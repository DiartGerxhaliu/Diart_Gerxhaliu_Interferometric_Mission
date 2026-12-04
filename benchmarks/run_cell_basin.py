"""Exact-score cell-jump search with greedy run-best updates and random restarts."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from benchmarks.build_submission import save_candidate_progress
from benchmarks.run_optimization import EXPORT_REFERENCE, VERIFY_REFERENCE
from src.evaluation.cases import CASE_ORDER, get_case
from src.evaluation.constraints import (
    enforce_observation_bounds,
    is_inside_observation_bounds,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASE_ORDER, default="hard")
    parser.add_argument("--evaluations", type=int, default=100_000)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=239817)
    parser.add_argument("--stagnation-evaluations", type=int, default=500_000)
    parser.add_argument("--checkpoint-every", type=int, default=10_000)
    parser.add_argument("--target-score", type=float, default=None)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args(argv)


def make_cell_jump_batch(anchor, count, *, lower, upper, n_sat, grid_size,
                         inverse_map, rng, exploration):
    """Move selected satellites by requested observation-cell offsets."""
    anchors = np.asarray(anchor, dtype=np.float64)
    if anchors.ndim == 1:
        bases = np.repeat(
            anchors.reshape(1, 6, n_sat), count, axis=0
        )
    elif anchors.shape == (count, 6 * n_sat):
        bases = anchors.reshape(count, 6, n_sat).copy()
    else:
        raise ValueError("anchor must be one state vector or one vector per proposal")
    width = (upper - lower).reshape(6, n_sat)
    proposals = bases.copy()
    for row in range(count):
        if rng.random() < 0.12:
            proposals[row] = rng.uniform(lower, upper, size=6 * n_sat).reshape(6, n_sat)
            continue

        satellite_count = int(
            rng.choice([1, 1, 1, 2, 2, 3, 5, 8, 12, n_sat])
        )
        satellites = rng.choice(
            n_sat, size=min(satellite_count, n_sat), replace=False
        )
        cell_reach = float(rng.choice([1, 1, 1, 2, 3, 5, 8])) * exploration
        for satellite in satellites:
            desired_cells = np.zeros(9, dtype=np.float64)
            changed_axes = rng.choice(9, size=int(rng.choice([1, 1, 2, 3])), replace=False)
            desired_cells[changed_axes] = rng.choice(
                [-cell_reach, -1.0, 1.0, cell_reach], size=len(changed_axes)
            )
            delta_position = desired_cells * (2.0 / grid_size)
            delta_state = inverse_map @ delta_position
            proposals[row, :, satellite] += delta_state

        # Occasional velocity-space noise breaks correlations missed by the
        # projected-cell move while keeping most proposals interpretable.
        if rng.random() < 0.25:
            satellites = rng.choice(
                n_sat, size=min(3, n_sat), replace=False
            )
            proposals[row, 3:, satellites] += rng.normal(
                0.0, 0.03 * exploration, size=(3, len(satellites))
            ) * width[3:, satellites]

    return np.clip(proposals.reshape(count, 6 * n_sat), lower, upper)


def atomic_checkpoint(path, *, case_id, seed, total_evaluations, run_number,
                     stagnant, run_x, run_f, rng):
    temporary = path.with_name(path.stem + ".tmp.npz")
    try:
        np.savez_compressed(
            temporary,
            run_x=run_x,
            metadata=json.dumps({
                "case": case_id,
                "seed": int(seed),
                "total_evaluations": int(total_evaluations),
                "run_number": int(run_number),
                "stagnant": int(stagnant),
                "run_f": float(run_f),
                "rng_state": rng.bit_generator.state,
            }),
        )
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def verify_and_save(case_id, candidate, proposed_fitness, evaluations, seed,
                    maps, n_sat, temp_dir):
    if not is_inside_observation_bounds(candidate, maps, n_sat):
        raise RuntimeError("Proposed best candidate violates observation bounds")
    candidate_path = Path(temp_dir) / "candidate.npz"
    verified_path = Path(temp_dir) / "verified.npz"
    np.savez_compressed(candidate_path, x=np.asarray(candidate, dtype=np.float64))
    subprocess.run(
        [sys.executable, "-c", VERIFY_REFERENCE, case_id,
         str(candidate_path), str(verified_path)], check=True
    )
    with np.load(verified_path, allow_pickle=False) as saved:
        cpu_fitness = float(saved["reference_fitness"])
        observation_scores = np.asarray(saved["observation_scores"], dtype=np.float64)
    if not np.isclose(cpu_fitness, proposed_fitness, rtol=1e-8, atol=1e-10):
        raise RuntimeError(f"CPU/GPU score mismatch: {cpu_fitness} vs {proposed_fitness}")
    save_candidate_progress(
        case_id,
        candidate,
        cpu_fitness,
        replace_if=lambda fields: cpu_fitness < float(
            fields.get("fitness", np.asarray(np.inf))
        ),
        algorithm="cell-basin",
        seed=seed,
        iterations=evaluations,
        observation_scores=observation_scores,
    )


def main(argv=None):
    args = parse_args(argv)
    if min(args.evaluations, args.batch_size, args.stagnation_evaluations,
           args.checkpoint_every) < 1:
        raise ValueError("evaluation, batch, stagnation, and checkpoint values must be positive")

    import torch
    from src.evaluation.gpu import gpu_fitness_batch

    if not torch.cuda.is_available():
        raise RuntimeError("cell-basin requires CUDA")

    case_id = args.case
    spec = get_case(case_id)
    n_sat = int(spec["n_sat"])
    rng = np.random.default_rng(args.seed)
    case_dir = Path("results/cases")
    log_dir = Path("results/logs")
    case_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    log_path = log_dir / f"{case_id}_cell-basin_{stamp}.log"
    checkpoint = case_dir / f"{case_id}_cell_basin_checkpoint.npz"
    best_path = case_dir / f"{case_id}_min_best.npz"

    with log_path.open("a", encoding="utf-8", buffering=1) as log:
        def emit(message):
            print(message, flush=True)
            log.write(message.rstrip("\n") + "\n")

        with tempfile.TemporaryDirectory(prefix="esa_cell_basin_") as temp_dir:
            temp_dir = Path(temp_dir)
            reference_path = temp_dir / "reference.npz"
            subprocess.run(
                [sys.executable, "-c", EXPORT_REFERENCE, case_id, str(reference_path)],
                check=True,
            )
            with np.load(reference_path, allow_pickle=False) as data:
                lower = np.asarray(data["lower_bounds"], dtype=np.float64)
                upper = np.asarray(data["upper_bounds"], dtype=np.float64)
                stms = np.asarray(data["stms"], dtype=np.float64)
                grid_size = int(data["grid_size"])
                inflation = float(data["inflation_factor"])
                maps = np.stack([
                    matrix[:3] / (inflation if epoch else 1.0)
                    for epoch, matrix in enumerate(stms)
                ])
                reference = SimpleNamespace(
                    stms=stms,
                    n_sat=n_sat,
                    grid_size=grid_size,
                    n_meas=int(data["n_meas"]),
                    scaling_factor=float(data["scaling_factor"]),
                    inflation_factor=inflation,
                )
            inverse_map = np.linalg.pinv(maps.reshape(-1, 6))

            # Scores depend only on the exact discrete cell assignment. The
            # bounded cache avoids rescoring repeated assignments within a run.
            cache = OrderedDict()
            cache_limit = 550_000
            exact_evaluations = 0

            def cells_for(candidates):
                states = candidates.reshape(-1, 6, n_sat).transpose(0, 2, 1)
                positions = np.einsum("eij,bnj->beni", maps, states)
                valid = (positions > -1.0).all(axis=-1) & (positions < 1.0).all(axis=-1)
                cells = (positions * grid_size / 2 + grid_size // 2).astype(np.int16)
                cells[~valid] = -1
                return cells.transpose(0, 2, 1, 3)

            def evaluate(candidates):
                nonlocal exact_evaluations
                candidates = np.asarray(candidates, dtype=np.float64).copy()
                enforce_observation_bounds(candidates, maps, n_sat)
                signatures = cells_for(candidates)
                keys = [row.tobytes() for row in signatures]
                values = np.empty(len(candidates), dtype=np.float64)
                new_mask = np.zeros(len(candidates), dtype=bool)
                pending = {}
                for i, key in enumerate(keys):
                    if key in cache:
                        values[i] = cache[key]
                    elif key in pending:
                        pending[key].append(i)
                    else:
                        pending[key] = [i]
                if pending:
                    first_rows = [indices[0] for indices in pending.values()]
                    scores = gpu_fitness_batch(
                        candidates[first_rows], reference
                    ).detach().cpu().numpy()
                    exact_evaluations += len(first_rows)
                    for (key, rows), score in zip(pending.items(), scores):
                        cache[key] = float(score)
                        values[rows] = float(score)
                        new_mask[rows[0]] = True
                    while len(cache) > cache_limit:
                        cache.popitem(last=False)
                return values, candidates, new_mask, signatures

            global_x = None
            global_f = float("inf")
            if best_path.exists():
                with np.load(best_path, allow_pickle=False) as saved:
                    global_x = np.asarray(saved["x"], dtype=np.float64).copy()
                    global_f = float(saved["fitness"])

            run_number = 1
            stagnant = 0
            run_x = None
            run_f = float("inf")
            resumed = False
            if args.resume and checkpoint.exists():
                with np.load(checkpoint, allow_pickle=False) as saved:
                    metadata = json.loads(str(saved["metadata"].item()))
                    if metadata["case"] != case_id or int(metadata["seed"]) != args.seed:
                        raise ValueError("cell-basin checkpoint case/seed mismatch")
                    run_x = np.asarray(saved["run_x"], dtype=np.float64).copy()
                    run_f = float(metadata["run_f"])
                    run_number = int(metadata["run_number"])
                    stagnant = int(metadata["stagnant"])
                    exact_evaluations = int(metadata["total_evaluations"])
                    rng.bit_generator.state = metadata["rng_state"]
                    resumed = True
                run_key = cells_for(run_x[None, :])[0].tobytes()
                cache[run_key] = run_f
                emit(f"Resume run {run_number}; run best={run_f:.12g}; saved global best={global_f:.12g}")
            else:
                start = rng.uniform(lower, upper, size=(1, 6 * n_sat))
                values, start, new_mask, _ = evaluate(start)
                run_x = start[0].copy()
                run_f = float(values[0])
                exact_evaluations += 0  # evaluate() already counted actual GPU calls
                if run_f < global_f:
                    verify_and_save(
                        case_id, run_x, run_f, exact_evaluations, args.seed,
                        maps, n_sat, temp_dir,
                    )
                    global_x, global_f = run_x.copy(), run_f
                    emit(f"evaluation {exact_evaluations:,}: global best {global_f:.12g}")
                emit(f"random start run={run_number}; run_best={run_f:.12g}; global_best={global_f:.12g}")

            segment_start = exact_evaluations if resumed else 0
            last_report = segment_start
            started = time.time()
            while (
                exact_evaluations - segment_start < args.evaluations
                and (args.target_score is None or global_f > args.target_score)
            ):
                remaining = args.evaluations - (exact_evaluations - segment_start)
                count = min(args.batch_size, remaining)
                exploration = 1.0 + 3.0 * min(
                    1.0, stagnant / args.stagnation_evaluations
                )
                run_count = (count + 1) // 2
                polish_count = count - run_count
                run_proposals = make_cell_jump_batch(
                    run_x,
                    run_count,
                    lower=lower,
                    upper=upper,
                    n_sat=n_sat,
                    grid_size=grid_size,
                    inverse_map=inverse_map,
                    rng=rng,
                    exploration=exploration,
                )
                proposal_parts = [run_proposals]
                if polish_count:
                    polish_anchors = np.repeat(
                        global_x[None, :], polish_count, axis=0
                    )
                    # Recombine blocks from the randomized run-best into the
                    # incumbent basin. This transfers good satellite subsets
                    # while the exact score remains the sole acceptance rule.
                    for row in range(polish_count):
                        if rng.random() < 0.30:
                            donor_count = int(rng.choice([1, 2, 3, 5, 8, 12]))
                            donor_satellites = rng.choice(
                                n_sat,
                                size=min(donor_count, n_sat),
                                replace=False,
                            )
                            target_states = polish_anchors[row].reshape(6, n_sat)
                            donor_states = run_x.reshape(6, n_sat)
                            target_states[:, donor_satellites] = donor_states[
                                :, donor_satellites
                            ]
                    polish_proposals = make_cell_jump_batch(
                        polish_anchors,
                        polish_count,
                        lower=lower,
                        upper=upper,
                        n_sat=n_sat,
                        grid_size=grid_size,
                        inverse_map=inverse_map,
                        rng=rng,
                        exploration=exploration,
                    )
                    proposal_parts.append(polish_proposals)
                proposals = np.concatenate(proposal_parts, axis=0)
                scores, proposals, newly_scored, _ = evaluate(proposals)

                # Apply observations in proposal order. Run-best only moves down;
                # duplicate cell patterns do not count toward the stagnation cap.
                for row, score in enumerate(scores):
                    score = float(score)
                    if newly_scored[row]:
                        if row < run_count:
                            if score < run_f - 1e-14:
                                run_x = proposals[row].copy()
                                run_f = score
                                stagnant = 0
                            else:
                                stagnant += 1
                        if score < global_f - 1e-14:
                            verify_and_save(
                                case_id,
                                proposals[row],
                                score,
                                exact_evaluations,
                                args.seed,
                                maps,
                                n_sat,
                                temp_dir,
                            )
                            global_x, global_f = proposals[row].copy(), score
                            emit(
                                f"evaluation {exact_evaluations:,}: global best {global_f:.12g}"
                            )

                if stagnant >= args.stagnation_evaluations:
                    emit(
                        f"RESTART run={run_number}; run_best={run_f:.12g}; "
                        f"stagnant unique evaluations={stagnant}; new randomized valid start"
                    )
                    run_number += 1
                    cache.clear()
                    start = rng.uniform(lower, upper, size=(1, 6 * n_sat))
                    values, start, _, _ = evaluate(start)
                    run_x = start[0].copy()
                    run_f = float(values[0])
                    stagnant = 0
                    if run_f < global_f - 1e-14:
                        verify_and_save(
                            case_id, run_x, run_f, exact_evaluations, args.seed,
                            maps, n_sat, temp_dir,
                        )
                        global_x, global_f = run_x.copy(), run_f
                        emit(f"evaluation {exact_evaluations:,}: global best {global_f:.12g}")

                if exact_evaluations - last_report >= args.checkpoint_every:
                    atomic_checkpoint(
                        checkpoint,
                        case_id=case_id,
                        seed=args.seed,
                        total_evaluations=exact_evaluations,
                        run_number=run_number,
                        stagnant=stagnant,
                        run_x=run_x,
                        run_f=run_f,
                        rng=rng,
                    )
                    emit(
                        f"progress {exact_evaluations-segment_start:,}/{args.evaluations:,} "
                        f"exact evaluations; best_this_run={run_f:.12g}; "
                        f"saved_global_best={global_f:.12g}; "
                        f"stagnant={stagnant:,}; run={run_number}; "
                        f"elapsed={time.time()-started:.1f}s"
                    )
                    last_report = exact_evaluations

            atomic_checkpoint(
                checkpoint,
                case_id=case_id,
                seed=args.seed,
                total_evaluations=exact_evaluations,
                run_number=run_number,
                stagnant=stagnant,
                run_x=run_x,
                run_f=run_f,
                rng=rng,
            )
            emit(
                f"complete; exact evaluations={exact_evaluations-segment_start:,}; "
                f"best_this_run={run_f:.12g}; saved_global_best={global_f:.12g}; "
                f"restarts={run_number-1}; checkpoint={checkpoint}; log={log_path}"
            )


if __name__ == "__main__":
    main()
