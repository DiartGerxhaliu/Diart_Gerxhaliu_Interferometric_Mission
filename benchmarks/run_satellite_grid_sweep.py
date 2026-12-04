"""Exhaustively sweep one satellite's initial position over every grid cell."""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from benchmarks.build_submission import save_candidate_progress
from src.evaluation.cases import CASE_ORDER, make_reference_problem
from src.evaluation.constraints import (
    enforce_observation_bounds,
    is_inside_observation_bounds,
    observation_position_maps,
)


RESULTS = Path("results")


def grid_cell_centers(grid_size: int) -> np.ndarray:
    """Return xyz centers that map to all grid indices under ESA's int cast."""
    center = grid_size // 2
    offsets = np.arange(grid_size, dtype=np.float64) - center
    # The evaluator adds the grid center before casting to int. Therefore the
    # midpoint for index i is i + 0.5 before subtracting that grid center.
    # Keep edge centers strictly inside [-1, 1), as the evaluator excludes
    # points on the edges.
    scaled = offsets + 0.5
    values = np.clip(2.0 * scaled / grid_size, -1.0 + 1e-10, 1.0 - 1e-10)
    return np.stack(np.meshgrid(values, values, values, indexing="ij"), axis=-1).reshape(-1, 3)


def feasible_satellite_cells(cell_positions, velocity, position_maps):
    """Filter target initial cells whose propagated positions remain valid."""
    maps = np.asarray(position_maps, dtype=np.float64)
    velocity = np.asarray(velocity, dtype=np.float64)
    propagated = np.einsum("tij,nj->nti", maps[:, :, :3], cell_positions)
    propagated += np.einsum("tij,j->ti", maps[:, :, 3:], velocity)[None, :, :]
    return np.all(np.abs(propagated) < 1.0, axis=(1, 2))


def pair_replacement_candidates(base, satellite_a, satellite_b, cells_a, cells_b,
                                n_sat):
    """Build every combination of two satellites' proposed initial cells."""
    cells_a = np.asarray(cells_a, dtype=np.float64).reshape(-1, 3)
    cells_b = np.asarray(cells_b, dtype=np.float64).reshape(-1, 3)
    base = np.asarray(base, dtype=np.float64)
    out = np.broadcast_to(base, (len(cells_a) * len(cells_b), len(base))).copy()
    rows_a = np.repeat(np.arange(len(cells_a)), len(cells_b))
    rows_b = np.tile(np.arange(len(cells_b)), len(cells_a))
    columns_a = [satellite_a, satellite_a + n_sat, satellite_a + 2 * n_sat]
    columns_b = [satellite_b, satellite_b + n_sat, satellite_b + 2 * n_sat]
    out[:, columns_a] = cells_a[rows_a]
    out[:, columns_b] = cells_b[rows_b]
    return out


def top_single_moves(base, satellite, all_cells, n_sat, udp, batch_size, top_k,
                     scorer):
    """Return the top exact-scoring single-satellite cell replacements."""
    columns = np.asarray(
        [satellite, satellite + n_sat, satellite + 2 * n_sat], dtype=np.int64
    )
    retained = []
    for first in range(0, len(all_cells), batch_size):
        cells = all_cells[first : first + batch_size]
        candidates = np.broadcast_to(base, (len(cells), len(base))).copy()
        candidates[:, columns] = cells
        fitness, observations = scorer(candidates)
        sums = observations.sum(axis=1)
        order = np.lexsort((np.arange(len(fitness)), -sums, fitness))[:top_k]
        retained.extend(
            (
                float(fitness[index]),
                -float(sums[index]),
                tuple(float(value) for value in cells[index]),
            )
            for index in order
        )
        retained = sorted(set(retained))[:top_k]
    return np.asarray([entry[2] for entry in retained], dtype=np.float64)


def atomic_checkpoint(path, *, case_id, current, current_fitness, current_observations,
                      sweep, next_satellite, evaluations, restarts, rng):
    temporary = path.with_name(path.stem + ".tmp.npz")
    try:
        np.savez_compressed(
            temporary,
            case_id=case_id,
            current=current,
            current_fitness=current_fitness,
            current_observations=current_observations,
            sweep=sweep,
            next_satellite=next_satellite,
            evaluations=evaluations,
            restarts=restarts,
            rng_state=json.dumps(rng.bit_generator.state),
        )
        for attempt in range(5):
            try:
                os.replace(temporary, path)
                break
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.05 * (attempt + 1))
    finally:
        if temporary.exists():
            temporary.unlink()


def random_restart(current, lower, upper, position_maps, n_sat, rng, count):
    """Perturb several complete satellite states, then restore validity."""
    for _ in range(200):
        candidate = np.asarray(current, dtype=np.float64).copy()
        states = candidate.reshape(6, n_sat)
        satellites = rng.choice(n_sat, size=min(count, n_sat), replace=False)
        states[:, satellites] = rng.uniform(
            lower.reshape(6, n_sat)[:, satellites],
            upper.reshape(6, n_sat)[:, satellites],
        )
        enforce_observation_bounds(candidate, position_maps, n_sat)
        if is_inside_observation_bounds(candidate, position_maps, n_sat):
            return candidate
    raise RuntimeError("Could not generate a valid satellite-state restart.")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASE_ORDER, default="hard")
    parser.add_argument("--target-score", type=float, default=-1.6)
    parser.add_argument("--evaluations", type=int, default=None,
                        help="optional per-segment budget; omit to keep searching")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--pair-top-k", type=int, default=12,
                        help="single-cell alternatives per satellite for pair search")
    parser.add_argument("--random-restart-satellites", type=int, default=4)
    parser.add_argument("--seed", type=int, default=239817)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args(argv)


def run(args):
    import torch

    from src.evaluation.gpu import gpu_fitness_batch

    if not torch.cuda.is_available():
        raise RuntimeError("satellite-grid-sweep requires CUDA.")
    if args.batch_size < 1 or args.random_restart_satellites < 1 or args.pair_top_k < 1:
        raise ValueError("batch-size, pair-top-k, and random-restart-satellites must be positive.")
    if args.evaluations is not None and args.evaluations < 1:
        raise ValueError("evaluations must be positive when supplied.")

    case_id = args.case
    udp = make_reference_problem(case_id)
    n_sat = int(udp.n_sat)
    maps = observation_position_maps(udp.stms, udp.inflation_factor)
    lower, upper = (np.asarray(bound, dtype=np.float64) for bound in udp.get_bounds())
    all_cells = grid_cell_centers(int(udp.grid_size))
    best_path = RESULTS / "cases" / f"{case_id}_min_best.npz"
    checkpoint = RESULTS / "cases" / f"{case_id}_satellite_grid_sweep.npz"
    log_dir = RESULTS / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    log_path = log_dir / f"{case_id}_satellite-grid-sweep_{stamp}.log"
    rng = np.random.default_rng(args.seed)

    with np.load(best_path, allow_pickle=False) as saved:
        best_x = np.asarray(saved["x"], dtype=np.float64).copy()
        best_fitness = float(saved["fitness"])
    official_best = float(udp.fitness(best_x.tolist())[0])
    if not np.isclose(official_best, best_fitness, rtol=1e-8, atol=1e-10):
        raise RuntimeError(
            f"Saved candidate score {best_fitness} differs from ESA score {official_best}."
        )
    if not is_inside_observation_bounds(best_x, maps, n_sat):
        raise RuntimeError("Saved best candidate violates current observation-bound validation.")

    current = best_x.copy()
    current_fitness = best_fitness
    current_observations = np.asarray(
        [udp.fitness(current.tolist())[0]], dtype=np.float64
    )
    # The per-epoch scores are fetched from the exact local helper after GPU
    # initialization below; checkpointing starts only after that initialization.
    sweep = 0
    next_satellite = 0
    evaluations = 0
    restarts = 0

    if args.resume and checkpoint.is_file():
        with np.load(checkpoint, allow_pickle=False) as saved:
            if str(saved["case_id"].item()) == case_id:
                current = np.asarray(saved["current"], dtype=np.float64).copy()
                current_fitness = float(saved["current_fitness"])
                current_observations = np.asarray(saved["current_observations"], dtype=np.float64)
                sweep = int(saved["sweep"])
                next_satellite = int(saved["next_satellite"])
                evaluations = int(saved["evaluations"])
                restarts = int(saved["restarts"])
                rng.bit_generator.state = json.loads(str(saved["rng_state"].item()))

    started = time.perf_counter()
    with log_path.open("a", encoding="utf-8", buffering=1) as log:
        def emit(message):
            print(message, flush=True)
            log.write(message.rstrip("\n") + "\n")

        emit(
            f"satellite-grid-sweep; case={case_id}; seed={args.seed}; "
            f"GPU={torch.cuda.get_device_name(0)}; cells/satellite={len(all_cells)}; "
            f"starting={current_fitness:.12g}; target={args.target_score:.12g}"
        )

        # GPU returns all three observation scores, while the saved score is
        # always checked against the official CPU UDP.
        _, observations = gpu_fitness_batch(
            current, udp, return_observation_scores=True
        )
        current_observations = observations.detach().cpu().numpy()[0]
        initial_gpu = float(
            gpu_fitness_batch(current, udp).detach().cpu().numpy()[0]
        )
        if not np.isclose(initial_gpu, current_fitness, rtol=1e-8, atol=1e-10):
            raise RuntimeError("GPU and official CPU scores disagree at initialization.")

        def score_population(candidates):
            scores, obs = gpu_fitness_batch(
                candidates, udp, return_observation_scores=True
            )
            return scores.detach().cpu().numpy(), obs.detach().cpu().numpy()

        while args.evaluations is None or evaluations < args.evaluations:
            if best_fitness <= args.target_score:
                emit(f"TARGET REACHED: verified global best {best_fitness:.12g}")
                return best_fitness

            if next_satellite >= n_sat:
                sweep += 1
                next_satellite = 0
                pair_estimate = (
                    n_sat * len(all_cells)
                    + (n_sat * (n_sat - 1) // 2) * args.pair_top_k**2
                )
                if (
                    args.evaluations is None
                    or evaluations + pair_estimate <= args.evaluations
                ):
                    pair_base = current.copy()
                    pair_key = (
                        current_fitness,
                        -float(current_observations.sum()),
                    )
                    pair_candidate = None
                    pair_fitness = current_fitness
                    pair_observations = current_observations.copy()
                    move_cells = []
                    for satellite in range(n_sat):
                        moves = top_single_moves(
                            pair_base,
                            satellite,
                            all_cells,
                            n_sat,
                            udp,
                            args.batch_size,
                            args.pair_top_k,
                            score_population,
                        )
                        evaluations += len(all_cells)
                        move_cells.append(moves)
                        if satellite % 5 == 4 or satellite == n_sat - 1:
                            emit(
                                f"pair shortlist: {satellite + 1}/{n_sat} satellites; "
                                f"evals={evaluations:,}"
                            )

                    pair_columns = [
                        np.asarray(
                            [satellite, satellite + n_sat, satellite + 2 * n_sat],
                            dtype=np.int64,
                        )
                        for satellite in range(n_sat)
                    ]
                    for satellite_a in range(n_sat):
                        for satellite_b in range(satellite_a + 1, n_sat):
                            candidates = pair_replacement_candidates(
                                pair_base,
                                satellite_a,
                                satellite_b,
                                move_cells[satellite_a],
                                move_cells[satellite_b],
                                n_sat,
                            )
                            for first in range(0, len(candidates), args.batch_size):
                                batch = candidates[first : first + args.batch_size]
                                fitness, obs = score_population(batch)
                                evaluations += len(batch)
                                sums = obs.sum(axis=1)
                                order = np.lexsort((-sums, fitness))
                                index = int(order[0])
                                key = (float(fitness[index]), -float(sums[index]))
                                if key < pair_key:
                                    pair_key = key
                                    pair_candidate = batch[index].copy()
                                    pair_fitness = key[0]
                                    pair_observations = obs[index].copy()

                    if pair_candidate is not None:
                        current = pair_candidate
                        current_fitness = pair_fitness
                        current_observations = pair_observations
                        emit(
                            f"pair sweep found a better current configuration: "
                            f"{current_fitness:.12g}; exact evaluations={evaluations:,}"
                        )
                        if (
                            current_fitness < best_fitness
                            and is_inside_observation_bounds(current, maps, n_sat)
                        ):
                            cpu_score = float(udp.fitness(current.tolist())[0])
                            if not np.isclose(
                                cpu_score, current_fitness, rtol=1e-8, atol=1e-10
                            ):
                                raise RuntimeError(
                                    "Paired candidate failed official CPU verification."
                                )
                            save_candidate_progress(
                                case_id,
                                current,
                                cpu_score,
                                algorithm="satellite-grid-sweep-pairs",
                                seed=args.seed,
                                iterations=evaluations,
                                sweep=sweep,
                                observation_scores=current_observations,
                            )
                            best_x = current.copy()
                            best_fitness = cpu_score
                            emit(f"*** VERIFIED GLOBAL BEST {best_fitness:.12g} ***")
                    else:
                        emit(
                            f"pair sweep found no better current configuration; "
                            f"exact evaluations={evaluations:,}"
                        )
                # A completed sweep with no official improvement starts a
                # fresh, independently perturbed basin; the global best stays safe.
                if current_fitness >= best_fitness:
                    current = random_restart(
                        best_x, lower, upper, maps, n_sat, rng,
                        args.random_restart_satellites,
                    )
                    score = gpu_fitness_batch(
                        current, udp, return_observation_scores=True
                    )
                    current_fitness = float(score[0].detach().cpu().numpy()[0])
                    current_observations = score[1].detach().cpu().numpy()[0]
                    evaluations += 1
                    restarts += 1
                    if not np.isclose(
                        current_fitness,
                        float(udp.fitness(current.tolist())[0]),
                        rtol=1e-8,
                        atol=1e-10,
                    ):
                        raise RuntimeError("Restart candidate failed official CPU verification.")
                    emit(
                        f"restart {restarts}: sweep={sweep}; "
                        f"start={current_fitness:.12g}; global={best_fitness:.12g}"
                    )

            sat = next_satellite
            states = current.reshape(6, n_sat).T
            # The ESA evaluator allows satellites to leave the observation
            # cube; it simply omits them from that observation's occupancy.
            # Search all 21^3 input-position cells and reserve the repository's
            # stricter all-observations check for promotion to saved results.
            target_cells = all_cells

            position_columns = np.asarray([sat, sat + n_sat, sat + 2 * n_sat])
            chosen = None
            chosen_fitness = current_fitness
            chosen_observations = current_observations.copy()
            chosen_key = (current_fitness, -float(current_observations.sum()))
            scanned = 0
            score_before_satellite = current_fitness

            for first in range(0, len(target_cells), args.batch_size):
                if args.evaluations is not None and evaluations >= args.evaluations:
                    break
                cells = target_cells[first : first + args.batch_size]
                if args.evaluations is not None:
                    remaining = args.evaluations - evaluations
                    cells = cells[:remaining]
                    if not len(cells):
                        break
                candidates = np.broadcast_to(current, (len(cells), len(current))).copy()
                candidates[:, position_columns] = cells
                scores, obs = gpu_fitness_batch(
                    candidates, udp, return_observation_scores=True
                )
                fitness = scores.detach().cpu().numpy()
                observations = obs.detach().cpu().numpy()
                evaluations += len(candidates)
                scanned += len(candidates)
                sums = observations.sum(axis=1)
                local_order = np.lexsort((-sums, fitness))
                best_row = int(local_order[0])
                key = (float(fitness[best_row]), -float(sums[best_row]))
                if key < chosen_key:
                    chosen = candidates[best_row].copy()
                    chosen_fitness = key[0]
                    chosen_observations = observations[best_row].copy()
                    chosen_key = key

                if evaluations % 50_000 < len(candidates):
                    emit(
                        f"progress evals={evaluations:,}; sweep={sweep}; "
                        f"satellite={sat + 1}/{n_sat}; current={current_fitness:.12g}; "
                        f"global={best_fitness:.12g}; valid_cells={len(target_cells):,}"
                    )

            if chosen is not None:
                current = chosen
                current_fitness = chosen_fitness
                current_observations = chosen_observations
                if current_fitness < best_fitness:
                    if is_inside_observation_bounds(current, maps, n_sat):
                        cpu_score = float(udp.fitness(current.tolist())[0])
                        if not np.isclose(cpu_score, current_fitness, rtol=1e-8, atol=1e-10):
                            raise RuntimeError(
                                f"GPU/CPU mismatch before promotion: {current_fitness} vs {cpu_score}."
                            )
                        save_candidate_progress(
                            case_id,
                            current,
                            cpu_score,
                            algorithm="satellite-grid-sweep",
                            seed=args.seed,
                            iterations=evaluations,
                            sweep=sweep,
                            satellite=sat,
                            observation_scores=current_observations,
                        )
                        best_x = current.copy()
                        best_fitness = cpu_score
                        emit(
                            f"*** VERIFIED GLOBAL BEST {best_fitness:.12g}; "
                            f"sweep={sweep}; satellite={sat + 1}; "
                            f"observations={np.array2string(current_observations, precision=9)} ***"
                        )
                    else:
                        emit(
                            f"candidate beats global on ESA score ({current_fitness:.12g}) "
                            "but fails the preserved local save check; continuing from it"
                        )

            emit(
                f"satellite {sat + 1}/{n_sat}: scanned={scanned:,}/"
                f"{len(target_cells):,} feasible position cells; "
                f"current={current_fitness:.12g}; global={best_fitness:.12g}; "
                f"improved_current={'yes' if current_fitness < score_before_satellite else 'no'}"
            )

            # If a segment ended partway through this satellite's complete
            # candidate set, resume that same satellite on the next segment.
            if scanned >= len(target_cells):
                next_satellite += 1
            atomic_checkpoint(
                checkpoint,
                case_id=case_id,
                current=current,
                current_fitness=current_fitness,
                current_observations=current_observations,
                sweep=sweep,
                next_satellite=next_satellite,
                evaluations=evaluations,
                restarts=restarts,
                rng=rng,
            )

        emit(
            f"segment complete; evaluations={evaluations:,}; sweeps={sweep}; "
            f"restarts={restarts}; verified_global_best={best_fitness:.12g}; "
            f"elapsed={time.perf_counter() - started:.1f}s; checkpoint={checkpoint}"
        )
        return best_fitness


def main(argv=None):
    args = parse_args(argv)
    try:
        run(args)
    except KeyboardInterrupt:
        print("Interrupted; the latest complete satellite checkpoint is preserved.", flush=True)


if __name__ == "__main__":
    main()
