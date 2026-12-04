"""GPU large-neighborhood search with annealed multi-satellite replacements."""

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
from src.evaluation.constraints import is_inside_observation_bounds, observation_position_maps


def project_states_inside(states, maps):
    positions = np.einsum("tij,bnj->btni", maps, states)
    maximum = np.max(np.abs(positions), axis=(1, 2, 3))
    scale = np.minimum(1.0, (1.0 - 1e-9) / np.maximum(maximum, 1e-300))
    return states * scale[:, None, None]


def block_trials(current, count, n_sat, lower, upper, maps, rng):
    """Replace a random block of full satellite states in each candidate."""
    base = np.asarray(current, dtype=np.float64).reshape(6, n_sat).T
    candidates = np.broadcast_to(current, (count, 6 * n_sat)).copy()
    states = candidates.reshape(count, 6, n_sat).transpose(0, 2, 1)
    ranges = upper - lower
    all_sizes = np.asarray([2, 3, 4, 6, 8, 12, 16, 24, 32, n_sat])
    all_probabilities = np.asarray([0.13, 0.16, 0.16, 0.15, 0.12, 0.1, 0.08, 0.05, 0.03, 0.02])
    size_mask = all_sizes <= n_sat
    block_sizes = all_sizes[size_mask]
    probabilities = all_probabilities[size_mask]
    probabilities /= probabilities.sum()
    sizes = rng.choice(block_sizes, size=count, p=probabilities)
    for row, size in enumerate(sizes):
        satellites = rng.choice(n_sat, size=int(size), replace=False)
        local_mask = rng.random(int(size)) < 0.65
        proposed = rng.uniform(lower, upper, size=(int(size), 6))
        if np.any(local_mask):
            scales = np.exp(rng.uniform(np.log(0.01), np.log(1.5), size=int(local_mask.sum())))
            proposed[local_mask] = (
                base[satellites[local_mask]]
                + rng.normal(size=(int(local_mask.sum()), 6))
                * ranges[None, :]
                * scales[:, None]
            )
        proposed = np.clip(proposed, lower, upper)
        # Project only this row's selected states, so untouched satellites stay exact.
        mapped = np.einsum("tij,nj->nti", maps, proposed)
        maxima = np.max(np.abs(mapped), axis=(1, 2))
        factors = np.minimum(1.0, (1.0 - 1e-9) / np.maximum(maxima, 1e-300))
        states[row, satellites] = proposed * factors[:, None]
    return candidates


def atomic_save(path, **data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp.npz")
    try:
        np.savez_compressed(temporary, **data)
        for attempt in range(5):
            try:
                os.replace(temporary, path)
                return
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.05 * (attempt + 1))
    finally:
        if temporary.exists():
            temporary.unlink()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASE_ORDER, default="hard")
    parser.add_argument("--target-score", type=float, default=-1.6)
    parser.add_argument("--evaluations", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args(argv)


def run(args):
    import torch

    from src.evaluation.gpu import gpu_fitness_batch

    if not torch.cuda.is_available():
        raise RuntimeError("satellite-block-anneal requires CUDA.")
    if args.batch_size < 1 or (args.evaluations is not None and args.evaluations < 1):
        raise ValueError("batch-size and evaluations must be positive.")
    case = args.case
    udp = make_reference_problem(case)
    n_sat = int(udp.n_sat)
    maps = observation_position_maps(udp.stms, udp.inflation_factor)
    lower_all, upper_all = (np.asarray(v, dtype=np.float64) for v in udp.get_bounds())
    lower = np.asarray([lower_all[i * n_sat] for i in range(6)])
    upper = np.asarray([upper_all[i * n_sat] for i in range(6)])
    best_path = Path("results/cases") / f"{case}_min_best.npz"
    checkpoint = Path("results/cases") / f"{case}_satellite_block_anneal.npz"
    logs = Path("results/logs")
    logs.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    log_path = logs / f"{case}_satellite-block-anneal_{stamp}.log"
    rng = np.random.default_rng(args.seed)

    with np.load(best_path, allow_pickle=False) as saved:
        global_x = np.asarray(saved["x"], dtype=np.float64).copy()
        global_fit = float(saved["fitness"])
    official = float(udp.fitness(global_x.tolist())[0])
    if not np.isclose(official, global_fit, rtol=1e-8, atol=1e-10):
        raise RuntimeError("Saved global candidate disagrees with official CPU evaluator.")
    if not is_inside_observation_bounds(global_x, maps, n_sat):
        raise RuntimeError("Saved global candidate fails current local validity check.")

    current = global_x.copy()
    current_fit = global_fit
    current_obs = None
    temperature = 0.01
    evaluations = 0
    iterations = 0
    accepted_worse = 0
    if args.resume and checkpoint.is_file():
        with np.load(checkpoint, allow_pickle=False) as saved:
            if str(saved["case"].item()) == case:
                current = np.asarray(saved["current"], dtype=np.float64).copy()
                current_fit = float(udp.fitness(current.tolist())[0])
                current_obs = np.asarray(saved["observations"], dtype=np.float64)
                temperature = float(saved["temperature"])
                evaluations = int(saved["evaluations"])
                iterations = int(saved["iterations"])
                accepted_worse = int(saved["accepted_worse"])
                rng.bit_generator.state = json.loads(str(saved["rng_state"].item()))

    started = time.perf_counter()
    with log_path.open("a", encoding="utf-8", buffering=1) as log:
        def emit(message):
            print(message, flush=True)
            log.write(message.rstrip("\n") + "\n")

        def score(rows):
            f, obs = gpu_fitness_batch(rows, udp, return_observation_scores=True)
            return f.detach().cpu().numpy(), obs.detach().cpu().numpy()

        if current_obs is None:
            _, obs = score(current[None, :])
            current_obs = obs[0]
        gpu_best, _ = score(global_x[None, :])
        if not np.isclose(gpu_best[0], global_fit, rtol=1e-8, atol=1e-10):
            raise RuntimeError("GPU and official CPU evaluators disagree at startup.")
        emit(
            f"satellite-block-anneal; case={case}; GPU={torch.cuda.get_device_name(0)}; "
            f"seed={args.seed}; batch={args.batch_size}; global={global_fit:.12g}; "
            f"target={args.target_score:.12g}"
        )

        while args.evaluations is None or evaluations < args.evaluations:
            if global_fit <= args.target_score:
                emit(f"TARGET REACHED after official CPU verification: {global_fit:.12g}")
                return global_fit
            count = args.batch_size
            if args.evaluations is not None:
                count = min(count, args.evaluations - evaluations)
            trials = block_trials(current, count, n_sat, lower, upper, maps, rng)
            fitness, observations = score(trials)
            evaluations += count
            iterations += 1
            sums = observations.sum(axis=1)
            order = np.lexsort((-sums, fitness))
            best_i = int(order[0])
            trial_fit = float(fitness[best_i])
            trial = trials[best_i].copy()
            trial_obs = observations[best_i].copy()

            accept = trial_fit < current_fit
            if trial_fit == current_fit and sums[best_i] > np.sum(current_obs):
                accept = True
            if not accept and trial_fit > current_fit:
                delta = trial_fit - current_fit
                accept = rng.random() < np.exp(-delta / max(temperature, 1e-9))
                accepted_worse += int(accept)
            if accept:
                current = trial
                current_fit = trial_fit
                current_obs = trial_obs

            improved = False
            if trial_fit < global_fit and is_inside_observation_bounds(trial, maps, n_sat):
                verified = float(udp.fitness(trial.tolist())[0])
                if not np.isclose(verified, trial_fit, rtol=1e-8, atol=1e-10):
                    raise RuntimeError("Candidate failed official CPU verification.")
                save_candidate_progress(
                    case, trial, verified, algorithm="satellite-block-anneal",
                    seed=args.seed, iterations=evaluations, temperature=temperature,
                )
                global_x = trial.copy()
                global_fit = verified
                improved = True
                emit(f"*** VERIFIED GLOBAL BEST {global_fit:.12g} at eval {evaluations:,} ***")
            elif trial_fit < global_fit:
                emit(f"unpromoted candidate {trial_fit:.12g} failed preserved local validity check")

            # Raise heat after a long dry spell; cool after genuine progress.
            if improved:
                temperature = max(0.002, temperature * 0.8)
            elif iterations % 80 == 0:
                temperature = min(0.05, temperature * 1.35)

            atomic_save(
                checkpoint, case=np.asarray(case), current=current,
                current_fitness=current_fit, observations=current_obs,
                temperature=temperature, evaluations=evaluations,
                iterations=iterations, accepted_worse=accepted_worse,
                rng_state=np.asarray(json.dumps(rng.bit_generator.state)),
            )
            if iterations % 10 == 0 or improved:
                emit(
                    f"iter={iterations:,}; evals={evaluations:,}; current={current_fit:.12g}; "
                    f"batch_best={trial_fit:.12g}; global={global_fit:.12g}; "
                    f"temp={temperature:.5g}; worse_moves={accepted_worse}; "
                    f"elapsed={time.perf_counter() - started:.1f}s"
                )

        emit(
            f"segment complete; evals={evaluations:,}; iterations={iterations:,}; "
            f"verified_global={global_fit:.12g}; accepted_worse={accepted_worse}; "
            f"elapsed={time.perf_counter() - started:.1f}s; checkpoint={checkpoint}"
        )
        return global_fit


def main(argv=None):
    try:
        run(parse_args(argv))
    except KeyboardInterrupt:
        print("Interrupted; the latest checkpoint is preserved.", flush=True)


if __name__ == "__main__":
    main()
