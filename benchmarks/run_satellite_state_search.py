"""GPU search replacing one satellite's six-value state within ESA input bounds."""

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
def make_state_trials(base, satellite, n_sat, lower, upper, rng, count):
    """Mix local six-dimensional mutations with independent full-state draws."""
    current = np.asarray(base, dtype=np.float64).reshape(6, n_sat).T[satellite]
    ranges = upper - lower
    local_count = (count * 3) // 4
    global_count = count - local_count

    # Log-spaced scales cover tiny cell-boundary changes through large moves.
    scales = np.exp(rng.uniform(np.log(0.002), np.log(1.25), size=local_count))
    local = current + rng.normal(size=(local_count, 6)) * ranges * scales[:, None]
    global_draws = rng.uniform(lower, upper, size=(global_count, 6))
    states = np.concatenate((local, global_draws), axis=0)
    states = np.clip(states, lower, upper)
    trials = np.broadcast_to(base, (count, len(base))).copy()
    trials.reshape(count, 6, n_sat)[:, :, satellite] = states
    return trials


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
    parser.add_argument("--evaluations", type=int, default=None,
                        help="per-segment evaluation budget; omit for continuous search")
    parser.add_argument("--trials-per-satellite", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.001,
                        help="Metropolis temperature for neutral-plateau escape")
    parser.add_argument("--neutral-move-probability", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args(argv)


def run(args):
    import torch

    from src.evaluation.gpu import gpu_fitness_batch

    if not torch.cuda.is_available():
        raise RuntimeError("satellite-state-search requires CUDA.")
    if args.trials_per_satellite < 1 or args.batch_size < 1:
        raise ValueError("trial and batch sizes must be positive.")
    if args.evaluations is not None and args.evaluations < 1:
        raise ValueError("evaluations must be positive.")
    if not np.isfinite(args.temperature) or args.temperature <= 0:
        raise ValueError("temperature must be positive and finite.")
    if not 0 <= args.neutral_move_probability <= 1:
        raise ValueError("neutral-move-probability must be between 0 and 1.")

    case = args.case
    udp = make_reference_problem(case)
    n_sat = int(udp.n_sat)
    lower_all, upper_all = (np.asarray(bound, dtype=np.float64) for bound in udp.get_bounds())
    # This optimizer samples one complete satellite state, six values at once.
    lower = np.asarray([lower_all[i * n_sat] for i in range(6)])
    upper = np.asarray([upper_all[i * n_sat] for i in range(6)])
    best_path = Path("results/cases") / f"{case}_min_best.npz"
    checkpoint = Path("results/cases") / f"{case}_satellite_state_search.npz"
    log_dir = Path("results/logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    log_path = log_dir / f"{case}_satellite-state-search_{stamp}.log"
    rng = np.random.default_rng(args.seed)

    with np.load(best_path, allow_pickle=False) as saved:
        global_x = np.asarray(saved["x"], dtype=np.float64).copy()
        global_fitness = float(saved["fitness"])
    cpu_score = float(udp.fitness(global_x.tolist())[0])
    if not np.isclose(cpu_score, global_fitness, rtol=1e-8, atol=1e-10):
        raise RuntimeError("Saved candidate disagrees with the official CPU evaluator.")
    if np.any(global_x < lower_all) or np.any(global_x > upper_all):
        raise RuntimeError("Saved candidate violates ESA decision-vector bounds.")

    current = global_x.copy()
    current_fitness = global_fitness
    current_obs = None
    evaluations = 0
    sweep = 0
    next_satellite = 0
    if args.resume and checkpoint.is_file():
        with np.load(checkpoint, allow_pickle=False) as saved:
            if str(saved["case"].item()) == case:
                candidate = np.asarray(saved["current"], dtype=np.float64)
                fit = float(udp.fitness(candidate.tolist())[0])
                current = candidate.copy()
                current_fitness = fit
                current_obs = np.asarray(saved["observations"], dtype=np.float64)
                evaluations = int(saved["evaluations"])
                sweep = int(saved["sweep"])
                next_satellite = int(saved["next_satellite"])
                rng.bit_generator.state = json.loads(str(saved["rng_state"].item()))

    segment_start_evaluations = evaluations
    started = time.perf_counter()
    with log_path.open("a", encoding="utf-8", buffering=1) as log:
        def emit(message):
            print(message, flush=True)
            log.write(message.rstrip("\n") + "\n")

        def score(candidates):
            values, obs = gpu_fitness_batch(candidates, udp, return_observation_scores=True)
            return values.detach().cpu().numpy(), obs.detach().cpu().numpy()

        if current_obs is None:
            _, values = score(current[None, :])
            current_obs = values[0]
        device_score, _ = score(global_x[None, :])
        if not np.isclose(device_score[0], global_fitness, rtol=1e-8, atol=1e-10):
            raise RuntimeError("GPU and official CPU evaluators disagree at startup.")

        emit(
            f"satellite-state-search; case={case}; GPU={torch.cuda.get_device_name(0)}; "
            f"seed={args.seed}; trials/satellite={args.trials_per_satellite}; "
            f"verified_global={global_fitness:.12g}; target={args.target_score:.12g}"
        )

        while (
            args.evaluations is None
            or evaluations - segment_start_evaluations < args.evaluations
        ):
            if global_fitness <= args.target_score:
                emit(f"TARGET REACHED after CPU verification: {global_fitness:.12g}")
                return global_fitness

            if next_satellite >= n_sat:
                sweep += 1
                next_satellite = 0
                emit(f"completed sweep {sweep}; current={current_fitness:.12g}; global={global_fitness:.12g}")

            satellite = next_satellite
            remaining = args.trials_per_satellite
            trial_parts = []
            fitness_parts = []
            observation_parts = []
            while remaining and (
                args.evaluations is None
                or evaluations - segment_start_evaluations < args.evaluations
            ):
                count = min(args.batch_size, remaining)
                if args.evaluations is not None:
                    count = min(
                        count,
                        args.evaluations
                        - (evaluations - segment_start_evaluations),
                    )
                if count <= 0:
                    break
                trials = make_state_trials(
                    current, satellite, n_sat, lower, upper, rng, count
                )
                fitness, observations = score(trials)
                evaluations += count
                remaining -= count
                trial_parts.append(trials)
                fitness_parts.append(fitness)
                observation_parts.append(observations)

            winner = None
            move_kind = "hold"
            if trial_parts:
                trials = np.concatenate(trial_parts)
                fitness = np.concatenate(fitness_parts)
                observations = np.concatenate(observation_parts)
                sums = observations.sum(axis=1)
                order = np.lexsort((-sums, fitness))
                best_i = int(order[0])
                current_key = (current_fitness, -float(current_obs.sum()))
                best_key = (float(fitness[best_i]), -float(sums[best_i]))

                if best_key < current_key:
                    winner = trials[best_i].copy()
                    winner_obs = observations[best_i].copy()
                    move_kind = "improve"
                else:
                    # The score is discrete. A strict hill climber can inspect
                    # millions of points yet never leave a plateau because it
                    # refuses moves with equal fitness. Walk across neutral
                    # states, preferring ones with better secondary coverage.
                    neutral = np.flatnonzero(fitness == current_fitness)
                    if len(neutral) and rng.random() < args.neutral_move_probability:
                        neutral_sums = sums[neutral]
                        cutoff = np.quantile(neutral_sums, 0.75)
                        preferred = neutral[neutral_sums >= cutoff]
                        chosen = int(rng.choice(preferred))
                        winner = trials[chosen].copy()
                        winner_obs = observations[chosen].copy()
                        move_kind = "neutral"
                    else:
                        # Occasionally accept a nearby worse score so a series
                        # of satellite changes can cross a shallow basin wall.
                        deltas = fitness - current_fitness
                        eligible = np.flatnonzero(
                            (deltas > 0)
                            & (deltas <= max(4 * args.temperature, 0.002))
                        )
                        if len(eligible):
                            weights = np.exp(-deltas[eligible] / args.temperature)
                            weights /= weights.sum()
                            chosen = int(rng.choice(eligible, p=weights))
                            if rng.random() < float(
                                np.exp(-deltas[chosen] / args.temperature)
                            ):
                                winner = trials[chosen].copy()
                                winner_obs = observations[chosen].copy()
                                move_kind = "anneal"

            if winner is not None:
                current = winner
                current_fitness = float(udp.fitness(current.tolist())[0])
                current_obs = winner_obs
                if current_fitness < global_fitness:
                    verified = float(udp.fitness(current.tolist())[0])
                    if not np.isclose(verified, current_fitness, rtol=1e-8, atol=1e-10):
                        raise RuntimeError("Improved candidate failed official CPU verification.")
                    save_candidate_progress(
                        case, current, verified, algorithm="satellite-state-search",
                        seed=args.seed, iterations=evaluations, sweep=sweep,
                        satellite=satellite,
                    )
                    global_x = current.copy()
                    global_fitness = verified
                    emit(f"*** VERIFIED GLOBAL BEST {global_fitness:.12g}; sweep={sweep}; satellite={satellite + 1} ***")

            next_satellite += 1
            atomic_save(
                checkpoint, case=np.asarray(case), current=current,
                current_fitness=current_fitness, observations=current_obs,
                evaluations=evaluations, sweep=sweep, next_satellite=next_satellite,
                rng_state=np.asarray(json.dumps(rng.bit_generator.state)),
            )
            emit(
                f"satellite {satellite + 1}/{n_sat}; evals={evaluations:,}; "
                f"current={current_fitness:.12g}; global={global_fitness:.12g}; "
                f"move={move_kind}; elapsed={time.perf_counter() - started:.1f}s"
            )

        emit(
            f"segment complete; evals={evaluations - segment_start_evaluations:,}; "
            f"total_evals={evaluations:,}; sweeps={sweep}; "
            f"verified_global={global_fitness:.12g}; "
            f"elapsed={time.perf_counter() - started:.1f}s; checkpoint={checkpoint}"
        )
        return global_fitness


def main(argv=None):
    try:
        run(parse_args(argv))
    except KeyboardInterrupt:
        print("Interrupted; the latest satellite checkpoint is preserved.", flush=True)


if __name__ == "__main__":
    main()
