"""Bottleneck-aware adaptive k-exchange search for the medium case.

This search keeps a diverse bank of feasible satellite trajectories, then
samples coordinated exchanges of 4--24 satellites. Every proposed complete
formation is scored by the full GPU objective; CPU verification gates saves.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
from itertools import combinations, product
import math
from pathlib import Path
import time

import numpy as np

from benchmarks.build_submission import save_candidate_progress
from benchmarks.run_incumbent_trajectory_sweep import (
    sample_pair_trajectories,
    save_search_state,
    save_verified_submission,
)
from src.evaluation.cases import make_reference_problem
from src.evaluation.constraints import observation_position_maps


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("medium",), default="medium")
    parser.add_argument("--evaluations", type=int, default=5_000_000)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--trajectory-candidates", type=int, default=20_000)
    parser.add_argument("--pool-size", type=int, default=32)
    parser.add_argument("--minimum-block", type=int, default=1)
    parser.add_argument("--maximum-block", type=int, default=40)
    parser.add_argument("--stagnation-evals", type=int, default=500_000)
    parser.add_argument("--seed", type=int, default=20261285)
    parser.add_argument("--target-score", type=float, default=-1.923260)
    parser.add_argument("--log-dir", type=Path, default=Path("results/logs"))
    return parser.parse_args(argv)


def _score_rows(rows, udp):
    import torch

    from src.evaluation.gpu import gpu_fitness_batch

    fitness, observations = gpu_fitness_batch(
        rows, udp, return_observation_scores=True
    )
    return fitness.detach().cpu().numpy(), observations.detach().cpu().numpy()


def _fitness_order(fitness, observations):
    """Rank by objective, then improve the weakest observation on ties."""
    ordered = np.sort(np.asarray(observations), axis=1)
    return np.lexsort(
        (-ordered[:, 2], -ordered[:, 1], -ordered[:, 0], fitness)
    )


def _balance_key(observations):
    return tuple(np.sort(np.asarray(observations)).tolist())


def build_satellite_pools(
    current_x, bank, pool_size, batch_size, udp, rng, budget, record_unique=None
):
    """Rank solo replacements, keeping strong and random alternatives per satellite."""
    n_sat = int(udp.n_sat)
    pools = []
    evaluations = 0
    elite_count = max(4, pool_size // 4)
    for satellite in range(n_sat):
        fitness_parts = []
        observation_parts = []
        candidate_parts = []
        for start in range(0, len(bank), batch_size):
            count = min(batch_size, budget - evaluations, len(bank) - start)
            if count <= 0:
                break
            candidates = bank[start : start + count]
            trials = np.broadcast_to(current_x, (count, len(current_x))).copy()
            trials.reshape(-1, 6, n_sat)[:, :, satellite] = candidates
            if record_unique is not None:
                record_unique(trials)
            fitness, observations = _score_rows(trials, udp)
            fitness_parts.append(fitness)
            observation_parts.append(observations)
            candidate_parts.append(candidates.copy())
            evaluations += count
        if not candidate_parts:
            pools.append(current_x.reshape(6, n_sat)[:, satellite][None, :].copy())
            continue

        fitness = np.concatenate(fitness_parts)
        observations = np.concatenate(observation_parts)
        candidates = np.concatenate(candidate_parts)
        ranking = _fitness_order(fitness, observations)
        elite = ranking[: min(elite_count, len(ranking))]
        elite_set = set(int(index) for index in elite)
        diverse_limit = min(len(candidates), max(256, pool_size * 16))
        remaining = np.asarray(
            [index for index in ranking[:diverse_limit] if int(index) not in elite_set],
            dtype=np.int64,
        )
        random_count = min(max(0, pool_size - len(elite)), len(remaining))
        random_indices = (
            rng.choice(remaining, size=random_count, replace=False)
            if random_count
            else np.empty(0, dtype=np.int64)
        )
        selected = np.concatenate((elite, random_indices))
        current_state = current_x.reshape(6, n_sat)[:, satellite][None, :]
        pools.append(np.concatenate((current_state, candidates[selected]), axis=0))
    return pools, evaluations


def _iter_pair_trials(base, pools, alternatives):
    """Enumerate every pair of elite solo replacements for this incumbent."""
    n_sat = len(pools)
    base_matrix = base.reshape(6, n_sat)
    for first in range(n_sat):
        first_pool = pools[first][1 : 1 + alternatives]
        if not len(first_pool):
            continue
        for second in range(first + 1, n_sat):
            second_pool = pools[second][1 : 1 + alternatives]
            if not len(second_pool):
                continue
            for first_state in first_pool:
                for second_state in second_pool:
                    trial = base_matrix.copy()
                    trial[:, first] = first_state
                    trial[:, second] = second_state
                    yield trial.reshape(-1)


def _iter_exchange_trials(base, pools, arity, alternatives):
    """Enumerate k-satellite combinations from each satellite's elite pool."""
    n_sat = len(pools)
    base_matrix = base.reshape(6, n_sat)
    choices = [pool[1 : 1 + alternatives] for pool in pools]
    for satellites in combinations(range(n_sat), arity):
        if any(not len(choices[satellite]) for satellite in satellites):
            continue
        for states in product(*(choices[satellite] for satellite in satellites)):
            trial = base_matrix.copy()
            for satellite, state in zip(satellites, states):
                trial[:, satellite] = state
            yield trial.reshape(-1)


def _propose_batch(current_x, pools, args, rng, no_best_evals, last_restart_evals):
    n_sat = len(pools)
    count = args.batch_size
    trials = np.broadcast_to(current_x, (count, len(current_x))).copy()
    matrix = trials.reshape(-1, 6, n_sat)
    restart_age = max(0, no_best_evals - last_restart_evals)
    progress = min(1.0, restart_age / args.stagnation_evals)
    sizes = np.unique(
        np.asarray(
            [1, 2, 3, 4, 6, 8, 12, 16, 20, 24, 28, 32, 36, 40],
            dtype=np.int64,
        )
    )
    sizes = sizes[(sizes >= args.minimum_block) & (sizes <= args.maximum_block)]
    scale = max(2.0, args.maximum_block * 0.18)
    low_weights = np.exp(-sizes / scale)
    high_weights = np.exp(-(args.maximum_block - sizes) / scale)
    weights = (1.0 - progress) * low_weights + progress * high_weights
    weights /= weights.sum()
    for row in range(count):
        block_size = int(rng.choice(sizes, p=weights))
        satellites = rng.choice(n_sat, size=block_size, replace=False)
        for satellite in satellites:
            pool = pools[int(satellite)]
            elite_size = max(1, min(len(pool), (args.pool_size // 4) + 1))
            if rng.random() < 0.65:
                choice = int(rng.integers(elite_size))
            else:
                choice = int(rng.integers(len(pool)))
            matrix[row, :, int(satellite)] = pool[choice]
    return trials, progress


def run_segment(args):
    import torch

    from src.evaluation.gpu import gpu_fitness_batch

    if not torch.cuda.is_available():
        raise RuntimeError("medium-bottleneck-exchange requires CUDA.")
    if min(
        args.evaluations,
        args.batch_size,
        args.trajectory_candidates,
        args.pool_size,
        args.minimum_block,
        args.maximum_block,
        args.stagnation_evals,
    ) < 1:
        raise ValueError("all evaluation, pool, block, and batch limits must be positive")
    if args.minimum_block > args.maximum_block or args.maximum_block > 40:
        raise ValueError("block bounds must satisfy 1 <= minimum <= maximum <= 40")

    rng = np.random.default_rng(args.seed)
    udp = make_reference_problem("medium")
    n_sat = int(udp.n_sat)
    lower, upper = (np.asarray(bound, dtype=np.float64) for bound in udp.get_bounds())
    maps = observation_position_maps(udp.stms, udp.inflation_factor)
    best_path = Path("results/cases/medium_min_best.npz")
    with np.load(best_path, allow_pickle=False) as saved:
        global_x = np.asarray(saved["x"], dtype=np.float64).copy()
        global_f = float(saved["fitness"])
    cpu_f = float(udp.fitness(global_x.tolist())[0])
    if not np.isclose(global_f, cpu_f, rtol=1e-8, atol=1e-10):
        raise RuntimeError("saved medium best disagrees with official CPU evaluation")
    current_x = global_x.copy()
    current_f = global_f
    current_obs = np.asarray(gpu_fitness_batch(
        current_x[None, :], udp, return_observation_scores=True
    )[1].detach().cpu().numpy()[0])

    lower_state = lower.reshape(6, n_sat)[:, 0]
    upper_state = upper.reshape(6, n_sat)[:, 0]
    bank = sample_pair_trajectories(
        args.trajectory_candidates,
        maps,
        int(udp.grid_size),
        lower_state,
        upper_state,
        rng,
    )
    args.log_dir.mkdir(parents=True, exist_ok=True)
    state_path = Path("results/cases/medium_bottleneck_exchange_checkpoint.npz")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    log_path = args.log_dir / f"medium_bottleneck-k-exchange_{stamp}.log"
    started = time.perf_counter()
    evaluations = 0
    no_best_evals = 0
    unique_evaluations = 0
    seen_configurations = set()
    accepted_worse = 0
    accepted_ties = 0
    best_updates = 0
    restarts = 0
    last_restart_evals = 0
    next_progress = args.batch_size * 50
    next_checkpoint = 100_000

    def emit(message):
        print(message, flush=True)
        with log_path.open("a", encoding="utf-8") as log:
            log.write(message + "\n")

    def score(rows):
        record_unique(rows)
        fitness, observations = gpu_fitness_batch(
            rows, udp, return_observation_scores=True
        )
        return fitness.detach().cpu().numpy(), observations.detach().cpu().numpy()

    def record_unique(rows):
        nonlocal unique_evaluations, no_best_evals
        new_count = 0
        for row in rows:
            key = hashlib.blake2b(
                np.ascontiguousarray(row, dtype=np.float64).view(np.uint8),
                digest_size=16,
            ).digest()
            if key not in seen_configurations:
                seen_configurations.add(key)
                new_count += 1
        unique_evaluations += new_count
        no_best_evals += new_count

    def scan_exchanges(arity, alternatives):
        nonlocal evaluations, global_x, global_f, current_x, current_f
        nonlocal current_obs, best_updates, no_best_evals, last_restart_evals
        candidate_limit = min(
            args.evaluations - evaluations,
            math.comb(n_sat, arity) * alternatives**arity,
        )
        if candidate_limit <= 0:
            return False
        emit(
            f"exhaustive {arity}-satellite sweep; candidates={candidate_limit:,}; "
            f"alternatives/satellite={alternatives}"
        )
        buffer = []
        scored = 0
        for trial in _iter_exchange_trials(
            current_x, pools, arity, alternatives
        ):
            if scored >= candidate_limit:
                break
            buffer.append(trial)
            scored += 1
            if len(buffer) < args.batch_size and scored < candidate_limit:
                continue

            fitness, observations = score(np.asarray(buffer))
            evaluations += len(buffer)
            order = _fitness_order(fitness, observations)
            candidate_index = int(order[0])
            candidate = buffer[candidate_index].copy()
            candidate_f = float(fitness[candidate_index])
            candidate_obs = observations[candidate_index].copy()
            buffer.clear()
            if candidate_f < global_f - 1e-12:
                check_f = float(udp.fitness(candidate.tolist())[0])
                if not np.isclose(check_f, candidate_f, rtol=1e-8, atol=1e-10):
                    raise RuntimeError(
                        f"GPU {arity}-satellite proposal failed CPU verification"
                    )
                global_x, global_f = candidate, check_f
                current_x, current_f, current_obs = (
                    candidate.copy(), check_f, candidate_obs
                )
                best_updates += 1
                no_best_evals = 0
                last_restart_evals = 0
                save_candidate_progress(
                    "medium",
                    global_x,
                    global_f,
                    algorithm="medium-bottleneck-exchange",
                    seed=args.seed,
                    evaluations=evaluations,
                    move=f"exhaustive-{arity}-satellite-exchange",
                    unique_evaluations=unique_evaluations,
                )
                save_verified_submission("medium", global_x, global_f, udp)
                emit(
                    f"*** CPU-VERIFIED GLOBAL BEST {global_f:.12g}; "
                    f"{arity}-exchange evals={evaluations:,}; "
                    f"updates={best_updates} ***"
                )
                return True
        return False

    emit(
        f"medium-bottleneck-exchange; GPU={torch.cuda.get_device_name(0)}; "
        f"start={global_f:.12g}; target={args.target_score:.12g}; "
        f"seed={args.seed}; trajectories={len(bank):,}; pool={args.pool_size}; "
        f"blocks={args.minimum_block}-{args.maximum_block}; "
        "whole-formation scoring; CPU-verified global saves"
    )

    while evaluations < args.evaluations and global_f > args.target_score:
        pools, pool_evaluations = build_satellite_pools(
            current_x,
            bank,
            args.pool_size,
            args.batch_size,
            udp,
            rng,
            args.evaluations - evaluations,
            record_unique,
        )
        evaluations += pool_evaluations
        emit(
            f"solo-pool refresh; evals={evaluations:,}/{args.evaluations:,}; "
            f"per-satellite alternatives={args.pool_size}"
        )
        pair_alternatives = min(args.pool_size, max(1, args.pool_size // 2))
        pair_buffer = []
        pair_improved = False
        pair_limit = min(
            args.evaluations - evaluations,
            n_sat * (n_sat - 1) // 2 * pair_alternatives**2,
        )
        if pair_limit:
            emit(
                f"exhaustive elite-pair sweep; candidates={pair_limit:,}; "
                f"alternatives/satellite={pair_alternatives}"
            )
        pair_scored = 0
        for trial in _iter_pair_trials(
            current_x, pools, pair_alternatives
        ):
            if pair_scored >= pair_limit:
                break
            pair_buffer.append(trial)
            pair_scored += 1
            if (
                len(pair_buffer) < args.batch_size
                and pair_scored < pair_limit
            ):
                continue

            fitness, observations = score(np.asarray(pair_buffer))
            evaluations += len(pair_buffer)
            order = _fitness_order(fitness, observations)
            candidate_index = int(order[0])
            candidate = pair_buffer[candidate_index].copy()
            candidate_f = float(fitness[candidate_index])
            candidate_obs = observations[candidate_index].copy()
            pair_buffer.clear()
            if candidate_f < global_f - 1e-12:
                check_f = float(udp.fitness(candidate.tolist())[0])
                if not np.isclose(check_f, candidate_f, rtol=1e-8, atol=1e-10):
                    raise RuntimeError(
                        "GPU elite-pair proposal failed official CPU verification"
                    )
                global_x, global_f = candidate, check_f
                current_x, current_f, current_obs = (
                    candidate.copy(), check_f, candidate_obs
                )
                best_updates += 1
                no_best_evals = 0
                last_restart_evals = 0
                save_candidate_progress(
                    "medium",
                    global_x,
                    global_f,
                    algorithm="medium-bottleneck-exchange",
                    seed=args.seed,
                    evaluations=evaluations,
                    move="exhaustive-elite-pair",
                    unique_evaluations=unique_evaluations,
                )
                save_verified_submission("medium", global_x, global_f, udp)
                emit(
                    f"*** CPU-VERIFIED GLOBAL BEST {global_f:.12g}; "
                    f"pair-evals={evaluations:,}; updates={best_updates} ***"
                )
                pair_improved = True
                break
        if pair_improved:
            continue
        if scan_exchanges(3, max(1, args.pool_size // 8)):
            continue
        if scan_exchanges(4, max(1, args.pool_size // 16)):
            continue
        while evaluations < args.evaluations and global_f > args.target_score:
            remaining = args.evaluations - evaluations
            if no_best_evals - last_restart_evals >= args.stagnation_evals:
                current_x = global_x.copy()
                current_f = global_f
                current_obs = gpu_fitness_batch(
                    current_x[None, :], udp, return_observation_scores=True
                )[1].detach().cpu().numpy()[0]
                last_restart_evals = no_best_evals
                restarts += 1
                emit(
                    f"block-search restart {restarts}; restored current to run best "
                    f"{current_f:.12g}; widening block proposals"
                )

            trials, progress = _propose_batch(
                current_x, pools, args, rng, no_best_evals, last_restart_evals
            )
            count = min(len(trials), remaining)
            trials = trials[:count]
            fitness, observations = score(trials)
            evaluations += count
            order = _fitness_order(fitness, observations)
            candidate_index = int(order[0])
            candidate = trials[candidate_index].copy()
            candidate_f = float(fitness[candidate_index])
            candidate_obs = observations[candidate_index].copy()
            delta = candidate_f - current_f
            restart_age = max(0, no_best_evals - last_restart_evals)
            # Reheat at every restart. The previous version cooled against the
            # lifetime stagnation counter, then stayed at its temperature floor.
            temperature = max(
                0.012,
                0.08 * math.exp(-restart_age / args.stagnation_evals),
            )
            tie_acceptance = max(
                0.08,
                0.25 * math.exp(-restart_age / args.stagnation_evals),
            )
            accept = delta < -1e-12
            if abs(delta) <= 1e-12:
                if (
                    _balance_key(candidate_obs) > _balance_key(current_obs)
                    or rng.random() < tie_acceptance
                ):
                    accept = True
                    accepted_ties += 1
            elif delta > 1e-12 and rng.random() < math.exp(-delta / temperature):
                accept = True
                accepted_worse += 1

            if accept:
                changed_satellites = int(
                    np.count_nonzero(
                        np.any(
                            candidate.reshape(6, n_sat)
                            != current_x.reshape(6, n_sat),
                            axis=0,
                        )
                    )
                )
                check_f = float(udp.fitness(candidate.tolist())[0])
                if not np.isclose(check_f, candidate_f, rtol=1e-8, atol=1e-10):
                    raise RuntimeError("GPU block proposal failed official CPU verification")
                current_x, current_f, current_obs = candidate, check_f, candidate_obs
                if current_f < global_f - 1e-12:
                    global_x = current_x.copy()
                    global_f = current_f
                    best_updates += 1
                    no_best_evals = 0
                    last_restart_evals = 0
                    save_candidate_progress(
                        "medium",
                        global_x,
                        global_f,
                        algorithm="medium-bottleneck-exchange",
                        seed=args.seed,
                        evaluations=evaluations,
                        block_size=changed_satellites,
                        unique_evaluations=unique_evaluations,
                    )
                    save_verified_submission("medium", global_x, global_f, udp)
                    pools, refresh_evaluations = build_satellite_pools(
                        global_x,
                        bank,
                        args.pool_size,
                        args.batch_size,
                        udp,
                        rng,
                        args.evaluations - evaluations,
                        record_unique,
                    )
                    evaluations += refresh_evaluations
                    emit(
                        f"*** CPU-VERIFIED GLOBAL BEST {global_f:.12g}; "
                        f"evals={evaluations:,}; updates={best_updates} ***"
                    )
            if evaluations >= next_progress:
                emit(
                    f"progress evals={evaluations:,}/{args.evaluations:,}; "
                    f"unique_evals={unique_evaluations:,}; "
                    f"stagnant_unique={no_best_evals:,}; "
                    f"current={current_f:.12g}; run_best={global_f:.12g}; "
                    f"best_updates={best_updates}; accepted_ties={accepted_ties}; "
                    f"accepted_worse={accepted_worse}; "
                    f"last_batch_best={candidate_f:.12g}; "
                    f"temperature={temperature:.5g}; "
                    f"tie_acceptance={tie_acceptance:.3f}; "
                    f"block_progress={progress:.2f}; "
                    f"elapsed={time.perf_counter() - started:.1f}s"
                )
                next_progress = evaluations + args.batch_size * 50
            if evaluations >= next_checkpoint:
                save_search_state(
                    state_path,
                    "medium",
                    current_x,
                    current_f,
                    current_obs,
                    args.seed,
                    evaluations,
                )
                next_checkpoint = evaluations + 100_000
            if evaluations >= args.evaluations or global_f <= args.target_score:
                break

        if global_f <= args.target_score:
            break
        break

    emit(
        f"segment complete; evals={evaluations:,}; run_best={global_f:.12g}; "
        f"unique_evals={unique_evaluations:,}; "
        f"updates={best_updates}; restarts={restarts}; "
        f"accepted_ties={accepted_ties}; accepted_worse={accepted_worse}; "
        f"elapsed={time.perf_counter() - started:.1f}s; log={log_path}"
    )
    return global_f


if __name__ == "__main__":
    run_segment(parse_args())
