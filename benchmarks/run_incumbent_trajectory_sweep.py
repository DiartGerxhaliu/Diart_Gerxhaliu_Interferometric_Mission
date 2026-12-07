"""Improve the saved ESA solution by exact one-satellite trajectory sweeps."""

from __future__ import annotations

import argparse
from datetime import datetime
from itertools import combinations
from itertools import product
import json
import os
from pathlib import Path
import time

import numpy as np

from benchmarks.build_submission import make_submission_record, save_candidate_progress
from benchmarks.run_satellite_grid_sweep import grid_cell_centers
from src.evaluation.cases import CASE_ORDER, make_reference_problem
from src.evaluation.constraints import observation_position_maps


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASE_ORDER, default="hard")
    parser.add_argument("--evaluations", type=int, default=5_000_000)
    parser.add_argument("--trajectory-candidates", type=int, default=50_000)
    parser.add_argument("--pair-pool-size", type=int, default=32)
    parser.add_argument("--triple-samples", type=int, default=1_000)
    parser.add_argument("--triple-alternatives", type=int, default=12)
    parser.add_argument("--quadruple-samples", type=int, default=1_000)
    parser.add_argument("--quadruple-alternatives", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=20261230)
    parser.add_argument("--target-score", type=float, default=-1.605)
    parser.add_argument("--log-dir", type=Path, default=Path("results/logs"))
    return parser.parse_args(argv)


def sample_pair_trajectories(count, maps, grid_size, lower, upper, rng):
    """Sample feasible decision states targeting each pair of observation grids.

    Choosing cells at any two epochs and solving the corresponding 6x6 state
    system directly samples useful trajectories. The third epoch may be
    outside the grid; that is allowed by the supplied evaluator and is not
    filtered out here.
    """
    if count < 1:
        raise ValueError("trajectory candidate count must be positive")
    cells = grid_cell_centers(grid_size)
    pairs = tuple(combinations(range(3), 2))
    per_pair = (count + len(pairs) - 1) // len(pairs)
    banks = []

    for first_epoch, second_epoch in pairs:
        transition = np.concatenate(
            (maps[first_epoch], maps[second_epoch]), axis=0
        )
        inverse = np.linalg.inv(transition)
        accepted = []
        accepted_count = 0
        attempts = 0
        max_attempts = per_pair * 1000
        while accepted_count < per_pair and attempts < max_attempts:
            wanted = per_pair - accepted_count
            draw_count = min(max(16_384, wanted * 80), max_attempts - attempts)
            first = cells[rng.integers(len(cells), size=draw_count)]
            second = cells[rng.integers(len(cells), size=draw_count)]
            # Keep each target inside its chosen grid cell, while sampling the
            # cell interior instead of only its center. The resulting state can
            # satisfy the input bounds even when the exact center solution does
            # not, and can land in different cells at the untargeted epoch.
            half_cell = 1.0 / grid_size
            first = first + rng.uniform(-half_cell, half_cell, size=first.shape)
            second = second + rng.uniform(-half_cell, half_cell, size=second.shape)
            targets = np.concatenate((first, second), axis=1)
            states = targets @ inverse.T
            attempts += draw_count
            valid = np.all(states >= lower, axis=1) & np.all(states <= upper, axis=1)
            states = states[valid]
            if len(states):
                take = min(wanted, len(states))
                accepted.append(states[:take].copy())
                accepted_count += take
        if accepted_count < per_pair:
            raise RuntimeError(
                f"Could generate only {accepted_count}/{per_pair} valid paths "
                f"for observation pair {first_epoch + 1},{second_epoch + 1}."
            )
        banks.append(np.concatenate(accepted, axis=0))

    bank = np.concatenate(banks, axis=0)[:count]
    positions = np.einsum("tij,nj->nti", maps, bank)
    inside = np.all((positions > -1.0) & (positions < 1.0), axis=2)
    mapped = np.trunc(positions * (grid_size / 2.0) + grid_size // 2).astype(
        np.int16
    )
    mapped[~inside] = -1

    # The objective only sees occupied cells. Keep one representative state
    # for each distinct three-epoch cell trajectory to avoid duplicate work.
    _, first_indices = np.unique(mapped, axis=0, return_index=True)
    return bank[np.sort(first_indices)]


def save_search_state(path, case_id, x, fitness, observations, seed, sweep):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp.npz")
    try:
        np.savez_compressed(
            temporary,
            case_id=case_id,
            x=np.asarray(x, dtype=np.float64),
            fitness=float(fitness),
            observation_scores=np.asarray(observations, dtype=np.float64),
            seed=int(seed),
            sweep=int(sweep),
        )
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def save_verified_submission(case_id, x, fitness, udp):
    """Atomically publish only a CPU-verified score better than the JSON file."""
    output_dir = Path("results/submissions")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{case_id}_min_submission.json"
    if output_path.exists():
        try:
            previous = json.loads(output_path.read_text(encoding="utf-8"))
            previous_x = np.asarray(previous[0]["decisionVector"], dtype=np.float64)
            previous_f = float(udp.fitness(previous_x.tolist())[0])
            if previous_f <= fitness:
                return False
        except (ValueError, KeyError, IndexError, TypeError, json.JSONDecodeError):
            # A malformed prior file is replaced only after the candidate below
            # passes the official CPU verifier and submission schema checks.
            pass

    record, cpu_fitness = make_submission_record(case_id, x, fitness)
    temporary = output_path.with_name(output_path.name + ".tmp")
    try:
        temporary.write_text(
            json.dumps([record], indent=6) + "\n", encoding="utf-8"
        )
        os.replace(temporary, output_path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return cpu_fitness


def run(args):
    import torch

    from src.evaluation.gpu import gpu_fitness_batch

    if not torch.cuda.is_available():
        raise RuntimeError("incumbent-trajectory-sweep requires CUDA.")
    if min(
        args.evaluations,
        args.trajectory_candidates,
        args.batch_size,
        args.pair_pool_size,
        args.triple_samples,
        args.triple_alternatives,
        args.quadruple_samples,
        args.quadruple_alternatives,
    ) < 1:
        raise ValueError("evaluation, trajectory, pair, and batch budgets must be positive")

    rng = np.random.default_rng(args.seed)
    udp = make_reference_problem(args.case)
    n_sat = int(udp.n_sat)
    lower, upper = (np.asarray(v, dtype=np.float64) for v in udp.get_bounds())
    maps = observation_position_maps(udp.stms, udp.inflation_factor)
    best_path = Path("results/cases") / f"{args.case}_min_best.npz"
    with np.load(best_path, allow_pickle=False) as saved:
        current_x = np.asarray(saved["x"], dtype=np.float64).copy()
        current_f = float(saved["fitness"])
    global_f = current_f
    verified = float(udp.fitness(current_x.tolist())[0])
    if not np.isclose(current_f, verified, rtol=1e-8, atol=1e-10):
        raise RuntimeError("Saved best disagrees with the official CPU evaluator")

    lower_state = lower.reshape(6, n_sat)[:, 0]
    upper_state = upper.reshape(6, n_sat)[:, 0]
    args.log_dir.mkdir(parents=True, exist_ok=True)
    state_path = Path("results/cases") / (
        f"{args.case}_incumbent_trajectory_checkpoint.npz"
    )
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    log_path = args.log_dir / f"{args.case}_incumbent-trajectory-sweep_{stamp}.log"
    started = time.perf_counter()
    evaluations = 0
    accepted_moves = 0
    accepted_by_neighborhood = {
        "single": 0,
        "pair": 0,
        "triple": 0,
        "quadruple": 0,
    }
    sweep_number = 0

    def score(rows):
        fitness, observations = gpu_fitness_batch(
            rows, udp, return_observation_scores=True
        )
        return fitness.detach().cpu().numpy(), observations.detach().cpu().numpy()

    args.log_dir.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8", buffering=1) as log:
        def emit(message):
            print(message, flush=True)
            log.write(message.rstrip("\n") + "\n")

        if state_path.exists():
            with np.load(state_path, allow_pickle=False) as saved:
                saved_x = np.asarray(saved["x"], dtype=np.float64).copy()
                saved_f = float(saved["fitness"])
            if (
                saved_x.shape == current_x.shape
                and np.isfinite(saved_x).all()
                and np.all(saved_x >= lower)
                and np.all(saved_x <= upper)
            ):
                state_cpu_f = float(udp.fitness(saved_x.tolist())[0])
                if (
                    np.isclose(saved_f, state_cpu_f, rtol=1e-8, atol=1e-10)
                    and state_cpu_f <= global_f + 1e-12
                ):
                    current_x = saved_x
                    current_f = state_cpu_f
        gpu_f, current_obs = score(current_x[None, :])
        current_obs = current_obs[0].copy()
        if not np.isclose(gpu_f[0], current_f, rtol=1e-8, atol=1e-10):
            raise RuntimeError("GPU and official CPU scores differ at startup")
        emit(
            f"incumbent-trajectory-sweep; case={args.case}; "
            f"GPU={torch.cuda.get_device_name(0)}; start={current_f:.12g}; "
            f"seed={args.seed}; target={args.target_score:.12g}; "
            f"requested_paths={args.trajectory_candidates}; "
            f"pair_pool={args.pair_pool_size}; "
            f"triple_samples={args.triple_samples}; "
            "targets=all three observation pairs; "
            "cycle=single -> pair -> triple -> quadruple; "
            "score improvements restart at single; score ties continue outward; "
            f"quadruple_samples={args.quadruple_samples}; "
            f"quadruple_alternatives={args.quadruple_alternatives}"
        )
        save_search_state(
            state_path, args.case, current_x, current_f, current_obs, args.seed, 0
        )

        def key_better(candidate_key, incumbent_key):
            if candidate_key[0] < incumbent_key[0] - 1e-12:
                return True
            return bool(
                np.isclose(
                    candidate_key[0], incumbent_key[0], rtol=0.0, atol=1e-12
                )
                and candidate_key[1] < incumbent_key[1] - 1e-12
            )

        all_triples = list(combinations(range(n_sat), 3))
        all_quadruples = list(combinations(range(n_sat), 4))
        while evaluations < args.evaluations:
            sweep_number += 1
            bank = sample_pair_trajectories(
                args.trajectory_candidates,
                maps,
                udp.grid_size,
                lower_state,
                upper_state,
                rng,
            )
            sweep_improved = False
            single_improved = False
            pair_improved = False
            triple_improved = False
            quadruple_improved = False
            full_single_pass = True
            single_evaluations = 0
            pair_evaluations = 0
            triple_evaluations = 0
            quadruple_evaluations = 0
            pair_pools = [
                [((current_f, -float(current_obs.sum())),
                  current_x.reshape(6, n_sat)[:, satellite].copy())]
                for satellite in range(n_sat)
            ]
            for satellite in range(n_sat):
                if evaluations >= args.evaluations:
                    full_single_pass = False
                    break
                best_candidate = None
                best_observations = None
                current_key = (current_f, -float(current_obs.sum()))
                best_key = current_key
                for start in range(0, len(bank), args.batch_size):
                    stop = min(start + args.batch_size, len(bank))
                    count = min(stop - start, args.evaluations - evaluations)
                    if count <= 0:
                        break
                    states = bank[start:start + count]
                    trials = np.broadcast_to(
                        current_x, (count, len(current_x))
                    ).copy()
                    trials.reshape(-1, 6, n_sat)[:, :, satellite] = states
                    fitness, observations = score(trials)
                    evaluations += count
                    single_evaluations += count
                    totals = observations.sum(axis=1)
                    order = np.lexsort((-totals, fitness))
                    for index in order[:args.pair_pool_size]:
                        key = (float(fitness[index]), -float(totals[index]))
                        pair_pools[satellite].append(
                            (key, bank[start + int(index)].copy())
                        )
                    pair_pools[satellite].sort(key=lambda item: item[0])
                    pair_pools[satellite] = pair_pools[satellite][
                        :args.pair_pool_size
                    ]
                    if len(order):
                        index = int(order[0])
                        key = (float(fitness[index]), -float(totals[index]))
                        if key_better(key, best_key):
                            best_key = key
                            best_candidate = trials[index].copy()
                            best_observations = observations[index].copy()
                    if evaluations >= args.evaluations:
                        break

                if best_candidate is not None:
                    cpu_f = float(udp.fitness(best_candidate.tolist())[0])
                    if not np.isclose(cpu_f, best_key[0], rtol=1e-8, atol=1e-10):
                        raise RuntimeError(
                            "GPU replacement score failed official CPU verification"
                        )
                    if key_better(best_key, current_key):
                        previous_f = current_f
                        current_x = best_candidate
                        current_f = cpu_f
                        current_obs = best_observations
                        accepted_moves += 1
                        accepted_by_neighborhood["single"] += 1
                        sweep_improved = True
                        if current_f < previous_f - 1e-12:
                            single_improved = True
                            save_candidate_progress(
                                args.case,
                                current_x,
                                current_f,
                                algorithm="incumbent-trajectory-sweep",
                                seed=args.seed,
                                evaluations=evaluations,
                                sweep=sweep_number,
                                satellite=int(satellite),
                            )
                            save_verified_submission(args.case, current_x, current_f, udp)
                            emit(
                                f"*** CPU-VERIFIED GLOBAL BEST {current_f:.12g}; "
                                f"sweep={sweep_number}; satellite={satellite + 1}; "
                                f"evals={evaluations:,} ***"
                            )
                        else:
                            emit(
                                f"CPU-VERIFIED score-tie balance move; score="
                                f"{current_f:.12g}; sweep={sweep_number}; "
                                f"satellite={satellite + 1}"
                            )
                        save_search_state(
                            state_path,
                            args.case,
                            current_x,
                            current_f,
                            current_obs,
                            args.seed,
                            sweep_number,
                        )
                        if current_f <= args.target_score:
                            break
                        # A score tie can improve the working observation
                        # balance, but it must not masquerade as a score gain
                        # or prevent pair/triple/quadruple search this sweep.
                        if current_f < previous_f - 1e-12:
                            break

            if (
                full_single_pass
                and not single_improved
                and evaluations < args.evaluations
            ):
                emit(
                    f"single-satellite stage stalled after "
                    f"{single_evaluations:,} evaluations; checking pairs"
                )
                for first_satellite, second_satellite in combinations(
                    range(n_sat), 2
                ):
                    left = [item[1] for item in pair_pools[first_satellite]]
                    right = [item[1] for item in pair_pools[second_satellite]]
                    left_states = np.asarray(left, dtype=np.float64)
                    right_states = np.asarray(right, dtype=np.float64)
                    first_states = np.repeat(left_states, len(right_states), axis=0)
                    second_states = np.tile(right_states, (len(left_states), 1))
                    current_key = (current_f, -float(current_obs.sum()))
                    pair_best_key = current_key
                    pair_best_candidate = None
                    pair_best_observations = None
                    for start in range(0, len(first_states), args.batch_size):
                        stop = min(start + args.batch_size, len(first_states))
                        count = min(stop - start, args.evaluations - evaluations)
                        if count <= 0:
                            break
                        trials = np.broadcast_to(
                            current_x, (count, len(current_x))
                        ).copy()
                        matrix = trials.reshape(-1, 6, n_sat)
                        matrix[:, :, first_satellite] = first_states[
                            start:start + count
                        ]
                        matrix[:, :, second_satellite] = second_states[
                            start:start + count
                        ]
                        fitness, observations = score(trials)
                        evaluations += count
                        pair_evaluations += count
                        totals = observations.sum(axis=1)
                        order = np.lexsort((-totals, fitness))
                        if len(order):
                            index = int(order[0])
                            key = (float(fitness[index]), -float(totals[index]))
                            if key_better(key, pair_best_key):
                                pair_best_key = key
                                pair_best_candidate = trials[index].copy()
                                pair_best_observations = observations[index].copy()
                        if evaluations >= args.evaluations:
                            break
                    if pair_best_candidate is not None:
                        previous_f = current_f
                        cpu_f = float(udp.fitness(pair_best_candidate.tolist())[0])
                        if not np.isclose(
                            cpu_f, pair_best_key[0], rtol=1e-8, atol=1e-10
                        ):
                            raise RuntimeError(
                                "GPU pair score failed official CPU verification"
                            )
                        current_x = pair_best_candidate
                        current_f = cpu_f
                        current_obs = pair_best_observations
                        accepted_moves += 1
                        accepted_by_neighborhood["pair"] += 1
                        sweep_improved = True
                        if current_f < previous_f - 1e-12:
                            pair_improved = True
                            save_candidate_progress(
                                args.case,
                                current_x,
                                current_f,
                                algorithm="incumbent-trajectory-sweep",
                                seed=args.seed,
                                evaluations=evaluations,
                                sweep=sweep_number,
                                satellites=(first_satellite, second_satellite),
                            )
                            save_verified_submission(args.case, current_x, current_f, udp)
                            emit(
                                f"*** CPU-VERIFIED GLOBAL BEST {current_f:.12g}; "
                                f"sweep={sweep_number}; satellites="
                                f"{first_satellite + 1},{second_satellite + 1}; "
                                f"evals={evaluations:,} ***"
                            )
                        else:
                            emit(
                                f"CPU-VERIFIED pair score-tie balance move; "
                                f"score={current_f:.12g}; sweep={sweep_number}; "
                                f"satellites={first_satellite + 1},"
                                f"{second_satellite + 1}"
                            )
                        save_search_state(
                            state_path,
                            args.case,
                            current_x,
                            current_f,
                            current_obs,
                            args.seed,
                            sweep_number,
                        )
                        if current_f < previous_f - 1e-12:
                            emit("pair move accepted; restarting with single-satellite search")
                            break
                        emit(
                            "pair score-tie move accepted; continuing the "
                            "multi-satellite sweep"
                        )
                    if evaluations >= args.evaluations:
                        break

            if (
                full_single_pass
                and not single_improved
                and not pair_improved
                and evaluations < args.evaluations
                and args.pair_pool_size >= 2
            ):
                triple_alternative_count = min(
                    args.triple_alternatives, args.pair_pool_size
                )
                quadruple_alternative_count = min(
                    args.quadruple_alternatives, args.pair_pool_size
                )
                quadruple_sample_count = (
                    min(args.quadruple_samples, len(all_quadruples))
                    if args.pair_pool_size >= 4
                    else 0
                )
                reserved_quadruple_evaluations = (
                    quadruple_sample_count * quadruple_alternative_count**4
                )
                available_for_triples = max(
                    0,
                    args.evaluations
                    - evaluations
                    - reserved_quadruple_evaluations,
                )
                budgeted_triple_samples = available_for_triples // (
                    triple_alternative_count**3
                )
                sample_count = min(
                    args.triple_samples,
                    len(all_triples),
                    budgeted_triple_samples,
                )
                emit(
                    f"pair stage stalled after {pair_evaluations:,} evaluations; "
                    f"checking {sample_count:,} sampled triples "
                    f"(reserving {reserved_quadruple_evaluations:,} evaluations "
                    "for quadruples)"
                )
                sampled_indices = rng.choice(
                    len(all_triples), size=sample_count, replace=False
                )
                for triple_index in sampled_indices:
                    satellites = all_triples[int(triple_index)]
                    alternatives = [
                        [
                            entry[1]
                            for entry in pair_pools[satellite][
                                :triple_alternative_count
                            ]
                        ]
                        for satellite in satellites
                    ]
                    combinations_for_triple = np.asarray(
                        list(product(*alternatives)), dtype=np.float64
                    )
                    current_key = (current_f, -float(current_obs.sum()))
                    triple_best_key = current_key
                    triple_best_candidate = None
                    triple_best_observations = None
                    for start in range(
                        0, len(combinations_for_triple), args.batch_size
                    ):
                        stop = min(start + args.batch_size, len(combinations_for_triple))
                        count = min(stop - start, args.evaluations - evaluations)
                        if count <= 0:
                            break
                        trials = np.broadcast_to(
                            current_x, (count, len(current_x))
                        ).copy()
                        matrix = trials.reshape(-1, 6, n_sat)
                        for position, satellite in enumerate(satellites):
                            matrix[:, :, satellite] = combinations_for_triple[
                                start:start + count, position, :
                            ]
                        fitness, observations = score(trials)
                        evaluations += count
                        triple_evaluations += count
                        totals = observations.sum(axis=1)
                        order = np.lexsort((-totals, fitness))
                        if len(order):
                            index = int(order[0])
                            key = (float(fitness[index]), -float(totals[index]))
                            if key_better(key, triple_best_key):
                                triple_best_key = key
                                triple_best_candidate = trials[index].copy()
                                triple_best_observations = observations[index].copy()
                        if evaluations >= args.evaluations:
                            break
                    if triple_best_candidate is not None:
                        previous_f = current_f
                        cpu_f = float(udp.fitness(triple_best_candidate.tolist())[0])
                        if not np.isclose(
                            cpu_f, triple_best_key[0], rtol=1e-8, atol=1e-10
                        ):
                            raise RuntimeError(
                                "GPU triple score failed official CPU verification"
                            )
                        current_x = triple_best_candidate
                        current_f = cpu_f
                        current_obs = triple_best_observations
                        accepted_moves += 1
                        accepted_by_neighborhood["triple"] += 1
                        sweep_improved = True
                        if current_f < previous_f - 1e-12:
                            triple_improved = True
                            save_candidate_progress(
                                args.case,
                                current_x,
                                current_f,
                                algorithm="incumbent-trajectory-sweep",
                                seed=args.seed,
                                evaluations=evaluations,
                                sweep=sweep_number,
                                satellites=satellites,
                            )
                            save_verified_submission(args.case, current_x, current_f, udp)
                            emit(
                                f"*** CPU-VERIFIED GLOBAL BEST {current_f:.12g}; "
                                f"sweep={sweep_number}; satellites="
                                f"{satellites[0] + 1},{satellites[1] + 1},"
                                f"{satellites[2] + 1}; evals={evaluations:,} ***"
                            )
                        else:
                            emit(
                                f"CPU-VERIFIED triple score-tie balance move; "
                                f"score={current_f:.12g}; sweep={sweep_number}; "
                                f"satellites={satellites[0] + 1},"
                                f"{satellites[1] + 1},{satellites[2] + 1}"
                            )
                        save_search_state(
                            state_path,
                            args.case,
                            current_x,
                            current_f,
                            current_obs,
                            args.seed,
                            sweep_number,
                        )
                        if current_f < previous_f - 1e-12:
                            emit(
                                "triple move accepted; restarting with "
                                "single-satellite search"
                            )
                            break
                        emit(
                            "triple score-tie move accepted; checking more "
                            "multi-satellite moves"
                        )
                    if evaluations >= args.evaluations:
                        break

            if (
                full_single_pass
                and not single_improved
                and not pair_improved
                and not triple_improved
                and evaluations < args.evaluations
                and args.pair_pool_size >= 4
            ):
                emit(
                    f"triple stage stalled after {triple_evaluations:,} evaluations; "
                    f"checking {min(args.quadruple_samples, len(all_quadruples)):,} "
                    "sampled quadruples"
                )
                sample_count = min(args.quadruple_samples, len(all_quadruples))
                sampled_indices = rng.choice(
                    len(all_quadruples), size=sample_count, replace=False
                )
                alternative_count = quadruple_alternative_count
                for quadruple_index in sampled_indices:
                    satellites = all_quadruples[int(quadruple_index)]
                    alternatives = [
                        [entry[1] for entry in pair_pools[satellite][:alternative_count]]
                        for satellite in satellites
                    ]
                    combinations_for_quadruple = np.asarray(
                        list(product(*alternatives)), dtype=np.float64
                    )
                    current_key = (current_f, -float(current_obs.sum()))
                    quadruple_best_key = current_key
                    quadruple_best_candidate = None
                    quadruple_best_observations = None
                    for start in range(
                        0, len(combinations_for_quadruple), args.batch_size
                    ):
                        stop = min(start + args.batch_size, len(combinations_for_quadruple))
                        count = min(stop - start, args.evaluations - evaluations)
                        if count <= 0:
                            break
                        trials = np.broadcast_to(
                            current_x, (count, len(current_x))
                        ).copy()
                        matrix = trials.reshape(-1, 6, n_sat)
                        for position, satellite in enumerate(satellites):
                            matrix[:, :, satellite] = combinations_for_quadruple[
                                start:start + count, position, :
                            ]
                        fitness, observations = score(trials)
                        evaluations += count
                        quadruple_evaluations += count
                        totals = observations.sum(axis=1)
                        order = np.lexsort((-totals, fitness))
                        if len(order):
                            index = int(order[0])
                            key = (float(fitness[index]), -float(totals[index]))
                            if key_better(key, quadruple_best_key):
                                quadruple_best_key = key
                                quadruple_best_candidate = trials[index].copy()
                                quadruple_best_observations = observations[index].copy()
                        if evaluations >= args.evaluations:
                            break
                    if quadruple_best_candidate is not None:
                        previous_f = current_f
                        cpu_f = float(udp.fitness(quadruple_best_candidate.tolist())[0])
                        if not np.isclose(
                            cpu_f, quadruple_best_key[0], rtol=1e-8, atol=1e-10
                        ):
                            raise RuntimeError(
                                "GPU quadruple score failed official CPU verification"
                            )
                        current_x = quadruple_best_candidate
                        current_f = cpu_f
                        current_obs = quadruple_best_observations
                        accepted_moves += 1
                        accepted_by_neighborhood["quadruple"] += 1
                        quadruple_improved = True
                        sweep_improved = True
                        if current_f < previous_f - 1e-12:
                            save_candidate_progress(
                                args.case,
                                current_x,
                                current_f,
                                algorithm="incumbent-trajectory-sweep",
                                seed=args.seed,
                                evaluations=evaluations,
                                sweep=sweep_number,
                                satellites=satellites,
                            )
                            save_verified_submission(args.case, current_x, current_f, udp)
                            emit(
                                f"*** CPU-VERIFIED GLOBAL BEST {current_f:.12g}; "
                                f"sweep={sweep_number}; satellites="
                                f"{satellites[0] + 1},{satellites[1] + 1},"
                                f"{satellites[2] + 1},{satellites[3] + 1}; "
                                f"evals={evaluations:,} ***"
                            )
                        else:
                            emit(
                                f"CPU-VERIFIED quadruple score-tie balance move; "
                                f"score={current_f:.12g}; sweep={sweep_number}; "
                                f"satellites={satellites[0] + 1},{satellites[1] + 1},"
                                f"{satellites[2] + 1},{satellites[3] + 1}"
                            )
                        save_search_state(
                            state_path,
                            args.case,
                            current_x,
                            current_f,
                            current_obs,
                            args.seed,
                            sweep_number,
                        )
                        emit(
                            "quadruple move accepted; restarting with "
                            "single-satellite search"
                        )
                        break
                    if evaluations >= args.evaluations:
                        break

            if sweep_number % 1 == 0:
                emit(
                    f"sweep={sweep_number}; evals={evaluations:,}/"
                    f"{args.evaluations:,}; current={current_f:.12g}; "
                    f"accepted_moves={accepted_moves}; "
                    f"accepted(single/pair/triple/quadruple)="
                    f"{accepted_by_neighborhood['single']}/"
                    f"{accepted_by_neighborhood['pair']}/"
                    f"{accepted_by_neighborhood['triple']}/"
                    f"{accepted_by_neighborhood['quadruple']}; "
                    f"stage_evals(single/pair/triple/quadruple)="
                    f"{single_evaluations:,}/{pair_evaluations:,}/"
                    f"{triple_evaluations:,}/{quadruple_evaluations:,}; "
                    f"sweep_improved={sweep_improved}; "
                    f"elapsed={time.perf_counter() - started:.1f}s"
                )
            if current_f <= args.target_score:
                break

        emit(
            f"segment complete; sweeps={sweep_number}; evals={evaluations:,}; "
            f"verified_global={current_f:.12g}; accepted_moves={accepted_moves}; "
            f"elapsed={time.perf_counter() - started:.1f}s; log={log_path}"
        )
    return current_f


if __name__ == "__main__":
    run(parse_args())
