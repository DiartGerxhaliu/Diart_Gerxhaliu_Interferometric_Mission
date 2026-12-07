"""Search coordinated pairs of complete satellite trajectories on the GPU."""

from __future__ import annotations

import argparse
from itertools import combinations, product
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from benchmarks.build_submission import save_candidate_progress
from benchmarks.run_satellite_state_search import make_state_trials
from src.evaluation.cases import CASE_ORDER, make_reference_problem
from src.evaluation.constraints import observation_position_maps


def trajectory_signature(state, maps, grid_size):
    mapped = np.einsum("tij,j->ti", maps, np.asarray(state, dtype=np.float64))
    cells = (mapped * grid_size / 2 + grid_size // 2).astype(np.int16)
    return tuple(cells.reshape(-1).tolist())


def shortlist_states(base, base_fitness, base_observations, satellite, n_sat, lower, upper,
                    maps, udp, scorer, rng, samples, top_k, batch_size,
                    seed_candidates=()):
    """Keep quality-diverse states, including candidates strong on each epoch."""
    current_state = base.reshape(6, n_sat).T[satellite].copy()
    original_signature = trajectory_signature(current_state, maps, udp.grid_size)
    records = {
        original_signature: (
            float(base_fitness),
            -float(np.sum(base_observations)),
            current_state,
            np.asarray(base_observations, dtype=np.float64).copy(),
        )
    }
    if len(seed_candidates):
        seeded = np.broadcast_to(base, (len(seed_candidates), len(base))).copy()
        seeded.reshape(-1, 6, n_sat)[:, :, satellite] = (
            np.asarray(seed_candidates).reshape(-1, 6, n_sat)[:, :, satellite]
        )
        seeded_fitness, seeded_observations = scorer(seeded)
        for row, full_candidate in enumerate(seeded):
            state = full_candidate.reshape(6, n_sat).T[satellite]
            signature = trajectory_signature(state, maps, udp.grid_size)
            key = (
                float(seeded_fitness[row]),
                -float(seeded_observations[row].sum()),
            )
            previous = records.get(signature)
            if previous is None or key < previous[:2]:
                records[signature] = (
                    key[0], key[1], state.copy(), seeded_observations[row].copy()
                )
    for first in range(0, samples, batch_size):
        count = min(batch_size, samples - first)
        candidates = make_state_trials(
            base, satellite, n_sat, lower, upper, rng, count
        )
        fitness, observations = scorer(candidates)
        sums = observations.sum(axis=1)
        states = candidates.reshape(count, 6, n_sat).transpose(0, 2, 1)[:, satellite]
        for row, state in enumerate(states):
            signature = trajectory_signature(state, maps, udp.grid_size)
            key = (float(fitness[row]), -float(sums[row]))
            previous = records.get(signature)
            if previous is None or key < previous[:2]:
                records[signature] = (
                    key[0], key[1], state.copy(), observations[row].copy()
                )

    ranked = list(records.items())
    selected = {}

    def take_best(key_function, amount):
        for signature, record in sorted(ranked, key=lambda item: key_function(item[1])):
            selected.setdefault(signature, record)
            if len(selected) >= top_k:
                return
            if len(selected) >= amount:
                break

    # First keep strong aggregate candidates, then separately preserve good
    # alternatives for each observation (important for pair/block complementarity).
    take_best(lambda item: (item[0], item[1]), max(1, top_k // 3))
    per_observation = max(1, top_k // 9)
    for epoch in range(len(base_observations)):
        take_best(
            lambda item, e=epoch: (-float(item[3][e]), item[0], item[1]),
            len(selected) + per_observation,
        )

    # Fill remaining slots with distinct alternatives from the best scalar band.
    scalar_band = sorted(ranked, key=lambda item: (item[1][0], item[1][1]))[:max(32, top_k * 16)]
    tail = [item for item in scalar_band if item[0] not in selected]
    fill = min(top_k - len(selected), len(tail))
    if fill > 0:
        for index in rng.choice(len(tail), size=fill, replace=False):
            selected[tail[int(index)][0]] = tail[int(index)][1]
    selected.setdefault(original_signature, records[original_signature])
    return (
        np.asarray([record[2] for record in selected.values()], dtype=np.float64),
        len(seed_candidates) + samples,
    )


def block_candidates(base, satellites, alternatives, n_sat):
    index_rows = np.asarray(list(product(*(range(len(alternatives[sat])) for sat in satellites))))
    candidates = np.broadcast_to(base, (len(index_rows), len(base))).copy()
    states = candidates.reshape(-1, 6, n_sat).transpose(0, 2, 1)
    for column, satellite in enumerate(satellites):
        states[:, satellite] = alternatives[satellite][index_rows[:, column]]
    return candidates


def sampled_block_candidates(base, count, alternatives, n_sat, rng):
    """Sample coordinated replacements from the per-satellite quality archive."""
    all_sizes = np.asarray([2, 3, 4, 5, 6, 8, 12, n_sat])
    all_weights = np.asarray([0.12, 0.23, 0.24, 0.17, 0.12, 0.07, 0.035, 0.015])
    valid = all_sizes <= n_sat
    sizes = all_sizes[valid]
    weights = all_weights[valid]
    weights /= weights.sum()
    block_sizes = rng.choice(sizes, size=count, p=weights)
    ordering = np.argsort(rng.random((count, n_sat)), axis=1)
    selected = np.zeros((count, n_sat), dtype=bool)
    max_size = int(block_sizes.max())
    selected[np.arange(count)[:, None], ordering[:, :max_size]] = (
        np.arange(max_size)[None, :] < block_sizes[:, None]
    )
    candidates = np.broadcast_to(base, (count, len(base))).copy()
    states = candidates.reshape(count, 6, n_sat).transpose(0, 2, 1)
    for satellite in range(n_sat):
        rows = np.flatnonzero(selected[:, satellite])
        if len(rows):
            choice = rng.integers(len(alternatives[satellite]), size=len(rows))
            states[rows, satellite] = alternatives[satellite][choice]
    return candidates


def load_seed_candidates(case, dimension):
    """Reuse old elite/checkpoint vectors as trajectory building blocks."""
    paths = [Path("results/cases") / f"{case}_diverse_archive.npz"]
    paths.extend(sorted(Path("results/experiments").glob(f"{case}_*.npz")))
    unique = {}
    for path in paths:
        try:
            with np.load(path, allow_pickle=False) as saved:
                for key in ("x", "elite_x", "global_best_x", "current_x"):
                    if key not in saved.files:
                        continue
                    values = np.asarray(saved[key], dtype=np.float64)
                    if values.ndim == 1 and values.shape == (dimension,):
                        values = values[None, :]
                    if values.ndim != 2 or values.shape[1] != dimension:
                        continue
                    for candidate in values:
                        if np.isfinite(candidate).all():
                            unique.setdefault(candidate.tobytes(), candidate.copy())
        except (OSError, ValueError, KeyError):
            continue
    return np.asarray(list(unique.values()), dtype=np.float64).reshape(-1, dimension)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASE_ORDER, default="hard")
    parser.add_argument("--target-score", type=float, default=-1.6)
    parser.add_argument("--evaluations", type=int, default=2_000_000)
    parser.add_argument("--samples-per-satellite", type=int, default=8192)
    parser.add_argument("--top-k", type=int, default=16)
    parser.add_argument("--move-arity", type=int, default=2,
                        help="number of satellites replaced together (2 or 3 are practical)")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=20261207)
    return parser.parse_args(argv)


def run(args):
    import torch

    from src.evaluation.gpu import gpu_fitness_batch

    if not torch.cuda.is_available():
        raise RuntimeError("trajectory-pair-search requires CUDA.")
    if min(args.evaluations, args.samples_per_satellite, args.top_k, args.batch_size, args.move_arity) < 1:
        raise ValueError("all budgets and batch sizes must be positive.")
    case = args.case
    udp = make_reference_problem(case)
    n_sat = int(udp.n_sat)
    if args.move_arity > n_sat:
        raise ValueError("move-arity cannot exceed the number of satellites.")
    maps = observation_position_maps(udp.stms, udp.inflation_factor)
    lower_all, upper_all = (np.asarray(value, dtype=np.float64) for value in udp.get_bounds())
    lower = np.asarray([lower_all[i * n_sat] for i in range(6)])
    upper = np.asarray([upper_all[i * n_sat] for i in range(6)])
    best_file = Path("results/cases") / f"{case}_min_best.npz"
    with np.load(best_file, allow_pickle=False) as saved:
        best_x = np.asarray(saved["x"], dtype=np.float64).copy()
        best_fitness = float(saved["fitness"])
    official = float(udp.fitness(best_x.tolist())[0])
    if not np.isclose(official, best_fitness, rtol=1e-8, atol=1e-10):
        raise RuntimeError("Saved global best disagrees with the official CPU evaluator.")
    if np.any(best_x < lower_all) or np.any(best_x > upper_all):
        raise RuntimeError("Saved global best violates ESA decision-vector bounds.")
    # Continue from the neutral plateau walk when it found a different state
    # with the same official score. The permanent incumbent remains separate.
    search_x = best_x.copy()
    search_fitness = best_fitness
    state_checkpoint = Path("results/cases") / f"{case}_satellite_state_search.npz"
    if state_checkpoint.is_file():
        try:
            with np.load(state_checkpoint, allow_pickle=False) as saved:
                candidate = np.asarray(saved["current"], dtype=np.float64).copy()
                stored = float(saved["current_fitness"])
            candidate_f = float(udp.fitness(candidate.tolist())[0])
            if (
                candidate.shape == best_x.shape
                and np.isfinite(candidate).all()
                and np.all(candidate >= lower_all)
                and np.all(candidate <= upper_all)
                and np.isclose(candidate_f, stored, rtol=1e-8, atol=1e-10)
                and candidate_f <= best_fitness
            ):
                search_x, search_fitness = candidate, candidate_f
        except (OSError, ValueError, KeyError):
            pass
    seed_candidates = load_seed_candidates(case, len(best_x))

    rng = np.random.default_rng(args.seed)
    logs = Path("results/logs")
    logs.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    log_path = logs / f"{case}_trajectory-pair_{stamp}.log"
    started = time.perf_counter()
    evaluations = 0
    rounds = 0

    with log_path.open("a", encoding="utf-8", buffering=1) as log:
        def emit(message):
            print(message, flush=True)
            log.write(message.rstrip("\n") + "\n")

        def score(rows):
            fitness, observations = gpu_fitness_batch(
                rows, udp, return_observation_scores=True
            )
            return fitness.detach().cpu().numpy(), observations.detach().cpu().numpy()

        device, _ = score(best_x[None, :])
        if not np.isclose(device[0], best_fitness, rtol=1e-8, atol=1e-10):
            raise RuntimeError("GPU and official CPU scores differ at startup.")
        emit(
            f"trajectory-block-search; case={case}; arity={args.move_arity}; "
            f"GPU={torch.cuda.get_device_name(0)}; "
            f"start={best_fitness:.12g}; archived building blocks={len(seed_candidates)}; "
            f"target={args.target_score:.12g}; seed={args.seed}"
        )

        while evaluations < args.evaluations and best_fitness > args.target_score:
            rounds += 1
            base = search_x.copy()
            base_fit = search_fitness
            base_score, base_obs = score(base[None, :])
            evaluations += 1
            base_sum = float(base_obs[0].sum())
            alternatives = []
            for satellite in range(n_sat):
                states, state_evaluations = shortlist_states(
                    base, base_score[0], base_obs[0], satellite, n_sat, lower, upper, maps, udp, score,
                    rng, args.samples_per_satellite, args.top_k, args.batch_size,
                    seed_candidates=seed_candidates,
                )
                alternatives.append(states)
                evaluations += state_evaluations
                if satellite % 5 == 4 or satellite == n_sat - 1:
                    emit(
                        f"round {rounds}: shortlisted {satellite + 1}/{n_sat}; "
                        f"evals={evaluations:,}; global={best_fitness:.12g}"
                    )
                if evaluations >= args.evaluations:
                    break

            if len(alternatives) != n_sat:
                emit("budget ended while shortlisting; block layer skipped")
                break

            best_pair = None
            best_key = (search_fitness, -base_sum)
            best_obs = None
            for satellites in combinations(range(n_sat), args.move_arity):
                    rows = block_candidates(base, satellites, alternatives, n_sat)
                    for first in range(0, len(rows), args.batch_size):
                        batch = rows[first:first + args.batch_size]
                        fitness, observations = score(batch)
                        evaluations += len(batch)
                        sums = observations.sum(axis=1)
                        order = np.lexsort((-sums, fitness))
                        index = int(order[0])
                        key = (float(fitness[index]), -float(sums[index]))
                        if key < best_key:
                            best_key = key
                            best_pair = batch[index].copy()
                            best_obs = observations[index].copy()
                        if evaluations >= args.evaluations:
                            break
                    if evaluations >= args.evaluations:
                        break

            sampled = 0
            while evaluations < args.evaluations:
                count = min(args.batch_size, args.evaluations - evaluations)
                batch = sampled_block_candidates(
                    base, count, alternatives, n_sat, rng
                )
                fitness, observations = score(batch)
                evaluations += count
                sampled += count
                sums = observations.sum(axis=1)
                order = np.lexsort((-sums, fitness))
                index = int(order[0])
                key = (float(fitness[index]), -float(sums[index]))
                if key < best_key:
                    best_key = key
                    best_pair = batch[index].copy()
                    best_obs = observations[index].copy()
                if sampled % 50_000 < count:
                    emit(
                        f"round {rounds}: sampled block evals={sampled:,}; "
                        f"best block={best_key[0]:.12g}; global={best_fitness:.12g}"
                    )

            if best_pair is not None:
                pair_score = float(udp.fitness(best_pair.tolist())[0])
                if not np.isclose(pair_score, best_key[0], rtol=1e-8, atol=1e-10):
                    raise RuntimeError("Pair candidate failed official CPU score verification.")
                improved_global = pair_score < best_fitness
                if improved_global:
                    save_candidate_progress(
                        case, best_pair, pair_score, algorithm="trajectory-pair-search",
                        seed=args.seed, iterations=evaluations, round=rounds,
                        observation_scores=best_obs,
                    )
                    best_x = best_pair
                    best_fitness = pair_score
                    emit(f"*** VERIFIED GLOBAL BEST {best_fitness:.12g} after {evaluations:,} evaluations ***")
                if best_key < (search_fitness, -base_sum):
                    search_x = best_pair
                    search_fitness = pair_score
                    if not improved_global and pair_score == best_fitness:
                        emit(f"round {rounds}: retained an equal-score plateau move with better observation sum")
                else:
                    emit(
                        f"round {rounds}: best block={pair_score:.12g}; "
                        f"saved global={best_fitness:.12g}; no promotion"
                    )
            else:
                emit(f"round {rounds}: no block improvement; global={best_fitness:.12g}")

            emit(
                f"round {rounds} complete; evals={evaluations:,}; "
                f"round_start={base_fit:.12g}; global={best_fitness:.12g}; "
                f"elapsed={time.perf_counter() - started:.1f}s"
            )

        emit(
            f"segment complete; evals={evaluations:,}; rounds={rounds}; "
            f"verified_global={best_fitness:.12g}; elapsed={time.perf_counter() - started:.1f}s"
        )
        return best_fitness


def main(argv=None):
    run(parse_args(argv))


if __name__ == "__main__":
    main()
