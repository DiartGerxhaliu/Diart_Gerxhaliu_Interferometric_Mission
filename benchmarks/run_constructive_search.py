"""Randomized constructive search with exact greedy satellite placement."""

from __future__ import annotations

import argparse
from datetime import datetime
import os
from pathlib import Path
import time

import numpy as np

from benchmarks.build_submission import save_candidate_progress
from benchmarks.run_trajectory_pair_search import load_seed_candidates
from benchmarks.run_incumbent_trajectory_sweep import sample_pair_trajectories
from src.evaluation.cases import CASE_ORDER, make_reference_problem
from src.evaluation.constraints import observation_position_maps
from benchmarks.run_satellite_grid_sweep import grid_cell_centers


def choose_balanced(observation_scores, rng):
    """Maximize the weakest observation, then total score; randomize exact ties."""
    scores = np.asarray(observation_scores, dtype=np.float64)
    minima = scores.min(axis=1)
    totals = scores.sum(axis=1)
    best_min = minima.max()
    tied = np.flatnonzero(np.isclose(minima, best_min, rtol=0.0, atol=1e-12))
    best_total = totals[tied].max()
    tied = tied[np.isclose(totals[tied], best_total, rtol=0.0, atol=1e-12)]
    return int(rng.choice(tied))


def sample_trajectory_bank(count, position_maps, grid_size, lower, upper, rng):
    """Build feasible trajectories by targeting cells at observations 2 and 3.

    The two 3-D target positions define a 6x6 linear system in the initial
    position and velocity. Solving it directly avoids wasting most random
    states on trajectories that miss the observation grids.
    """
    if count < 1:
        raise ValueError("trajectory bank size must be positive")
    cells = grid_cell_centers(grid_size)
    transition = np.concatenate((position_maps[1], position_maps[2]), axis=0)
    inverse = np.linalg.inv(transition)
    accepted = []
    accepted_count = 0
    attempts = 0
    max_attempts = count * 1000

    while accepted_count < count and attempts < max_attempts:
        wanted = count - accepted_count
        draw_count = min(max(16_384, wanted * 80), max_attempts - attempts)
        first = cells[rng.integers(len(cells), size=draw_count)]
        second = cells[rng.integers(len(cells), size=draw_count)]
        targets = np.concatenate((first, second), axis=1)
        states = targets @ inverse.T
        attempts += draw_count

        valid = np.all(states >= lower, axis=1) & np.all(states <= upper, axis=1)
        states = states[valid]
        if not len(states):
            continue
        positions = np.einsum("tij,nj->nti", position_maps, states)
        valid = np.all(np.abs(positions) < 1.0, axis=(1, 2))
        states = states[valid]
        if len(states):
            take = min(wanted, len(states))
            accepted.append(states[:take].copy())
            accepted_count += take

    if accepted_count < count:
        raise RuntimeError(
            f"Could generate only {accepted_count}/{count} feasible targeted trajectories."
        )
    return np.concatenate(accepted, axis=0)


def trajectory_cells(states, position_maps, grid_size):
    """Map decision states to the exact occupied 3-D evaluator cells."""
    states = np.asarray(states, dtype=np.float64)
    positions = np.einsum("tij,nj->nti", position_maps, states)
    inside = np.all((positions > -1.0) & (positions < 1.0), axis=2)
    cells = np.trunc(positions * (grid_size / 2.0) + grid_size // 2).astype(
        np.int16
    )
    cells[~inside] = -1
    return cells


class CoverageState:
    """Incrementally maintain exact projected baseline coverage."""

    _AXES = ((0, 1), (0, 2), (1, 2))

    def __init__(self, grid_size):
        self.grid_size = int(grid_size)
        self.offset = self.grid_size - 1
        self.baseline_size = 2 * self.grid_size - 1
        self.volume_points = [set() for _ in range(3)]
        self.projection_points = [
            [set() for _ in range(3)] for _ in range(3)
        ]
        self.baselines = [
            [
                np.zeros((self.baseline_size, self.baseline_size), dtype=bool)
                for _ in range(3)
            ]
            for _ in range(3)
        ]
        self.counts = np.zeros(3, dtype=np.int64)

    def _projection_gain(self, observation, plane, point):
        points = self.projection_points[observation][plane]
        if point in points:
            return 0
        covered = self.baselines[observation][plane]
        new_baselines = set()
        px, py = point
        for ox, oy in points:
            for dx, dy in ((px - ox, py - oy), (ox - px, oy - py)):
                ix, iy = dx + self.offset, dy + self.offset
                if not covered[ix, iy]:
                    new_baselines.add((ix, iy))
        zero = (self.offset, self.offset)
        if not covered[zero]:
            new_baselines.add(zero)
        return len(new_baselines)

    def marginal_counts(self, cells):
        """Return each candidate trajectory's exact new baselines per epoch."""
        cells = np.asarray(cells, dtype=np.int16)
        result = np.zeros((len(cells), 3), dtype=np.int64)
        for observation in range(3):
            valid_rows = np.flatnonzero(cells[:, observation, 0] >= 0)
            if not len(valid_rows):
                continue
            for plane, axes in enumerate(self._AXES):
                projected = cells[valid_rows, observation][:, axes]
                unique, inverse = np.unique(projected, axis=0, return_inverse=True)
                gains = np.asarray(
                    [
                        self._projection_gain(
                            observation, plane, (int(point[0]), int(point[1]))
                        )
                        for point in unique
                    ],
                    dtype=np.int64,
                )
                result[valid_rows, observation] += gains[inverse]
        return result

    def _add_projection_point(self, observation, plane, point):
        points = self.projection_points[observation][plane]
        if point in points:
            return 0
        covered = self.baselines[observation][plane]
        px, py = point
        new_count = 0
        for ox, oy in points:
            for dx, dy in ((px - ox, py - oy), (ox - px, oy - py)):
                ix, iy = dx + self.offset, dy + self.offset
                if not covered[ix, iy]:
                    covered[ix, iy] = True
                    new_count += 1
        zero = (self.offset, self.offset)
        if not covered[zero]:
            covered[zero] = True
            new_count += 1
        points.add(point)
        return new_count

    def add(self, cells):
        """Add one satellite trajectory and update exact baseline counts."""
        cells = np.asarray(cells, dtype=np.int16)
        if cells.shape != (3, 3):
            raise ValueError("one trajectory must contain three 3-D cells")
        for observation in range(3):
            cell = cells[observation]
            if cell[0] < 0:
                continue
            volume_point = tuple(int(value) for value in cell)
            if volume_point in self.volume_points[observation]:
                continue
            self.volume_points[observation].add(volume_point)
            for plane, axes in enumerate(self._AXES):
                projected = (int(cell[axes[0]]), int(cell[axes[1]]))
                self.counts[observation] += self._add_projection_point(
                    observation, plane, projected
                )

    def observation_scores(self):
        return self.counts.astype(np.float64) / (self.baseline_size**2)

    def copy(self):
        duplicate = CoverageState(self.grid_size)
        duplicate.counts = self.counts.copy()
        duplicate.volume_points = [set(points) for points in self.volume_points]
        duplicate.projection_points = [
            [set(points) for points in observation]
            for observation in self.projection_points
        ]
        duplicate.baselines = [
            [plane.copy() for plane in observation]
            for observation in self.baselines
        ]
        return duplicate


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASE_ORDER, default="hard")
    parser.add_argument("--evaluations", type=int, default=5_000_000)
    parser.add_argument("--build-candidates", type=int, default=512)
    parser.add_argument("--local-candidates", type=int, default=256)
    parser.add_argument("--local-passes", type=int, default=4)
    parser.add_argument("--beam-width", type=int, default=4)
    parser.add_argument("--children-per-parent", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--target-score", type=float, default=-1.6)
    parser.add_argument("--log-dir", type=Path, default=Path("results/logs"))
    return parser.parse_args(argv)


def run(args):
    import torch

    from src.evaluation.gpu import gpu_fitness_batch

    if not torch.cuda.is_available():
        raise RuntimeError("constructive-search requires CUDA.")
    if (
        min(args.evaluations, args.local_candidates, args.local_passes, args.beam_width,
            args.children_per_parent) < 1
        or args.build_candidates < 8
    ):
        raise ValueError(
            "evaluation, local, beam, and child budgets must be positive; "
            "build pool must be at least 8"
        )

    rng = np.random.default_rng(args.seed)
    search_profile = int(args.seed % 3)
    profile_names = ("strict-local", "pair-targeted-large-repair", "balanced")
    profile_name = profile_names[search_profile]
    random_restart_probability = (0.35, 0.10, 0.25)[search_profile]
    udp = make_reference_problem(args.case)
    n_sat = int(udp.n_sat)
    lower, upper = (np.asarray(v, dtype=np.float64) for v in udp.get_bounds())
    state_lower = np.asarray([-1.0, -1.0, -1.0, -10.0, -10.0, -10.0])
    state_upper = -state_lower
    maps = observation_position_maps(udp.stms, udp.inflation_factor)
    best_path = Path("results/cases") / f"{args.case}_min_best.npz"
    with np.load(best_path, allow_pickle=False) as saved:
        global_x = np.asarray(saved["x"], dtype=np.float64).copy()
        global_f = float(saved["fitness"])
    cpu_start = float(udp.fitness(global_x.tolist())[0])
    if not np.isclose(global_f, cpu_start, rtol=1e-8, atol=1e-10):
        raise RuntimeError("Saved global checkpoint disagrees with the official CPU evaluator")

    archived = load_seed_candidates(args.case, len(global_x))
    seed_vectors = [global_x]
    if len(archived):
        seed_vectors.extend(
            row for row in archived
            if np.all(row >= lower) and np.all(row <= upper)
        )
    unique_vectors = {}
    for vector in seed_vectors:
        unique_vectors.setdefault(vector.tobytes(), vector)
    seed_vectors = np.asarray(list(unique_vectors.values()), dtype=np.float64)
    archive_scores = np.asarray(
        [float(udp.fitness(row.tolist())[0]) for row in seed_vectors]
    )
    seed_vectors = seed_vectors[np.argsort(archive_scores)]
    seed_states = seed_vectors.reshape(-1, 6, n_sat).transpose(0, 2, 1)
    strict_count, pair_targeted_count = ((7_500, 2_500), (2_500, 7_500), (5_000, 5_000))[search_profile]
    strict_bank = sample_trajectory_bank(
        strict_count, maps, udp.grid_size, state_lower, state_upper, rng
    )
    pair_targeted_bank = sample_pair_trajectories(
        pair_targeted_count, maps, udp.grid_size, state_lower, state_upper, rng
    )
    trajectory_bank = np.concatenate((strict_bank, pair_targeted_bank), axis=0)

    args.log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    log_path = args.log_dir / f"{args.case}_constructive-search_{stamp}.log"
    started = time.perf_counter()
    evaluations = 0
    constructions = 0
    lns_constructions = 0
    random_constructions = 0
    accepted_local_moves = 0
    # Keep this run's record independent from the lifetime checkpoint. A new
    # segment has no run best until one of its own completed candidates is
    # officially evaluated.
    run_best_x = None
    run_best_key = (float("inf"), float("inf"))
    experiment_path = Path("results/experiments") / (
        f"{args.case}_constructive-greedy_{stamp}_seed{args.seed}.npz"
    )
    experiment_path.parent.mkdir(parents=True, exist_ok=True)

    def score(rows):
        fitness, observations = gpu_fitness_batch(
            rows, udp, return_observation_scores=True
        )
        return fitness.detach().cpu().numpy(), observations.detach().cpu().numpy()

    with log_path.open("a", encoding="utf-8", buffering=1) as log:
        def emit(message):
            print(message, flush=True)
            log.write(message.rstrip("\n") + "\n")

        check_gpu, _ = score(global_x[None, :])
        if not np.isclose(check_gpu[0], global_f, rtol=1e-8, atol=1e-10):
            raise RuntimeError("GPU and official CPU scores differ at startup")
        emit(
            f"constructive-greedy; case={args.case}; GPU={torch.cuda.get_device_name(0)}; "
            f"global={global_f:.12g}; seed={args.seed}; target={args.target_score:.12g}; "
            f"build_pool={args.build_candidates}; local_pool={args.local_candidates}; "
            f"local_passes={args.local_passes}; "
            f"beam={args.beam_width}; children/parent={args.children_per_parent}; "
            f"profile={profile_name}; "
            f"random-start-rate={random_restart_probability:.2f}; "
            f"archived formations={len(seed_vectors)}; "
            f"trajectory bank={len(trajectory_bank)} "
            f"(all-epoch-inside={len(strict_bank)}, pair-targeted="
            f"{len(pair_targeted_bank)})"
        )

        # Most constructions now destroy and repair a randomized satellite
        # subset of a strong archived formation. A smaller share remains fully
        # random to explore independently. Partial formations are ranked using
        # exact incremental coverage counts; completed candidates are then
        # checked by the full GPU evaluator and the official CPU evaluator.
        # Reserve enough budget for a worst-case full construction and polish;
        # never count a half-finished candidate as a run-best result.
        build_budget = n_sat * (
            args.build_candidates * args.beam_width
            + args.local_candidates * args.local_passes
        )
        while evaluations + build_budget + args.beam_width <= args.evaluations:
            constructions += 1
            random_restart = rng.random() < random_restart_probability
            if random_restart:
                random_constructions += 1
                base_matrix = np.zeros((6, n_sat), dtype=np.float64)
                order = rng.permutation(n_sat)
                base_coverage = CoverageState(udp.grid_size)
                mode = "random"
            else:
                lns_constructions += 1
                # Usually repair the current global best; periodically start
                # from another strong archived basin for broader exploration.
                if (
                    run_best_x is not None
                    and run_best_key[0] <= global_f + 1e-12
                    and rng.random() < 0.20
                ):
                    base_vector = run_best_x
                elif len(seed_vectors) > 1 and rng.random() < 0.25:
                    base_index = int(rng.integers(1, min(len(seed_vectors), 6)))
                    base_vector = seed_vectors[base_index]
                else:
                    base_vector = global_x
                base_matrix = base_vector.reshape(6, n_sat).copy()
                small_sizes = np.unique(
                    np.clip(
                        np.asarray([4, 6, 8, 12, 16, 20, 24], dtype=np.int64),
                        1,
                        n_sat,
                    )
                )
                large_sizes = np.unique(
                    np.clip(
                        np.asarray([16, 20, 24, 28, 32, 36, n_sat], dtype=np.int64),
                        1,
                        n_sat,
                    )
                )
                # After repeated no-gain generations, do not spend nearly all
                # repairs on tiny neighborhoods. Half of LNS starts now rebuild
                # 40--90% of the formation to cross stronger interaction traps.
                if search_profile == 0:
                    repair_count = int(rng.choice(small_sizes))
                elif search_profile == 1:
                    repair_count = int(rng.choice(large_sizes))
                else:
                    repair_count = int(
                        rng.choice(large_sizes if rng.random() < 0.5 else small_sizes)
                    )
                order = rng.choice(n_sat, size=repair_count, replace=False)
                fixed = np.ones(n_sat, dtype=bool)
                fixed[order] = False
                base_coverage = CoverageState(udp.grid_size)
                base_cells = trajectory_cells(
                    base_matrix.T, maps, udp.grid_size
                )
                for satellite in np.flatnonzero(fixed):
                    base_coverage.add(base_cells[satellite])
                mode = f"incumbent-repair-{repair_count}"
            beam = [(base_coverage, base_matrix.copy())]
            complete = True

            for satellite in order:
                seed_count = min(len(seed_states), max(1, args.build_candidates // 8))
                uniform_count = max(1, args.build_candidates // 8)
                target_count = (
                    args.build_candidates - 1 - seed_count - uniform_count
                )
                states = np.empty((args.build_candidates, 6), dtype=np.float64)
                # Preserve one option from the chosen base while adding
                # trajectory-targeted, archive, and global alternatives.
                states[0] = base_matrix[:, satellite]
                bank_indices = rng.choice(
                    len(trajectory_bank), size=target_count, replace=False
                )
                states[1:1 + target_count] = trajectory_bank[bank_indices]
                seed_indices = rng.choice(len(seed_states), size=seed_count, replace=False)
                seed_start = 1 + target_count
                states[seed_start:seed_start + seed_count] = (
                    seed_states[seed_indices, satellite]
                )
                states[seed_start + seed_count:] = rng.uniform(
                    state_lower,
                    state_upper,
                    size=(uniform_count, 6),
                )
                cells = trajectory_cells(states, maps, udp.grid_size)
                expanded = []
                for parent_index, (parent_coverage, parent_states) in enumerate(beam):
                    totals = (
                        parent_coverage.counts[None, :]
                        + parent_coverage.marginal_counts(cells)
                    )
                    evaluations += len(states)
                    order_indices = np.lexsort(
                        (rng.random(len(states)), -totals.sum(axis=1), -totals.min(axis=1))
                    )
                    chosen_indices = []
                    seen_trajectories = set()
                    for index in order_indices:
                        signature = tuple(int(value) for value in cells[index].reshape(-1))
                        if signature in seen_trajectories:
                            continue
                        seen_trajectories.add(signature)
                        chosen_indices.append(int(index))
                        if len(chosen_indices) >= args.children_per_parent:
                            break

                    for index in chosen_indices:
                        child_coverage = parent_coverage.copy()
                        child_coverage.add(cells[index])
                        child_states = parent_states.copy()
                        child_states[:, satellite] = states[index]
                        child_key = (
                            int(child_coverage.counts.min()),
                            int(child_coverage.counts.sum()),
                        )
                        expanded.append(
                            (child_key, parent_index, child_coverage, child_states)
                        )

                ranked = sorted(
                    expanded,
                    key=lambda child: (
                        -child[0][0], -child[0][1], float(rng.random())
                    ),
                )
                next_beam = []
                used_parents = set()
                selected_children = set()
                for child_index, child in enumerate(ranked):
                    if child[1] in used_parents:
                        continue
                    next_beam.append((child[2], child[3]))
                    selected_children.add(child_index)
                    used_parents.add(child[1])
                    if len(next_beam) >= args.beam_width:
                        break
                if len(next_beam) < args.beam_width:
                    for child_index, child in enumerate(ranked):
                        if child_index in selected_children:
                            continue
                        next_beam.append((child[2], child[3]))
                        if len(next_beam) >= args.beam_width:
                            break
                beam = next_beam

            formations = np.stack([states.reshape(-1) for _, states in beam])
            gpu_fitness, gpu_observations = score(formations)
            evaluations += len(formations)
            for index, (coverage, _) in enumerate(beam):
                incremental_fitness = -float(coverage.observation_scores().min())
                if not np.isclose(
                    incremental_fitness, gpu_fitness[index],
                    rtol=1e-8, atol=1e-10,
                ):
                    raise RuntimeError(
                        "Incremental baseline score disagrees with full GPU evaluator: "
                        f"{incremental_fitness} vs {gpu_fitness[index]}."
                    )
            selected = choose_balanced(gpu_observations, rng)
            current = formations[selected].copy()
            current_f = float(gpu_fitness[selected])
            current_obs = gpu_observations[selected].copy()

            # Coordinate polish tests global proposals and neighborhood proposals
            # for one satellite at a time. Every accepted step improves either
            # the official min-observation score or its balanced tie-break.
            for _pass in range(args.local_passes):
                pass_improved = False
                sat_order = rng.permutation(n_sat)
                for satellite in sat_order:
                    if evaluations + args.local_candidates > args.evaluations:
                        complete = False
                        break
                    count = args.local_candidates
                    center = current.reshape(6, n_sat)[:, satellite]
                    proposals = np.empty((count, 6), dtype=np.float64)
                    # The score is piecewise constant between grid-cell changes.
                    # Keep some local/continuous proposals, but spend equal effort
                    # on archived trajectories, feasible grid-targeted paths,
                    # and global states.
                    local_count = (count + 3) // 4
                    scales = np.asarray([0.08, 0.08, 0.08, 0.8, 0.8, 0.8])
                    proposals[:local_count] = center + rng.normal(
                        size=(local_count, 6)
                    ) * scales
                    remaining = count - local_count
                    archive_count = remaining // 3
                    if archive_count:
                        archive_indices = rng.integers(
                            len(seed_states), size=archive_count
                        )
                        archive_centers = seed_states[archive_indices, satellite]
                        proposals[local_count:local_count + archive_count] = (
                            archive_centers
                            + rng.normal(size=(archive_count, 6)) * scales
                        )
                    targeted_count = (remaining - archive_count) // 2
                    targeted_start = local_count + archive_count
                    if targeted_count:
                        targeted_indices = rng.choice(
                            len(trajectory_bank),
                            size=targeted_count,
                            replace=False,
                        )
                        proposals[targeted_start:targeted_start + targeted_count] = (
                            trajectory_bank[targeted_indices]
                        )
                    global_start = targeted_start + targeted_count
                    if global_start < count:
                        proposals[global_start:] = rng.uniform(
                            state_lower,
                            state_upper,
                            size=(count - global_start, 6),
                        )
                    np.clip(proposals, state_lower, state_upper, out=proposals)

                    trials = np.broadcast_to(current, (count, len(current))).copy()
                    trials.reshape(-1, 6, n_sat)[:, :, satellite] = proposals
                    _, observations = score(trials)
                    evaluations += count
                    keys = np.column_stack(
                        (observations.min(axis=1), observations.sum(axis=1))
                    )
                    current_key = np.asarray(
                        [current_obs.min(), current_obs.sum()]
                    )
                    better = np.flatnonzero(
                        (keys[:, 0] > current_key[0] + 1e-12)
                        | (
                            np.isclose(
                                keys[:, 0], current_key[0], rtol=0.0, atol=1e-12
                            )
                            & (keys[:, 1] > current_key[1] + 1e-12)
                        )
                    )
                    if len(better):
                        local_index = choose_balanced(observations[better], rng)
                        selected = int(better[local_index])
                        current.reshape(6, n_sat)[:, satellite] = proposals[selected]
                        current_obs = observations[selected].copy()
                        current_f = -float(current_obs.min())
                        accepted_local_moves += 1
                        pass_improved = True
                if not complete or not pass_improved:
                    break

            if complete:
                verified = float(udp.fitness(current.tolist())[0])
                if not np.isclose(current_f, verified, rtol=1e-8, atol=1e-10):
                    raise RuntimeError("Constructed candidate failed official CPU verification")
                candidate_key = (verified, -float(current_obs.sum()))
                if candidate_key < run_best_key:
                    run_best_x = current.copy()
                    run_best_key = candidate_key
                    temporary = experiment_path.with_name(
                        experiment_path.stem + ".tmp.npz"
                    )
                    try:
                        np.savez_compressed(
                            temporary,
                            case_id=args.case,
                            x=run_best_x,
                            fitness=verified,
                            observation_scores=current_obs,
                            algorithm="constructive-greedy",
                            seed=args.seed,
                            evaluations=evaluations,
                            construction=constructions,
                        )
                        os.replace(temporary, experiment_path)
                    finally:
                        if temporary.exists():
                            temporary.unlink()
                if verified < global_f:
                    save_candidate_progress(
                        args.case,
                        current,
                        verified,
                        algorithm="constructive-search",
                        seed=args.seed,
                        evaluations=evaluations,
                        construction=constructions,
                        observation_scores=current_obs,
                    )
                    global_x, global_f = current.copy(), verified
                    emit(
                        f"*** CPU-VERIFIED GLOBAL BEST {global_f:.12g}; "
                        f"construction={constructions}; evals={evaluations:,} ***"
                    )

            if constructions % 5 == 0 or not complete:
                emit(
                    f"progress constructions={constructions}; evals={evaluations:,}/"
                    f"{args.evaluations:,}; run_best={run_best_key[0]:.12g}; "
                    f"global={global_f:.12g}; beam={len(beam)}; mode={mode}; "
                    f"lns/random={lns_constructions}/{random_constructions}; "
                    f"accepted_local_moves={accepted_local_moves}; "
                    f"elapsed={time.perf_counter() - started:.1f}s"
                )
            if not complete or global_f <= args.target_score:
                break

        emit(
            f"segment complete; constructions={constructions}; evals={evaluations:,}; "
            f"run_best={run_best_key[0]:.12g}; verified_global={global_f:.12g}; "
            f"elapsed={time.perf_counter() - started:.1f}s; log={log_path}"
        )
        return global_f


if __name__ == "__main__":
    run(parse_args())
