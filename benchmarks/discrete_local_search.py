"""Exact discrete scoring and local moves for the ESA grid objective."""

from collections import OrderedDict
from dataclasses import dataclass

import numpy as np


PROJECTIONS = ((0, 1), (0, 2), (1, 2))
BOUND_MARGIN = 1e-9


@dataclass(frozen=True)
class MoveEvaluation:
    fitness: float
    observation_scores: np.ndarray
    replacements: tuple
    source_version: int
    cache_hit: bool

    @property
    def secondary_score(self):
        return float(self.observation_scores.sum())


def save_best_checkpoint(
    path,
    case_id,
    candidate,
    fitness,
    seed,
    evaluations,
    unique_scores,
    cache_hits,
):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f"{path.stem}.tmp.npz")
    try:
        np.savez_compressed(
            temporary_path,
            case_id=case_id,
            x=candidate,
            fitness=fitness,
            algorithm="multisat-grid",
            seed=seed,
            iterations=evaluations,
            unique_scores=unique_scores,
            cache_hits=cache_hits,
        )
        temporary_path.replace(path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


class DiscreteFormation:
    """Track projection difference sets while changing satellite states."""

    def __init__(
        self,
        candidate,
        position_maps,
        grid_size,
        lower,
        upper,
        cache_size=50_000,
    ):
        self.position_maps = np.asarray(position_maps, dtype=np.float64)
        self.grid_size = int(grid_size)
        self.lower = np.asarray(lower, dtype=np.float64)
        self.upper = np.asarray(upper, dtype=np.float64)
        candidate = np.asarray(candidate, dtype=np.float64)
        if self.position_maps.ndim != 3 or self.position_maps.shape[1:] != (3, 6):
            raise ValueError("Position maps must have shape (observations, 3, 6).")
        if not np.isfinite(self.position_maps).all():
            raise ValueError("Position maps must be finite.")
        if self.grid_size < 2 or self.grid_size > 255:
            raise ValueError("Grid size must be between 2 and 255.")
        if candidate.ndim != 1 or candidate.size == 0 or candidate.size % 6:
            raise ValueError("Candidate must contain six values per satellite.")
        if not np.isfinite(candidate).all():
            raise ValueError("Candidate must be finite.")
        self.n_sat = candidate.size // 6
        if self.lower.shape != candidate.shape or self.upper.shape != candidate.shape:
            raise ValueError("Bounds must match the candidate.")
        if not np.isfinite(self.lower).all() or not np.isfinite(self.upper).all():
            raise ValueError("Bounds must be finite.")
        if np.any(self.lower >= self.upper):
            raise ValueError("Each lower bound must be below its upper bound.")
        if cache_size < 1:
            raise ValueError("Cache size must be positive.")

        self.cache_size = int(cache_size)
        self.states = candidate.reshape(6, self.n_sat).T.copy()
        self.states = np.stack(
            [
                self.constrain_state(satellite, state)
                for satellite, state in enumerate(self.states)
            ],
            axis=0,
        )
        self.cells = self._cells_for_states(self.states)
        self.n_observations = len(self.position_maps)
        self.difference_size = 2 * self.grid_size - 1
        self.denominator = self.difference_size**2
        self.occupancy_counts = np.zeros(
            (self.n_observations, len(PROJECTIONS), self.grid_size, self.grid_size),
            dtype=np.int16,
        )
        self.difference_counts = np.zeros(
            (
                self.n_observations,
                len(PROJECTIONS),
                self.difference_size,
                self.difference_size,
            ),
            dtype=np.int16,
        )
        self._build_difference_sets()
        self.version = 0
        self.proposals = 0
        self.cache_hits = 0
        self.unique_scores = 0
        self._score_cache = OrderedDict()
        self.observation_scores = self._observation_scores(self.difference_counts)
        self.fitness = -float(self.observation_scores.min())
        self._remember(self.cells, self.fitness, self.observation_scores)
        self.unique_scores = 1

    @property
    def candidate(self):
        return self.states.T.reshape(-1).copy()

    def constrain_state(self, satellite, state):
        state = np.asarray(state, dtype=np.float64)
        if state.shape != (6,) or not np.isfinite(state).all():
            raise ValueError("A satellite state must contain six finite values.")
        lower = self.lower.reshape(6, self.n_sat)[:, satellite]
        upper = self.upper.reshape(6, self.n_sat)[:, satellite]
        bounded = np.clip(state, lower, upper)
        positions = np.einsum("oij,j->oi", self.position_maps, bounded)
        maximum = float(np.max(np.abs(positions)))
        scale = min(1.0, (1.0 - BOUND_MARGIN) / max(maximum, 1e-300))
        return bounded * scale

    def _constrain_satellite(self, satellite, state):
        return self.constrain_state(satellite, state)

    def _cells_for_states(self, states):
        positions = np.einsum("oij,nj->oni", self.position_maps, states)
        if not np.isfinite(positions).all() or np.any(np.abs(positions) >= 1.0):
            raise ValueError("Candidate states must satisfy observation bounds.")
        cells = (
            positions * self.grid_size / 2.0 + int(self.grid_size / 2)
        ).astype(np.int16)
        if np.any(cells < 0) or np.any(cells >= self.grid_size):
            raise ValueError("Candidate maps outside the evaluator grid.")
        return cells

    def _cells_for_state(self, state):
        positions = np.einsum("oij,j->oi", self.position_maps, state)
        if not np.isfinite(positions).all() or np.any(np.abs(positions) >= 1.0):
            raise ValueError("Candidate state must satisfy observation bounds.")
        cells = (
            positions * self.grid_size / 2.0 + int(self.grid_size / 2)
        ).astype(np.int16)
        if np.any(cells < 0) or np.any(cells >= self.grid_size):
            raise ValueError("Candidate maps outside the evaluator grid.")
        return cells

    def _build_difference_sets(self):
        offset = self.grid_size - 1
        for observation in range(self.n_observations):
            for projection, axes in enumerate(PROJECTIONS):
                points = self.cells[observation][:, axes]
                occupancy = self.occupancy_counts[observation, projection]
                np.add.at(occupancy, (points[:, 0], points[:, 1]), 1)
                occupied = np.argwhere(occupancy > 0)
                differences = occupied[:, None, :] - occupied[None, :, :]
                pair_counts = self.difference_counts[observation, projection]
                np.add.at(
                    pair_counts,
                    (
                        differences[..., 0] + offset,
                        differences[..., 1] + offset,
                    ),
                    1,
                )

    def _update_pairs(self, pair_counts, point, other_points, amount):
        offset = self.grid_size - 1
        if len(other_points):
            forward = other_points - point
            backward = point - other_points
            np.add.at(
                pair_counts,
                (forward[:, 0] + offset, forward[:, 1] + offset),
                amount,
            )
            np.add.at(
                pair_counts,
                (backward[:, 0] + offset, backward[:, 1] + offset),
                amount,
            )
        pair_counts[offset, offset] += amount

    def _replace_projection(self, occupancy, pair_counts, old_point, new_point):
        if np.array_equal(old_point, new_point):
            return

        occupied = np.argwhere(occupancy > 0)
        old_index = tuple(old_point)
        new_index = tuple(new_point)
        if occupancy[old_index] == 1:
            others = occupied[np.any(occupied != old_point, axis=1)]
            self._update_pairs(pair_counts, old_point, others, -1)
        occupancy[old_index] -= 1

        if occupancy[new_index] == 0:
            others = np.argwhere(occupancy > 0)
            self._update_pairs(pair_counts, new_point, others, 1)
        occupancy[new_index] += 1

    def _observation_scores(self, difference_counts):
        return np.count_nonzero(difference_counts, axis=(1, 2, 3)) / self.denominator

    def _signature(self, cells):
        by_satellite = cells.transpose(1, 0, 2).reshape(self.n_sat, -1).astype(
            np.uint8, copy=False
        )
        keys = tuple(
            by_satellite[:, column]
            for column in range(by_satellite.shape[1] - 1, -1, -1)
        )
        return by_satellite[np.lexsort(keys)].tobytes()

    def _remember(self, cells, fitness, observation_scores):
        key = self._signature(cells)
        self._score_cache[key] = (float(fitness), observation_scores.copy())
        self._score_cache.move_to_end(key)
        if len(self._score_cache) > self.cache_size:
            self._score_cache.popitem(last=False)
        return key

    def prepare_replacements(self, replacements):
        replacements = tuple(replacements)
        if not replacements:
            raise ValueError("At least one satellite replacement is required.")
        satellites = [int(satellite) for satellite, _ in replacements]
        if len(set(satellites)) != len(satellites):
            raise ValueError("Each satellite may be replaced at most once.")
        if any(satellite < 0 or satellite >= self.n_sat for satellite in satellites):
            raise ValueError("Satellite index is out of range.")

        candidate = self.candidate
        genes = candidate.reshape(6, self.n_sat)
        local_cells = self.cells.copy()
        constrained = []
        for satellite, proposed_state in replacements:
            satellite = int(satellite)
            state = self._constrain_satellite(satellite, proposed_state)
            new_cells = self._cells_for_state(state)
            genes[:, satellite] = state
            local_cells[:, satellite, :] = new_cells
            constrained.append((satellite, state))
        return candidate, tuple(constrained), self._signature(local_cells)

    def cached_evaluation(self, signature, replacements):
        cached = self._score_cache.get(signature)
        if cached is None:
            return None
        self.cache_hits += 1
        self._score_cache.move_to_end(signature)
        fitness, observation_scores = cached
        return MoveEvaluation(
            fitness,
            observation_scores.copy(),
            tuple(replacements),
            self.version,
            True,
        )

    def remember_evaluation(self, signature, fitness, observation_scores):
        if signature not in self._score_cache:
            self.unique_scores += 1
        self._score_cache[signature] = (
            float(fitness),
            np.asarray(observation_scores, dtype=np.float64).copy(),
        )
        self._score_cache.move_to_end(signature)
        if len(self._score_cache) > self.cache_size:
            self._score_cache.popitem(last=False)

    def evaluate_replacements(self, replacements):
        replacements = tuple(replacements)
        if not replacements:
            raise ValueError("At least one satellite replacement is required.")
        satellites = [int(satellite) for satellite, _ in replacements]
        if len(set(satellites)) != len(satellites):
            raise ValueError("Each satellite may be replaced at most once.")
        if any(satellite < 0 or satellite >= self.n_sat for satellite in satellites):
            raise ValueError("Satellite index is out of range.")

        self.proposals += 1
        local_cells = self.cells.copy()
        local_occupancy = self.occupancy_counts.copy()
        local_differences = self.difference_counts.copy()
        constrained = []
        for satellite, proposed_state in replacements:
            satellite = int(satellite)
            state = self._constrain_satellite(satellite, proposed_state)
            new_cells = self._cells_for_state(state)
            for observation in range(self.n_observations):
                for projection, axes in enumerate(PROJECTIONS):
                    self._replace_projection(
                        local_occupancy[observation, projection],
                        local_differences[observation, projection],
                        local_cells[observation, satellite, list(axes)],
                        new_cells[observation, list(axes)],
                    )
            local_cells[:, satellite, :] = new_cells
            constrained.append((satellite, state))

        key = self._signature(local_cells)
        cached = self._score_cache.get(key)
        if cached is not None:
            self.cache_hits += 1
            self._score_cache.move_to_end(key)
            fitness, observation_scores = cached
            return MoveEvaluation(
                fitness,
                observation_scores.copy(),
                tuple(constrained),
                self.version,
                True,
            )

        observation_scores = self._observation_scores(local_differences)
        fitness = -float(observation_scores.min())
        self._score_cache[key] = (fitness, observation_scores.copy())
        self._score_cache.move_to_end(key)
        if len(self._score_cache) > self.cache_size:
            self._score_cache.popitem(last=False)
        self.unique_scores += 1
        return MoveEvaluation(
            fitness,
            observation_scores,
            tuple(constrained),
            self.version,
            False,
        )

    def commit(self, evaluation):
        if evaluation.source_version != self.version:
            raise ValueError("Cannot commit a move evaluated from a stale formation.")
        for satellite, state in evaluation.replacements:
            new_cells = self._cells_for_state(state)
            for observation in range(self.n_observations):
                for projection, axes in enumerate(PROJECTIONS):
                    self._replace_projection(
                        self.occupancy_counts[observation, projection],
                        self.difference_counts[observation, projection],
                        self.cells[observation, satellite, list(axes)],
                        new_cells[observation, list(axes)],
                    )
            self.states[satellite] = state
            self.cells[:, satellite, :] = new_cells
        self.version += 1
        self.observation_scores = self._observation_scores(self.difference_counts)
        self.fitness = -float(self.observation_scores.min())

    def satellite_weights(self):
        weakest = self.observation_scores.min()
        tied = np.flatnonzero(
            np.abs(self.observation_scores - weakest) <= 1e-12
        )
        contributions = np.zeros(self.n_sat, dtype=np.float64)
        for satellite in range(self.n_sat):
            for observation in tied:
                contribution = 0
                for projection, axes in enumerate(PROJECTIONS):
                    point = self.cells[observation, satellite, list(axes)]
                    occupancy = self.occupancy_counts[observation, projection]
                    if occupancy[tuple(point)] > 1:
                        continue
                    pair_counts = self.difference_counts[
                        observation, projection
                    ].copy()
                    occupied = np.argwhere(occupancy > 0)
                    others = occupied[np.any(occupied != point, axis=1)]
                    self._update_pairs(pair_counts, point, others, -1)
                    contribution += np.count_nonzero(self.difference_counts[
                        observation, projection
                    ]) - np.count_nonzero(pair_counts)
                contributions[satellite] += contribution

        positive = contributions[contributions > 0]
        if not len(positive):
            return np.full(self.n_sat, 1.0 / self.n_sat)
        floor = max(float(np.median(positive)) * 0.1, 1e-12)
        weights = 1.0 / (contributions + floor)
        return weights / weights.sum()


def make_boundary_actions(
    formation,
    satellite,
    mutation_map,
    rng,
    cell_steps=(1, 2, 4, 8, 16),
):
    """Create distinct one-satellite states that cross projected grid boundaries."""
    satellite = int(satellite)
    if satellite < 0 or satellite >= formation.n_sat:
        raise ValueError("Satellite index is out of range.")
    mutation_map = np.asarray(mutation_map, dtype=np.float64)
    if mutation_map.shape != (6, 6) or not np.isfinite(mutation_map).all():
        raise ValueError("Mutation map must be a finite 6-by-6 matrix.")

    state = formation.states[satellite]
    center = int(formation.grid_size / 2)
    epsilon = 1e-4
    seen = {formation.cells[:, satellite, :].tobytes()}
    actions = []

    def add_action(proposed):
        constrained = formation._constrain_satellite(satellite, proposed)
        cells = formation._cells_for_state(constrained)
        signature = cells.tobytes()
        if signature not in seen:
            seen.add(signature)
            actions.append(constrained)

    for observation, position_map in enumerate(formation.position_maps):
        for axis in range(3):
            row = position_map[axis]
            norm_squared = float(np.einsum("i,i->", row, row))
            if norm_squared <= 1e-24:
                continue
            position = float(np.einsum("i,i->", row, state))
            transformed = position * formation.grid_size / 2.0 + center
            cell = int(transformed)
            for direction in (-1, 1):
                for step in cell_steps:
                    target_cell = cell + direction * int(step)
                    if target_cell < 0 or target_cell >= formation.grid_size:
                        continue
                    target_transformed = target_cell + (
                        epsilon if direction > 0 else 1.0 - epsilon
                    )
                    target_position = (
                        target_transformed - center
                    ) * 2.0 / formation.grid_size
                    base = state + row * (
                        (target_position - position) / norm_squared
                    )
                    add_action(base)

                    noise = np.einsum(
                        "ij,j->i", mutation_map, rng.normal(size=6)
                    )
                    noise -= row * (
                        np.einsum("i,i->", row, noise) / norm_squared
                    )
                    noise *= float(rng.choice((0.25, 0.5, 1.0)))
                    variant = base + noise
                    reached = float(np.einsum("i,i->", row, variant))
                    variant += row * (
                        (target_position - reached) / norm_squared
                    )
                    add_action(variant)
    return actions


def make_coverage_guided_actions(
    formation,
    satellite,
    mutation_map,
    rng,
    target_limit=3,
):
    """Target weak-observation cells with the greatest combined difference gain."""
    satellite = int(satellite)
    if satellite < 0 or satellite >= formation.n_sat:
        raise ValueError("Satellite index is out of range.")
    if target_limit < 1:
        raise ValueError("Target limit must be positive.")
    mutation_map = np.asarray(mutation_map, dtype=np.float64)
    if mutation_map.shape != (6, 6) or not np.isfinite(mutation_map).all():
        raise ValueError("Mutation map must be a finite 6-by-6 matrix.")

    weakest = formation.observation_scores.min()
    tied_observations = np.flatnonzero(
        np.abs(formation.observation_scores - weakest) <= 1e-12
    )
    center = int(formation.grid_size / 2)
    state = formation.states[satellite]
    seen = {formation.cells[:, satellite, :].tobytes()}
    actions = []

    def add_action(
        proposed, observation, target, target_position, projection_map, inverse
    ):
        initial_count = len(actions)
        constrained = formation.constrain_state(satellite, proposed)
        cells = formation._cells_for_state(constrained)
        if not np.array_equal(cells[observation], target):
            return 0
        signature = cells.tobytes()
        if signature not in seen:
            seen.add(signature)
            actions.append(constrained)

        noise = mutation_map @ rng.normal(size=6)
        noise -= inverse @ (projection_map @ noise)
        variant = proposed + noise * float(rng.choice((0.25, 0.5)))
        variant += inverse @ (target_position - projection_map @ variant)
        constrained_variant = formation.constrain_state(satellite, variant)
        variant_cells = formation._cells_for_state(constrained_variant)
        if not np.array_equal(variant_cells[observation], target):
            return len(actions) - initial_count
        variant_signature = variant_cells.tobytes()
        if variant_signature not in seen:
            seen.add(variant_signature)
            actions.append(constrained_variant)
        return len(actions) - initial_count

    for observation in tied_observations:
        projected_gains = []
        for projection, axes in enumerate(PROJECTIONS):
            occupancy = formation.occupancy_counts[observation, projection]
            pair_counts = formation.difference_counts[observation, projection]
            old_point = formation.cells[observation, satellite, list(axes)]
            current_count = occupancy[tuple(old_point)]
            occupied = np.argwhere(occupancy > 0)
            base_counts = pair_counts
            if current_count == 1:
                others = occupied[np.any(occupied != old_point, axis=1)]
                base_counts = pair_counts.copy()
                formation._update_pairs(base_counts, old_point, others, -1)
                occupied = others

            base_mask = base_counts > 0
            base_score = int(np.count_nonzero(base_mask))
            current_score = int(np.count_nonzero(pair_counts))
            gains = np.full(
                (formation.grid_size, formation.grid_size),
                base_score - current_score,
                dtype=np.int32,
            )
            gains[tuple(old_point)] = 0
            for target in np.argwhere(occupancy == 0):
                forward = occupied - target
                backward = target - occupied
                differences = np.concatenate(
                    (forward, backward, np.zeros((1, 2), dtype=np.int16)),
                    axis=0,
                )
                offset = formation.grid_size - 1
                flat_indices = (
                    (differences[:, 0] + offset) * formation.difference_size
                    + differences[:, 1]
                    + offset
                )
                new_count = np.unique(
                    flat_indices[~base_mask.ravel()[flat_indices]]
                ).size
                gains[tuple(target)] += new_count
            projected_gains.append(gains)

        total_gain = (
            projected_gains[0][:, :, None]
            + projected_gains[1][:, None, :]
            + projected_gains[2][None, :, :]
        )
        flat_scores = total_gain.ravel()
        eligible = np.flatnonzero(flat_scores > 0)
        if not len(eligible):
            continue
        order = eligible[np.argsort(flat_scores[eligible])[::-1]]
        projection_map = formation.position_maps[observation]
        inverse = np.linalg.pinv(projection_map)
        current_position = projection_map @ state
        initial_count = len(actions)
        for flat_index in order[: max(target_limit * 64, 128)]:
            target = np.asarray(
                np.unravel_index(flat_index, total_gain.shape), dtype=np.int16
            )
            target_position = (
                target.astype(np.float64) + 0.5 - center
            ) * (2.0 / formation.grid_size)
            proposed = state + inverse @ (target_position - current_position)
            add_action(
                proposed,
                observation,
                target,
                target_position,
                projection_map,
                inverse,
            )
            if len(actions) - initial_count >= target_limit:
                break
    return actions
