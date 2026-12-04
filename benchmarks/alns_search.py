"""Reusable search primitives for adaptive large-neighborhood search."""

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np


DESTROY_OPERATORS = (
    "contribution",
    "random",
    "weakest-observation",
    "large-neighborhood",
)
DEFAULT_INITIAL_ACCEPTANCE_TARGET = 0.35
DEFAULT_REHEAT_ACCEPTANCE_TARGET = 0.65
LEGACY_INITIAL_ACCEPTANCE_TARGET = 0.8


@dataclass(frozen=True)
class CandidateBatch:
    candidates: tuple
    signatures: tuple
    generated: int
    unique_formations_before_dedup: int
    duplicates: int
    diversity_rejections: int
    diversity_filtered: int


@dataclass(frozen=True)
class Evaluation:
    candidate: np.ndarray
    signature: bytes
    fitness: float
    observation_scores: np.ndarray

    @property
    def secondary_score(self):
        return float(np.sum(self.observation_scores))


@dataclass(frozen=True)
class EvaluationBatch:
    evaluations: tuple
    scored: int
    cache_hits: int


def _signature_distance(left, right, n_sat):
    a = np.frombuffer(left, dtype=np.uint8).reshape(n_sat, -1)
    b = np.frombuffer(right, dtype=np.uint8).reshape(n_sat, -1)
    return int(np.count_nonzero(np.any(a != b, axis=1)))


def build_candidate_batch(
    base_candidate,
    n_sat,
    destroyed_satellites,
    alternatives,
    candidate_count,
    greedy_fraction,
    rng,
    signature_for,
):
    """Sample bounded complete formations from per-satellite feasible states."""
    if candidate_count < 1:
        raise ValueError("candidate_count must be positive.")
    if not 0.0 <= greedy_fraction <= 1.0:
        raise ValueError("greedy_fraction must be between zero and one.")
    satellites = tuple(int(value) for value in destroyed_satellites)
    if not satellites or len(set(satellites)) != len(satellites):
        raise ValueError("Destroyed satellites must be a non-empty unique sequence.")
    if any(value < 0 or value >= n_sat for value in satellites):
        raise ValueError("Destroyed satellite index is out of range.")
    if any(not alternatives.get(satellite) for satellite in satellites):
        raise ValueError("Every destroyed satellite needs at least one alternative.")

    base = np.asarray(base_candidate, dtype=np.float64)
    if base.shape != (6 * n_sat,) or not np.isfinite(base).all():
        raise ValueError("Base candidate must contain six finite values per satellite.")

    unique = {}
    seen_signatures = set()
    generated = 0
    duplicates = 0
    diversity_rejections = 0
    diversity_filtered = 0
    greedy_target = int(round(candidate_count * greedy_fraction))
    phases = ((True, greedy_target), (False, candidate_count - greedy_target))
    possible_combinations = math.prod(
        len(alternatives[satellite]) for satellite in satellites
    )
    maximum_attempts = min(
        candidate_count * 20,
        max(20, possible_combinations * 3),
    )
    minimum_satellite_distance = max(1, len(satellites) // 4)

    for greedy, target in phases:
        accepted = 0
        attempts = 0
        while accepted < target and attempts < maximum_attempts:
            attempts += 1
            generated += 1
            candidate = base.copy()
            genes = candidate.reshape(6, n_sat)
            for satellite in satellites:
                options = alternatives[satellite]
                if greedy:
                    biases = np.asarray(
                        [float(option[1]) for option in options],
                        dtype=np.float64,
                    )
                    ranks = np.argsort(np.argsort(-biases, kind="stable"), kind="stable")
                    weights = 1.0 / np.power(ranks + 1.0, 1.25)
                    scaled_bias = biases - float(np.max(biases))
                    spread = max(float(np.std(biases)), 1e-12)
                    weights *= np.exp(np.clip(scaled_bias / spread, -20.0, 0.0))
                    weights /= weights.sum()
                    option_index = int(rng.choice(len(options), p=weights))
                else:
                    option_index = int(rng.integers(len(options)))
                state = np.asarray(options[option_index][0], dtype=np.float64)
                if state.shape != (6,) or not np.isfinite(state).all():
                    raise ValueError("Alternative states must contain six finite values.")
                genes[:, satellite] = state

            signature = bytes(signature_for(candidate))
            seen_signatures.add(signature)
            if signature in unique:
                duplicates += 1
                continue
            if unique and any(
                _signature_distance(signature, existing, n_sat)
                < minimum_satellite_distance
                for existing in unique
            ):
                diversity_rejections += 1
                if accepted < max(1, target * 3 // 4):
                    diversity_filtered += 1
                    continue
            unique[signature] = candidate
            accepted += 1

    return CandidateBatch(
        tuple(unique.values()),
        tuple(unique.keys()),
        generated,
        len(seen_signatures),
        duplicates,
        diversity_rejections,
        diversity_filtered,
    )


class EvaluationCache:
    """Exact in-memory objective cache keyed by discrete formation signature."""

    def __init__(self):
        self._values = {}

    def get(self, signature):
        value = self._values.get(bytes(signature))
        if value is None:
            return None
        fitness, observations = value
        return float(fitness), observations.copy()

    def put(self, signature, fitness, observation_scores):
        self._values[bytes(signature)] = (
            float(fitness),
            np.asarray(observation_scores, dtype=np.float64).copy(),
        )

    def to_arrays(self, signature_width, observation_count):
        if not self._values:
            return (
                np.empty((0, signature_width), dtype=np.uint8),
                np.empty((0, observation_count + 1), dtype=np.float64),
            )
        signatures = np.stack(
            [
                np.frombuffer(key, dtype=np.uint8)
                for key in self._values
            ]
        )
        values = np.empty(
            (len(self._values), observation_count + 1), dtype=np.float64
        )
        for index, (fitness, observations) in enumerate(self._values.values()):
            values[index, 0] = fitness
            values[index, 1:] = observations
        return signatures, values

    @classmethod
    def from_arrays(cls, signatures, values):
        cache = cls()
        signatures = np.asarray(signatures, dtype=np.uint8)
        values = np.asarray(values, dtype=np.float64)
        if signatures.ndim != 2 or values.ndim != 2:
            raise ValueError("Checkpoint cache arrays must be two-dimensional.")
        if len(signatures) != len(values) or values.shape[1] < 2:
            raise ValueError("Checkpoint cache arrays have incompatible shapes.")
        for signature, value in zip(signatures, values):
            cache.put(signature.tobytes(), value[0], value[1:])
        return cache

    def __len__(self):
        return len(self._values)


def evaluate_candidate_batch(
    batch,
    cache,
    scorer,
    batch_size,
    evaluation_limit,
):
    """Score only uncached unique formations, in bounded GPU batches."""
    if batch_size < 1 or evaluation_limit < 0:
        raise ValueError("batch_size must be positive and evaluation_limit non-negative.")
    evaluations = []
    pending = []
    cache_hits = 0
    for candidate, signature in zip(batch.candidates, batch.signatures):
        cached = cache.get(signature)
        if cached is not None:
            cache_hits += 1
            evaluations.append(
                Evaluation(candidate.copy(), signature, cached[0], cached[1])
            )
        elif len(pending) < evaluation_limit:
            pending.append((candidate, signature))

    for start in range(0, len(pending), batch_size):
        chunk = pending[start : start + batch_size]
        fitnesses, observations = scorer(
            np.stack([item[0] for item in chunk])
        )
        for (candidate, signature), fitness, scores in zip(
            chunk, fitnesses, observations
        ):
            cache.put(signature, float(fitness), scores)
            evaluations.append(
                Evaluation(
                    candidate.copy(),
                    signature,
                    float(fitness),
                    np.asarray(scores, dtype=np.float64).copy(),
                )
            )
    return EvaluationBatch(tuple(evaluations), len(pending), cache_hits)


def acceptance_probability(new_fitness, current_fitness, temperature):
    delta = float(new_fitness) - float(current_fitness)
    if not np.isfinite(delta):
        raise ValueError("fitness values must have a finite difference.")
    if delta <= 0.0:
        return 1.0
    if not np.isfinite(temperature) or temperature <= 0.0:
        raise ValueError("temperature must be positive and finite.")
    return float(np.exp(-delta / temperature))


def candidate_acceptance_probability(
    new_fitness,
    current_fitness,
    temperature,
):
    delta = float(new_fitness) - float(current_fitness)
    if not np.isfinite(delta):
        raise ValueError("fitness values must have a finite difference.")
    if delta <= 0.0:
        return 1.0
    return acceptance_probability(new_fitness, current_fitness, temperature)


def accept_candidate(
    new_fitness,
    current_fitness,
    temperature,
    rng,
):
    """Apply the standard minimization acceptance rule."""
    delta = float(new_fitness) - float(current_fitness)
    if not np.isfinite(delta):
        raise ValueError("fitness values must have a finite difference.")
    if delta <= 0.0:
        return True
    return bool(rng.random() < acceptance_probability(
        new_fitness, current_fitness, temperature
    ))


def update_current(current, candidate, accepted):
    """Advance only the exploratory state; the verified global best is separate."""
    return candidate if accepted else current


def positive_fitness_deltas(fitnesses, reference_fitness):
    reference = float(reference_fitness)
    if not np.isfinite(reference):
        return np.empty(0, dtype=np.float64)
    values = np.asarray(fitnesses, dtype=np.float64).reshape(-1)
    values = values[np.isfinite(values)]
    with np.errstate(over="ignore", invalid="ignore"):
        deltas = values - reference
    return deltas[np.isfinite(deltas) & (deltas > 0.0)]


def median_positive_delta(deltas):
    values = np.asarray(deltas, dtype=np.float64).reshape(-1)
    values = np.sort(values[np.isfinite(values) & (values > 0.0)])
    if not len(values):
        return None
    middle = len(values) // 2
    if len(values) % 2:
        return float(values[middle])
    return float(values[middle - 1] * 0.5 + values[middle] * 0.5)


def temperature_for_delta(delta, target_acceptance):
    if not 0.0 < target_acceptance < 1.0:
        raise ValueError("target_acceptance must be between zero and one.")
    if not np.isfinite(delta) or delta <= 0.0:
        raise ValueError("delta must be positive and finite.")
    divisor = -float(np.log(target_acceptance))
    maximum = np.finfo(np.float64).max
    temperature = (
        maximum
        if divisor < 1.0 and delta > maximum * divisor
        else float(delta) / divisor
    )
    return float(np.clip(
        temperature,
        np.nextafter(0.0, 1.0),
        np.finfo(np.float64).max,
    ))


def estimate_initial_temperature(
    fitnesses,
    reference_fitness,
    target_acceptance=DEFAULT_INITIAL_ACCEPTANCE_TARGET,
    objective_quantum=1e-3,
):
    """Calibrate T from the median observed positive fitness deterioration."""
    if not 0.0 < target_acceptance < 1.0:
        raise ValueError("target_acceptance must be between zero and one.")
    delta = median_positive_delta(
        positive_fitness_deltas(fitnesses, reference_fitness)
    )
    if delta is None:
        if not np.isfinite(objective_quantum) or objective_quantum <= 0.0:
            raise ValueError("objective_quantum must be positive and finite.")
        delta = float(objective_quantum)
    return temperature_for_delta(delta, target_acceptance)


def estimate_maximum_temperature(
    positive_delta,
    initial_temperature,
    target_acceptance=DEFAULT_REHEAT_ACCEPTANCE_TARGET,
    objective_quantum=1e-3,
):
    if not np.isfinite(initial_temperature) or initial_temperature <= 0.0:
        raise ValueError("initial_temperature must be positive and finite.")
    scale = positive_delta
    if scale is None or not np.isfinite(scale) or scale <= 0.0:
        scale = objective_quantum
    return max(
        float(initial_temperature),
        temperature_for_delta(float(scale), target_acceptance),
    )


def cool_temperature(temperature, cooling_rate, minimum_temperature):
    if not np.isfinite(temperature) or temperature <= 0.0:
        raise ValueError("temperature must be positive and finite.")
    if not 0.0 < cooling_rate <= 1.0:
        raise ValueError("cooling_rate must be in (0, 1].")
    if not np.isfinite(minimum_temperature) or minimum_temperature <= 0.0:
        raise ValueError("minimum_temperature must be positive and finite.")
    return max(float(temperature) * float(cooling_rate), float(minimum_temperature))


def reheat_temperature(temperature, base_temperature, maximum_temperature, stage):
    if (
        not np.isfinite(base_temperature)
        or base_temperature <= 0.0
        or not np.isfinite(maximum_temperature)
        or maximum_temperature < base_temperature
        or not np.isfinite(temperature)
        or temperature <= 0.0
        or int(stage) < 0
    ):
        raise ValueError("Invalid temperature or reheat stage.")
    if stage == 0:
        return min(float(temperature), float(maximum_temperature))
    maximum_stage = max(
        0,
        int(np.ceil(
            np.log2(maximum_temperature) - np.log2(base_temperature)
        )),
    )
    if stage >= maximum_stage:
        target = float(maximum_temperature)
    else:
        try:
            target = float(np.ldexp(base_temperature, int(stage)))
        except OverflowError:
            target = float(maximum_temperature)
    return min(
        float(maximum_temperature),
        max(float(temperature), target),
    )


def restore_temperature_state(
    temperature,
    base_temperature,
    maximum_temperature,
    observed_median_delta,
    iteration_history,
    *,
    configured_initial_temperature,
    initial_target_acceptance,
    reheat_target_acceptance,
    objective_quantum,
):
    """Restore new thermal state or safely migrate a checkpoint predating it."""
    if not np.isfinite(objective_quantum) or objective_quantum <= 0.0:
        raise ValueError("objective_quantum must be positive and finite.")
    if not 0.0 < initial_target_acceptance < 1.0:
        raise ValueError("initial_target_acceptance must be between zero and one.")
    if not initial_target_acceptance < reheat_target_acceptance < 1.0:
        raise ValueError(
            "reheat_target_acceptance must exceed the initial target and be below one."
        )

    legacy = maximum_temperature is None
    delta = observed_median_delta
    source = "checkpoint"
    if delta is None or not np.isfinite(delta) or delta <= 0.0:
        history_deltas = [
            float(item["fitness_delta"])
            for item in iteration_history
            if item.get("fitness_delta") is not None
            and np.isfinite(item["fitness_delta"])
            and float(item["fitness_delta"]) > 0.0
        ]
        delta = median_positive_delta(history_deltas)
        if delta is not None:
            source = "checkpoint-history"

    old_base = base_temperature
    if delta is None and legacy and old_base is not None and np.isfinite(old_base):
        if configured_initial_temperature is None:
            delta = float(old_base) * -float(
                np.log(LEGACY_INITIAL_ACCEPTANCE_TARGET)
            )
            source = "legacy-temperature-inference"

    if delta is not None and (not np.isfinite(delta) or delta <= 0.0):
        delta = None
    if legacy and delta is None:
        restored_base = (
            float(configured_initial_temperature)
            if configured_initial_temperature is not None
            else base_temperature
        )
        return (
            temperature,
            restored_base,
            None,
            None,
            "awaiting-observed-deltas",
            True,
        )

    scale = float(delta) if delta is not None else float(objective_quantum)
    if configured_initial_temperature is not None:
        restored_base = float(configured_initial_temperature)
    elif legacy or base_temperature is None:
        restored_base = temperature_for_delta(scale, initial_target_acceptance)
    else:
        restored_base = float(base_temperature)

    if maximum_temperature is None or not np.isfinite(maximum_temperature):
        restored_maximum = estimate_maximum_temperature(
            delta,
            restored_base,
            reheat_target_acceptance,
            objective_quantum,
        )
    else:
        restored_maximum = max(float(maximum_temperature), restored_base)

    restored_temperature = temperature
    if restored_temperature is None or not np.isfinite(restored_temperature):
        restored_temperature = restored_base
    restored_temperature = min(
        float(restored_temperature), restored_maximum
    )
    return (
        restored_temperature,
        restored_base,
        restored_maximum,
        None if delta is None else float(delta),
        source,
        legacy,
    )


def destroy_size_levels(minimum, maximum, n_sat):
    upper = min(int(maximum), int(n_sat))
    lower = min(int(minimum), upper)
    if lower < 1 or upper < 1:
        raise ValueError("Destroy sizes must be positive.")
    groups = []
    for start, stop in ((3, 4), (5, 6), (8, 10), (12, 16)):
        values = tuple(
            size for size in range(start, stop + 1)
            if lower <= size <= upper
        )
        if values:
            groups.append(values)
    if not groups:
        groups = [tuple(range(lower, upper + 1))]
    return tuple(groups)


def adapt_destroy_size(
    minimum,
    maximum,
    n_sat,
    stagnant_iterations,
    stagnation_threshold,
    rng,
    improved=False,
    weights=None,
):
    if stagnation_threshold < 1:
        raise ValueError("stagnation_threshold must be positive.")
    levels = destroy_size_levels(minimum, maximum, n_sat)
    stage = min(
        len(levels) - 1,
        max(0, int(stagnant_iterations) // int(stagnation_threshold)),
    )
    if improved:
        stage = max(0, stage - 1)
    selected = levels[stage]
    if weights:
        probabilities = np.asarray(
            [max(1e-12, float(weights.get(str(size), 1.0))) for size in selected],
            dtype=np.float64,
        )
        probabilities /= probabilities.sum()
        return int(rng.choice(selected, p=probabilities))
    return int(rng.choice(selected))


def choose_destroy_size(
    minimum,
    maximum,
    n_sat,
    global_stagnant_iterations,
    stagnation_threshold,
    rng,
    weights=None,
):
    """Escalate neighborhoods with global, not merely current, stagnation."""
    return adapt_destroy_size(
        minimum,
        maximum,
        n_sat,
        global_stagnant_iterations,
        stagnation_threshold,
        rng,
        weights=weights,
    )


class AdaptiveOperatorPolicy:
    def __init__(self, weights=None, learning_rate=0.2):
        self.learning_rate = float(learning_rate)
        if not 0.0 < self.learning_rate <= 1.0:
            raise ValueError("learning_rate must be in (0, 1].")
        self.weights = {
            operator: 1.0 for operator in DESTROY_OPERATORS
        }
        self.size_weights = {}
        if weights:
            operator_weights = weights.get("operators", weights)
            for size, weight in weights.get("destroy_sizes", {}).items():
                if not np.isfinite(weight) or weight <= 0:
                    raise ValueError("Invalid destroy-size weights.")
                self.size_weights[str(size)] = float(weight)
            for operator, weight in operator_weights.items():
                if (
                    operator not in self.weights
                    or not np.isfinite(weight)
                    or weight <= 0
                ):
                    raise ValueError("Invalid destroy-operator weights.")
                self.weights[operator] = float(weight)

    def choose(self, rng):
        names = tuple(self.weights)
        values = np.asarray([self.weights[name] for name in names])
        return str(rng.choice(names, p=values / values.sum()))

    def reward(self, operator, amount):
        if operator not in self.weights:
            raise ValueError(f"Unknown destroy operator: {operator}")
        reward = float(np.clip(amount, 0.0, 5.0))
        old = self.weights[operator]
        self.weights[operator] = max(
            0.1,
            (1.0 - self.learning_rate) * old + self.learning_rate * reward,
        )

    def reward_destroy_size(self, size, amount):
        key = str(int(size))
        old = self.size_weights.get(key, 1.0)
        reward = float(np.clip(amount, 0.0, 5.0))
        self.size_weights[key] = max(
            0.1,
            (1.0 - self.learning_rate) * old + self.learning_rate * reward,
        )

    def to_dict(self):
        return {
            "learning_rate": self.learning_rate,
            "weights": {
                "operators": dict(self.weights),
                "destroy_sizes": dict(self.size_weights),
            },
        }

    @classmethod
    def from_dict(cls, state):
        return cls(state["weights"], state["learning_rate"])


class EliteArchive:
    """Keep high-quality formations while rejecting near-identical entries."""

    def __init__(self, capacity, n_sat, minimum_different_satellites=None):
        if capacity < 1 or n_sat < 1:
            raise ValueError("Archive capacity and satellite count must be positive.")
        self.capacity = int(capacity)
        self.n_sat = int(n_sat)
        self.minimum_different_satellites = (
            max(1, int(np.ceil(n_sat * 0.05)))
            if minimum_different_satellites is None
            else max(1, int(minimum_different_satellites))
        )
        self.items = []

    def add(self, evaluation):
        for index, item in enumerate(self.items):
            if item.signature == evaluation.signature:
                if _rank(evaluation) < _rank(item):
                    self.items[index] = evaluation
                    return True
                return False

        close_indices = [
            index for index, item in enumerate(self.items)
            if _signature_distance(
                item.signature, evaluation.signature, self.n_sat
            ) < self.minimum_different_satellites
        ]
        if close_indices:
            closest = min(
                close_indices,
                key=lambda index: _signature_distance(
                    self.items[index].signature,
                    evaluation.signature,
                    self.n_sat,
                ),
            )
            if _rank(evaluation) < _rank(self.items[closest]):
                self.items[closest] = evaluation
                return True
            return False

        if len(self.items) < self.capacity:
            self.items.append(evaluation)
            return True
        worst = max(range(len(self.items)), key=lambda index: _rank(self.items[index]))
        if _rank(evaluation) < _rank(self.items[worst]):
            self.items[worst] = evaluation
            return True
        return False

    def choose(
        self,
        rng,
        exclude_signature=None,
        exclude_current_signature=None,
    ):
        options = [
            item for item in self.items
            if item.signature != exclude_signature
            and item.signature != exclude_current_signature
        ]
        if not options:
            return None
        return options[int(rng.integers(len(options)))]

    def diversity_summary(self):
        distances = [
            _signature_distance(left.signature, right.signature, self.n_sat)
            for index, left in enumerate(self.items)
            for right in self.items[index + 1 :]
        ]
        return {
            "entries": len(self.items),
            "unique_formations": len({item.signature for item in self.items}),
            "minimum_satellite_distance": min(distances) if distances else None,
            "median_satellite_distance": (
                float(np.median(distances)) if distances else None
            ),
            "maximum_satellite_distance": max(distances) if distances else None,
        }


def _rank(evaluation):
    return float(evaluation.fitness), -float(evaluation.secondary_score)


def write_checkpoint(path, arrays, metadata):
    """Atomically persist numeric state plus JSON-compatible adaptive metadata."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(
        prefix=path.stem + ".", suffix=".tmp.npz", dir=path.parent
    )
    os.close(handle)
    temporary_path = Path(temporary_name)
    try:
        np.savez_compressed(
            temporary_path,
            metadata=np.asarray(json.dumps(metadata, separators=(",", ":"))),
            **arrays,
        )
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def read_checkpoint(path):
    with np.load(path, allow_pickle=False) as saved:
        metadata = json.loads(str(saved["metadata"].item()))
        arrays = {
            key: np.asarray(saved[key]).copy()
            for key in saved.files
            if key != "metadata"
        }
    return arrays, metadata


def atomic_write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    try:
        temporary_path.write_text(
            json.dumps(value, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def atomic_save_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(
        prefix=path.stem + ".", suffix=".tmp.npz", dir=path.parent
    )
    os.close(handle)
    temporary_path = Path(temporary_name)
    try:
        np.savez_compressed(temporary_path, **arrays)
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
