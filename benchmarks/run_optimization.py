"""Search one ESA satellite formation with orbital preconditioning and evolution."""

from __future__ import annotations

import os

# Set before importing NumPy/PyTorch to mitigate duplicate OpenMP runtimes on Windows/Conda.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from benchmarks.build_submission import save_candidate_progress
from benchmarks.coverage_heuristic import (
    make_coverage_guided_offspring,
    satellite_coverage_guidance,
)
from benchmarks.cma_es import (
    CMAES,
    default_population_size,
    reflect_to_unit_box,
)
from benchmarks.shared_elite_archive import update_shared_archive
from src.evaluation.cases import CASE_ORDER, get_case
from src.evaluation.constraints import (
    enforce_observation_bounds,
    is_inside_observation_bounds,
)
from src.evaluation.gpu import gpu_fitness_batch

EXPORT_REFERENCE = """
import sys
import numpy as np
from src.evaluation.cases import make_reference_problem

udp = make_reference_problem(sys.argv[1])
lower, upper = udp.get_bounds()
position_maps = np.stack(
    [
        stm[:3, :] / (udp.inflation_factor if observation else 1.0)
        for observation, stm in enumerate(udp.stms)
    ]
)
weighted_maps = []
for observation, stm in enumerate(udp.stms):
    inflation = udp.inflation_factor if observation else 1.0
    weighted_maps.append(stm[:3, :] * (udp.grid_size / (2.0 * inflation)))
dynamics = np.concatenate(weighted_maps, axis=0)
_, singular_values, right_vectors = np.linalg.svd(dynamics, full_matrices=False)
floor = singular_values.max() * 1e-8
mutation_map = right_vectors.T * (1.0 / np.maximum(singular_values, floor))[None, :]
np.savez_compressed(
    sys.argv[2],
    stms=udp.stms,
    n_sat=udp.n_sat,
    grid_size=udp.grid_size,
    position_maps=position_maps,
    n_meas=udp.n_meas,
    scaling_factor=udp.scaling_factor,
    inflation_factor=udp.inflation_factor,
    lower_bounds=lower,
    upper_bounds=upper,
    mutation_map=mutation_map,
)
"""

VERIFY_REFERENCE = """
import sys
import numpy as np
from src.evaluation.cases import make_reference_problem
from src.evaluation.objectives import observation_scores

udp = make_reference_problem(sys.argv[1])
with np.load(sys.argv[2]) as saved:
    x = np.asarray(saved["x"], dtype=np.float64)
scores = observation_scores(x, udp)
reference_fitness = float(udp.fitness(x.tolist())[0])
score_fitness = -float(scores.min())
np.savez_compressed(
    sys.argv[3],
    reference_fitness=reference_fitness,
    score_fitness=score_fitness,
    observation_scores=scores,
)
"""

DE_NEUTRAL_ACCEPTANCE = 0.2
VELOCITY_SCALES = np.asarray([0.1, 0.3, 0.5, 0.75, 1.0], dtype=np.float64)
VELOCITY_SCALE_PROBS = np.asarray([0.10, 0.20, 0.20, 0.25, 0.25], dtype=np.float64)
MUTATION_FRACTIONS = np.asarray([0.025, 0.05, 0.1, 0.2, 0.4, 0.75], dtype=np.float64)
MUTATION_FRACTION_PROBS = np.asarray([0.08, 0.12, 0.16, 0.20, 0.24, 0.20], dtype=np.float64)
CROSSOVER_RATES = np.asarray([0.05, 0.15, 0.3, 0.5, 0.75], dtype=np.float64)
CROSSOVER_RATE_PROBS = np.asarray([0.08, 0.12, 0.20, 0.25, 0.35], dtype=np.float64)
DE_RATES = np.asarray([0.05, 0.1, 0.25, 0.5, 0.9], dtype=np.float64)
DE_RATE_PROBS = np.asarray([0.05, 0.10, 0.20, 0.30, 0.35], dtype=np.float64)
DUAL_ANNEAL_VISIT = 2.62
DUAL_ANNEAL_ACCEPT = -5.0
DUAL_ANNEAL_INITIAL_TEMPERATURE = 0.05
HYBRID_PROGRESS_EVALUATIONS = 5_000


def should_report_progress(algorithm, generation, scored, last_reported, total):
    if scored >= total:
        return True
    if algorithm == "hybrid":
        return scored - last_reported >= HYBRID_PROGRESS_EVALUATIONS
    return generation % 25 == 0


@dataclass
class SearchState:
    best_x: np.ndarray
    best_fitness: float
    initial_fitness: float
    best_found_at: int
    scored: int
    stagnant_generations: int = 0
    stagnant_evaluations: int = 0
    cma_restart_count: int = 0
    heuristic_restart_count: int = 0
    heuristic_scale: float = 1.0
    heuristic_guidance: tuple | None = None
    step_multiplier: float = 1.0
    hybrid_anneal_credit: float = 0.0
    cma_restart_interval: int = 0
    cma_restart_reference: float = np.inf
    cma_restart_sigma: float = 0.2
    improvement_count: int = 0
    total_best_improvement: float = 0.0
    successful_cma_restarts: int = 0
    initial_population_diversity: float = 0.0
    population_restart_interval: int = 0
    population_restart_reference: float = np.inf
    population_restart_count: int = 0
    successful_population_restarts: int = 0


class Evaluator:
    """Evaluates candidate formations on GPU with optional chunking and canonicalization."""

    def __init__(
        self,
        reference: SimpleNamespace,
        position_maps: np.ndarray,
        n_sat: int,
        lower: np.ndarray,
        upper: np.ndarray,
    ) -> None:
        self.reference = reference
        self.position_maps = position_maps
        self.n_sat = n_sat
        self.lower = lower
        self.upper = upper
        self.width = upper - lower

    def normalize(self, candidates: np.ndarray) -> np.ndarray:
        return 2.0 * (candidates - self.lower) / self.width - 1.0

    def denormalize(self, normalized: np.ndarray) -> np.ndarray:
        return self.lower + (normalized + 1.0) * self.width / 2.0

    def score(
        self,
        candidates: np.ndarray,
        *,
        canonicalize: bool = True,
        chunk_size: int | None = None,
        return_observation_scores: bool = False,
    ):
        arr = np.asarray(candidates, dtype=np.float64)
        if not arr.flags.writeable:
            arr = arr.copy()
        single = arr.ndim == 1
        # Keep constrained candidate vectors paired with the scores they produce.
        batch = arr[None, :] if single else arr

        if chunk_size is None or len(batch) <= chunk_size:
            return self._score_chunk(
                batch,
                canonicalize=canonicalize,
                return_observation_scores=return_observation_scores,
                squeeze_single=single,
            )

        fitness_parts = []
        obs_parts = []
        for start in range(0, len(batch), chunk_size):
            chunk = batch[start : start + chunk_size]
            out = self._score_chunk(
                chunk,
                canonicalize=canonicalize,
                return_observation_scores=return_observation_scores,
                squeeze_single=False,
            )
            if return_observation_scores:
                f_chunk, o_chunk = out
                fitness_parts.append(f_chunk)
                obs_parts.append(o_chunk)
            else:
                fitness_parts.append(out)

        fitness = np.concatenate(fitness_parts)
        if return_observation_scores:
            return fitness, np.concatenate(obs_parts, axis=0)
        return fitness

    def _score_chunk(
        self,
        batch: np.ndarray,
        *,
        canonicalize: bool,
        return_observation_scores: bool,
        squeeze_single: bool,
    ):
        enforce_observation_bounds(batch, self.position_maps, self.n_sat)
        if canonicalize:
            batch[...] = canonicalize_candidates(batch, self.n_sat)
        result = gpu_fitness_batch(
            batch,
            self.reference,
            return_observation_scores=return_observation_scores,
        )
        if return_observation_scores:
            fitnesses, obs_scores = result
            f_np = fitnesses.detach().cpu().numpy()
            o_np = obs_scores.detach().cpu().numpy()
            return (f_np[0], o_np[0]) if squeeze_single else (f_np, o_np)
        f_np = result.detach().cpu().numpy()
        return f_np[0] if squeeze_single else f_np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASE_ORDER, default="hard")
    parser.add_argument("--iterations", type=int, default=2_000_000)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument(
        "--population-size",
        type=int,
        default=None,
        help="population size (default: dimension-scaled for the hybrid, otherwise 256)",
    )
    parser.add_argument(
        "--algorithm",
        choices=("de", "genetic", "hybrid", "heuristic"),
        default="de",
        help=(
            "GPU-batched differential evolution, genetic, CMA/annealing hybrid, "
            "or coverage-guided heuristic search"
        ),
    )
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument(
        "--target-score",
        type=float,
        default=None,
        help="stop once the best ESA fitness reaches this value or lower",
    )
    parser.add_argument(
        "--resume-rng",
        type=Path,
        default=None,
        help="continue the random stream recorded in a search checkpoint",
    )
    parser.add_argument(
        "--shared-archive",
        type=Path,
        default=None,
        help="read and update a bounded, diverse archive shared across runs",
    )
    parser.add_argument("--recovery-stage", type=int, default=0)
    parser.add_argument(
        "--recovery-strategy",
        choices=("wide", "basin", "satellite"),
        default="wide",
    )
    parser.add_argument(
        "--save-rng-checkpoint",
        type=Path,
        default=None,
        help="save the progressed random stream when the run ends",
    )
    parser.add_argument(
        "--rng-jump",
        type=int,
        default=0,
        help="advance the seeded PCG64 stream before the next search segment",
    )
    parser.add_argument("--velocity-bound", type=float, default=10.0)
    parser.add_argument(
        "--restart-after",
        type=int,
        default=100,
        help=(
            "stagnation generations before population refresh; the hybrid uses "
            "the equivalent evaluation budget"
        ),
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.35,
        help="parent-selection spread for genetic search",
    )
    parser.add_argument(
        "--balanced-weight",
        type=float,
        default=0.0,
        help=(
            "for genetic search, rank the evolving population by a blend of "
            "weakest-observation and mean-observation scores; exact ESA fitness "
            "still controls saved-best promotion"
        ),
    )
    parser.add_argument(
        "--skip-cpu-verification",
        action="store_true",
        help="defer CPU verification to a separate launcher process",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if min(args.iterations, args.batch_size, args.population_size, args.restart_after) <= 0:
        raise ValueError(
            "iterations, batch-size, population-size, and restart-after must be positive."
        )
    if args.velocity_bound <= 0 or args.temperature <= 0:
        raise ValueError(
            "velocity-bound and temperature must be positive."
        )
    if not 0.0 <= args.balanced_weight < 1.0:
        raise ValueError("balanced-weight must be in [0, 1).")
    if args.balanced_weight and args.algorithm != "genetic":
        raise ValueError("balanced-weight is currently supported for genetic search only.")
    if args.algorithm in ("de", "hybrid") and args.population_size < 4:
        raise ValueError(f"{args.algorithm} requires population-size >= 4.")
    if args.iterations <= args.population_size:
        raise ValueError("iterations must exceed population-size to include initialization.")
    if args.rng_jump < 0:
        raise ValueError("rng-jump must be non-negative.")
    if args.recovery_stage < 0:
        raise ValueError("recovery-stage must be non-negative.")


def apply_recovery_profile(args: argparse.Namespace) -> float:
    """Escalate exploration without replacing the optimizer's population."""
    if args.recovery_stage == 0:
        return 1.0
    intensity = 1.0 + 0.15 * args.recovery_stage
    args.restart_after = max(
        1, round(args.restart_after / np.sqrt(intensity))
    )
    if args.recovery_strategy == "wide":
        args.velocity_bound *= intensity
    elif args.recovery_strategy == "basin":
        args.temperature *= intensity
    return intensity


def random_candidates(
    count: int,
    lower: np.ndarray,
    upper: np.ndarray,
    n_sat: int,
    velocity_bound: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw bounded formations with broad coverage of velocity magnitudes."""
    candidates = rng.uniform(lower, upper, size=(count, lower.size))
    scales = rng.choice(VELOCITY_SCALES, size=count, p=VELOCITY_SCALE_PROBS)
    velocity_scales = velocity_bound * scales
    candidates[:, 3 * n_sat :] = (
        rng.uniform(-1.0, 1.0, size=(count, 3 * n_sat)) * velocity_scales[:, None]
    )
    return candidates


def sample_orbital_perturbations(
    count: int, n_sat: int, mutation_map: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Scale each satellite's six-state perturbation by orbital sensitivity."""
    mutation_map = np.asarray(mutation_map, dtype=np.float64)
    if mutation_map.shape != (6, 6):
        raise ValueError(f"Mutation map must have shape (6, 6), got {mutation_map.shape}.")
    noise = rng.normal(size=(count, n_sat, 6))
    return noise @ mutation_map.T


def canonicalize_candidates(candidates: np.ndarray, n_sat: int) -> np.ndarray:
    """Sort interchangeable satellites by their initial x position."""
    values = np.asarray(candidates, dtype=np.float64)
    single = values.ndim == 1
    batch = values[None, :] if single else values
    states = batch.reshape(len(batch), 6, n_sat).transpose(0, 2, 1)
    order = np.argsort(states[:, :, 0], axis=1, kind="stable")
    states = np.take_along_axis(states, order[:, :, None], axis=1)
    result = states.transpose(0, 2, 1).reshape(len(batch), 6 * n_sat)
    return result[0] if single else result


def load_diverse_archive(
    path: Path,
    case_id: str,
    n_sat: int,
    lower: np.ndarray,
    upper: np.ndarray,
) -> np.ndarray:
    """Load and normalize saved basin seeds for population initialization."""
    with np.load(path, allow_pickle=False) as saved:
        if "case_id" not in saved.files or str(saved["case_id"].item()) != case_id:
            raise ValueError(f"Diverse archive does not match case {case_id!r}.")
        if "x" not in saved.files:
            raise ValueError(f"Diverse archive is missing candidates: {path}")
        candidates = np.asarray(saved["x"], dtype=np.float64)

    if (
        candidates.ndim != 2
        or candidates.shape[1] != 6 * n_sat
        or len(candidates) == 0
        or not np.isfinite(candidates).all()
    ):
        raise ValueError(f"Diverse archive candidates have invalid shape or values: {path}")
    candidates = np.clip(canonicalize_candidates(candidates, n_sat), lower, upper)
    return candidates


def make_restart_candidates(
    count: int,
    best_x: np.ndarray,
    archive_candidates: np.ndarray | None,
    lower: np.ndarray,
    upper: np.ndarray,
    n_sat: int,
    velocity_bound: float,
    mutation_map: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, int]:
    """Mix random explorers with local neighborhoods around saved basins."""
    refreshed = random_candidates(count, lower, upper, n_sat, velocity_bound, rng)
    local_count = count // 2
    archive_exact_count = 0
    archive_local_count = 0
    if archive_candidates is not None and local_count:
        archive_exact_count = min(len(archive_candidates), max(1, count // 20))
        refreshed[:archive_exact_count] = archive_candidates[:archive_exact_count]
        archive_local_count = min(
            local_count // 2, count - archive_exact_count
        )
        if archive_local_count:
            archive_parents = archive_candidates[
                rng.integers(len(archive_candidates), size=archive_local_count)
            ]
            start = archive_exact_count
            refreshed[start : start + archive_local_count] = mutate_candidates(
                archive_parents,
                lower,
                upper,
                n_sat,
                mutation_map,
                rng,
                temperature=0.6,
            )

    best_local_count = min(
        local_count - archive_local_count,
        count - archive_exact_count - archive_local_count,
    )
    if best_local_count:
        start = archive_exact_count + archive_local_count
        refreshed[start : start + best_local_count] = mutate_candidates(
            np.repeat(best_x[None, :], best_local_count, axis=0),
            lower,
            upper,
            n_sat,
            mutation_map,
            rng,
            temperature=1.5,
        )

    guided_count = archive_exact_count + archive_local_count + best_local_count
    return canonicalize_candidates(refreshed, n_sat), guided_count


def _ensure_at_least_one_true(mask: np.ndarray, n_cols: int, rng: np.random.Generator) -> None:
    empty = np.flatnonzero(~mask.any(axis=1))
    if empty.size:
        mask[empty, rng.integers(0, n_cols, size=empty.size)] = True


def mutate_candidates(
    parents: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    n_sat: int,
    mutation_map: np.ndarray,
    rng: np.random.Generator,
    temperature: float = 1.0,
    step_multiplier: float = 1.0,
    reset_prob: float = 0.025,
) -> np.ndarray:
    """Mutate whole satellite states in coordinates scaled by orbital sensitivity."""
    count = len(parents)
    genes = parents.reshape(count, 6, n_sat).transpose(0, 2, 1).copy()

    fractions = rng.choice(MUTATION_FRACTIONS, size=count, p=MUTATION_FRACTION_PROBS)
    changed = rng.random((count, n_sat)) < fractions[:, None]
    _ensure_at_least_one_true(changed, n_sat, rng)

    cell_steps = (
        np.exp(rng.uniform(np.log(0.25), np.log(8.0), size=count))
        * np.clip(temperature, 0.10, 2.5)
        * step_multiplier
    )
    scaled_noise = sample_orbital_perturbations(count, n_sat, mutation_map, rng)
    genes += scaled_noise * cell_steps[:, None, None] * changed[..., None]

    if reset_prob > 0.0:
        reset = rng.random((count, n_sat)) < reset_prob
        reset_rows, reset_sats = np.nonzero(reset)
        if reset_rows.size:
            reset_values = (
                random_candidates(reset_rows.size, lower, upper, n_sat, 1.0, rng)
                .reshape(-1, 6, n_sat)
                .transpose(0, 2, 1)
            )
            genes[reset_rows, reset_sats] = reset_values[
                np.arange(reset_rows.size), reset_sats
            ]

    candidates = genes.transpose(0, 2, 1).reshape(count, 6 * n_sat)
    return np.clip(candidates, lower, upper)


def rank_fitnesses(
    fitnesses: np.ndarray, rng: np.random.Generator, secondary_scores: np.ndarray | None = None
) -> np.ndarray:
    """Rank by official fitness, then secondary progress, then random ties."""
    fitnesses = np.asarray(fitnesses)
    ties = rng.random(len(fitnesses))
    if secondary_scores is None:
        return np.lexsort((ties, fitnesses))
    secondary_scores = np.asarray(secondary_scores)
    if secondary_scores.shape != fitnesses.shape:
        raise ValueError("Fitnesses and secondary scores must have matching shapes.")
    return np.lexsort((ties, -secondary_scores, fitnesses))


def balanced_minimax_ranking(fitnesses, secondary_scores, mean_weight=0.25):
    """Smooth the exact maximin ranking toward balanced observation quality.

    ``fitnesses`` remains the official score ``-min(observation_scores)``.
    This surrogate is only for selecting genetic parents and survivors; global
    best tracking and submission promotion continue to use the exact score.
    """
    fitnesses = np.asarray(fitnesses, dtype=np.float64)
    secondary_scores = np.asarray(secondary_scores, dtype=np.float64)
    if fitnesses.shape != secondary_scores.shape:
        raise ValueError("Fitnesses and secondary scores must have matching shapes.")
    if not np.isfinite(fitnesses).all() or not np.isfinite(secondary_scores).all():
        raise ValueError("Ranking scores must be finite.")
    if not 0.0 <= mean_weight < 1.0:
        raise ValueError("mean_weight must be in [0, 1).")
    # Negative of (1-w)*min + w*mean, so lower still means better.
    return (1.0 - mean_weight) * fitnesses - mean_weight * secondary_scores / 3.0


def _tournament_select(
    rank_order: np.ndarray,
    count: int,
    rng: np.random.Generator,
    tournament_size: int = 3,
) -> np.ndarray:
    """Pick winners from small tournaments over rank-ordered population indices."""
    pop_size = len(rank_order)
    k = min(max(2, tournament_size), pop_size)
    contenders = rng.integers(0, pop_size, size=(count, k))
    winner_pos = contenders.min(axis=1)
    return rank_order[winner_pos]


def make_offspring(
    population: np.ndarray,
    fitnesses: np.ndarray,
    count: int,
    lower: np.ndarray,
    upper: np.ndarray,
    n_sat: int,
    velocity_bound: float,
    mutation_map: np.ndarray,
    rng: np.random.Generator,
    temperature: float,
    step_multiplier: float,
    secondary_scores: np.ndarray | None = None,
    best_x: np.ndarray | None = None,
    stagnation_ratio: float = 0.0,
    selection_fitnesses: np.ndarray | None = None,
):
    """Breed a batch using rank + tournament selection, satellite crossover, and blend/mutation."""
    pop_size = len(population)
    if secondary_scores is not None:
        secondary_scores = np.asarray(secondary_scores)

    if selection_fitnesses is None:
        rank_order = rank_fitnesses(fitnesses, rng, secondary_scores)
    else:
        selection_fitnesses = np.asarray(selection_fitnesses, dtype=np.float64)
        if selection_fitnesses.shape != np.asarray(fitnesses).shape:
            raise ValueError("Selection fitnesses must match the population.")
        rank_order = rank_fitnesses(selection_fitnesses, rng)
    spread = max(1.0, pop_size * np.clip(temperature, 0.05, 2.0))
    weights = np.exp(-np.arange(pop_size) / spread)
    weights /= weights.sum()

    first = rng.choice(rank_order, size=count, p=weights)
    second = _tournament_select(rank_order, count, rng, tournament_size=3)

    # Mix discrete satellite swaps (~70%) and continuous BLX-style orbital blending (~30%).
    blend_mask = rng.random(count) < 0.30
    children = population[first].copy()
    other = population[second]

    if (~blend_mask).any():
        idx = np.flatnonzero(~blend_mask)
        c_sat = children[idx].reshape(len(idx), 6, n_sat).transpose(0, 2, 1)
        o_sat = other[idx].reshape(len(idx), 6, n_sat).transpose(0, 2, 1)
        rates = rng.choice(CROSSOVER_RATES, size=len(idx), p=CROSSOVER_RATE_PROBS)
        swap = rng.random((len(idx), n_sat)) < rates[:, None]
        c_sat[swap] = o_sat[swap]
        children[idx] = c_sat.transpose(0, 2, 1).reshape(len(idx), 6 * n_sat)

    if blend_mask.any():
        idx = np.flatnonzero(blend_mask)
        # Allow slight extrapolation beyond parents [-0.2, 1.2] to follow gradient directions.
        alpha = rng.uniform(-0.2, 1.2, size=(len(idx), 1))
        children[idx] = children[idx] + alpha * (other[idx] - children[idx])

    # Dedicate a small fraction of offspring directly around best_x for local exploitation.
    local_count = max(1, count // 5) if best_x is not None and count >= 16 else 0
    if local_count:
        children[:local_count] = best_x[None, :]

    effective_step = step_multiplier * (1.0 + 1.5 * np.clip(stagnation_ratio, 0.0, 2.0))
    mutated = mutate_candidates(
        children,
        lower,
        upper,
        n_sat,
        mutation_map,
        rng,
        temperature=max(temperature, 0.25),
        step_multiplier=effective_step,
        reset_prob=0.015 if local_count == 0 else 0.025,
    )
    # Keep ~60% of local-exploitation offspring on a finer step around best_x.
    if local_count:
        fine_n = max(1, (local_count * 3) // 5)
        mutated[:fine_n] = mutate_candidates(
            np.repeat(best_x[None, :], fine_n, axis=0),
            lower,
            upper,
            n_sat,
            mutation_map,
            rng,
            temperature=0.25,
            step_multiplier=max(0.15, 0.35 * step_multiplier),
            reset_prob=0.0,
        )

    immigrant_count = max(1, count // 12)
    immigrant_rows = rng.choice(count, size=immigrant_count, replace=False)
    mutated[immigrant_rows] = random_candidates(
        immigrant_count, lower, upper, n_sat, velocity_bound, rng
    )
    out = (mutated, fitnesses[first], immigrant_rows)
    return out + (secondary_scores[first],) if secondary_scores is not None else out


def select_population(
    candidates: np.ndarray,
    fitnesses: np.ndarray,
    population_size: int,
    rng: np.random.Generator,
    secondary_scores: np.ndarray | None = None,
    pinned_x: np.ndarray | None = None,
    pinned_fitness: float | None = None,
    pinned_secondary: float | None = None,
    ranking_fitnesses: np.ndarray | None = None,
):
    """Keep strong elites, optionally pin best_x, and sample diverse near-best candidates."""
    if secondary_scores is not None:
        secondary_scores = np.asarray(secondary_scores)
    if ranking_fitnesses is None:
        order = rank_fitnesses(fitnesses, rng, secondary_scores)
    else:
        ranking_fitnesses = np.asarray(ranking_fitnesses, dtype=np.float64)
        if ranking_fitnesses.shape != np.asarray(fitnesses).shape:
            raise ValueError("Ranking fitnesses must match the candidate batch.")
        order = rank_fitnesses(ranking_fitnesses, rng)
    elite_count = max(1, population_size // 2)
    elites = order[:elite_count]

    pool = order[elite_count : min(len(order), population_size * 4)]
    needed = population_size - elite_count
    if needed and len(pool) >= needed:
        ranks = np.arange(len(pool), dtype=np.float64)
        weights = np.exp(-ranks / max(1.0, population_size * 0.35))
        weights /= weights.sum()
        diverse = rng.choice(pool, size=needed, replace=False, p=weights)
        selected = np.concatenate((elites, diverse))
    else:
        selected = order[:population_size]

    out_x = candidates[selected].copy()
    out_f = fitnesses[selected].copy()
    out_s = secondary_scores[selected].copy() if secondary_scores is not None else None

    if pinned_x is not None and pinned_fitness is not None:
        out_x[0] = pinned_x
        out_f[0] = pinned_fitness
        if out_s is not None and pinned_secondary is not None:
            out_s[0] = pinned_secondary

    return (out_x, out_f, out_s) if out_s is not None else (out_x, out_f)


def sample_de_indices(count: int, population_size: int, rng: np.random.Generator) -> np.ndarray:
    """Draw four distinct population indices per trial."""
    if population_size < 4:
        raise ValueError("Differential evolution requires population-size >= 4.")
    if count < 0:
        raise ValueError("Trial count must be non-negative.")

    indices = rng.integers(population_size, size=(count, 4))
    while count:
        dups = np.any(
            [
                indices[:, i] == indices[:, j]
                for i in range(4)
                for j in range(i + 1, 4)
            ],
            axis=0,
        )
        if not np.any(dups):
            break
        indices[dups] = rng.integers(population_size, size=(int(dups.sum()), 4))
    return indices.T


def make_de_offspring(
    population: np.ndarray,
    count: int,
    lower: np.ndarray,
    upper: np.ndarray,
    n_sat: int,
    velocity_bound: float,
    rng: np.random.Generator,
    step_multiplier: float,
    best_x: np.ndarray,
    population_fitness: np.ndarray | None = None,
):
    """Generate diverse differential-evolution trials, crossing whole satellites."""
    targets, i1, i2, i3 = sample_de_indices(count, len(population), rng)
    factors = rng.uniform(0.25, 1.35, size=count) * step_multiplier
    mutant = population[i1] + factors[:, None] * (population[i2] - population[i3])

    c2b = rng.random(count) < 0.5
    if c2b.any():
        target_x = population[targets[c2b]]
        if population_fitness is not None:
            pool_size = max(4, len(population) // 10)
            elite_indices = np.lexsort(
                (rng.random(len(population)), np.asarray(population_fitness))
            )[:pool_size]
            pbest = population[
                rng.choice(elite_indices, size=int(c2b.sum()), replace=True)
            ]
            pbest_mask = rng.random(int(c2b.sum())) < 0.7
            guides = pbest.copy()
            guides[~pbest_mask] = best_x
            mutant[c2b] = (
                target_x
                + factors[c2b, None] * (guides - target_x)
                + factors[c2b, None]
                * (population[i1[c2b]] - population[i2[c2b]])
            )
        else:
            mutant[c2b] = (
                target_x
                + factors[c2b, None] * (best_x - target_x)
                + factors[c2b, None]
                * (population[i1[c2b]] - population[i2[c2b]])
            )

    rates = rng.choice(DE_RATES, size=count, p=DE_RATE_PROBS)
    sat_mask = rng.random((count, n_sat)) < rates[:, None]
    _ensure_at_least_one_true(sat_mask, n_sat, rng)

    targets_x = population[targets].reshape(count, 6, n_sat).transpose(0, 2, 1)
    mutant_x = mutant.reshape(count, 6, n_sat).transpose(0, 2, 1)
    trials = targets_x.copy()
    trials[sat_mask] = mutant_x[sat_mask]
    trials = np.clip(trials.transpose(0, 2, 1).reshape(count, 6 * n_sat), lower, upper)

    immigrant_count = max(1, count // 10)
    immigrant_rows = rng.choice(count, size=immigrant_count, replace=False)
    trials[immigrant_rows] = random_candidates(
        immigrant_count, lower, upper, n_sat, velocity_bound, rng
    )
    return trials, targets, immigrant_rows


def _accept_mask(
    new_fitness: np.ndarray,
    old_fitness: np.ndarray,
    rng: np.random.Generator,
    neutral_acceptance: float = 0.0,
    new_secondary: np.ndarray | None = None,
    old_secondary: np.ndarray | None = None,
    novel: np.ndarray | None = None,
) -> np.ndarray:
    improving = new_fitness < old_fitness
    equal = new_fitness == old_fitness
    if new_secondary is None or old_secondary is None:
        sec_improving = np.zeros_like(equal)
        neutral = equal
    else:
        sec_improving = equal & (new_secondary > old_secondary)
        neutral = equal & (new_secondary == old_secondary)
    if novel is not None:
        neutral = neutral & novel
    neutral_accepted = neutral & (rng.random(len(new_fitness)) < neutral_acceptance)
    return improving | sec_improving | neutral_accepted


def update_de_population(
    population: np.ndarray,
    population_fitness: np.ndarray,
    children: np.ndarray,
    child_fitness: np.ndarray,
    target_indices: np.ndarray,
    rng: np.random.Generator,
    neutral_acceptance: float = DE_NEUTRAL_ACCEPTANCE,
    population_secondary: np.ndarray | None = None,
    child_secondary: np.ndarray | None = None,
) -> None:
    """Keep better trials per target, preferring secondary gains on score ties."""
    if (population_secondary is None) != (child_secondary is None):
        raise ValueError("Population and child secondary scores must be provided together.")
    if population_secondary is not None:
        population_secondary = np.asarray(population_secondary)
        child_secondary = np.asarray(child_secondary)

    novel = np.any(children != population[target_indices], axis=1)
    sort_keys = (
        (rng.random(len(child_fitness)), ~novel, child_fitness, target_indices)
        if child_secondary is None
        else (
            rng.random(len(child_fitness)),
            ~novel,
            -child_secondary,
            child_fitness,
            target_indices,
        )
    )
    order = np.lexsort(sort_keys)
    ordered_targets = target_indices[order]
    boundaries = np.flatnonzero(ordered_targets[1:] != ordered_targets[:-1]) + 1
    best_rows = order[np.concatenate((np.asarray([0]), boundaries))]
    best_targets = target_indices[best_rows]

    accepted = _accept_mask(
        child_fitness[best_rows],
        population_fitness[best_targets],
        rng,
        neutral_acceptance=neutral_acceptance,
        new_secondary=None if child_secondary is None else child_secondary[best_rows],
        old_secondary=None if population_secondary is None else population_secondary[best_targets],
        novel=novel[best_rows],
    )
    acc_targets = best_targets[accepted]
    acc_rows = best_rows[accepted]
    population[acc_targets] = children[acc_rows]
    population_fitness[acc_targets] = child_fitness[acc_rows]
    if population_secondary is not None and child_secondary is not None:
        population_secondary[acc_targets] = child_secondary[acc_rows]


def adapt_de_step_multiplier(step_multiplier: float, success_rate: float) -> float:
    if success_rate < 0.1:
        return min(2.0, step_multiplier * 1.03)
    if success_rate > 0.2:
        return max(0.25, step_multiplier * 0.9)
    return step_multiplier


def adapt_genetic_step_multiplier(
    step_multiplier: float, success_rate: float, stagnant_generations: int = 0
) -> float:
    if success_rate > 0.03:
        return max(0.5, step_multiplier * 0.95)
    boost = 1.015 if stagnant_generations > 15 else 1.004
    return min(2.0, step_multiplier * boost)


def adapt_cma_restart(
    interval: int,
    sigma: float,
    *,
    improved_since_restart: bool,
    minimum_interval: int,
) -> tuple[int, float]:
    """Lengthen ineffective CMA runs; contract and cool after a productive run."""
    maximum_interval = minimum_interval * 8
    if improved_since_restart:
        return (
            max(minimum_interval, int(interval * 0.75)),
            max(0.2, sigma / 1.5),
        )
    return min(maximum_interval, interval * 2), min(1.0, sigma * 1.5)


def adapt_population_restart_interval(interval, minimum_interval, improved):
    if interval < minimum_interval or minimum_interval < 1:
        raise ValueError("Restart interval must be at least one configured interval.")
    if improved:
        return max(minimum_interval, int(interval * 0.75))
    return min(minimum_interval * 8, interval * 2)


def schedule_hybrid_annealing(credit: float, fraction: float) -> tuple[bool, float]:
    """Allocate whole evaluation batches to annealing at its requested share."""
    if (
        not np.isfinite(credit)
        or not 0 <= credit < 1
        or not np.isfinite(fraction)
        or not 0 <= fraction <= 1
    ):
        raise ValueError(
            "Credit must be in [0, 1) and fraction must be in [0, 1]."
        )
    credit += fraction
    use_annealing = credit >= 1.0
    return use_annealing, credit - 1.0 if use_annealing else credit


def population_diversity(population, lower, upper) -> float:
    """Mean normalized per-coordinate standard deviation in the population."""
    population = np.asarray(population, dtype=np.float64)
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    if population.ndim != 2 or population.shape[1:] != lower.shape or lower.shape != upper.shape:
        raise ValueError("Population and bounds must have compatible shapes.")
    if np.any(upper <= lower):
        raise ValueError("Upper bounds must exceed lower bounds.")
    normalized = (population - lower) / (upper - lower)
    return float(np.mean(np.std(normalized, axis=0)))


def diversity_based_refresh_size(population_size, diversity, initial_diversity):
    if population_size < 1 or diversity < 0 or initial_diversity < 0:
        raise ValueError("Population size and diversity values must be non-negative.")
    ratio = diversity / initial_diversity if initial_diversity > 0 else 0.0
    fraction = 0.75 if ratio <= 0.25 else 0.5 if ratio <= 0.5 else 0.25
    return min(population_size, max(1, int(np.ceil(population_size * fraction))))


def dual_annealing_temperature(
    generation: int,
    restart_after: int,
    initial_temperature: float = DUAL_ANNEAL_INITIAL_TEMPERATURE,
) -> float:
    if generation < 1 or restart_after < 1 or initial_temperature <= 0:
        raise ValueError("Generation, restart interval, and temperature must be positive.")
    cycle_generation = (generation - 1) % restart_after + 1
    exponent = DUAL_ANNEAL_VISIT - 1.0
    return float(
        initial_temperature
        * (2.0**exponent - 1.0)
        / ((cycle_generation + 1.0) ** exponent - 1.0)
    )


def parent_improvement_rate(
    child_fitness: np.ndarray,
    parent_fitness: np.ndarray,
    excluded_rows=(),
    neutral_acceptance: float = 0.0,
    child_secondary: np.ndarray | None = None,
    parent_secondary: np.ndarray | None = None,
) -> float:
    child_fitness = np.asarray(child_fitness)
    parent_fitness = np.asarray(parent_fitness)
    if child_fitness.shape != parent_fitness.shape:
        raise ValueError("Child and parent fitness arrays must have matching shapes.")
    if (child_secondary is None) != (parent_secondary is None):
        raise ValueError("Child and parent secondary scores must be provided together.")

    eligible = np.ones(len(child_fitness), dtype=bool)
    eligible[np.asarray(excluded_rows, dtype=np.int64)] = False
    if not np.any(eligible):
        return 0.0

    c_fit, p_fit = child_fitness[eligible], parent_fitness[eligible]
    improving = c_fit < p_fit
    equal = c_fit == p_fit
    if child_secondary is None or parent_secondary is None:
        sec_improving = np.zeros_like(equal)
        neutral = equal
    else:
        c_sec = np.asarray(child_secondary)[eligible]
        p_sec = np.asarray(parent_secondary)[eligible]
        sec_improving = equal & (c_sec > p_sec)
        neutral = equal & (c_sec == p_sec)

    return float(np.mean(improving | sec_improving) + neutral_acceptance * np.mean(neutral))


def make_dual_annealing_proposals(
    parents: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    n_sat: int,
    mutation_map: np.ndarray,
    rng: np.random.Generator,
    temperature: float,
    initial_temperature: float = DUAL_ANNEAL_INITIAL_TEMPERATURE,
) -> np.ndarray:
    """Make heavy-tailed, blockwise generalized-annealing proposals."""
    count = len(parents)
    if count < 1 or temperature <= 0 or initial_temperature <= 0:
        raise ValueError("Proposal count and temperatures must be positive.")
    genes = parents.reshape(count, 6, n_sat).transpose(0, 2, 1).copy()
    move_sizes = np.minimum(
        rng.choice(
            np.asarray([1, 2, 4, 8, max(1, n_sat // 2), n_sat]),
            size=count,
            p=[0.26, 0.20, 0.18, 0.14, 0.12, 0.10],
        ),
        n_sat,
    )
    changed = np.zeros((count, n_sat), dtype=bool)
    for row, move_size in enumerate(move_sizes):
        satellites = rng.choice(n_sat, size=int(move_size), replace=False)
        changed[row, satellites] = True

    degrees_of_freedom = 2.0 / (DUAL_ANNEAL_VISIT - 1.0)
    visiting_steps = rng.standard_t(
        degrees_of_freedom, size=(count, n_sat, 6)
    )
    scaled_noise = np.einsum("bnj,ij->bni", visiting_steps, mutation_map)
    scale = (temperature / initial_temperature) ** (
        1.0 / (DUAL_ANNEAL_VISIT - 1.0)
    )
    genes += scaled_noise * scale * changed[..., None]

    proposals = genes.transpose(0, 2, 1).reshape(count, 6 * n_sat)
    return np.clip(proposals, lower, upper)


def make_hybrid_proposals(
    cma_candidates: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    n_sat: int,
    mutation_map: np.ndarray,
    rng: np.random.Generator,
    temperature: float,
) -> np.ndarray:
    """Mix covariance-guided CMA samples with annealed block visits."""
    count = len(cma_candidates)
    if count < 1:
        raise ValueError("Hybrid proposals require at least one CMA candidate.")
    annealing_fraction = 0.35 + 0.4 * min(
        1.0, temperature / DUAL_ANNEAL_INITIAL_TEMPERATURE
    )
    annealing_count = min(count, max(1, round(count * annealing_fraction)))
    annealing_rows = rng.choice(count, size=annealing_count, replace=False)
    proposals = np.asarray(cma_candidates, dtype=np.float64).copy()
    proposals[annealing_rows] = make_dual_annealing_proposals(
        proposals[annealing_rows],
        lower,
        upper,
        n_sat,
        mutation_map,
        rng,
        temperature,
    )
    return proposals


def dual_annealing_acceptance_mask(
    new_fitness: np.ndarray,
    old_fitness: np.ndarray,
    new_secondary: np.ndarray,
    old_secondary: np.ndarray,
    temperature: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply generalized-annealing acceptance while retaining neutral drift."""
    new_fitness = np.asarray(new_fitness, dtype=np.float64)
    old_fitness = np.asarray(old_fitness, dtype=np.float64)
    new_secondary = np.asarray(new_secondary, dtype=np.float64)
    old_secondary = np.asarray(old_secondary, dtype=np.float64)
    if not (
        new_fitness.shape
        == old_fitness.shape
        == new_secondary.shape
        == old_secondary.shape
    ):
        raise ValueError("Fitness and secondary-score arrays must have matching shapes.")
    if temperature <= 0 or not np.isfinite(temperature):
        raise ValueError("Temperature must be positive and finite.")

    delta = new_fitness - old_fitness
    tied = delta == 0
    delta[tied] = np.maximum(
        0.0, old_secondary[tied] - new_secondary[tied]
    ) * 0.1
    delta = np.maximum(delta, 0.0)
    acceptance_base = 1.0 - (1.0 - DUAL_ANNEAL_ACCEPT) * delta / temperature
    probabilities = np.zeros_like(delta)
    valid = acceptance_base > 0.0
    probabilities[valid] = acceptance_base[valid] ** (
        1.0 / (1.0 - DUAL_ANNEAL_ACCEPT)
    )
    return (new_fitness < old_fitness) | (rng.random(len(delta)) < probabilities)


def record_best(
    state: SearchState,
    candidate_x: np.ndarray,
    candidate_fitness: float,
    case_id: str,
    args: argparse.Namespace,
) -> bool:
    if candidate_fitness >= state.best_fitness:
        return False
    state.total_best_improvement += state.best_fitness - float(candidate_fitness)
    state.improvement_count += 1
    state.best_x = candidate_x.copy()
    state.best_fitness = float(candidate_fitness)
    state.best_found_at = state.scored
    state.stagnant_generations = 0
    state.stagnant_evaluations = 0
    save_candidate_progress(
        case_id,
        state.best_x,
        state.best_fitness,
        objective="min",
        algorithm=args.algorithm,
        seed=args.seed,
        iterations=state.scored,
        best_found_at=state.best_found_at,
    )
    print(f"evaluation {state.scored:,}: best {state.best_fitness:.12g}", flush=True)
    return True


def export_and_load_reference(case_id: str, temp_path: Path):
    cache_path = temp_path / "reference.npz"
    subprocess.run(
        [sys.executable, "-c", EXPORT_REFERENCE, case_id, str(cache_path)],
        check=True,
    )
    with np.load(cache_path) as data:
        n_sat = int(data["n_sat"])
        lower = np.asarray(data["lower_bounds"], dtype=np.float64)
        upper = np.asarray(data["upper_bounds"], dtype=np.float64)
        mutation_map = np.asarray(data["mutation_map"], dtype=np.float64)
        position_maps = np.asarray(data["position_maps"], dtype=np.float64)
        reference = SimpleNamespace(
            stms=np.asarray(data["stms"], dtype=np.float64),
            n_sat=n_sat,
            grid_size=int(data["grid_size"]),
            n_meas=int(data["n_meas"]),
            scaling_factor=float(data["scaling_factor"]),
            inflation_factor=float(data["inflation_factor"]),
        )
    return n_sat, lower, upper, mutation_map, position_maps, reference


def verify_on_cpu(case_id: str, best_x: np.ndarray, best_fitness: float, temp_path: Path):
    candidate_path = temp_path / "candidate.npz"
    verified_path = temp_path / "verified.npz"
    np.savez_compressed(candidate_path, x=best_x)
    subprocess.run(
        [
            sys.executable,
            "-c",
            VERIFY_REFERENCE,
            case_id,
            str(candidate_path),
            str(verified_path),
        ],
        check=True,
    )
    with np.load(verified_path) as verified:
        cpu_fitness = float(verified["reference_fitness"])
        score_fitness = float(verified["score_fitness"])
        obs_scores = np.asarray(verified["observation_scores"])
    diff = abs(best_fitness - cpu_fitness)
    if diff > 1e-10 or abs(cpu_fitness - score_fitness) > 1e-10:
        raise RuntimeError(
            f"GPU/CPU score mismatch for {case_id}: {best_fitness} vs {cpu_fitness}."
        )
    return cpu_fitness, obs_scores, diff


def main() -> None:
    args = parse_args()
    if args.population_size is None:
        args.population_size = (
            default_population_size(6 * get_case(args.case)["n_sat"])
            if args.algorithm == "hybrid"
            else 256
        )
    validate_args(args)
    recovery_intensity = apply_recovery_profile(args)

    case_id = args.case
    spec = get_case(case_id)
    rng = np.random.default_rng(args.seed)
    if args.resume_rng is not None:
        with np.load(args.resume_rng, allow_pickle=False) as saved_state:
            if "seed" in saved_state.files and int(saved_state["seed"]) != args.seed:
                raise ValueError("RNG checkpoint seed does not match --seed.")
            rng.bit_generator.state = json.loads(str(saved_state["rng_state"].item()))
        print(f"Continuing RNG stream from: {args.resume_rng}", flush=True)
    if args.rng_jump:
        rng.bit_generator.advance(args.rng_jump)
        print(f"Advanced RNG stream by {args.rng_jump:,} draws", flush=True)

    best_path = Path("results/cases") / f"{case_id}_min_best.npz"
    best_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="esa_gpu_search_") as temp_dir:
        temp_path = Path(temp_dir)
        n_sat, lower, upper, mutation_map, position_maps, reference = export_and_load_reference(
            case_id, temp_path
        )
        if args.recovery_stage and args.recovery_strategy == "basin":
            mutation_map = mutation_map * recovery_intensity

        search_lower = lower.copy()
        search_upper = upper.copy()
        search_lower[3 * n_sat :] = np.maximum(search_lower[3 * n_sat :], -args.velocity_bound)
        search_upper[3 * n_sat :] = np.minimum(search_upper[3 * n_sat :], args.velocity_bound)

        evaluator = Evaluator(reference, position_maps, n_sat, search_lower, search_upper)

        if best_path.exists():
            with np.load(best_path) as saved:
                seed_x = np.clip(
                    canonicalize_candidates(np.asarray(saved["x"], dtype=np.float64), n_sat),
                    search_lower,
                    search_upper,
                )
            print(f"Seeding from saved best: {best_path}", flush=True)
        else:
            seed_x = random_candidates(1, search_lower, search_upper, n_sat, args.velocity_bound, rng)[0]
        seed_fitness = float(evaluator.score(seed_x))

        cma_strategy = None
        archive_candidates = None
        archive_sources = []
        if args.shared_archive is not None and args.shared_archive.is_file():
            archive_sources.append(
                load_diverse_archive(
                    args.shared_archive,
                    case_id,
                    n_sat,
                    search_lower,
                    search_upper,
                )
            )
        legacy_archive_path = (
            Path("results/cases") / f"{case_id}_diverse_archive.npz"
        )
        if (
            args.algorithm in ("de", "genetic")
            and legacy_archive_path.is_file()
        ):
            archive_sources.append(
                load_diverse_archive(
                    legacy_archive_path,
                    case_id,
                    n_sat,
                    search_lower,
                    search_upper,
                )
            )
        archive_evaluations = 0
        archive_fitness = archive_secondary = None
        if archive_sources:
            archive_candidates = np.unique(
                np.concatenate(archive_sources, axis=0), axis=0
            )
            archive_fitness, archive_observations = evaluator.score(
                archive_candidates, return_observation_scores=True
            )
            archive_secondary = archive_observations.sum(axis=1)
            archive_order = rank_fitnesses(
                archive_fitness, rng, archive_secondary
            )
            archive_candidates = archive_candidates[archive_order]
            archive_fitness = archive_fitness[archive_order]
            archive_secondary = archive_secondary[archive_order]
            archive_evaluations = len(archive_candidates)
            print(
                f"Loaded and re-evaluated {len(archive_candidates)} diverse "
                f"archive members.",
                flush=True,
            )
        if args.algorithm == "hybrid":
            cma_strategy = CMAES(
                evaluator.normalize(seed_x), args.population_size
            )
            if args.recovery_stage and args.recovery_strategy == "satellite":
                cma_strategy.sigma *= recovery_intensity
            init_dirs = cma_strategy.ask(rng)
            population = evaluator.denormalize(
                reflect_to_unit_box(cma_strategy.mean + cma_strategy.sigma * init_dirs)
            )
            pop_fitness, pop_obs = evaluator.score(
                population, canonicalize=False, chunk_size=args.batch_size, return_observation_scores=True
            )
            pop_secondary = pop_obs.sum(axis=1)
            eff_dirs = (evaluator.normalize(population) - cma_strategy.mean) / cma_strategy.sigma
            cma_strategy.tell(
                eff_dirs, pop_fitness, rng, secondary_scores=pop_secondary
            )
        else:
            population = random_candidates(
                args.population_size, search_lower, search_upper, n_sat, args.velocity_bound, rng
            )
            if archive_candidates is None:
                warm_count = max(1, args.population_size // 3)
                population[:warm_count] = mutate_candidates(
                    np.repeat(seed_x[None, :], warm_count, axis=0),
                    search_lower,
                    search_upper,
                    n_sat,
                    mutation_map,
                    rng,
                    temperature=1.0,
                )
                population[0] = seed_x
            else:
                population[0] = seed_x
                archive_count = min(
                    len(archive_candidates),
                    max(1, args.population_size // 20),
                    args.population_size - 1,
                )
                population[1 : 1 + archive_count] = archive_candidates[:archive_count]

                next_row = 1 + archive_count
                best_local_count = min(
                    args.population_size // 4,
                    args.population_size - next_row,
                )
                if best_local_count:
                    population[next_row : next_row + best_local_count] = (
                        mutate_candidates(
                            np.repeat(seed_x[None, :], best_local_count, axis=0),
                            search_lower,
                            search_upper,
                            n_sat,
                            mutation_map,
                            rng,
                            temperature=0.6,
                        )
                    )
                next_row += best_local_count

                archive_local_count = min(
                    args.population_size // 4,
                    args.population_size - next_row,
                )
                if archive_local_count:
                    archive_parents = archive_candidates[
                        rng.integers(len(archive_candidates), size=archive_local_count)
                    ]
                    population[next_row : next_row + archive_local_count] = (
                        mutate_candidates(
                            archive_parents,
                            search_lower,
                            search_upper,
                            n_sat,
                            mutation_map,
                            rng,
                            temperature=0.6,
                        )
                    )
            population = canonicalize_candidates(population, n_sat)
            pop_fitness, pop_obs = evaluator.score(population, return_observation_scores=True)
            pop_secondary = pop_obs.sum(axis=1)
        if args.algorithm == "hybrid" and archive_candidates is not None:
            archive_count = min(
                len(archive_candidates),
                max(1, args.population_size // 20),
                args.population_size,
            )
            population[-archive_count:] = archive_candidates[:archive_count]
            pop_fitness[-archive_count:] = archive_fitness[:archive_count]
            pop_secondary[-archive_count:] = archive_secondary[:archive_count]

        state = SearchState(
            best_x=seed_x,
            best_fitness=seed_fitness,
            initial_fitness=seed_fitness,
            best_found_at=0,
            scored=len(population) + 1 + archive_evaluations,
            cma_restart_interval=args.restart_after * args.population_size,
            cma_restart_reference=seed_fitness,
            cma_restart_sigma=(
                0.2 * recovery_intensity
                if args.recovery_stage
                and args.recovery_strategy == "satellite"
                else 0.2
            ),
            initial_population_diversity=population_diversity(
                population, search_lower, search_upper
            ),
            population_restart_interval=args.restart_after,
            population_restart_reference=seed_fitness,
            step_multiplier=(
                recovery_intensity
                if args.recovery_stage
                and args.recovery_strategy == "satellite"
                else 1.0
            ),
            heuristic_scale=(
                recovery_intensity
                if args.recovery_stage
                and args.recovery_strategy == "satellite"
                else 1.0
            ),
        )

        best_init_idx = int(np.argmin(pop_fitness))
        record_best(state, population[best_init_idx], float(pop_fitness[best_init_idx]), case_id, args)

        print("Search:", args.algorithm, "| GPU-batched population")
        print("Case:", case_id, "| ESA problem:", spec["problem_id"])
        print("Objective: minimize ESA reference fitness")
        print("GPU:", torch.cuda.get_device_name(0))
        print(
            "Population:", args.population_size,
            "| Batch:", args.batch_size,
            "| Velocity bound:", args.velocity_bound,
            "| Seed:", args.seed,
        )
        print("Starting fitness:", state.initial_fitness, flush=True)
        if args.recovery_stage:
            print(
                f"Recovery diversification: stage {args.recovery_stage}, "
                f"strategy {args.recovery_strategy}, "
                f"intensity {recovery_intensity:.3g}",
                flush=True,
            )

        started = time.perf_counter()
        generation = 0
        last_progress_scored = state.scored

        while state.scored < args.iterations and (
            args.target_score is None or state.best_fitness > args.target_score
        ):
            generation += 1
            remaining = args.iterations - state.scored
            batch_size = min(args.batch_size, remaining)
            target_indices = None
            immigrant_rows = np.empty(0, dtype=np.int64)

            if args.algorithm == "de":
                children, target_indices, immigrant_rows = make_de_offspring(
                    population,
                    batch_size,
                    search_lower,
                    search_upper,
                    n_sat,
                    args.velocity_bound,
                    rng,
                    state.step_multiplier,
                    state.best_x,
                    population_fitness=pop_fitness,
                )
                parent_fitness = pop_fitness[target_indices]
                parent_secondary = pop_secondary[target_indices]
                child_fitness, child_obs = evaluator.score(children, return_observation_scores=True)
                child_secondary = child_obs.sum(axis=1)
            elif args.algorithm == "hybrid":
                batch_size = min(args.population_size, remaining)
                target_indices = rng.choice(
                    args.population_size, size=batch_size, replace=False
                )
                current_temperature = dual_annealing_temperature(
                    generation, args.restart_after
                )
                annealing_fraction = 0.35 + 0.4 * min(
                    1.0, current_temperature / DUAL_ANNEAL_INITIAL_TEMPERATURE
                )
                annealing_generation, state.hybrid_anneal_credit = (
                    schedule_hybrid_annealing(
                        state.hybrid_anneal_credit,
                        annealing_fraction,
                    )
                )
                if annealing_generation:
                    children = make_dual_annealing_proposals(
                        population[target_indices],
                        search_lower,
                        search_upper,
                        n_sat,
                        mutation_map,
                        rng,
                        current_temperature,
                    )
                    effective_cma_directions = None
                else:
                    cma_directions = cma_strategy.ask(rng, batch_size)
                    children = evaluator.denormalize(
                        reflect_to_unit_box(
                            cma_strategy.mean
                            + cma_strategy.sigma * cma_directions
                        )
                    )
                    effective_cma_directions = cma_directions
                child_fitness, child_obs = evaluator.score(
                    children, canonicalize=False, chunk_size=args.batch_size, return_observation_scores=True
                )
                child_secondary = child_obs.sum(axis=1)
                parent_fitness = pop_fitness[target_indices]
                parent_secondary = pop_secondary[target_indices]
            elif args.algorithm == "heuristic":
                if state.heuristic_guidance is None or generation % 25 == 0:
                    state.heuristic_guidance = satellite_coverage_guidance(
                        state.best_x, position_maps, reference.grid_size, n_sat
                    )
                _, _, _, sat_weights = state.heuristic_guidance
                parents = np.repeat(state.best_x[None, :], batch_size, axis=0)
                diverse_n = batch_size // 3
                if diverse_n:
                    parents[:diverse_n] = population[rng.integers(len(population), size=diverse_n)]
                children = make_coverage_guided_offspring(
                    parents,
                    batch_size,
                    search_lower,
                    search_upper,
                    n_sat,
                    mutation_map,
                    sat_weights,
                    rng,
                    step_multiplier=state.heuristic_scale,
                )
                parent_fitness = np.full(batch_size, state.best_fitness)
                parent_secondary = np.zeros(batch_size, dtype=np.float64)
                child_fitness, child_obs = evaluator.score(children, return_observation_scores=True)
                child_secondary = child_obs.sum(axis=1)
            else:
                stagnation_ratio = state.stagnant_generations / max(1, args.restart_after)
                children, parent_fitness, immigrant_rows, parent_secondary = make_offspring(
                    population,
                    pop_fitness,
                    batch_size,
                    search_lower,
                    search_upper,
                    n_sat,
                    args.velocity_bound,
                    mutation_map,
                    rng,
                    args.temperature,
                    state.step_multiplier,
                    secondary_scores=pop_secondary,
                    best_x=state.best_x,
                    stagnation_ratio=stagnation_ratio,
                    selection_fitnesses=(
                        balanced_minimax_ranking(
                            pop_fitness, pop_secondary, args.balanced_weight
                        )
                        if args.balanced_weight
                        else None
                    ),
                )
                child_fitness, child_obs = evaluator.score(children, return_observation_scores=True)
                child_secondary = child_obs.sum(axis=1)

            state.scored += batch_size

            success_rate = (
                parent_improvement_rate(
                    child_fitness,
                    parent_fitness,
                    immigrant_rows,
                    DE_NEUTRAL_ACCEPTANCE if args.algorithm == "de" else 0.0,
                    child_secondary=child_secondary,
                    parent_secondary=parent_secondary,
                )
                if args.algorithm in ("de", "genetic")
                else 0.0
            )

            best_child_idx = int(rank_fitnesses(child_fitness, rng, child_secondary)[0])
            found_new_best = record_best(
                state, children[best_child_idx], float(child_fitness[best_child_idx]), case_id, args
            )
            if found_new_best:
                if args.algorithm == "heuristic":
                    state.heuristic_scale = 1.0
                    state.heuristic_restart_count = 0
                    state.heuristic_guidance = satellite_coverage_guidance(
                        state.best_x, position_maps, reference.grid_size, n_sat
                    )
                elif args.algorithm == "genetic":
                    state.step_multiplier = max(0.5, state.step_multiplier * 0.85)
                elif args.algorithm == "hybrid":
                    minimum_interval = args.restart_after * args.population_size
                    state.cma_restart_interval = max(
                        minimum_interval,
                        int(state.cma_restart_interval * 0.75),
                    )
            else:
                state.stagnant_generations += 1
                state.stagnant_evaluations += batch_size
                if args.algorithm == "genetic":
                    state.step_multiplier = adapt_genetic_step_multiplier(
                        state.step_multiplier, success_rate, state.stagnant_generations
                    )

            if args.algorithm == "de":
                state.step_multiplier = adapt_de_step_multiplier(
                    state.step_multiplier, success_rate
                )
                update_de_population(
                    population,
                    pop_fitness,
                    children,
                    child_fitness,
                    target_indices,
                    rng,
                    population_secondary=pop_secondary,
                    child_secondary=child_secondary,
                )
            elif args.algorithm == "hybrid":
                accept = dual_annealing_acceptance_mask(
                    child_fitness,
                    parent_fitness,
                    child_secondary,
                    parent_secondary,
                    current_temperature,
                    rng,
                )
                acc_rows = np.flatnonzero(accept)
                acc_targets = target_indices[acc_rows]
                population[acc_targets] = children[acc_rows]
                pop_fitness[acc_targets] = child_fitness[acc_rows]
                pop_secondary[acc_targets] = child_secondary[acc_rows]
            elif args.algorithm == "genetic":
                combined_fitness = np.concatenate((pop_fitness, child_fitness))
                combined_secondary = np.concatenate((pop_secondary, child_secondary))
                ranking_fitnesses = (
                    balanced_minimax_ranking(
                        combined_fitness,
                        combined_secondary,
                        args.balanced_weight,
                    )
                    if args.balanced_weight
                    else None
                )
                population, pop_fitness, pop_secondary = select_population(
                    np.concatenate((population, children), axis=0),
                    combined_fitness,
                    args.population_size,
                    rng,
                    secondary_scores=combined_secondary,
                    pinned_x=state.best_x if not args.balanced_weight else None,
                    pinned_fitness=(
                        state.best_fitness if not args.balanced_weight else None
                    ),
                    pinned_secondary=(
                        float(pop_secondary.max()) if not args.balanced_weight else None
                    ),
                    ranking_fitnesses=ranking_fitnesses,
                )
            elif args.algorithm == "heuristic":
                population, pop_fitness, pop_secondary = select_population(
                    np.concatenate((population, children), axis=0),
                    np.concatenate((pop_fitness, child_fitness)),
                    args.population_size,
                    rng,
                    secondary_scores=np.concatenate((pop_secondary, child_secondary)),
                    pinned_x=state.best_x,
                    pinned_fitness=state.best_fitness,
                )
            if (
                args.algorithm == "hybrid"
                and batch_size == args.population_size
                and effective_cma_directions is not None
            ):
                cma_strategy.tell(
                    effective_cma_directions,
                    child_fitness,
                    rng,
                    secondary_scores=child_secondary,
                )

            if state.scored < args.iterations:
                if args.algorithm == "heuristic" and state.stagnant_generations >= args.restart_after:
                    weakest_obs = (
                        state.heuristic_guidance[0]
                        if state.heuristic_guidance is not None
                        else "unknown"
                    )
                    scales = (1.0, 2.0, 4.0)
                    state.heuristic_scale = scales[state.heuristic_restart_count % len(scales)]
                    state.heuristic_restart_count += 1
                    state.stagnant_generations = 0
                    state.heuristic_guidance = None
                    print(
                        f"Coverage-heuristic restart {state.heuristic_restart_count}; "
                        f"mutation scale {state.heuristic_scale:g}; "
                        f"weakest observation {weakest_obs}",
                        flush=True,
                    )
                elif (
                    args.algorithm == "hybrid"
                    and state.stagnant_evaluations
                    >= state.cma_restart_interval
                ):
                    improved_since_restart = (
                        state.best_fitness < state.cma_restart_reference
                    )
                    if improved_since_restart:
                        state.successful_cma_restarts += 1
                    minimum_interval = args.restart_after * args.population_size
                    state.cma_restart_interval, state.cma_restart_sigma = (
                        adapt_cma_restart(
                            state.cma_restart_interval,
                            state.cma_restart_sigma,
                            improved_since_restart=improved_since_restart,
                            minimum_interval=minimum_interval,
                        )
                    )
                    cma_strategy.restart(
                        evaluator.normalize(state.best_x),
                        state.cma_restart_sigma,
                    )
                    state.cma_restart_count += 1
                    state.cma_restart_reference = state.best_fitness
                    state.stagnant_evaluations = 0
                    print(
                        f"Hybrid CMA restart {state.cma_restart_count}; "
                        f"next interval {state.cma_restart_interval:,} evaluations; "
                        f"sigma {state.cma_restart_sigma:.3g}; "
                        f"productive {'yes' if improved_since_restart else 'no'}",
                        flush=True,
                    )
                elif (
                    args.algorithm not in ("heuristic", "hybrid")
                    and state.stagnant_generations
                    >= state.population_restart_interval
                ):
                    diversity = population_diversity(
                        population, search_lower, search_upper
                    )
                    refresh_n = min(
                        diversity_based_refresh_size(
                            args.population_size,
                            diversity,
                            state.initial_population_diversity,
                        ),
                        args.iterations - state.scored,
                    )
                    refreshed, local_n = make_restart_candidates(
                        refresh_n,
                        state.best_x,
                        archive_candidates,
                        search_lower,
                        search_upper,
                        n_sat,
                        args.velocity_bound,
                        mutation_map,
                        rng,
                    )
                    ref_fitness, ref_obs = evaluator.score(refreshed, return_observation_scores=True)
                    ref_secondary = ref_obs.sum(axis=1)
                    state.scored += len(refreshed)

                    if args.algorithm == "de":
                        worst = np.argsort(pop_fitness)[-refresh_n:]
                        population[worst] = refreshed
                        pop_fitness[worst] = ref_fitness
                        pop_secondary[worst] = ref_secondary
                    else:
                        restart_fitness = np.concatenate((pop_fitness, ref_fitness))
                        restart_secondary = np.concatenate((pop_secondary, ref_secondary))
                        restart_ranking = (
                            balanced_minimax_ranking(
                                restart_fitness,
                                restart_secondary,
                                args.balanced_weight,
                            )
                            if args.algorithm == "genetic" and args.balanced_weight
                            else None
                        )
                        population, pop_fitness, pop_secondary = select_population(
                            np.concatenate((population, refreshed), axis=0),
                            restart_fitness,
                            args.population_size,
                            rng,
                            secondary_scores=restart_secondary,
                            pinned_x=(
                                state.best_x
                                if args.algorithm == "genetic" and not args.balanced_weight
                                else None
                            ),
                            pinned_fitness=(
                                state.best_fitness
                                if args.algorithm == "genetic" and not args.balanced_weight
                                else None
                            ),
                            pinned_secondary=(
                                float(pop_secondary.max())
                                if args.algorithm == "genetic" and not args.balanced_weight
                                else None
                            ),
                            ranking_fitnesses=restart_ranking,
                        )
                        if args.algorithm == "genetic":
                            explorer_n = min(max(1, args.population_size // 10), len(refreshed) - local_n)
                            if explorer_n:
                                population[-explorer_n:] = refreshed[local_n : local_n + explorer_n]
                                pop_fitness[-explorer_n:] = ref_fitness[local_n : local_n + explorer_n]
                                pop_secondary[-explorer_n:] = ref_secondary[local_n : local_n + explorer_n]

                    best_before_restart = state.best_fitness
                    best_ref_idx = int(rank_fitnesses(ref_fitness, rng, ref_secondary)[0])
                    record_best(state, refreshed[best_ref_idx], float(ref_fitness[best_ref_idx]), case_id, args)
                    restart_productive = state.best_fitness < best_before_restart
                    improved_since_restart = (
                        state.best_fitness < state.population_restart_reference
                    )
                    if improved_since_restart:
                        state.successful_population_restarts += 1
                    state.population_restart_interval = (
                        adapt_population_restart_interval(
                            state.population_restart_interval,
                            args.restart_after,
                            improved_since_restart,
                        )
                    )
                    state.population_restart_reference = state.best_fitness
                    state.population_restart_count += 1
                    state.stagnant_generations = 0
                    if args.algorithm in ("de", "genetic"):
                        state.step_multiplier = (
                            recovery_intensity
                            if args.recovery_stage
                            and args.recovery_strategy == "satellite"
                            else 1.0
                        )
                    print(
                        f"Population recovery {state.population_restart_count}; "
                        f"replaced {refresh_n}/{args.population_size}; "
                        f"diversity ratio "
                        f"{diversity / max(state.initial_population_diversity, 1e-12):.3f}; "
                        f"next interval {state.population_restart_interval} generations; "
                        f"productive {'yes' if restart_productive else 'no'}",
                        flush=True,
                    )

            if should_report_progress(
                args.algorithm,
                generation,
                state.scored,
                last_progress_scored,
                args.iterations,
            ):
                last_progress_scored = state.scored
                pop_best = state.best_fitness if args.algorithm == "hybrid" else pop_fitness.min()
                if args.algorithm == "heuristic":
                    weakest_obs = (
                        state.heuristic_guidance[0]
                        if state.heuristic_guidance is not None
                        else "pending"
                    )
                    detail = f"weakest observation {weakest_obs}; mutation scale {state.heuristic_scale:g}"
                elif args.algorithm == "hybrid":
                    detail = (
                        f"sigma {cma_strategy.sigma:.4g}; "
                        f"temperature {current_temperature:.4g}; "
                        f"operator {'annealing' if annealing_generation else 'CMA'}"
                    )
                else:
                    detail = f"mutation scale {state.step_multiplier:.3f}"
                diversity = population_diversity(
                    population, search_lower, search_upper
                )
                print(
                    f"progress {state.scored}/{args.iterations}; "
                    f"best fitness {state.best_fitness:.12g}; "
                    f"population best {pop_best:.12g}; "
                    f"{detail}; diversity {diversity:.5f}; "
                    f"stagnant evals {state.stagnant_evaluations:,}; "
                    f"best improvements {state.improvement_count}; "
                    f"population recoveries {state.population_restart_count}; "
                    f"elapsed/eval "
                    f"{(time.perf_counter() - started) / max(1, state.scored):.6g}s",
                    flush=True,
                )

        if args.target_score is not None and state.best_fitness <= args.target_score:
            print(f"Target reached: {state.best_fitness:.12g} <= {args.target_score}", flush=True)

        obs_values = None
        difference = None
        if args.skip_cpu_verification:
            cpu_fitness = state.best_fitness
            print("CPU verification deferred to launcher.", flush=True)
        else:
            cpu_fitness, obs_values, difference = verify_on_cpu(
                case_id, state.best_x, state.best_fitness, temp_path
            )

    if not is_inside_observation_bounds(state.best_x, position_maps, n_sat):
        raise RuntimeError(f"Best {case_id} candidate violates observation bounds.")

    save_metadata = {
        "initial_fitness": state.initial_fitness,
        "best_found_at": state.best_found_at,
        "seed": args.seed,
        "iterations": state.scored,
        "batch_size": args.batch_size,
        "population_size": args.population_size,
        "velocity_bound": args.velocity_bound,
        "restart_after": args.restart_after,
        "temperature": args.temperature,
        "objective": "min",
    }
    if obs_values is not None:
        save_metadata["observation_scores"] = obs_values
    save_candidate_progress(case_id, state.best_x, cpu_fitness, algorithm=args.algorithm, **save_metadata)
    if args.shared_archive is not None:
        archive_order = np.lexsort((-pop_secondary, pop_fitness))
        archive_count = min(len(archive_order), 64)
        selected = archive_order[:archive_count]
        archive_x = np.concatenate(
            (population[selected], state.best_x[None, :]), axis=0
        )
        archive_x = canonicalize_candidates(archive_x, n_sat)
        archive_fitness = np.concatenate(
            (pop_fitness[selected], [state.best_fitness])
        )
        archive_secondary = np.concatenate(
            (pop_secondary[selected], [0.0])
        )
        archive_x, archive_fitness, _ = update_shared_archive(
            args.shared_archive,
            case_id,
            archive_x,
            archive_fitness,
            archive_secondary,
            search_lower,
            search_upper,
        )
        print(
            f"Updated shared archive with {len(archive_fitness)} diverse members: "
            f"{args.shared_archive}",
            flush=True,
        )

    if difference is not None and obs_values is not None:
        print("CPU verification difference:", difference)
        print("Observation scores:", np.array2string(obs_values, precision=6))
    else:
        print("Final GPU fitness:", cpu_fitness)
    print("Evaluations:", state.scored)
    print("Elapsed seconds:", round(time.perf_counter() - started, 2))
    print(
        f"Best improvements: {state.improvement_count}; "
        f"total improvement: {state.total_best_improvement:.12g}; "
        f"CMA restarts: {state.cma_restart_count}; "
        f"productive CMA restarts: {state.successful_cma_restarts}; "
        f"population recoveries: {state.population_restart_count}; "
        f"productive population recoveries: "
        f"{state.successful_population_restarts}",
        flush=True,
    )
    print("Saved best:", best_path)
    print("Final fitness:", cpu_fitness)

    rng_checkpoint_path = args.save_rng_checkpoint or (
        Path("results/cases") / f"{case_id}_optimizer_rng.npz"
    )
    rng_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        rng_checkpoint_path,
        case_id=case_id,
        seed=args.seed,
        rng_state=json.dumps(rng.bit_generator.state),
        best_x=state.best_x,
        best_fitness=cpu_fitness,
        evaluations=state.scored,
    )
    print("Saved RNG checkpoint:", rng_checkpoint_path)


if __name__ == "__main__":
    main()
