"""Adaptive large-neighborhood search for ESA interferometric formations."""

import argparse
from collections import deque
import signal
import tempfile
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from benchmarks.alns_search import (
    DESTROY_OPERATORS,
    DEFAULT_INITIAL_ACCEPTANCE_TARGET,
    DEFAULT_REHEAT_ACCEPTANCE_TARGET,
    AdaptiveOperatorPolicy,
    EliteArchive,
    Evaluation,
    EvaluationCache,
    accept_candidate,
    atomic_save_npz,
    atomic_write_json,
    build_candidate_batch,
    candidate_acceptance_probability,
    choose_destroy_size,
    cool_temperature,
    estimate_initial_temperature,
    estimate_maximum_temperature,
    evaluate_candidate_batch,
    median_positive_delta,
    positive_fitness_deltas,
    read_checkpoint,
    reheat_temperature,
    restore_temperature_state,
    _signature_distance,
    update_current,
    write_checkpoint,
)
from benchmarks.discrete_local_search import (
    DiscreteFormation,
    PROJECTIONS,
    make_satellite_actions,
)
from benchmarks.lp_grid_search import CellFeasibilityLP, LPGridProblem
from benchmarks.run_optimization import Evaluator, export_and_load_reference, verify_on_cpu
from src.evaluation.cases import CASE_ORDER
from src.evaluation.constraints import is_inside_observation_bounds


DEFAULTS = {
    "batch_size": 2048,
    "candidate_count": 512,
    "alternatives_per_satellite": 12,
    "greedy_fraction": 0.6,
    "minimum_destroy_size": 3,
    "maximum_destroy_size": 16,
    "initial_temperature": None,
    "initial_acceptance_target": DEFAULT_INITIAL_ACCEPTANCE_TARGET,
    "reheat_acceptance_target": DEFAULT_REHEAT_ACCEPTANCE_TARGET,
    "cooling_rate": 0.995,
    "stagnation_threshold": 50,
    "elite_archive_size": 12,
    "checkpoint_every": 25,
    "lp_candidates_per_satellite": 1,
}
DEFAULT_EVALUATIONS = 100_000
DEFAULT_SEED = 239817


def _make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASE_ORDER, default=None)
    parser.add_argument("--evaluations", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--candidate-count", type=int, default=None)
    parser.add_argument("--alternatives-per-satellite", type=int, default=None)
    parser.add_argument("--greedy-fraction", type=float, default=None)
    parser.add_argument("--minimum-destroy-size", type=int, default=None)
    parser.add_argument("--maximum-destroy-size", type=int, default=None)
    parser.add_argument("--initial-temperature", type=float, default=None)
    parser.add_argument("--initial-acceptance-target", type=float, default=None)
    parser.add_argument("--reheat-acceptance-target", type=float, default=None)
    parser.add_argument("--cooling-rate", type=float, default=None)
    parser.add_argument("--stagnation-threshold", type=int, default=None)
    parser.add_argument("--elite-archive-size", type=int, default=None)
    parser.add_argument("--checkpoint-every", type=int, default=None)
    parser.add_argument("--lp-candidates-per-satellite", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--initial-candidate", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--target-score", type=float, default=None)
    parser.add_argument("--promote", action="store_true")
    return parser


def _resolve_config(args, saved_config=None):
    if saved_config is None:
        config = dict(DEFAULTS)
        for key in DEFAULTS:
            value = getattr(args, key)
            if value is not None:
                config[key] = value
        return config

    config = dict(DEFAULTS)
    config.update(saved_config)
    for key in DEFAULTS:
        requested = getattr(args, key)
        if requested is not None and requested != config[key]:
            raise ValueError(
                f"Resumed ALNS configuration differs for {key}: "
                f"checkpoint={config[key]!r}, requested={requested!r}."
            )
    return config


def _validate_config(config, evaluations, seed):
    if evaluations < 1:
        raise ValueError("evaluations must be positive.")
    if seed < 0:
        raise ValueError("seed must be non-negative.")
    for name in (
        "batch_size",
        "candidate_count",
        "alternatives_per_satellite",
        "minimum_destroy_size",
        "maximum_destroy_size",
        "stagnation_threshold",
        "elite_archive_size",
        "checkpoint_every",
    ):
        if int(config[name]) < 1:
            raise ValueError(f"{name} must be positive.")
    if config["minimum_destroy_size"] > config["maximum_destroy_size"]:
        raise ValueError("minimum_destroy_size cannot exceed maximum_destroy_size.")
    if config["lp_candidates_per_satellite"] < 0:
        raise ValueError("lp_candidates_per_satellite must be non-negative.")
    if not 0.0 <= config["greedy_fraction"] <= 1.0:
        raise ValueError("greedy_fraction must be between zero and one.")
    if not 0.0 < config["cooling_rate"] <= 1.0:
        raise ValueError("cooling_rate must be in (0, 1].")
    initial_target = float(config["initial_acceptance_target"])
    reheat_target = float(config["reheat_acceptance_target"])
    if not 0.0 < initial_target < reheat_target < 1.0:
        raise ValueError(
            "acceptance targets must satisfy 0 < initial < reheat < 1."
        )
    temperature = config["initial_temperature"]
    if temperature is not None and (
        not np.isfinite(temperature) or temperature <= 0.0
    ):
        raise ValueError("initial_temperature must be positive and finite.")


def _signature_for(formation, candidate):
    states = np.asarray(candidate, dtype=np.float64).reshape(6, formation.n_sat).T
    return formation._signature(formation._cells_for_states(states))


def _format_probability(value, worsening=False):
    value = float(value)
    if value == 1.0:
        return (
            "1.0 (rounded; worsening probability)"
            if worsening else "1.0 (exact)"
        )
    rendered = f"{value:.10g}"
    if rendered == "1":
        return (
            "1.0 (rounded; worsening probability)"
            if worsening else "1.0 (rounded; below 1)"
        )
    return rendered


def _alternative_priority(formation, satellite, state):
    cells = formation._cells_for_state(state)
    weakest = float(np.min(formation.observation_scores))
    quantum = 1.0 / formation.denominator
    priority = 0.0
    for observation in range(formation.n_observations):
        gap = max(0.0, float(formation.observation_scores[observation]) - weakest)
        weight = 1.0 / (1.0 + gap / quantum)
        for projection, axes in enumerate(PROJECTIONS):
            old_point = formation.cells[
                observation, satellite, list(axes)
            ]
            new_point = cells[observation, list(axes)]
            if np.array_equal(old_point, new_point):
                continue
            occupancy = formation.occupancy_counts[observation, projection]
            pair_counts = formation.difference_counts[observation, projection]
            occupied = np.argwhere(occupancy > 0)
            base_counts = pair_counts
            if occupancy[tuple(old_point)] == 1:
                others = occupied[np.any(occupied != old_point, axis=1)]
                base_counts = pair_counts.copy()
                formation._update_pairs(base_counts, old_point, others, -1)
                occupied = others
            if occupancy[tuple(new_point)] > 0:
                continue
            differences = np.concatenate(
                (
                    occupied - new_point,
                    new_point - occupied,
                    np.zeros((1, 2), dtype=np.int16),
                ),
                axis=0,
            )
            offset = formation.grid_size - 1
            flat_indices = (
                (differences[:, 0] + offset) * formation.difference_size
                + differences[:, 1]
                + offset
            )
            missing = flat_indices[base_counts.ravel()[flat_indices] == 0]
            priority += weight * np.unique(missing).size
    return priority


def _destroy_weights(formation, operator, recent_counts):
    contribution_weights = formation.satellite_weights()
    if operator == "random":
        weights = np.ones(formation.n_sat, dtype=np.float64)
    elif operator == "weakest-observation":
        weakest = int(np.argmin(formation.observation_scores))
        redundancy = np.ones(formation.n_sat, dtype=np.float64)
        for satellite in range(formation.n_sat):
            repeated = 0
            for projection in range(formation.occupancy_counts.shape[1]):
                axes = ((0, 1), (0, 2), (1, 2))[projection]
                point = formation.cells[
                    weakest, satellite, list(axes)
                ]
                occupancy = formation.occupancy_counts[weakest, projection]
                repeated += int(occupancy[tuple(point)] > 1)
            redundancy[satellite] += repeated
        weights = contribution_weights * redundancy
    elif operator == "large-neighborhood":
        uniform = np.full(formation.n_sat, 1.0 / formation.n_sat)
        weights = 0.5 * contribution_weights + 0.5 * uniform
    else:
        weights = contribution_weights.copy()

    if recent_counts is not None:
        weights = weights / (1.0 + np.asarray(recent_counts, dtype=np.float64))
    weights = np.maximum(weights, 1e-12)
    return weights / weights.sum()


def _select_satellites(formation, operator, size, recent_satellites, rng):
    recent_counts = np.zeros(formation.n_sat, dtype=np.float64)
    for satellite in recent_satellites:
        recent_counts[int(satellite)] += 1.0
    probabilities = _destroy_weights(formation, operator, recent_counts)
    count = min(int(size), formation.n_sat)
    selected = rng.choice(
        formation.n_sat, size=count, replace=False, p=probabilities
    )
    return tuple(int(value) for value in selected)


def _make_alternatives(
    formation,
    satellites,
    mutation_map,
    rng,
    config,
    lp_models,
):
    alternatives = {}
    requested = int(config["alternatives_per_satellite"])
    generator_limit = max(1, (requested + 1) // 2)

    for satellite in satellites:
        states = []
        seen = {formation.cells[:, satellite, :].tobytes()}

        def add_state(state):
            bounded = formation.constrain_state(satellite, state)
            cells = formation._cells_for_state(bounded)
            key = cells.tobytes()
            if key in seen:
                return False
            seen.add(key)
            states.append(bounded)
            return True

        generated = make_satellite_actions(
            formation,
            satellite,
            mutation_map,
            rng,
            candidate_limit=generator_limit,
            lp_models=lp_models,
            lp_candidates_per_satellite=int(
                config["lp_candidates_per_satellite"]
            ),
        )
        for state in generated:
            add_state(state)
            if len(states) >= requested:
                break

        attempts = 0
        while len(states) < requested and attempts < requested * 32:
            attempts += 1
            scale = float(np.exp(rng.uniform(np.log(0.25), np.log(8.0))))
            perturbation = mutation_map @ rng.normal(size=6)
            add_state(formation.states[satellite] + scale * perturbation)

        if not states:
            continue
        ranked = [
            (state, _alternative_priority(formation, satellite, state))
            for state in states
        ]
        ranked.sort(key=lambda item: -item[1])
        alternatives[satellite] = ranked[:requested]
    return alternatives


def _new_stats():
    return {
        "iterations": 0,
        "evaluations": 0,
        "unique_full_objective_evaluations": 0,
        "cache_hits": 0,
        "candidate_proposals": 0,
        "unique_formations_before_dedup": 0,
        "unique_formations_after_dedup": 0,
        "duplicate_proposals": 0,
        "candidates_generated": 0,
        "duplicates_discarded": 0,
        "diversity_rejections": 0,
        "diversity_candidates_filtered": 0,
        "candidates_evaluated": 0,
        "improvements_found": 0,
        "accepted_current_improvements": 0,
        "worse_solutions_accepted": 0,
        "global_improvements": 0,
        "worsening_proposals_considered": 0,
        "worsening_proposals_accepted": 0,
        "worsening_metrics_start_iteration": 0,
        "median_positive_delta": None,
        "maximum_temperature": None,
        "reheating_events": [],
        "temperature_migrations": [],
        "candidate_generation_seconds": 0.0,
        "evaluation_seconds": 0.0,
        "cpu_verification_seconds": 0.0,
        "actual_destroy_size_distribution": {},
        "distinct_satellites_modified_distribution": {},
        "elite_archive_diversity": {},
        "restarts": [],
        "by_operator": {
            operator: {
                "attempts": 0,
                "accepted_improvements": 0,
                "global_improvements": 0,
                "reward": 0.0,
            }
            for operator in DESTROY_OPERATORS
        },
        "by_destroy_size": {},
        "iteration_history": [],
    }


def _upgrade_stats(stats):
    history = stats.get("iteration_history", [])
    has_delta_history = any(item.get("fitness_delta") is not None for item in history)
    if "worsening_metrics_start_iteration" not in stats:
        stats["worsening_metrics_start_iteration"] = (
            0 if has_delta_history else int(stats.get("iterations", 0))
        )
    if "worsening_proposals_considered" not in stats:
        stats["worsening_proposals_considered"] = sum(
            item.get("fitness_delta") is not None
            and float(item["fitness_delta"]) > 0.0
            for item in history
        )
    if "worsening_proposals_accepted" not in stats:
        stats["worsening_proposals_accepted"] = sum(
            item.get("fitness_delta") is not None
            and float(item["fitness_delta"]) > 0.0
            and bool(item.get("worse_accepted"))
            for item in history
        )
    if "reheating_events" not in stats:
        prior_temperature = None
        events = []
        for item in history:
            current_temperature = item.get("temperature")
            if (
                prior_temperature is not None
                and current_temperature is not None
                and float(current_temperature) > float(prior_temperature)
            ):
                events.append(
                    {
                        "iteration": int(item.get("iteration", 0)),
                        "temperature_before": float(prior_temperature),
                        "temperature_after": float(current_temperature),
                        "reconstructed": True,
                    }
                )
            if current_temperature is not None:
                prior_temperature = float(current_temperature)
        stats["reheating_events"] = events
    for key, value in _new_stats().items():
        stats.setdefault(key, value)
    return stats


def _update_stat_bucket(stats, operator, destroy_size):
    size_key = str(int(destroy_size))
    if size_key not in stats["by_destroy_size"]:
        stats["by_destroy_size"][size_key] = {
            "attempts": 0,
            "accepted_improvements": 0,
            "global_improvements": 0,
            "reward": 0.0,
        }
    return stats["by_operator"][operator], stats["by_destroy_size"][size_key]


def _save_run_state(
    checkpoint_path,
    stats_path,
    *,
    case_id,
    output_path,
    config,
    seed,
    budget,
    evaluations,
    iteration,
    current,
    global_best,
    archive,
    cache,
    formation,
    rng,
    policy,
    stats,
    temperature,
    base_temperature,
    stagnant_current,
    stagnant_global,
    last_restart,
    recent_satellites,
):
    signatures, cache_values = cache.to_arrays(
        formation.n_sat * formation.n_observations * 3,
        formation.n_observations,
    )
    arrays = {
        "current_x": current.candidate,
        "current_observations": current.observation_scores,
        "global_best_x": global_best.candidate,
        "global_best_observations": global_best.observation_scores,
        "elite_x": (
            np.stack([item.candidate for item in archive.items])
            if archive.items
            else np.empty((0, 6 * formation.n_sat), dtype=np.float64)
        ),
        "elite_fitness": np.asarray(
            [item.fitness for item in archive.items], dtype=np.float64
        ),
        "elite_observations": (
            np.stack([item.observation_scores for item in archive.items])
            if archive.items
            else np.empty((0, formation.n_observations), dtype=np.float64)
        ),
        "cache_signatures": signatures,
        "cache_values": cache_values,
    }
    metadata = {
        "format_version": 1,
        "case_id": case_id,
        "output_path": str(output_path.resolve()),
        "config": config,
        "seed": int(seed),
        "evaluation_budget": int(budget),
        "evaluations": int(evaluations),
        "iteration": int(iteration),
        "current_fitness": float(current.fitness),
        "global_best_fitness": float(global_best.fitness),
        "temperature": temperature,
        "base_temperature": base_temperature,
        "maximum_temperature": stats.get("maximum_temperature"),
        "median_positive_delta": stats.get("median_positive_delta"),
        "temperature_targets": {
            "initial_acceptance": config["initial_acceptance_target"],
            "reheat_acceptance": config["reheat_acceptance_target"],
        },
        "rng_state": rng.bit_generator.state,
        "policy": policy.to_dict(),
        "stats": stats,
        "stagnant_current": int(stagnant_current),
        "stagnant_global": int(stagnant_global),
        "last_restart": int(last_restart),
        "recent_satellites": list(recent_satellites),
    }
    write_checkpoint(checkpoint_path, arrays, metadata)
    atomic_write_json(
        stats_path,
        {
            "case": case_id,
            "algorithm": "alns",
            "seed": seed,
            "evaluation_budget": budget,
            "evaluations": evaluations,
            "iterations": iteration,
            "current_fitness": current.fitness,
            "global_best_fitness": global_best.fitness,
            "temperature": temperature,
            "maximum_temperature": stats.get("maximum_temperature"),
            "median_positive_delta": stats.get("median_positive_delta"),
            "config": config,
            "operator_weights": policy.weights,
            "statistics": stats,
            "checkpoint": str(checkpoint_path.resolve()),
        },
    )


def _load_resume(args):
    arrays, metadata = read_checkpoint(args.resume)
    if metadata.get("format_version") != 1:
        raise ValueError("Unsupported ALNS checkpoint format.")
    case_id = args.case or metadata["case_id"]
    if case_id != metadata["case_id"]:
        raise ValueError("ALNS checkpoint case does not match --case.")
    config = _resolve_config(args, metadata["config"])
    seed = int(metadata["seed"])
    if args.seed is not None and int(args.seed) != seed:
        raise ValueError("ALNS checkpoint seed does not match --seed.")
    saved_budget = int(metadata["evaluation_budget"])
    budget = saved_budget if args.evaluations is None else int(args.evaluations)
    if budget < int(metadata["evaluations"]):
        raise ValueError("New evaluation budget is below checkpoint progress.")
    output_path = Path(metadata["output_path"])
    if args.output is not None and args.output.resolve() != output_path.resolve():
        raise ValueError("ALNS resume output path must match its checkpoint.")
    return arrays, metadata, case_id, config, seed, budget, output_path


def run_search(args):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for batched ALNS scoring.")

    resumed = args.resume is not None
    if resumed:
        (
            resume_arrays,
            resume_metadata,
            case_id,
            config,
            seed,
            budget,
            output_path,
        ) = _load_resume(args)
    else:
        case_id = args.case or "hard"
        config = _resolve_config(args)
        seed = DEFAULT_SEED if args.seed is None else int(args.seed)
        budget = (
            DEFAULT_EVALUATIONS
            if args.evaluations is None
            else int(args.evaluations)
        )
        output_path = args.output or Path("results/experiments") / (
            f"{case_id}_alns_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_"
            f"seed{seed}.npz"
        )
    _validate_config(config, budget, seed)
    if budget < 1:
        raise ValueError("evaluations must be positive.")
    checkpoint_path = (
        args.resume
        if resumed
        else output_path.with_name(f"{output_path.stem}.checkpoint.npz")
    )
    stats_path = output_path.with_name(f"{output_path.stem}_stats.json")
    if not resumed and (output_path.exists() or checkpoint_path.exists()):
        raise FileExistsError(
            f"Refusing to overwrite ALNS output or checkpoint for {output_path}."
        )
    if not resumed and args.initial_candidate is None:
        initial_path = Path("results/cases") / f"{case_id}_min_best.npz"
    else:
        initial_path = args.initial_candidate

    rng = np.random.default_rng(seed)
    policy = AdaptiveOperatorPolicy()
    stats = _new_stats()
    archive = None
    cache = EvaluationCache()
    current_stagnant = 0
    global_stagnant = 0
    last_restart = 0
    recent_satellites = deque(
        maxlen=max(32, int(config["maximum_destroy_size"]) * 4)
    )
    temperature = config["initial_temperature"]
    base_temperature = config["initial_temperature"]
    maximum_temperature = None
    observed_median_delta = None
    iterations = 0
    evaluations = 0

    if resumed:
        if args.initial_candidate is not None:
            raise ValueError("--initial-candidate cannot be changed while resuming.")
        if not initial_path:
            initial_path = Path("results/cases") / f"{case_id}_min_best.npz"
        rng.bit_generator.state = resume_metadata["rng_state"]
        policy = AdaptiveOperatorPolicy.from_dict(resume_metadata["policy"])
        stats = _upgrade_stats(resume_metadata["stats"])
        current_stagnant = int(resume_metadata["stagnant_current"])
        global_stagnant = int(resume_metadata["stagnant_global"])
        last_restart = int(resume_metadata["last_restart"])
        recent_satellites.extend(resume_metadata["recent_satellites"])
        temperature = resume_metadata["temperature"]
        base_temperature = resume_metadata["base_temperature"]
        maximum_temperature = resume_metadata.get(
            "maximum_temperature", stats.get("maximum_temperature")
        )
        observed_median_delta = resume_metadata.get(
            "median_positive_delta", stats.get("median_positive_delta")
        )
        iterations = int(resume_metadata["iteration"])
        evaluations = int(resume_metadata["evaluations"])

    started = time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for batched ALNS scoring.")
    with tempfile.TemporaryDirectory(prefix="esa_alns_") as temporary_directory:
        temp_path = Path(temporary_directory)
        n_sat, lower, upper, mutation_map, position_maps, reference = (
            export_and_load_reference(case_id, temp_path)
        )
        evaluator = Evaluator(reference, position_maps, n_sat, lower, upper)
        lp_problem = LPGridProblem(reference, lower, upper)
        lp_models = (
            [
                CellFeasibilityLP(lp_problem, observation)
                for observation in range(reference.n_meas)
            ]
            if config["lp_candidates_per_satellite"]
            else []
        )

        if resumed:
            current_x = resume_arrays["current_x"]
            global_x = resume_arrays["global_best_x"]
            current_formation = DiscreteFormation(
                current_x, position_maps, reference.grid_size, lower, upper
            )
            global_formation = DiscreteFormation(
                global_x, position_maps, reference.grid_size, lower, upper
            )
            current = Evaluation(
                current_formation.candidate,
                _signature_for(current_formation, current_formation.candidate),
                float(resume_metadata["current_fitness"]),
                resume_arrays["current_observations"],
            )
            global_best = Evaluation(
                global_formation.candidate,
                _signature_for(global_formation, global_formation.candidate),
                float(resume_metadata["global_best_fitness"]),
                resume_arrays["global_best_observations"],
            )
            if (
                not np.isclose(
                    current_formation.fitness,
                    current.fitness,
                    rtol=1e-10,
                    atol=1e-12,
                )
                or not np.isclose(
                    global_formation.fitness,
                    global_best.fitness,
                    rtol=1e-10,
                    atol=1e-12,
                )
                or not np.allclose(
                    current_formation.observation_scores,
                    current.observation_scores,
                    rtol=0.0,
                    atol=1e-12,
                )
                or not np.allclose(
                    global_formation.observation_scores,
                    global_best.observation_scores,
                    rtol=0.0,
                    atol=1e-12,
                )
            ):
                raise ValueError("ALNS checkpoint scores do not match its formations.")
            cache = EvaluationCache.from_arrays(
                resume_arrays["cache_signatures"], resume_arrays["cache_values"]
            )
            for entry in (current, global_best):
                cached = cache.get(entry.signature)
                if cached is None or not np.isclose(
                    cached[0], entry.fitness, rtol=1e-10, atol=1e-12
                ):
                    raise ValueError(
                        "ALNS checkpoint is missing a current/global score cache entry."
                    )
            archive = EliteArchive(
                int(config["elite_archive_size"]), n_sat
            )
            for candidate, fitness, observations in zip(
                resume_arrays["elite_x"],
                resume_arrays["elite_fitness"],
                resume_arrays["elite_observations"],
            ):
                formation_for_candidate = DiscreteFormation(
                    candidate, position_maps, reference.grid_size, lower, upper
                )
                archive.add(
                    Evaluation(
                        formation_for_candidate.candidate,
                        _signature_for(
                            formation_for_candidate,
                            formation_for_candidate.candidate,
                        ),
                        float(fitness),
                        observations,
                    )
                )
            if len(cache) != evaluations:
                raise ValueError(
                    "ALNS checkpoint cache size does not match its evaluation counter."
                )
        else:
            if initial_path is None or not initial_path.is_file():
                raise FileNotFoundError(
                    f"Initial candidate not found: {initial_path}"
                )
            with np.load(initial_path, allow_pickle=False) as saved:
                initial_x = np.asarray(saved["x"], dtype=np.float64).copy()
                saved_fitness = float(saved["fitness"])
            current_formation = DiscreteFormation(
                initial_x, position_maps, reference.grid_size, lower, upper
            )
            initial_x = current_formation.candidate
            initial_fitness, initial_observations = evaluator.score(
                initial_x.copy(), canonicalize=False, return_observation_scores=True
            )
            initial_fitness = float(initial_fitness)
            initial_observations = np.asarray(
                initial_observations, dtype=np.float64
            )
            if not np.isclose(
                current_formation.fitness, saved_fitness, rtol=1e-10, atol=1e-12
            ) or not np.isclose(
                initial_fitness, saved_fitness, rtol=1e-10, atol=1e-12
            ):
                raise ValueError(
                    f"Saved fitness {saved_fitness} does not match discrete "
                    f"fitness {current_formation.fitness} and GPU fitness "
                    f"{initial_fitness}."
                )
            initial_signature = _signature_for(current_formation, initial_x)
            current = Evaluation(
                initial_x.copy(), initial_signature, initial_fitness,
                initial_observations.copy(),
            )
            global_best = current
            cache.put(
                initial_signature, initial_fitness, initial_observations
            )
            archive = EliteArchive(
                int(config["elite_archive_size"]), n_sat
            )
            archive.add(current)
            evaluations = 1
            stats["evaluations"] = 1
            stats["unique_full_objective_evaluations"] = 1

        stats["elite_archive_diversity"] = archive.diversity_summary()

        if not is_inside_observation_bounds(
            current.candidate, position_maps, n_sat
        ) or not is_inside_observation_bounds(
            global_best.candidate, position_maps, n_sat
        ):
            raise ValueError("ALNS checkpoint contains an infeasible formation.")

        if resumed:
            archive.add(global_best)
            (
                temperature,
                base_temperature,
                maximum_temperature,
                observed_median_delta,
                temperature_scale_source,
                migrated_temperature_state,
            ) = restore_temperature_state(
                temperature,
                base_temperature,
                maximum_temperature,
                observed_median_delta,
                stats["iteration_history"],
                configured_initial_temperature=config["initial_temperature"],
                initial_target_acceptance=float(
                    config["initial_acceptance_target"]
                ),
                reheat_target_acceptance=float(
                    config["reheat_acceptance_target"]
                ),
                objective_quantum=1.0 / ((2 * reference.grid_size - 1) ** 2),
            )
            stats["maximum_temperature"] = maximum_temperature
            stats["median_positive_delta"] = observed_median_delta
            if migrated_temperature_state:
                migration = {
                    "iteration": iterations,
                    "source": temperature_scale_source,
                    "restored_temperature": temperature,
                    "initial_temperature": base_temperature,
                    "maximum_temperature": maximum_temperature,
                    "median_positive_delta": observed_median_delta,
                }
                stats["temperature_migrations"].append(migration)
                restored_temperature_text = (
                    f"{temperature:.8g}" if temperature is not None
                    else "uninitialized"
                )
                restored_initial_text = (
                    f"{base_temperature:.8g}" if base_temperature is not None
                    else "uninitialized"
                )
                restored_maximum_text = (
                    f"{maximum_temperature:.8g}"
                    if maximum_temperature is not None
                    else "awaiting observed deltas"
                )
                print(
                    "ALNS migrated legacy temperature state: "
                    f"source {temperature_scale_source}; "
                    f"current {restored_temperature_text}, "
                    f"initial {restored_initial_text}, "
                    f"maximum {restored_maximum_text}, "
                    f"median positive delta "
                    f"{observed_median_delta if observed_median_delta is not None else 'unavailable'}.",
                    flush=True,
                )

        interrupted = False
        old_handler = signal.getsignal(signal.SIGINT)

        def request_interrupt(signum, frame):
            nonlocal interrupted
            interrupted = True

        signal.signal(signal.SIGINT, request_interrupt)
        try:
            if not resumed:
                _save_run_state(
                    checkpoint_path, stats_path, case_id=case_id,
                    output_path=output_path, config=config, seed=seed,
                    budget=budget, evaluations=evaluations,
                    iteration=iterations, current=current,
                    global_best=global_best, archive=archive,
                    cache=cache, formation=current_formation, rng=rng,
                    policy=policy, stats=stats, temperature=temperature,
                    base_temperature=base_temperature,
                    stagnant_current=current_stagnant,
                    stagnant_global=global_stagnant,
                    last_restart=last_restart,
                    recent_satellites=recent_satellites,
                )
            print(
                f"ALNS | case {case_id} | seed {seed} | "
                f"GPU {torch.cuda.get_device_name(0)} | "
                f"starting {evaluations:,}/{budget:,} unique evaluations; "
                f"current {current.fitness:.12g}; "
                f"global best {global_best.fitness:.12g}",
                flush=True,
            )

            while (
                not interrupted
                and evaluations < budget
                and (
                    args.target_score is None
                    or global_best.fitness > args.target_score
                )
            ):
                iteration_started = time.perf_counter()
                current_formation = DiscreteFormation(
                    current.candidate,
                    position_maps,
                    reference.grid_size,
                    lower,
                    upper,
                )
                operator = policy.choose(rng)
                destroy_size = choose_destroy_size(
                    int(config["minimum_destroy_size"]),
                    int(config["maximum_destroy_size"]),
                    n_sat,
                    global_stagnant,
                    int(config["stagnation_threshold"]),
                    rng,
                    weights=policy.size_weights,
                )
                if operator == "large-neighborhood":
                    destroy_size = max(
                        destroy_size, min(8, int(config["maximum_destroy_size"]), n_sat)
                    )
                satellites = _select_satellites(
                    current_formation,
                    operator,
                    destroy_size,
                    recent_satellites,
                    rng,
                )
                recent_satellites.extend(satellites)

                generation_started = time.perf_counter()
                alternatives = _make_alternatives(
                    current_formation,
                    satellites,
                    mutation_map,
                    rng,
                    config,
                    lp_models,
                )
                active_satellites = tuple(
                    satellite for satellite in satellites
                    if alternatives.get(satellite)
                )
                if not active_satellites:
                    raise RuntimeError(
                        "ALNS could not generate a feasible alternative for "
                        "any destroyed satellite."
                    )
                batch = build_candidate_batch(
                    current.candidate,
                    n_sat,
                    active_satellites,
                    alternatives,
                    int(config["candidate_count"]),
                    float(config["greedy_fraction"]),
                    rng,
                    lambda candidate: _signature_for(
                        current_formation, candidate
                    ),
                )
                generation_seconds = time.perf_counter() - generation_started
                current_signature = _signature_for(
                    current_formation, current.candidate
                )
                modified_satellite_counts = [
                    _signature_distance(current_signature, signature, n_sat)
                    for signature in batch.signatures
                ]

                def score_chunk(candidates):
                    return evaluator.score(
                        candidates,
                        canonicalize=False,
                        chunk_size=int(config["batch_size"]),
                        return_observation_scores=True,
                    )

                evaluation_started = time.perf_counter()
                scored = evaluate_candidate_batch(
                    batch,
                    cache,
                    score_chunk,
                    int(config["batch_size"]),
                    budget - evaluations,
                )
                evaluation_seconds = time.perf_counter() - evaluation_started
                evaluations += scored.scored
                stats["evaluations"] = evaluations
                stats["unique_full_objective_evaluations"] = evaluations
                stats["cache_hits"] += scored.cache_hits
                stats["candidate_proposals"] += batch.generated
                stats["unique_formations_before_dedup"] += (
                    batch.unique_formations_before_dedup
                )
                stats["unique_formations_after_dedup"] += len(batch.candidates)
                stats["duplicate_proposals"] += (
                    batch.generated - batch.unique_formations_before_dedup
                )
                stats["candidates_generated"] += len(batch.candidates)
                stats["duplicates_discarded"] += batch.duplicates
                stats["diversity_rejections"] += batch.diversity_rejections
                stats["diversity_candidates_filtered"] += batch.diversity_filtered
                destroy_size_key = str(len(active_satellites))
                size_distribution = stats["actual_destroy_size_distribution"]
                size_distribution[destroy_size_key] = (
                    size_distribution.get(destroy_size_key, 0) + 1
                )
                modified_distribution = stats[
                    "distinct_satellites_modified_distribution"
                ]
                for count in modified_satellite_counts:
                    key = str(count)
                    modified_distribution[key] = (
                        modified_distribution.get(key, 0) + 1
                    )
                stats["candidates_evaluated"] += scored.scored
                stats["candidate_generation_seconds"] += generation_seconds
                stats["evaluation_seconds"] += evaluation_seconds

                if not scored.evaluations:
                    policy.reward(operator, 0.0)
                    policy.reward_destroy_size(len(active_satellites), 0.0)
                    operator_stats, size_stats = _update_stat_bucket(
                        stats, operator, len(active_satellites)
                    )
                    for bucket in (operator_stats, size_stats):
                        bucket["attempts"] += 1
                    stats["iterations"] += 1
                    iterations += 1
                    current_stagnant += 1
                    global_stagnant += 1
                    stats["iteration_history"].append(
                        {
                            "iteration": iterations,
                            "operator": operator,
                            "requested_destroy_size": destroy_size,
                            "destroy_size": len(active_satellites),
                            "satellites_modified": len(active_satellites),
                            "distinct_satellites_modified_min": (
                                min(modified_satellite_counts)
                                if modified_satellite_counts else 0
                            ),
                            "distinct_satellites_modified_median": (
                                float(np.median(modified_satellite_counts))
                                if modified_satellite_counts else 0.0
                            ),
                            "distinct_satellites_modified_max": (
                                max(modified_satellite_counts)
                                if modified_satellite_counts else 0
                            ),
                            "candidate_proposals": batch.generated,
                            "unique_formations_before_dedup": (
                                batch.unique_formations_before_dedup
                            ),
                            "unique_formations_after_dedup": len(batch.candidates),
                            "duplicate_proposals": (
                                batch.generated
                                - batch.unique_formations_before_dedup
                            ),
                            "unique_candidates": len(batch.candidates),
                            "duplicates_discarded": batch.duplicates,
                            "diversity_rejections": batch.diversity_rejections,
                            "diversity_candidates_filtered": (
                                batch.diversity_filtered
                            ),
                            "candidates_evaluated": 0,
                            "improvements_found": 0,
                            "accepted_improvement": False,
                            "worse_accepted": False,
                            "global_improvement": False,
                            "current_fitness": current.fitness,
                            "global_best_fitness": global_best.fitness,
                            "temperature": temperature,
                            "temperature_at_decision": None,
                            "fitness_delta": None,
                            "acceptance_probability": None,
                            "generation_seconds": generation_seconds,
                            "evaluation_seconds": evaluation_seconds,
                        }
                    )
                    if iterations % int(config["checkpoint_every"]) == 0:
                        _save_run_state(
                            checkpoint_path, stats_path, case_id=case_id,
                            output_path=output_path, config=config, seed=seed,
                            budget=budget, evaluations=evaluations,
                            iteration=iterations, current=current,
                            global_best=global_best, archive=archive,
                            cache=cache, formation=current_formation, rng=rng,
                            policy=policy, stats=stats, temperature=temperature,
                            base_temperature=base_temperature,
                            stagnant_current=current_stagnant,
                            stagnant_global=global_stagnant,
                            last_restart=last_restart,
                            recent_satellites=recent_satellites,
                        )
                    if current_stagnant >= 10:
                        print(
                            "ALNS stopped after ten iterations without any "
                            "new unique formations.",
                            flush=True,
                        )
                        break
                    continue

                ordered = sorted(
                    scored.evaluations,
                    key=lambda item: (item.fitness, -item.secondary_score),
                )
                iteration_best = ordered[0]
                improvements_found = sum(
                    item.fitness < current.fitness
                    for item in scored.evaluations
                )
                stats["improvements_found"] += int(improvements_found)
                for item in ordered:
                    archive.add(item)
                stats["elite_archive_diversity"] = archive.diversity_summary()

                objective_quantum = 1.0 / ((2 * reference.grid_size - 1) ** 2)
                if maximum_temperature is None:
                    observed_median_delta = median_positive_delta(
                        positive_fitness_deltas(
                            [item.fitness for item in scored.evaluations],
                            current.fitness,
                        )
                    )
                    if base_temperature is None:
                        base_temperature = estimate_initial_temperature(
                            [item.fitness for item in scored.evaluations],
                            current.fitness,
                            target_acceptance=float(
                                config["initial_acceptance_target"]
                            ),
                            objective_quantum=objective_quantum,
                        )
                        temperature = base_temperature
                    maximum_temperature = estimate_maximum_temperature(
                        observed_median_delta,
                        float(base_temperature),
                        target_acceptance=float(
                            config["reheat_acceptance_target"]
                        ),
                        objective_quantum=objective_quantum,
                    )
                    if temperature is not None:
                        temperature = min(
                            float(temperature), maximum_temperature
                        )
                    stats["median_positive_delta"] = observed_median_delta
                    stats["maximum_temperature"] = maximum_temperature
                    print(
                        f"ALNS temperature scale: initial {base_temperature:.8g} "
                        f"(target acceptance "
                        f"{float(config['initial_acceptance_target']):.0%}), "
                        f"maximum {maximum_temperature:.8g} "
                        f"(reheat target "
                        f"{float(config['reheat_acceptance_target']):.0%}), "
                        f"median positive delta "
                        f"{observed_median_delta if observed_median_delta is not None else 'unavailable'}"
                        + (
                            " (objective-quantum fallback)"
                            if observed_median_delta is None
                            else ""
                        )
                        + ".",
                        flush=True,
                    )

                temperature_at_decision = float(temperature)
                fitness_delta = float(iteration_best.fitness - current.fitness)
                acceptance_chance = candidate_acceptance_probability(
                    iteration_best.fitness,
                    current.fitness,
                    temperature_at_decision,
                )
                accepted = accept_candidate(
                    iteration_best.fitness,
                    current.fitness,
                    float(temperature),
                    rng,
                )
                accepted_improvement = False
                worse_accepted = False
                if accepted:
                    accepted_improvement = (
                        iteration_best.fitness < current.fitness
                        or (
                            iteration_best.fitness == current.fitness
                            and iteration_best.secondary_score
                            > current.secondary_score
                        )
                    )
                    worse_accepted = iteration_best.fitness > current.fitness
                    current = update_current(current, iteration_best, True)
                    if accepted_improvement:
                        current_stagnant = 0
                        stats["accepted_current_improvements"] += 1
                    else:
                        current_stagnant += 1
                    if worse_accepted:
                        stats["worse_solutions_accepted"] += 1
                else:
                    current_stagnant += 1
                if fitness_delta > 0.0:
                    stats["worsening_proposals_considered"] += 1
                    if worse_accepted:
                        stats["worsening_proposals_accepted"] += 1

                previous_global_stagnant = global_stagnant
                global_improvement = iteration_best.fitness < global_best.fitness
                verification_seconds = 0.0
                if global_improvement:
                    candidate = iteration_best.candidate.copy()
                    if not is_inside_observation_bounds(
                        candidate, position_maps, n_sat
                    ):
                        raise RuntimeError(
                            "A proposed ALNS global best violates observation bounds."
                        )
                    verification_started = time.perf_counter()
                    cpu_fitness, cpu_observations, difference = verify_on_cpu(
                        case_id, candidate, iteration_best.fitness, temp_path
                    )
                    verification_seconds = time.perf_counter() - verification_started
                    stats["cpu_verification_seconds"] += verification_seconds
                    if not np.isclose(
                        cpu_fitness,
                        iteration_best.fitness,
                        rtol=1e-10,
                        atol=1e-12,
                    ):
                        raise RuntimeError(
                            "ALNS global-best candidate failed CPU verification."
                        )
                    global_best = Evaluation(
                        candidate,
                        iteration_best.signature,
                        cpu_fitness,
                        np.asarray(cpu_observations, dtype=np.float64),
                    )
                    archive.add(global_best)
                    global_stagnant = 0
                    last_restart = 0
                    temperature = min(
                        float(temperature),
                        float(base_temperature),
                    )
                    stats["global_improvements"] += 1
                    if args.promote:
                        from benchmarks.build_submission import (
                            save_candidate_progress,
                        )

                        save_candidate_progress(
                            case_id,
                            candidate,
                            cpu_fitness,
                            objective="min",
                            algorithm="alns",
                            seed=seed,
                            iterations=evaluations,
                            best_found_at=evaluations,
                        )
                    print(
                        f"evaluation {evaluations:,}: best "
                        f"{cpu_fitness:.12g}; CPU/GPU difference {difference:.3g}",
                        flush=True,
                    )
                else:
                    global_stagnant += 1

                stats["elite_archive_diversity"] = archive.diversity_summary()
                operator_reward = (
                    5.0 if global_improvement
                    else 2.0 if accepted_improvement
                    else 0.0
                )
                policy.reward(operator, operator_reward)
                policy.reward_destroy_size(
                    len(active_satellites), operator_reward
                )
                operator_stats, size_stats = _update_stat_bucket(
                    stats, operator, len(active_satellites)
                )
                for bucket in (operator_stats, size_stats):
                    bucket["attempts"] += 1
                    bucket["reward"] += operator_reward
                    if accepted_improvement:
                        bucket["accepted_improvements"] += 1
                    if global_improvement:
                        bucket["global_improvements"] += 1

                temperature = cool_temperature(
                    float(temperature),
                    float(config["cooling_rate"]),
                    max(
                        float(base_temperature) * 1e-12,
                        float(np.nextafter(0.0, 1.0)),
                    ),
                )
                previous_stage = (
                    previous_global_stagnant
                    // int(config["stagnation_threshold"])
                )
                current_stage = (
                    global_stagnant // int(config["stagnation_threshold"])
                )
                if current_stage > previous_stage and current_stage > 0:
                    temperature_before_reheat = temperature
                    temperature = reheat_temperature(
                        temperature,
                        float(base_temperature),
                        float(maximum_temperature),
                        current_stage,
                    )
                    if temperature > temperature_before_reheat:
                        stats["reheating_events"].append(
                            {
                                "iteration": iterations + 1,
                                "global_stagnant": global_stagnant,
                                "stage": current_stage,
                                "temperature_before": temperature_before_reheat,
                                "temperature_after": temperature,
                                "maximum_temperature": maximum_temperature,
                            }
                        )

                restart_event = None
                if (
                    global_stagnant >= int(config["stagnation_threshold"])
                    and global_stagnant - last_restart
                    >= int(config["stagnation_threshold"])
                ):
                    restart_source = current
                    elite = archive.choose(
                        rng,
                        exclude_signature=global_best.signature,
                        exclude_current_signature=current.signature,
                    )
                    if elite is not None:
                        restart_event = {
                            "iteration": iterations + 1,
                            "global_stagnant": global_stagnant,
                            "from_fitness": float(restart_source.fitness),
                            "to_fitness": float(elite.fitness),
                            "different_satellites": _signature_distance(
                                restart_source.signature,
                                elite.signature,
                                n_sat,
                            ),
                        }
                        current = elite
                        current_stagnant = 0
                        last_restart = global_stagnant
                        stats["restarts"].append(restart_event)
                        print(
                            f"ALNS diversified current from elite archive "
                            f"after {global_stagnant} stagnant iterations; "
                            f"fitness {restart_event['from_fitness']:.12g} -> "
                            f"{restart_event['to_fitness']:.12g}; "
                            f"{restart_event['different_satellites']} "
                            f"satellite rows changed.",
                            flush=True,
                        )

                iterations += 1
                stats["iterations"] = iterations
                stats["iteration_history"].append(
                    {
                        "iteration": iterations,
                        "operator": operator,
                        "requested_destroy_size": destroy_size,
                        "destroy_size": len(active_satellites),
                        "satellites_modified": len(active_satellites),
                        "distinct_satellites_modified_min": min(
                            modified_satellite_counts
                        ),
                        "distinct_satellites_modified_median": float(
                            np.median(modified_satellite_counts)
                        ),
                        "distinct_satellites_modified_max": max(
                            modified_satellite_counts
                        ),
                        "candidate_proposals": batch.generated,
                        "unique_formations_before_dedup": (
                            batch.unique_formations_before_dedup
                        ),
                        "unique_formations_after_dedup": len(batch.candidates),
                        "duplicate_proposals": (
                            batch.generated
                            - batch.unique_formations_before_dedup
                        ),
                        "unique_candidates": len(batch.candidates),
                        "duplicates_discarded": batch.duplicates,
                        "diversity_rejections": batch.diversity_rejections,
                        "diversity_candidates_filtered": (
                            batch.diversity_filtered
                        ),
                        "candidates_evaluated": scored.scored,
                        "cache_hits": scored.cache_hits,
                        "improvements_found": int(improvements_found),
                        "accepted_improvement": bool(accepted_improvement),
                        "worse_accepted": bool(worse_accepted),
                        "global_improvement": bool(global_improvement),
                        "current_fitness": current.fitness,
                        "global_best_fitness": global_best.fitness,
                        "temperature": temperature,
                        "temperature_at_decision": temperature_at_decision,
                        "fitness_delta": fitness_delta,
                        "acceptance_probability": acceptance_chance,
                        "restart": restart_event,
                        "generation_seconds": generation_seconds,
                        "evaluation_seconds": evaluation_seconds,
                        "verification_seconds": verification_seconds,
                        "iteration_seconds": time.perf_counter() - iteration_started,
                    }
                )

                if (
                    iterations % int(config["checkpoint_every"]) == 0
                    or global_improvement
                    or interrupted
                    or evaluations >= budget
                ):
                    _save_run_state(
                        checkpoint_path, stats_path, case_id=case_id,
                        output_path=output_path, config=config, seed=seed,
                        budget=budget, evaluations=evaluations,
                        iteration=iterations, current=current,
                        global_best=global_best, archive=archive,
                        cache=cache, formation=current_formation, rng=rng,
                        policy=policy, stats=stats, temperature=temperature,
                        base_temperature=base_temperature,
                        stagnant_current=current_stagnant,
                        stagnant_global=global_stagnant,
                        last_restart=last_restart,
                        recent_satellites=recent_satellites,
                    )
                    worsening_probabilities = [
                        float(item["acceptance_probability"])
                        for item in stats["iteration_history"]
                        if item.get("fitness_delta") is not None
                        and float(item["fitness_delta"]) > 0.0
                        and item.get("acceptance_probability") is not None
                    ]
                    if worsening_probabilities:
                        mean_worsening_probability = float(
                            np.mean(worsening_probabilities)
                        )
                        median_worsening_probability = float(
                            np.median(worsening_probabilities)
                        )
                    else:
                        mean_worsening_probability = None
                        median_worsening_probability = None
                    worsening_count = stats["worsening_proposals_considered"]
                    worsening_accepted = stats["worsening_proposals_accepted"]
                    accepted_percent = (
                        100.0 * worsening_accepted / worsening_count
                        if worsening_count else 0.0
                    )
                    median_delta_text = (
                        f"{observed_median_delta:.8g}"
                        if observed_median_delta is not None
                        else "unavailable"
                    )
                    mean_probability_text = (
                        _format_probability(
                            mean_worsening_probability, worsening=True
                        )
                        if mean_worsening_probability is not None
                        else "n/a"
                    )
                    median_probability_text = (
                        _format_probability(
                            median_worsening_probability, worsening=True
                        )
                        if median_worsening_probability is not None
                        else "n/a"
                    )
                    decision_probability_text = _format_probability(
                        acceptance_chance,
                        worsening=fitness_delta > 0.0,
                    )
                    print(
                        f"ALNS progress {iterations:,} iterations; "
                        f"{evaluations:,}/{budget:,} unique full-objective "
                        f"evaluations; current {current.fitness:.12g}; "
                        f"global best {global_best.fitness:.12g}; "
                        f"T {temperature:.8g} "
                        f"(initial {base_temperature:.8g}, "
                        f"maximum {maximum_temperature:.8g}); "
                        f"median positive delta {median_delta_text}; "
                        f"delta {fitness_delta:.6g}; "
                        f"decision P(accept) {decision_probability_text}; "
                        f"worse proposals since iteration "
                        f"{stats['worsening_metrics_start_iteration']}: "
                        f"{worsening_count}, accepted {worsening_accepted} "
                        f"({accepted_percent:.2f}%, "
                        f"{stats['worse_solutions_accepted']} total accepted); "
                        f"worse P mean/median "
                        f"{mean_probability_text}/{median_probability_text}; "
                        f"current improvements "
                        f"{stats['accepted_current_improvements']}; "
                        f"global improvements {stats['global_improvements']}; "
                        f"reheats {len(stats['reheating_events'])}; "
                        f"diversifications {len(stats['restarts'])}; destroy "
                        f"{len(active_satellites)} via {operator}; "
                        f"modified rows "
                        f"{min(modified_satellite_counts)} / "
                        f"{np.median(modified_satellite_counts):.1f} / "
                        f"{max(modified_satellite_counts)} min/median/max; "
                        f"proposals {batch.generated}; "
                        f"unique before/after dedup "
                        f"{batch.unique_formations_before_dedup}/"
                        f"{len(batch.candidates)}; "
                        f"{batch.generated - batch.unique_formations_before_dedup} "
                        f"repeat proposals; {batch.duplicates} duplicate discards; "
                        f"{batch.diversity_filtered} diversity filters "
                        f"({batch.diversity_rejections} close encounters); "
                        f"{scored.scored} evaluated; "
                        f"current improvements "
                        f"{stats['accepted_current_improvements']}; "
                        f"worse accepted {stats['worse_solutions_accepted']}; "
                        f"global improvements {stats['global_improvements']}; "
                        f"destroy sizes {stats['actual_destroy_size_distribution']}; "
                        f"global gains by size {stats['by_destroy_size']}; "
                        f"archive diversity {stats['elite_archive_diversity']}; "
                        f"generation {generation_seconds:.2f}s; "
                        f"evaluation {evaluation_seconds:.2f}s",
                        flush=True,
                    )
        finally:
            signal.signal(signal.SIGINT, old_handler)

        _save_run_state(
            checkpoint_path, stats_path, case_id=case_id,
            output_path=output_path, config=config, seed=seed,
            budget=budget, evaluations=evaluations,
            iteration=iterations, current=current,
            global_best=global_best, archive=archive,
            cache=cache, formation=current_formation, rng=rng,
            policy=policy, stats=stats, temperature=temperature,
            base_temperature=base_temperature,
            stagnant_current=current_stagnant,
            stagnant_global=global_stagnant,
            last_restart=last_restart,
            recent_satellites=recent_satellites,
        )

        if not interrupted:
            verification_started = time.perf_counter()
            cpu_fitness, cpu_observations, difference = verify_on_cpu(
                case_id, global_best.candidate, global_best.fitness, temp_path
            )
            stats["cpu_verification_seconds"] += (
                time.perf_counter() - verification_started
            )
            if not np.isclose(
                cpu_fitness, global_best.fitness, rtol=1e-10, atol=1e-12
            ):
                raise RuntimeError(
                    f"Final ALNS CPU verification mismatch: "
                    f"{global_best.fitness} vs {cpu_fitness}."
                )
            atomic_save_npz(
                output_path,
                case_id=case_id,
                x=global_best.candidate,
                fitness=cpu_fitness,
                observation_scores=cpu_observations,
                algorithm="alns",
                seed=seed,
                evaluations=evaluations,
                iterations=iterations,
                current_fitness=current.fitness,
                temperature=temperature,
                unique_full_objective_evaluations=evaluations,
                cache_hits=stats["cache_hits"],
                lp_calls=sum(model.calls for model in lp_models),
                cpu_gpu_difference=difference,
                elapsed_seconds=time.perf_counter() - started,
            )
            if args.promote:
                from benchmarks.build_submission import save_candidate_progress

                promoted = save_candidate_progress(
                    case_id,
                    global_best.candidate,
                    cpu_fitness,
                    objective="min",
                    algorithm="alns",
                    seed=seed,
                    iterations=evaluations,
                    best_found_at=evaluations,
                )
                print(f"CPU-verified incumbent checked at {promoted}.", flush=True)
            print(
                f"ALNS complete: {cpu_fitness:.12g}; "
                f"{evaluations:,} unique full-objective evaluations; "
                f"{iterations:,} iterations; CPU/GPU difference {difference:.3g}; "
                f"saved {output_path}",
                flush=True,
            )
        else:
            print(
                f"ALNS interrupted safely; {evaluations:,} unique evaluations "
                f"saved in {checkpoint_path}.",
                flush=True,
            )


def main(argv=None):
    parser = _make_parser()
    args = parser.parse_args(argv)
    try:
        run_search(args)
    except (OSError, UnicodeError, ValueError, RuntimeError, ImportError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
