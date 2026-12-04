"""Optimize ESA formations with exact grid-difference and multi-satellite moves."""

import argparse
import signal
import tempfile
import time
from collections import OrderedDict, deque
from pathlib import Path

from benchmarks.run_optimization import (
    Evaluator,
    export_and_load_reference,
    verify_on_cpu,
)
from benchmarks.discrete_local_search import (
    DiscreteFormation,
    FormationArchive,
    MoveEvaluation,
    coordinated_beam_search,
    make_satellite_actions,
    move_rank_key,
    select_diverse_beam,
    save_best_checkpoint,
    promote_verified_improvement,
    update_global_incumbent,
)
from benchmarks.lp_grid_search import CellFeasibilityLP, LPGridProblem
from benchmarks.multisat_grid_checkpoint import (
    atomic_save_checkpoint,
    load_latest_checkpoint,
)
from src.evaluation.cases import CASE_ORDER
from src.evaluation.constraints import is_inside_observation_bounds

import numpy as np
import torch


def _rank_key(evaluation):
    return move_rank_key(evaluation)


def _make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASE_ORDER, default="hard")
    parser.add_argument("--evaluations", type=int, default=100_000)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=239817)
    parser.add_argument("--target-score", type=float, default=None)
    parser.add_argument("--temperature", type=float, default=0.005)
    parser.add_argument("--beam-width", type=int, default=16)
    parser.add_argument("--candidate-limit", type=int, default=6)
    parser.add_argument("--compound-limit", type=int, default=1024)
    parser.add_argument("--max-move-arity", type=int, default=3)
    parser.add_argument("--lp-candidates-per-satellite", type=int, default=1)
    parser.add_argument("--initial-candidate", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--archive-size", type=int, default=12)
    parser.add_argument("--stagnation-threshold", type=int, default=25)
    parser.add_argument("--continuous", action="store_true")
    parser.add_argument("--promote", action="store_true")
    return parser


def _candidate_path(case_id, path):
    return path or Path("results/cases") / f"{case_id}_min_best.npz"


def _choose_annealing_move(
    evaluations, current_fitness, current_secondary, temperature, rng
):
    if not evaluations:
        return None
    ranked = sorted(evaluations, key=_rank_key)
    if ranked[0].fitness < current_fitness:
        return ranked[0]
    tied_improvements = [
        item
        for item in ranked
        if item.fitness == current_fitness
        and item.secondary_score > current_secondary
    ]
    if tied_improvements:
        return min(tied_improvements, key=_rank_key)
    eligible = [
        evaluation
        for evaluation in ranked
        if evaluation.fitness <= current_fitness + max(6.0 * temperature, 1e-3)
    ]
    if not eligible:
        return None
    return eligible[int(rng.integers(len(eligible)))]


def _emit(message, log_handle=None, *, durable=False):
    print(message, flush=True)
    if log_handle is not None:
        log_handle.write(message + "\n")
        log_handle.flush()
        if durable:
            import os

            os.fsync(log_handle.fileno())


def _cache_arrays(formation):
    entries = list(formation._score_cache.items())
    signature_size = formation.n_sat * formation.n_observations * 3
    signatures = np.empty((len(entries), signature_size), dtype=np.uint8)
    fitnesses = np.empty(len(entries), dtype=np.float64)
    observations = np.empty(
        (len(entries), formation.n_observations), dtype=np.float64
    )
    for index, (signature, (fitness, scores)) in enumerate(entries):
        signatures[index] = np.frombuffer(signature, dtype=np.uint8)
        fitnesses[index] = fitness
        observations[index] = scores
    return signatures, fitnesses, observations


def _checkpoint_state(
    *,
    case_id,
    seed,
    evaluations,
    epochs,
    formation,
    best_candidate,
    best_fitness,
    best_observations,
    archive,
    rng,
    adaptive,
    recent_restarts,
    last_global_improvement,
    config,
):
    cache_signatures, cache_fitnesses, cache_observations = _cache_arrays(
        formation
    )
    arrays = {
        "current_x": formation.candidate,
        "global_best_x": np.asarray(best_candidate, dtype=np.float64),
        "global_best_observations": np.asarray(
            best_observations, dtype=np.float64
        ),
        "archive_x": (
            np.stack([entry.candidate for entry in archive.items])
            if archive.items
            else np.empty((0, 6 * formation.n_sat), dtype=np.float64)
        ),
        "archive_fitness": np.asarray(
            [entry.fitness for entry in archive.items], dtype=np.float64
        ),
        "archive_observations": (
            np.stack([entry.observation_scores for entry in archive.items])
            if archive.items
            else np.empty((0, formation.n_observations), dtype=np.float64)
        ),
        "cache_signatures": cache_signatures,
        "cache_fitnesses": cache_fitnesses,
        "cache_observations": cache_observations,
    }
    metadata = {
        "format_version": 1,
        "case_id": case_id,
        "seed": int(seed),
        "evaluations": int(evaluations),
        "iterations": int(epochs),
        "current_fitness": float(formation.fitness),
        "global_best_fitness": float(best_fitness),
        "unique_scores": int(formation.unique_scores),
        "proposals": int(formation.proposals),
        "cache_hits": int(formation.cache_hits),
        "rng_state": rng.bit_generator.state,
        "adaptive": adaptive,
        "recent_restarts": [value.hex() for value in recent_restarts],
        "last_global_improvement": float(last_global_improvement),
        "config": config,
    }
    return arrays, metadata


def _save_search_checkpoint(path, previous_path, **state):
    arrays, metadata = _checkpoint_state(**state)
    atomic_save_checkpoint(path, previous_path, arrays, metadata)


def _save_experiment_result(
    path,
    case_id,
    candidate,
    fitness,
    seed,
    evaluations,
    epochs,
    unique_scores,
    cache_hits,
    lp_calls,
    search_seconds,
    verification_seconds,
    elapsed_seconds,
):
    import os

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("wb") as result_file:
            np.savez_compressed(
                result_file,
                case_id=case_id,
                x=candidate,
                fitness=fitness,
                algorithm="multisat-grid",
                seed=seed,
                iterations=evaluations,
                epochs=epochs,
                unique_scores=unique_scores,
                cache_hits=cache_hits,
                lp_calls=lp_calls,
                search_elapsed_seconds=search_seconds,
                verification_elapsed_seconds=verification_seconds,
                elapsed_seconds=elapsed_seconds,
            )
            result_file.flush()
            os.fsync(result_file.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def run_search(args, *, continuous=None, log_handle=None):
    continuous = (
        bool(getattr(args, "continuous", False))
        if continuous is None
        else bool(continuous)
    )
    if args.evaluations is not None and args.evaluations < 1:
        raise ValueError("evaluations must be positive.")
    if args.evaluations is None and not continuous:
        raise ValueError("evaluations are required for a bounded grid search.")
    if args.batch_size < 1:
        raise ValueError("batch-size must be positive.")
    if args.temperature <= 0 or not np.isfinite(args.temperature):
        raise ValueError("temperature must be positive and finite.")
    if (
        args.beam_width < 1
        or args.candidate_limit < 1
        or args.compound_limit < 1
    ):
        raise ValueError("Beam width and candidate limits must be positive.")
    if args.max_move_arity < 2:
        raise ValueError("max-move-arity must be at least two.")
    if args.lp_candidates_per_satellite < 0:
        raise ValueError("lp-candidates-per-satellite must be non-negative.")
    if args.checkpoint_every < 1 or args.archive_size < 1:
        raise ValueError("Checkpoint interval and archive size must be positive.")
    if args.stagnation_threshold < 1:
        raise ValueError("Stagnation threshold must be positive.")

    case_id = args.case
    requested_seed = args.seed
    checkpoint_path = None
    previous_checkpoint_path = None
    resume_data = None
    if continuous:
        checkpoint_path = (
            Path(args.checkpoint)
            if args.checkpoint is not None
            else Path("results/experiments")
            / f"{case_id}_multisat_grid.checkpoint.npz"
        )
        if args.resume is not None:
            checkpoint_path = Path(args.resume)
        previous_checkpoint_path = checkpoint_path.with_name(
            checkpoint_path.stem + ".previous.npz"
        )
        resume_path = checkpoint_path
        resume_previous_path = resume_path.with_name(
            resume_path.stem + ".previous.npz"
        )
        try:
            resume_data = load_latest_checkpoint(
                resume_path, resume_previous_path
            )
        except ValueError as error:
            _emit(
                f"Checkpoint warning: {error}. Starting from the verified "
                "candidate file without deleting checkpoint files.",
                log_handle,
            )
        if resume_data is not None:
            _, resume_metadata, actual_checkpoint, fallback_errors = resume_data
            if resume_metadata.get("case_id") != case_id:
                raise ValueError("Checkpoint case does not match --case.")
            if (
                requested_seed is not None
                and int(requested_seed) != int(resume_metadata["seed"])
            ):
                raise ValueError("Checkpoint seed does not match --seed.")
            args.seed = int(resume_metadata["seed"])
            if actual_checkpoint != resume_path:
                _emit(
                    f"Recovered search state from prior valid checkpoint "
                    f"{actual_checkpoint}; latest checkpoint was invalid.",
                    log_handle,
                )
            for error in fallback_errors:
                _emit(f"Checkpoint warning: {error}", log_handle)
        else:
            args.seed = (
                int(requested_seed) if requested_seed is not None else 239817
            )
        output_path = args.output
        if output_path is not None and Path(output_path).exists():
            raise FileExistsError(
                f"Refusing to overwrite experiment output: {output_path}"
            )
    else:
        args.seed = int(requested_seed) if requested_seed is not None else 239817
        output_path = args.output
        if output_path is None:
            output_path = Path("results/experiments") / (
                f"{case_id}_multisat_grid_seed{args.seed}.npz"
            )
        else:
            output_path = Path(output_path)
        if output_path.exists():
            raise FileExistsError(
                f"Refusing to overwrite experiment output: {output_path}"
            )
        checkpoint_path = Path(args.checkpoint) if args.checkpoint else (
            output_path.with_name(f"{output_path.stem}.checkpoint.npz")
        )
        previous_checkpoint_path = checkpoint_path.with_name(
            checkpoint_path.stem + ".previous.npz"
        )
        if checkpoint_path.exists():
            raise FileExistsError(
                f"Interrupted-run checkpoint already exists: {checkpoint_path}"
            )

    incumbent_path = _candidate_path(case_id, args.initial_candidate)
    if not incumbent_path.is_file():
        raise FileNotFoundError(f"Initial candidate not found: {incumbent_path}")
    with np.load(incumbent_path, allow_pickle=False) as saved:
        initial_candidate = np.asarray(saved["x"], dtype=np.float64).copy()
        saved_fitness = float(saved["fitness"])

    rng = np.random.default_rng(args.seed)
    started = time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for batched grid scoring.")
    with tempfile.TemporaryDirectory(prefix="esa_grid_search_") as temp_dir:
        temp_path = Path(temp_dir)
        n_sat, lower, upper, mutation_map, position_maps, reference = (
            export_and_load_reference(case_id, temp_path)
        )
        evaluator = Evaluator(
            reference,
            position_maps,
            n_sat,
            lower,
            upper,
        )
        formation = DiscreteFormation(
            initial_candidate,
            position_maps,
            reference.grid_size,
            lower,
            upper,
        )
        lp_problem = LPGridProblem(reference, lower, upper)
        lp_models = (
            [
                CellFeasibilityLP(lp_problem, epoch)
                for epoch in range(reference.n_meas)
            ]
            if args.lp_candidates_per_satellite
            else []
        )
        initial_candidate = formation.candidate
        archive = FormationArchive(args.archive_size, n_sat)
        best_candidate = initial_candidate.copy()
        best_fitness = formation.fitness
        best_observations = formation.observation_scores.copy()
        best_secondary = float(best_observations.sum())
        evaluations = 0
        epochs = 0
        stagnant_epochs = 0
        global_improvements = 0
        total_generation_seconds = 0.0
        total_gpu_seconds = 0.0
        recent_restarts = deque(maxlen=8)
        last_global_improvement = time.time()
        adaptive = {
            "base_beam_width": int(args.beam_width),
            "base_candidate_limit": int(args.candidate_limit),
            "base_compound_limit": int(args.compound_limit),
            "base_max_move_arity": int(args.max_move_arity),
            "beam_width": int(args.beam_width),
            "candidate_limit": int(args.candidate_limit),
            "compound_limit": int(args.compound_limit),
            "max_move_arity": int(args.max_move_arity),
            "temperature": float(args.temperature),
        }

        if resume_data is None:
            gpu_initial = float(
                evaluator.score(
                    initial_candidate.copy(),
                    canonicalize=False,
                )
            )
            if not np.isclose(
                formation.fitness, saved_fitness, rtol=1e-10, atol=1e-12
            ) or not np.isclose(
                gpu_initial, saved_fitness, rtol=1e-10, atol=1e-12
            ):
                raise ValueError(
                    f"Saved fitness {saved_fitness} does not match discrete "
                    f"fitness {formation.fitness} and GPU fitness {gpu_initial}."
                )
            evaluations = 1
            archive.add(
                initial_candidate,
                formation.fitness,
                formation.observation_scores,
                formation,
            )
        else:
            resume_arrays, resume_metadata, _, _ = resume_data
            try:
                if resume_metadata.get("case_id") != case_id:
                    raise ValueError("Checkpoint case does not match --case.")
                saved_current = DiscreteFormation(
                    resume_arrays["current_x"],
                    position_maps,
                    reference.grid_size,
                    lower,
                    upper,
                )
                saved_global = DiscreteFormation(
                    resume_arrays["global_best_x"],
                    position_maps,
                    reference.grid_size,
                    lower,
                    upper,
                )
                if not np.isclose(
                    saved_current.fitness,
                    resume_metadata["current_fitness"],
                    rtol=1e-10,
                    atol=1e-12,
                ) or not np.isclose(
                    saved_global.fitness,
                    resume_metadata["global_best_fitness"],
                    rtol=1e-10,
                    atol=1e-12,
                ):
                    raise ValueError(
                        "Checkpoint scores do not match its saved formations."
                    )
                if not np.allclose(
                    saved_global.observation_scores,
                    resume_arrays["global_best_observations"],
                    rtol=0.0,
                    atol=1e-12,
                ):
                    raise ValueError(
                        "Checkpoint observation scores do not match its global best."
                    )

                config = resume_metadata["config"]
                args.beam_width = int(config["base_beam_width"])
                args.candidate_limit = int(config["base_candidate_limit"])
                args.compound_limit = int(config["base_compound_limit"])
                args.max_move_arity = int(config["base_max_move_arity"])
                args.temperature = float(config["temperature"])
                args.archive_size = int(config["archive_size"])
                args.batch_size = int(config["batch_size"])
                args.lp_candidates_per_satellite = int(
                    config["lp_candidates_per_satellite"]
                )
                args.stagnation_threshold = int(
                    config["stagnation_threshold"]
                )
                archive = FormationArchive(args.archive_size, n_sat)
                for candidate, fitness, observations in zip(
                    resume_arrays["archive_x"],
                    resume_arrays["archive_fitness"],
                    resume_arrays["archive_observations"],
                ):
                    archive.add(candidate, fitness, observations, saved_current)

                cache_signatures = resume_arrays["cache_signatures"]
                cache_fitnesses = resume_arrays["cache_fitnesses"]
                cache_observations = resume_arrays["cache_observations"]
                signature_size = n_sat * reference.n_meas * 3
                if (
                    cache_signatures.ndim != 2
                    or cache_signatures.shape[1] != signature_size
                    or cache_fitnesses.shape != (len(cache_signatures),)
                    or cache_observations.shape
                    != (len(cache_signatures), reference.n_meas)
                ):
                    raise ValueError("Checkpoint evaluation cache is malformed.")
                saved_current._score_cache.clear()
                for signature, fitness, observations in zip(
                    cache_signatures, cache_fitnesses, cache_observations
                ):
                    saved_current._score_cache[signature.tobytes()] = (
                        float(fitness),
                        observations.copy(),
                    )
                if len(saved_current._score_cache) > saved_current.cache_size:
                    raise ValueError("Checkpoint cache exceeds its configured size.")
                saved_current.unique_scores = int(
                    resume_metadata["unique_scores"]
                )
                saved_current.proposals = int(resume_metadata["proposals"])
                saved_current.cache_hits = int(resume_metadata["cache_hits"])
                formation = saved_current

                best_candidate = saved_global.candidate.copy()
                best_fitness = float(resume_metadata["global_best_fitness"])
                best_observations = saved_global.observation_scores.copy()
                best_secondary = float(best_observations.sum())
                evaluations = int(resume_metadata["evaluations"])
                epochs = int(resume_metadata["iterations"])
                adaptive.update(resume_metadata["adaptive"])
                args.temperature = float(config["temperature"])
                stagnant_epochs = int(adaptive.get("stagnant_epochs", 0))
                global_improvements = int(
                    adaptive.get("global_improvements", 0)
                )
                total_generation_seconds = float(
                    adaptive.get("generation_seconds", 0.0)
                )
                total_gpu_seconds = float(adaptive.get("gpu_seconds", 0.0))
                recent_restarts.extend(
                    bytes.fromhex(value)
                    for value in resume_metadata.get("recent_restarts", [])
                )
                last_global_improvement = float(
                    resume_metadata["last_global_improvement"]
                )
                rng.bit_generator.state = resume_metadata["rng_state"]

                if saved_fitness < best_fitness:
                    cpu_fitness, cpu_observations, _ = verify_on_cpu(
                        case_id, initial_candidate, saved_fitness, temp_path
                    )
                    if not np.isclose(
                        cpu_fitness, saved_fitness, rtol=1e-10, atol=1e-12
                    ):
                        raise ValueError(
                            "Canonical candidate failed CPU verification during resume."
                        )
                    best_candidate = initial_candidate.copy()
                    best_fitness = cpu_fitness
                    best_observations = np.asarray(
                        cpu_observations, dtype=np.float64
                    )
                    best_secondary = float(best_observations.sum())
                elif best_fitness < saved_fitness:
                    from benchmarks.build_submission import save_candidate_progress

                    save_candidate_progress(
                        case_id,
                        best_candidate,
                        best_fitness,
                        objective="min",
                        algorithm="multisat-grid",
                        seed=args.seed,
                        iterations=evaluations,
                        best_found_at=evaluations,
                    )
                archive.add(
                    best_candidate,
                    best_fitness,
                    best_observations,
                    formation,
                )
                _emit(
                    f"Resumed {evaluations:,} unique evaluations at iteration "
                    f"{epochs:,}; current {formation.fitness:.12g}; "
                    f"global best {best_fitness:.12g}; archive "
                    f"{len(archive.items)}.",
                    log_handle,
                )
            except (KeyError, TypeError, ValueError) as error:
                _emit(
                    f"Checkpoint state is invalid ({error}); starting from "
                    "the verified candidate file without deleting checkpoint files.",
                    log_handle,
                )
                formation = DiscreteFormation(
                    initial_candidate,
                    position_maps,
                    reference.grid_size,
                    lower,
                    upper,
                )
                best_candidate = initial_candidate.copy()
                best_fitness = formation.fitness
                best_observations = formation.observation_scores.copy()
                best_secondary = float(best_observations.sum())
                archive = FormationArchive(args.archive_size, n_sat)
                archive.add(
                    initial_candidate,
                    formation.fitness,
                    formation.observation_scores,
                    formation,
                )
                gpu_initial = float(
                    evaluator.score(
                        formation.candidate.copy(),
                        canonicalize=False,
                    )
                )
                if not np.isclose(
                    gpu_initial, saved_fitness, rtol=1e-10, atol=1e-12
                ):
                    raise ValueError(
                        "Canonical candidate does not match the official GPU score."
                    )
                evaluations = 1
                epochs = 0
                stagnant_epochs = 0
                global_improvements = 0
                total_generation_seconds = 0.0
                total_gpu_seconds = 0.0
                recent_restarts.clear()
                last_global_improvement = time.time()

        search_started = time.perf_counter()
        interrupt_requested = False
        previous_sigint_handler = signal.getsignal(signal.SIGINT)
        checkpoint_config = {
            "base_beam_width": adaptive["base_beam_width"],
            "base_candidate_limit": adaptive["base_candidate_limit"],
            "base_compound_limit": adaptive["base_compound_limit"],
            "base_max_move_arity": adaptive["base_max_move_arity"],
            "archive_size": archive.capacity,
            "temperature": float(args.temperature),
            "batch_size": int(args.batch_size),
            "lp_candidates_per_satellite": int(
                args.lp_candidates_per_satellite
            ),
            "stagnation_threshold": int(args.stagnation_threshold),
        }

        def persist_state(new_best=None):
            adaptive["stagnant_epochs"] = int(stagnant_epochs)
            adaptive["no_score_epochs"] = int(no_score_epochs)
            adaptive["global_improvements"] = int(global_improvements)
            adaptive["generation_seconds"] = float(
                total_generation_seconds
            )
            adaptive["gpu_seconds"] = float(total_gpu_seconds)
            candidate, fitness, observations = (
                new_best
                if new_best is not None
                else (best_candidate, best_fitness, best_observations)
            )
            arrays, metadata = _checkpoint_state(
                case_id=case_id,
                seed=args.seed,
                evaluations=evaluations,
                epochs=epochs,
                formation=formation,
                best_candidate=candidate,
                best_fitness=fitness,
                best_observations=observations,
                archive=archive,
                rng=rng,
                adaptive=adaptive,
                recent_restarts=recent_restarts,
                last_global_improvement=last_global_improvement,
                config=checkpoint_config,
            )
            atomic_save_checkpoint(
                checkpoint_path, previous_checkpoint_path, arrays, metadata
            )

        def verify_candidate(candidate, proposed_fitness):
            cpu_fitness, observations, difference = verify_on_cpu(
                case_id, candidate, proposed_fitness, temp_path
            )
            verification["observations"] = np.asarray(
                observations, dtype=np.float64
            )
            verification["difference"] = float(difference)
            return float(cpu_fitness)

        def promote_candidate(candidate, fitness):
            if continuous or args.promote:
                from benchmarks.build_submission import save_candidate_progress

                save_candidate_progress(
                    case_id,
                    candidate,
                    fitness,
                    objective="min",
                    algorithm="multisat-grid",
                    seed=args.seed,
                    iterations=evaluations,
                    best_found_at=evaluations,
                )

        def save_global_checkpoint(candidate, fitness):
            nonlocal global_improvements, last_global_improvement
            nonlocal stagnant_epochs
            global_improvements += 1
            last_global_improvement = time.time()
            stagnant_epochs = 0
            adaptive["temperature"] = max(
                float(args.temperature),
                adaptive["temperature"] * 0.8,
            )
            for key, base_key, step in (
                ("beam_width", "base_beam_width", 2),
                ("candidate_limit", "base_candidate_limit", 1),
                ("compound_limit", "base_compound_limit", 128),
                ("max_move_arity", "base_max_move_arity", 1),
            ):
                adaptive[key] = max(adaptive[base_key], adaptive[key] - step)
            observations = verification["observations"]
            if continuous:
                persist_state((candidate, fitness, observations))
            else:
                save_best_checkpoint(
                    checkpoint_path,
                    case_id,
                    candidate,
                    fitness,
                    args.seed,
                    evaluations,
                    formation.unique_scores,
                    formation.cache_hits,
                )

        verification = {}

        def request_interrupt(signum, frame):
            nonlocal interrupt_requested
            interrupt_requested = True

        signal.signal(signal.SIGINT, request_interrupt)

        def score_moves(move_specs):
            nonlocal evaluations, total_gpu_seconds
            results = [None] * len(move_specs)
            pending_candidates = {}
            pending_indices = {}
            pending_replacements = {}
            for index, replacements in enumerate(move_specs):
                candidate, normalized, signature = (
                    formation.prepare_replacements(replacements)
                )
                cached = formation.cached_evaluation(signature, normalized)
                if cached is not None:
                    results[index] = cached
                    continue
                if signature not in pending_candidates:
                    pending_candidates[signature] = candidate
                    pending_indices[signature] = []
                else:
                    formation.cache_hits += 1
                pending_indices[signature].append(index)
                pending_replacements[index] = normalized

            pending_signatures = list(pending_candidates)
            for start in range(0, len(pending_signatures), args.batch_size):
                signatures = pending_signatures[
                    start : start + args.batch_size
                ]
                candidates = np.stack(
                    [pending_candidates[signature] for signature in signatures]
                )
                gpu_started = time.perf_counter()
                fitnesses, observations = evaluator.score(
                    candidates,
                    canonicalize=False,
                    chunk_size=args.batch_size,
                    return_observation_scores=True,
                )
                total_gpu_seconds += time.perf_counter() - gpu_started
                evaluations += len(signatures)
                for row, signature in enumerate(signatures):
                    fitness = float(fitnesses[row])
                    observation_scores = observations[row]
                    formation.remember_evaluation(
                        signature, fitness, observation_scores
                    )
                    indices = pending_indices[signature]
                    for index in indices:
                        results[index] = MoveEvaluation(
                            fitness,
                            observation_scores.copy(),
                            pending_replacements[index],
                            formation.version,
                            index != indices[0],
                        )
            formation.proposals += len(move_specs)
            return results

        _emit(
            f"Multi-satellite grid search | case {case_id} | seed {args.seed} | "
            f"GPU {torch.cuda.get_device_name(0)} | "
            f"starting verified incumbent {best_fitness:.12g}",
            log_handle,
        )
        no_score_epochs = int(adaptive.get("no_score_epochs", 0))
        while not interrupt_requested and (
            args.evaluations is None or evaluations < args.evaluations
        ) and (
            args.target_score is None or best_fitness > args.target_score
        ):
            epochs += 1
            epoch_started = time.perf_counter()
            gpu_at_epoch_start = total_gpu_seconds
            evaluations_at_epoch_start = evaluations
            epoch_budget = max(256, args.batch_size)
            if args.evaluations is not None:
                epoch_budget = min(
                    args.evaluations - evaluations, epoch_budget
                )
            single_budget = max(1, epoch_budget // 3)
            current_fitness = formation.fitness
            current_secondary = float(formation.observation_scores.sum())
            satellite_weights = formation.satellite_weights()
            satellites = np.argsort(-satellite_weights, kind="stable")

            single_specs = []
            single_satellites = []
            satellite_actions = {}
            for satellite in satellites:
                satellite_actions[int(satellite)] = make_satellite_actions(
                    formation,
                    int(satellite),
                    mutation_map,
                    rng,
                    candidate_limit=args.candidate_limit,
                    lp_models=lp_models,
                    lp_candidates_per_satellite=args.lp_candidates_per_satellite,
                )
            generation_seconds = time.perf_counter() - epoch_started
            total_generation_seconds += generation_seconds
            for action_index in range(args.candidate_limit * 2):
                for satellite in satellites:
                    satellite = int(satellite)
                    actions = satellite_actions[satellite]
                    if action_index >= len(actions):
                        continue
                    if len(single_specs) >= single_budget:
                        break
                    single_specs.append(
                        ((satellite, actions[action_index]),)
                    )
                    single_satellites.append(satellite)
                if len(single_specs) >= single_budget:
                    break
            singles = score_moves(single_specs)

            per_satellite = {}
            for satellite, result in zip(single_satellites, singles):
                per_satellite.setdefault(satellite, []).append(result)
            for satellite in per_satellite:
                per_satellite[satellite] = select_diverse_beam(
                    per_satellite[satellite],
                    formation,
                    adaptive["candidate_limit"],
                )

            compound_budget = min(
                adaptive["compound_limit"],
                max(0, epoch_budget - len(single_specs)),
            )
            compound_evaluations = (
                coordinated_beam_search(
                    singles,
                    per_satellite,
                    formation,
                    score_moves,
                    beam_width=adaptive["beam_width"],
                    candidate_limit=adaptive["candidate_limit"],
                    max_arity=adaptive["max_move_arity"],
                    compound_limit=compound_budget,
                    satellite_order=satellites,
                )
                if compound_budget
                else []
            )
            all_evaluations = singles + compound_evaluations
            for item in select_diverse_beam(
                all_evaluations,
                formation,
                min(
                    archive.capacity,
                    max(1, adaptive["beam_width"]),
                ),
            ):
                archive.add_move(item, formation)
            improving_moves = [
                item
                for item in all_evaluations
                if item.fitness < current_fitness
            ]
            chosen = min(improving_moves, key=_rank_key) if improving_moves else None

            if chosen is None:
                chosen = _choose_annealing_move(
                    all_evaluations,
                    current_fitness,
                    current_secondary,
                    adaptive["temperature"],
                    rng,
                )
                if chosen is not None:
                    delta = max(0.0, chosen.fitness - current_fitness)
                    if rng.random() >= np.exp(
                        -delta / adaptive["temperature"]
                    ):
                        chosen = None

            if chosen is None:
                stagnant_epochs += 1
            else:
                formation.commit(chosen)
                current_improvement = formation.fitness < current_fitness or (
                    formation.fitness == current_fitness
                    and formation.observation_scores.sum() > current_secondary
                )
                if current_improvement:
                    stagnant_epochs = 0
                else:
                    stagnant_epochs += 1

                if formation.fitness < best_fitness:
                    candidate = formation.candidate
                    if not is_inside_observation_bounds(
                        candidate, position_maps, n_sat
                    ):
                        raise RuntimeError(
                            "A proposed global best violates observation bounds."
                        )
                    verification = {}
                    previous_best = best_fitness
                    archive.add(
                        candidate,
                        formation.fitness,
                        formation.observation_scores,
                        formation,
                    )
                    verified_fitness = promote_verified_improvement(
                        candidate,
                        formation.fitness,
                        best_fitness,
                        verify=verify_candidate,
                        promote=promote_candidate,
                        save_checkpoint=save_global_checkpoint,
                    )
                    if verified_fitness is not None:
                        best_candidate, best_fitness = update_global_incumbent(
                            best_candidate,
                            best_fitness,
                            candidate,
                            verified_fitness,
                        )
                        best_observations = verification["observations"]
                        best_secondary = float(best_observations.sum())
                        amount = previous_best - verified_fitness
                        _emit(
                            f"\n*** NEW VERIFIED GLOBAL BEST ***\n"
                            f"Previous: {previous_best:.12g}; new: "
                            f"{verified_fitness:.12g}; improvement: {amount:.12g}; "
                            f"unique evaluations: {evaluations:,}; "
                            f"candidate: {_candidate_path(case_id, None)}; "
                            f"checkpoint: {checkpoint_path}\n"
                            f"*** SAVED AFTER CPU/GPU CHECK "
                            f"(difference {verification['difference']:.3g}) ***",
                            log_handle,
                            durable=True,
                        )

            archive.add(
                formation.candidate,
                formation.fitness,
                formation.observation_scores,
                formation,
            )
            if evaluations == evaluations_at_epoch_start:
                no_score_epochs += 1
            else:
                no_score_epochs = 0

            if stagnant_epochs >= args.stagnation_threshold:
                adaptive["beam_width"] = min(
                    64, adaptive["beam_width"] + 4
                )
                adaptive["candidate_limit"] = min(
                    16, adaptive["candidate_limit"] + 2
                )
                adaptive["compound_limit"] = min(
                    8192, max(256, int(adaptive["compound_limit"] * 1.5))
                )
                adaptive["max_move_arity"] = min(
                    5, adaptive["max_move_arity"] + 1
                )
                adaptive["temperature"] = min(
                    0.02, adaptive["temperature"] * 1.5
                )
                current_signature = formation._signature(formation.cells)
                restart = archive.choose_restart(
                    current_signature, recent_restarts, rng
                )
                if restart is not None:
                    old_formation = formation
                    new_formation = DiscreteFormation(
                        restart.candidate,
                        position_maps,
                        reference.grid_size,
                        lower,
                        upper,
                    )
                    new_formation._score_cache = old_formation._score_cache
                    new_formation.unique_scores = old_formation.unique_scores
                    new_formation.proposals = old_formation.proposals
                    new_formation.cache_hits = old_formation.cache_hits
                    formation = new_formation
                    recent_restarts.append(restart.signature)
                    _emit(
                        f"Diversifying from archive score {restart.fitness:.12g}; "
                        f"beam {adaptive['beam_width']}, candidates "
                        f"{adaptive['candidate_limit']}, arity "
                        f"{adaptive['max_move_arity']}.",
                        log_handle,
                    )
                stagnant_epochs = 0
                no_score_epochs = 0

            if continuous and epochs % args.checkpoint_every == 0:
                persist_state()
            elapsed_since_best = max(
                0.0, time.time() - last_global_improvement
            )
            if epochs % 10 == 0 or interrupt_requested:
                epoch_elapsed = time.perf_counter() - epoch_started
                total_generation_seconds += max(
                    0.0,
                    epoch_elapsed
                    - generation_seconds
                    - (total_gpu_seconds - gpu_at_epoch_start),
                )
                budget_text = (
                    "unlimited"
                    if args.evaluations is None
                    else f"{evaluations:,}/{args.evaluations:,}"
                )
                _emit(
                    f"progress {evaluations:,} unique GPU evaluations "
                    f"({budget_text}); iteration {epochs:,}; current "
                    f"{formation.fitness:.12g}; global {best_fitness:.12g}; "
                    f"global improvements {global_improvements}; beam "
                    f"{adaptive['beam_width']}; arity "
                    f"{adaptive['max_move_arity']}; generation "
                    f"{total_generation_seconds:.1f}s; GPU "
                    f"{total_gpu_seconds:.1f}s; cache hits "
                    f"{formation.cache_hits:,}; proposals "
                    f"{formation.proposals:,}; archive "
                    f"{len(archive.items)}; time since global improvement "
                    f"{elapsed_since_best:.0f}s.",
                    log_handle,
                )
            if not continuous and no_score_epochs >= 10:
                _emit(
                    "No new objective evaluations after repeated diversification; "
                    "ending the bounded search safely.",
                    log_handle,
                )
                break

        interrupted = interrupt_requested
        if interrupted:
            _emit(
                "Interrupt received; verifying and saving the best candidate "
                "before exit.",
                log_handle,
            )
        if continuous:
            persist_state()
        search_elapsed = time.perf_counter() - search_started
        lp_calls = sum(model.calls for model in lp_models)
        verification_started = time.perf_counter()
        cpu_fitness, _, difference = verify_on_cpu(
            case_id, best_candidate, best_fitness, temp_path
        )
        verification_elapsed = time.perf_counter() - verification_started

    if not np.isclose(cpu_fitness, best_fitness, rtol=1e-10, atol=1e-12):
        raise RuntimeError(
            f"Discrete fitness {best_fitness} does not match official CPU "
            f"fitness {cpu_fitness}."
        )
    if continuous:
        persist_state()
        from benchmarks.build_submission import save_candidate_progress

        save_candidate_progress(
            case_id,
            best_candidate,
            cpu_fitness,
            objective="min",
            algorithm="multisat-grid",
            seed=args.seed,
            iterations=evaluations,
            best_found_at=evaluations,
        )
        _emit(
            f"CPU fitness {cpu_fitness:.12g}; GPU/CPU difference "
            f"{difference:.3g}; {evaluations:,} unique GPU evaluations; "
            f"{epochs:,} iterations; checkpoint {checkpoint_path}; "
            f"candidate {_candidate_path(case_id, None)}.",
            log_handle,
            durable=True,
        )
        if output_path is not None:
            _save_experiment_result(
                output_path,
                case_id,
                best_candidate,
                cpu_fitness,
                args.seed,
                evaluations,
                epochs,
                formation.unique_scores,
                formation.cache_hits,
                lp_calls,
                search_elapsed,
                verification_elapsed,
                time.perf_counter() - started,
            )
    else:
        if output_path.exists():
            raise FileExistsError(
                f"Refusing to overwrite experiment output: {output_path}"
            )
        _save_experiment_result(
            output_path,
            case_id,
            best_candidate,
            cpu_fitness,
            args.seed,
            evaluations,
            epochs,
            formation.unique_scores,
            formation.cache_hits,
            lp_calls,
            search_elapsed,
            verification_elapsed,
            time.perf_counter() - started,
        )
        _emit(
            f"CPU fitness: {cpu_fitness:.12g}; GPU/CPU difference: "
            f"{difference:.3g}; evaluations {evaluations:,}; unique scores "
            f"{formation.unique_scores:,}; cache hits "
            f"{formation.cache_hits:,}; LP calls {lp_calls:,}; "
            f"search {search_elapsed:.2f}s; CPU verification "
            f"{verification_elapsed:.2f}s; total "
            f"{time.perf_counter() - started:.2f}s; saved {output_path}",
            log_handle,
        )
        if args.promote:
            from benchmarks.build_submission import save_candidate_progress

            best_path = save_candidate_progress(
                case_id,
                best_candidate,
                cpu_fitness,
                objective="min",
                algorithm="multisat-grid",
                seed=args.seed,
                iterations=evaluations,
                best_found_at=evaluations,
            )
            _emit(
                f"CPU-verified incumbent checked at {best_path}.",
                log_handle,
            )
        if checkpoint_path.exists():
            checkpoint_path.unlink()
    signal.signal(signal.SIGINT, previous_sigint_handler)
    if interrupted:
        _emit(
            f"Interrupted run saved CPU-verified best {cpu_fitness:.12g} "
            f"after {evaluations:,} evaluations.",
            log_handle,
            durable=True,
        )


def main():
    parser = _make_parser()
    args = parser.parse_args()
    run_search(args)


if __name__ == "__main__":
    main()
