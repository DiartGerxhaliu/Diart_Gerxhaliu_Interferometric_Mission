"""Optimize ESA formations with exact grid-difference and multi-satellite moves."""

import argparse
from itertools import combinations, product
import signal
import tempfile
import time
from pathlib import Path

from benchmarks.run_optimization import (
    Evaluator,
    export_and_load_reference,
    verify_on_cpu,
)
from benchmarks.discrete_local_search import (
    DiscreteFormation,
    MoveEvaluation,
    make_boundary_actions,
    make_coverage_guided_actions,
    save_best_checkpoint,
)
from src.evaluation.cases import CASE_ORDER

import numpy as np
import torch


def _rank_key(evaluation):
    return evaluation.fitness, -evaluation.secondary_score


def _make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASE_ORDER, default="hard")
    parser.add_argument("--evaluations", type=int, default=100_000)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=239817)
    parser.add_argument("--target-score", type=float, default=None)
    parser.add_argument("--temperature", type=float, default=0.005)
    parser.add_argument("--initial-candidate", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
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


def run_search(args):
    if args.evaluations < 1:
        raise ValueError("evaluations must be positive.")
    if args.batch_size < 1:
        raise ValueError("batch-size must be positive.")
    if args.temperature <= 0 or not np.isfinite(args.temperature):
        raise ValueError("temperature must be positive and finite.")

    case_id = args.case
    incumbent_path = _candidate_path(case_id, args.initial_candidate)
    if not incumbent_path.is_file():
        raise FileNotFoundError(f"Initial candidate not found: {incumbent_path}")
    with np.load(incumbent_path, allow_pickle=False) as saved:
        initial_candidate = np.asarray(saved["x"], dtype=np.float64).copy()
        saved_fitness = float(saved["fitness"])

    if args.output is None:
        output_path = Path("results/experiments") / (
            f"{case_id}_multisat_grid_seed{args.seed}.npz"
        )
    else:
        output_path = args.output
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite experiment output: {output_path}")
    checkpoint_path = output_path.with_name(
        f"{output_path.stem}.checkpoint.npz"
    )
    if checkpoint_path.exists():
        raise FileExistsError(
            f"Interrupted-run checkpoint already exists: {checkpoint_path}"
        )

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
        initial_candidate = formation.candidate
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

        best_candidate = initial_candidate.copy()
        best_fitness = formation.fitness
        best_secondary = float(formation.observation_scores.sum())
        evaluations = 1
        epochs = 0
        stagnant_epochs = 0
        search_started = time.perf_counter()
        interrupt_requested = False
        previous_sigint_handler = signal.getsignal(signal.SIGINT)

        def request_interrupt(signum, frame):
            nonlocal interrupt_requested
            interrupt_requested = True

        signal.signal(signal.SIGINT, request_interrupt)

        def score_moves(move_specs):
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
                fitnesses, observations = evaluator.score(
                    candidates,
                    canonicalize=False,
                    chunk_size=args.batch_size,
                    return_observation_scores=True,
                )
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

        print(
            f"Multi-satellite grid search | case {case_id} | seed {args.seed} | "
            f"GPU {torch.cuda.get_device_name(0)} | "
            f"starting verified incumbent {saved_fitness:.12g}",
            flush=True,
        )
        while not interrupt_requested and evaluations < args.evaluations and (
            args.target_score is None or best_fitness > args.target_score
        ):
            epochs += 1
            evaluations_at_epoch_start = evaluations
            epoch_budget = min(
                args.evaluations - evaluations,
                max(256, args.batch_size),
            )
            single_budget = max(1, epoch_budget // 2)
            current_fitness = formation.fitness
            current_secondary = float(formation.observation_scores.sum())
            satellite_weights = formation.satellite_weights()
            satellite_count = min(
                formation.n_sat, max(8, formation.n_sat // 3)
            )
            satellites = rng.choice(
                formation.n_sat,
                size=satellite_count,
                replace=False,
                p=satellite_weights,
            )

            single_specs = []
            single_satellites = []
            for satellite in satellites:
                actions = make_coverage_guided_actions(
                    formation, int(satellite), mutation_map, rng
                )
                actions.extend(make_boundary_actions(
                    formation, int(satellite), mutation_map, rng
                ))
                remaining = single_budget - len(single_specs)
                if remaining <= 0:
                    break
                for state in actions[:remaining]:
                    single_specs.append(((int(satellite), state),))
                    single_satellites.append(int(satellite))
            singles = score_moves(single_specs)
            evaluations += len(single_specs)

            per_satellite = {}
            for satellite, result in zip(single_satellites, singles):
                per_satellite.setdefault(satellite, []).append(result)
            for satellite in per_satellite:
                per_satellite[satellite] = sorted(
                    per_satellite[satellite], key=_rank_key
                )[:2]

            best_single = min(singles, key=_rank_key) if singles else None
            chosen = (
                best_single
                if best_single is not None
                and best_single.fitness < current_fitness
                else None
            )
            compound_evaluations = []
            compound_budget = epoch_budget - len(single_specs)
            if chosen is None and compound_budget > 0:
                compound_specs = []
                active_satellites = [
                    int(satellite)
                    for satellite in satellites
                    if per_satellite.get(int(satellite))
                ]
                for arity in range(2, len(active_satellites) + 1):
                    for selected in combinations(active_satellites, arity):
                        move_sets = [
                            per_satellite[satellite] for satellite in selected
                        ]
                        for selected_moves in product(*move_sets):
                            if len(compound_specs) >= compound_budget:
                                break
                            compound_specs.append(
                                tuple(
                                    replacement
                                    for move in selected_moves
                                    for replacement in move.replacements
                                )
                            )
                        if len(compound_specs) >= compound_budget:
                            break
                    if len(compound_specs) >= compound_budget:
                        break
                compound_evaluations = score_moves(compound_specs)
                evaluations += len(compound_specs)
                improving_moves = [
                    item
                    for item in compound_evaluations
                    if item.fitness < current_fitness
                ]
                if improving_moves:
                    chosen = min(improving_moves, key=_rank_key)

            if chosen is None:
                chosen = _choose_annealing_move(
                    singles + compound_evaluations,
                    current_fitness,
                    current_secondary,
                    args.temperature,
                    rng,
                )
                if chosen is not None and chosen.fitness > current_fitness:
                    delta = chosen.fitness - current_fitness
                    if rng.random() >= np.exp(-delta / args.temperature):
                        chosen = None

            if chosen is None:
                stagnant_epochs += 1
            else:
                formation.commit(chosen)
                if formation.fitness < current_fitness or (
                    formation.fitness == current_fitness
                    and formation.observation_scores.sum() > current_secondary
                ):
                    stagnant_epochs = 0
                else:
                    stagnant_epochs += 1

                if (
                    formation.fitness < best_fitness
                    or (
                        formation.fitness == best_fitness
                        and formation.observation_scores.sum() > best_secondary
                    )
                ):
                    if formation.fitness < best_fitness:
                        best_candidate = formation.candidate
                        best_fitness = formation.fitness
                        best_secondary = float(
                            formation.observation_scores.sum()
                        )
                        save_best_checkpoint(
                            checkpoint_path,
                            case_id,
                            best_candidate,
                            best_fitness,
                            args.seed,
                            evaluations,
                            formation.unique_scores,
                            formation.cache_hits,
                        )
                        print(
                            f"evaluation {evaluations:,}: discrete best "
                            f"{best_fitness:.12g}",
                            flush=True,
                        )
                    else:
                        best_secondary = float(
                            formation.observation_scores.sum()
                        )

            if epochs % 10 == 0:
                elapsed = time.perf_counter() - search_started
                print(
                    f"progress {evaluations:,}/{args.evaluations}; "
                    f"best {best_fitness:.12g}; "
                    f"walker {formation.fitness:.12g}; "
                    f"temperature {args.temperature:g}; "
                    f"unique scores {formation.unique_scores:,}; "
                    f"cache hits {formation.cache_hits:,}; "
                    f"elapsed {elapsed:.1f}s",
                    flush=True,
                )

            if stagnant_epochs >= 25:
                args.temperature = min(0.02, args.temperature * 1.5)
                stagnant_epochs = 0
            if evaluations == evaluations_at_epoch_start:
                break

        interrupted = interrupt_requested
        if interrupted:
            print(
                "Interrupt received; verifying and saving the best candidate "
                "before exit.",
                flush=True,
            )
        search_elapsed = time.perf_counter() - search_started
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
    if args.output is None:
        output_path = Path("results/experiments") / (
            f"{case_id}_multisat_grid_seed{args.seed}.npz"
        )
    else:
        output_path = args.output
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite experiment output: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        case_id=case_id,
        x=best_candidate,
        fitness=cpu_fitness,
        algorithm="multisat-grid",
        seed=args.seed,
        iterations=evaluations,
        epochs=epochs,
        unique_scores=formation.unique_scores,
        cache_hits=formation.cache_hits,
        search_elapsed_seconds=search_elapsed,
        verification_elapsed_seconds=verification_elapsed,
        elapsed_seconds=time.perf_counter() - started,
    )
    print(
        f"CPU fitness: {cpu_fitness:.12g}; GPU/CPU difference: {difference:.3g}; "
        f"evaluations {evaluations:,}; unique scores {formation.unique_scores:,}; "
        f"cache hits {formation.cache_hits:,}; "
        f"search {search_elapsed:.2f}s; "
        f"CPU verification {verification_elapsed:.2f}s; "
        f"total {time.perf_counter() - started:.2f}s",
        flush=True,
    )
    print("Saved experiment:", output_path)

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
        with np.load(best_path, allow_pickle=False) as saved_best:
            persisted_fitness = float(saved_best["fitness"])
            persisted_candidate = np.asarray(saved_best["x"], dtype=np.float64)
        if np.array_equal(persisted_candidate, best_candidate):
            print(
                f"CPU-verified incumbent at {best_path}: "
                f"{persisted_fitness:.12g}"
            )
        else:
            print(
                f"Result not promoted; existing incumbent at {best_path} "
                f"remains {persisted_fitness:.12g}."
            )

    if checkpoint_path.exists():
        checkpoint_path.unlink()
    signal.signal(signal.SIGINT, previous_sigint_handler)
    if interrupted:
        print(
            f"Interrupted run saved CPU-verified best {cpu_fitness:.12g} "
            f"after {evaluations:,} evaluations.",
            flush=True,
        )


def main():
    parser = _make_parser()
    args = parser.parse_args()
    run_search(args)


if __name__ == "__main__":
    main()
