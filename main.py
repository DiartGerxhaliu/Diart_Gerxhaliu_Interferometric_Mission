"""Run an ESA case optimizer and update its submission when the score improves."""

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from benchmarks.adaptive_scheduler import (
    load_state as load_auto_budget_state,
    record_segment as record_auto_segment,
    recommended_budget as recommended_auto_budget,
    save_state as save_auto_budget_state,
)
from benchmarks.build_submission import VERIFY_SUBMISSION, submission_record
from benchmarks.cma_es import default_population_size
from src.evaluation.cases import get_case


ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
CASE_RESULTS_DIR = RESULTS_DIR / "cases"
SUBMISSION_DIR = RESULTS_DIR / "submissions"
LOG_DIR = RESULTS_DIR / "logs"
ALGORITHMS = (
    "coordinate-search",
    "de",
    "genetic",
    "hybrid",
    "heuristic",
    "lp-grid",
    "multisat-grid",
)
DEFAULT_ALGORITHMS = {
    "easy": "coordinate-search",
    "medium": "de",
    "hard": "de",
}
SEARCH_CYCLES = {
    "easy": (
        "coordinate-search",
        "de",
        "genetic",
        "hybrid",
        "heuristic",
        "lp-grid",
        "multisat-grid",
    ),
    "medium": (
        "de",
        "coordinate-search",
        "genetic",
        "hybrid",
        "heuristic",
        "lp-grid",
        "multisat-grid",
    ),
    "hard": (
        "de",
        "coordinate-search",
        "genetic",
        "hybrid",
        "heuristic",
        "lp-grid",
        "multisat-grid",
    ),
}


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Search one ESA case continuously until Ctrl+C. Scores are minimized; "
            "each new feasible best updates that case's submission JSON."
        )
    )
    cases = parser.add_mutually_exclusive_group(required=True)
    cases.add_argument("--easy", dest="case", action="store_const", const="easy")
    cases.add_argument("--medium", dest="case", action="store_const", const="medium")
    cases.add_argument("--hard", dest="case", action="store_const", const="hard")
    parser.add_argument(
        "--algorithm",
        choices=("auto",) + ALGORITHMS,
        default="auto",
        help=(
            "auto rotates through all case algorithms each segment"
        ),
    )
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument(
        "--iterations",
        type=int,
        default=None,
        help=(
            "evaluation or LP-call limit per segment (overrides the algorithm's "
            "default; auto applies this limit to each algorithm segment)"
        ),
    )
    parser.add_argument(
        "--fixed-auto-budgets",
        action="store_true",
        help="keep the default per-algorithm budgets unchanged in auto mode",
    )
    parser.add_argument(
        "--shared-archive",
        action="store_true",
        help="share a diverse candidate archive across population-search segments",
    )
    parser.add_argument("--lp-limit", type=int, default=50_000)
    parser.add_argument("--lp-improvements", type=int, default=1)
    parser.add_argument("--lp-epsilon", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--target-score",
        type=float,
        default=None,
        help="remove the score cutoff after this score or lower is reached",
    )
    parser.add_argument(
        "--population-size",
        type=int,
        default=None,
        help=(
            "population size (hard DE defaults to 4096; the hybrid uses a "
            "dimension-scaled default; otherwise 256)"
        ),
    )
    parser.add_argument("--velocity-bound", type=float, default=10.0)
    parser.add_argument("--restart-after", type=int, default=100)
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.35,
        help="genetic selection temperature",
    )
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument(
        "--anneal-temperature",
        type=float,
        default=0.005,
        help="coordinate-search annealing temperature",
    )
    parser.add_argument(
        "--resume-rng",
        type=Path,
        default=None,
        help="use this RNG checkpoint instead of the selected case's default",
    )
    parser.add_argument("--rng-jump", type=int, default=0)
    return parser.parse_args()


def checkpoint_seed(path, fallback):
    if not path.is_file():
        return fallback
    with np.load(path, allow_pickle=False) as saved:
        if "seed" in saved.files:
            return int(saved["seed"])
    return fallback


def starting_search_score(case_id, algorithm):
    best_path = CASE_RESULTS_DIR / f"{case_id}_min_best.npz"
    with np.load(best_path, allow_pickle=False) as saved:
        starting_best = float(saved["fitness"])
    if algorithm == "coordinate-search":
        checkpoint_path = CASE_RESULTS_DIR / f"{case_id}_boundary_checkpoint.npz"
        if checkpoint_path.exists():
            with np.load(checkpoint_path, allow_pickle=False) as saved:
                if "incumbent_fitness" in saved.files:
                    starting_best = min(
                        starting_best, float(saved["incumbent_fitness"])
                    )
    return starting_best


def next_search_algorithm(case_id, current_algorithm):
    cycle = SEARCH_CYCLES[case_id]
    return cycle[(cycle.index(current_algorithm) + 1) % len(cycle)]


def glop_available():
    try:
        from ortools.linear_solver import pywraplp
    except ImportError:
        return False
    return pywraplp.Solver.CreateSolver("GLOP") is not None


def validate_auto_dependencies(args):
    if (
        args.algorithm == "auto"
        and "lp-grid" in SEARCH_CYCLES[args.case]
        and not glop_available()
    ):
        raise SystemExit(
            "Auto includes lp-grid, which requires GLOP from OR-Tools. "
            "Install it with: python -m pip install -r requirements-lp.txt"
        )


def build_search_command(
    args, algorithm=None, segment_number=1, budget_override=None
):
    selected_algorithm = algorithm or (
        DEFAULT_ALGORITHMS[args.case]
        if args.algorithm == "auto"
        else args.algorithm
    )
    if segment_number < 1:
        raise ValueError("segment-number must be positive.")
    coordinate_search = selected_algorithm == "coordinate-search"
    lp_grid_search = selected_algorithm == "lp-grid"
    multisat_grid_search = selected_algorithm == "multisat-grid"
    if args.rng_jump < 0:
        raise ValueError("rng-jump must be non-negative.")
    if args.iterations is not None and args.iterations <= 0:
        raise ValueError("iterations must be positive.")
    if (
        (coordinate_search or lp_grid_search or multisat_grid_search)
        and args.algorithm != "auto"
        and (args.resume_rng is not None or args.rng_jump)
    ):
        raise ValueError(
            "--resume-rng and --rng-jump apply only to population algorithms."
        )
    if lp_grid_search:
        if args.lp_improvements <= 0:
            raise ValueError("lp-improvements must be positive.")
        if args.lp_limit <= 0:
            raise ValueError("lp-limit must be positive.")
        if (
            not np.isfinite(args.lp_epsilon)
            or not 0 < args.lp_epsilon < 1 / (4 * get_case(args.case)["grid_size"])
        ):
            raise ValueError(
                "lp-epsilon must be positive and smaller than 1/(4*grid_size)."
            )
        budget = args.lp_limit
    elif multisat_grid_search:
        budget = 100_000
    elif args.algorithm == "auto":
        budget = 5_000_000
    else:
        budget = (
            10_000_000
            if coordinate_search
            or (args.case == "hard" and selected_algorithm == "de")
            else 2_000_000
        )
    if args.iterations is not None:
        budget = args.iterations
    if budget_override is not None:
        if budget_override <= 0:
            raise ValueError("budget override must be positive.")
        budget = budget_override
    if args.batch_size <= 0:
        raise ValueError("batch-size must be positive.")
    population_size = args.population_size
    if population_size is None:
        if args.case == "hard" and selected_algorithm == "de":
            population_size = 4096
        elif selected_algorithm == "hybrid":
            dimension = 6 * get_case(args.case)["n_sat"]
            population_size = default_population_size(dimension)
        else:
            population_size = 256

    if coordinate_search:
        checkpoint = CASE_RESULTS_DIR / f"{args.case}_boundary_checkpoint.npz"
        seed = args.seed
        if seed is None:
            seed = checkpoint_seed(checkpoint, 777)
        command = [
            sys.executable,
            "-u",
            "-m",
            "benchmarks.run_coordinate_search",
            "--case",
            args.case,
            "--evaluations",
            str(budget),
            "--batch-size",
            str(args.batch_size),
            "--seed",
            str(seed),
            "--target-score="
            + str(args.target_score if args.target_score is not None else -1e300),
            "--checkpoint-every",
            str(args.checkpoint_every),
            "--anneal-temperature",
            str(args.anneal_temperature),
            "--skip-cpu-verification",
        ]
    elif lp_grid_search:
        output_path = RESULTS_DIR / "experiments" / (
            f"{args.case}_lp_grid_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.npz"
        )
        command = [
            sys.executable,
            "-u",
            "-m",
            "benchmarks.run_lp_grid_search",
            "--case",
            args.case,
            "--lp-limit",
            str(budget),
            "--improvements",
            str(args.lp_improvements),
            "--epsilon",
            str(args.lp_epsilon),
            "--output",
            str(output_path),
            "--promote",
        ]
        if args.target_score is not None:
            command.append(f"--target-score={args.target_score}")
    elif multisat_grid_search:
        seed = (args.seed if args.seed is not None else 239817) + segment_number - 1
        output_path = RESULTS_DIR / "experiments" / (
            f"{args.case}_multisat_grid_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_"
            f"seed{seed}.npz"
        )
        command = [
            sys.executable,
            "-u",
            "-m",
            "benchmarks.run_grid_pair_search",
            "--case",
            args.case,
            "--evaluations",
            str(budget),
            "--batch-size",
            str(args.batch_size),
            "--seed",
            str(seed),
            "--output",
            str(output_path),
            "--promote",
        ]
        if args.target_score is not None:
            command.append(f"--target-score={args.target_score}")
    else:
        default_rng = CASE_RESULTS_DIR / f"{args.case}_optimizer_rng.npz"
        resume_rng = args.resume_rng
        if resume_rng is not None:
            resume_rng = resume_rng.expanduser()
            if not resume_rng.is_absolute():
                resume_rng = (Path.cwd() / resume_rng).resolve()
            if not resume_rng.is_file():
                raise FileNotFoundError(f"RNG checkpoint not found: {resume_rng}")
        else:
            resume_rng = default_rng
        seed = args.seed
        if seed is None:
            seed = checkpoint_seed(resume_rng, 43)
        elif resume_rng == default_rng and resume_rng.is_file():
            saved_seed = checkpoint_seed(resume_rng, seed)
            if saved_seed != seed:
                resume_rng = None
        command = [
            sys.executable,
            "-u",
            "-m",
            "benchmarks.run_optimization",
            "--case",
            args.case,
            "--iterations",
            str(budget),
            "--batch-size",
            str(args.batch_size),
            "--population-size",
            str(population_size),
            "--algorithm",
            selected_algorithm,
            "--seed",
            str(seed),
            "--velocity-bound",
            str(args.velocity_bound),
            "--restart-after",
            str(args.restart_after),
            "--temperature",
            str(args.temperature),
            "--skip-cpu-verification",
        ]
        if resume_rng is not None and resume_rng.is_file():
            command.extend(["--resume-rng", str(resume_rng)])
        if args.target_score is not None:
            command.append(f"--target-score={args.target_score}")
        if args.rng_jump:
            if args.rng_jump < 0:
                raise ValueError("rng-jump must be non-negative.")
            command.extend(["--rng-jump", str(args.rng_jump)])
        if getattr(args, "shared_archive", False):
            command.extend(
                [
                    "--shared-archive",
                    str(
                        CASE_RESULTS_DIR
                        / f"{args.case}_shared_elite_archive.npz"
                    ),
                ]
            )

    return command


def command_budget(command, algorithm):
    option = {
        "coordinate-search": "--evaluations",
        "lp-grid": "--lp-limit",
        "multisat-grid": "--evaluations",
    }.get(algorithm, "--iterations")
    return int(command[command.index(option) + 1])


def evaluations_from_log(log_path, algorithm, fallback):
    text = log_path.read_text(encoding="utf-8", errors="replace")
    if algorithm == "lp-grid":
        matches = re.findall(r"LP calls ([0-9,]+)", text)
    elif algorithm == "multisat-grid":
        matches = re.findall(r"evaluations ([0-9,]+)", text)
    elif algorithm == "coordinate-search":
        matches = re.findall(r"progress ([0-9,]+)/[0-9,]+", text)
    else:
        matches = re.findall(r"^Evaluations: ([0-9,]+)$", text, re.MULTILINE)
    if not matches:
        return fallback
    return max(int(value.replace(",", "")) for value in matches)


def run_search_and_log(command, case_id, algorithm, segment_number):
    starting_best = starting_search_score(case_id, algorithm)

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    started = datetime.now().astimezone()
    log_path = LOG_DIR / (
        f"{case_id}_{algorithm}_segment{segment_number:04d}_"
        f"{started.strftime('%Y%m%d_%H%M%S_%f')}.log"
    )
    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"Started: {started.isoformat(timespec='seconds')}\n")
        log.write(
            f"Segment: {segment_number}; case: {case_id}; algorithm: {algorithm}\n"
        )
        log.write(
            f"Starting best candidate/checkpoint: {starting_best:.12g}\n\n"
        )
        print(f"Run log: {log_path}", flush=True)

        process = subprocess.Popen(
            command,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        process_started = time.perf_counter()
        if process.stdout is None:
            raise RuntimeError("Could not capture optimizer output.")
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
                if line.startswith("evaluation ") and ": best " in line:
                    write_candidate_submission(case_id)
        except KeyboardInterrupt:
            log.write("\nInterrupted by user before this segment completed.\n")
            log.flush()
            try:
                timeout = 60 if algorithm in ("lp-grid", "multisat-grid") else 10
                process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                if algorithm == "multisat-grid":
                    log.write(
                        "Grid search did not finish its interrupt-save within "
                        "60 seconds; any atomic best-checkpoint remains on disk.\n"
                    )
                    log.flush()
                process.terminate()
                process.wait()
            raise
        return_code = process.wait()
        if return_code != 0:
            log.write(f"\nSearch exited with code {return_code}.\n")
            raise subprocess.CalledProcessError(return_code, command)

        best_path = CASE_RESULTS_DIR / f"{case_id}_min_best.npz"
        with np.load(best_path, allow_pickle=False) as saved:
            run_best = float(saved["fitness"])
        improved = run_best < starting_best
        elapsed_seconds = time.perf_counter() - process_started
        evaluations = evaluations_from_log(
            log_path, algorithm, command_budget(command, algorithm)
        )
        summary = (
            f"\nRun-local best (including starting candidate): {run_best:.12g}\n"
            f"Improved saved best this run: {'yes' if improved else 'no'}\n"
            f"Segment evaluations/calls: {evaluations:,}; "
            f"elapsed: {elapsed_seconds:.2f}s; "
            f"seconds/evaluation: "
            f"{elapsed_seconds / max(1, evaluations):.6g}\n"
        )
        print(summary, end="", flush=True)
        log.write(summary)

    print(f"Full run log saved to: {log_path}", flush=True)
    return {
        "improved": improved,
        "score_before": starting_best,
        "score_after": run_best,
        "evaluations": evaluations,
        "elapsed_seconds": elapsed_seconds,
    }


def write_submission_if_better(case_id):
    candidate_path = CASE_RESULTS_DIR / f"{case_id}_min_best.npz"
    submission_path = SUBMISSION_DIR / f"{case_id}_min_submission.json"
    with tempfile.TemporaryDirectory(prefix="esa_submission_verification_") as folder:
        verified_path = Path(folder) / "verified.npz"
        subprocess.run(
            [
                sys.executable,
                "-c",
                VERIFY_SUBMISSION,
                case_id,
                str(candidate_path),
                str(submission_path),
                str(verified_path),
            ],
            cwd=ROOT,
            check=True,
        )
        with np.load(verified_path, allow_pickle=False) as verified:
            candidate_feasible = bool(verified["candidate_feasible"])
            cpu_fitness = float(verified["candidate_fitness"])
            previous_present = bool(verified["previous_present"])
            previous_feasible = bool(verified["previous_feasible"])
            previous_fitness = float(verified["previous_fitness"])

    if not candidate_feasible:
        print(
            "Submission not updated: the candidate is not feasible at every "
            "observation."
        )
        return
    if previous_present and previous_feasible and cpu_fitness >= previous_fitness:
        print(
            f"Submission unchanged: {cpu_fitness:.12g} is not better than "
            f"{previous_fitness:.12g}."
        )
        return

    with np.load(candidate_path, allow_pickle=False) as saved:
        candidate = np.asarray(saved["x"], dtype=np.float64)
    record = submission_record(case_id, candidate, cpu_fitness)
    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    temporary_path = submission_path.with_name(submission_path.name + ".tmp")
    try:
        with temporary_path.open("w", encoding="utf-8") as output:
            json.dump([record], output, indent=6)
            output.write("\n")
        temporary_path.replace(submission_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    print(f"Updated {submission_path} with CPU-verified score {cpu_fitness:.12g}.")


def write_candidate_submission(case_id):
    candidate_path = CASE_RESULTS_DIR / f"{case_id}_min_best.npz"
    with np.load(candidate_path, allow_pickle=False) as saved:
        candidate = np.asarray(saved["x"], dtype=np.float64)
        fitness = float(saved["fitness"])
    if candidate.ndim != 1 or not np.isfinite(candidate).all():
        raise ValueError(f"Invalid candidate vector in {candidate_path}.")

    record = submission_record(case_id, candidate, fitness)
    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    submission_path = SUBMISSION_DIR / f"{case_id}_min_submission.json"
    temporary_path = submission_path.with_name(submission_path.name + ".tmp")
    try:
        with temporary_path.open("w", encoding="utf-8") as output:
            json.dump([record], output, indent=6)
            output.write("\n")
        temporary_path.replace(submission_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    print(f"Submission updated with new best candidate score {fitness:.12g}.")


def main():
    args = parse_args()
    validate_auto_dependencies(args)
    if args.target_score is not None:
        best_path = CASE_RESULTS_DIR / f"{args.case}_min_best.npz"
        with np.load(best_path, allow_pickle=False) as saved:
            if float(saved["fitness"]) <= args.target_score:
                print(
                    "Target already reached; continuing without a score cutoff.",
                    flush=True,
                )
                args.target_score = None

    segment_number = 0
    active_algorithm = (
        DEFAULT_ALGORITHMS[args.case]
        if args.algorithm == "auto"
        else args.algorithm
    )
    adaptive_budgets = (
        args.algorithm == "auto"
        and args.iterations is None
        and not args.fixed_auto_budgets
    )
    auto_budget_state = None
    base_budgets = {}
    budget_state_path = CASE_RESULTS_DIR / f"{args.case}_auto_budget_state.json"
    if adaptive_budgets:
        for algorithm in SEARCH_CYCLES[args.case]:
            base_command = build_search_command(args, algorithm, segment_number=1)
            base_budgets[algorithm] = command_budget(base_command, algorithm)
        auto_budget_state = load_auto_budget_state(
            budget_state_path, args.case, LOG_DIR, base_budgets
        )
    print(
        f"Running {active_algorithm} for {args.case}"
        f"{' once' if args.algorithm == 'lp-grid' else ' continuously'}"
        f"{' with automatic algorithm switching' if args.algorithm == 'auto' else ''}. "
        "Press Ctrl+C to stop.",
        flush=True,
    )
    try:
        while True:
            segment_number += 1
            budget_override = None
            if adaptive_budgets:
                budget_override = recommended_auto_budget(
                    auto_budget_state,
                    active_algorithm,
                    base_budgets[active_algorithm],
                )
            command = build_search_command(
                args,
                active_algorithm,
                segment_number=segment_number,
                budget_override=budget_override,
            )
            if adaptive_budgets:
                print(
                    f"Adaptive segment budget: {budget_override:,} "
                    f"(default {base_budgets[active_algorithm]:,}).",
                    flush=True,
                )
            print(
                f"\nStarting segment {segment_number} with {active_algorithm}.",
                flush=True,
            )
            segment_result = run_search_and_log(
                command, args.case, active_algorithm, segment_number
            )
            if adaptive_budgets:
                run_metrics = record_auto_segment(
                    auto_budget_state,
                    active_algorithm,
                    base_budget=base_budgets[active_algorithm],
                    budget=budget_override,
                    improved=segment_result["improved"],
                    score_before=segment_result["score_before"],
                    score_after=segment_result["score_after"],
                    evaluations=segment_result["evaluations"],
                    elapsed_seconds=segment_result["elapsed_seconds"],
                )
                save_auto_budget_state(budget_state_path, auto_budget_state)
                throughput = (
                    run_metrics["evaluations"]
                    / max(run_metrics["elapsed_seconds"], 1e-12)
                )
                print(
                    f"Next {active_algorithm} budget: "
                    f"{run_metrics['next_budget']:,}; stagnant segments: "
                    f"{run_metrics['consecutive_stagnant']}; "
                    f"score gain: {run_metrics['score_gain']:.6g}; "
                    f"throughput: {throughput:.2f} evaluations/s.",
                    flush=True,
                )
            write_submission_if_better(args.case)
            if args.algorithm == "lp-grid":
                break
            if args.algorithm == "auto":
                next_algorithm = next_search_algorithm(
                    args.case, active_algorithm
                )
                print(
                    f"Segment complete; switching from {active_algorithm} "
                    f"to {next_algorithm}. Auto switches after each algorithm "
                    "completes its segment, regardless of improvement.",
                    flush=True,
                )
                active_algorithm = next_algorithm
            if args.target_score is not None:
                with np.load(
                    CASE_RESULTS_DIR / f"{args.case}_min_best.npz",
                    allow_pickle=False,
                ) as saved:
                    if float(saved["fitness"]) <= args.target_score:
                        print(
                            "Target reached; continuing without a score cutoff.",
                            flush=True,
                        )
                        args.target_score = None
    except KeyboardInterrupt:
        print(
            "\nStopped by Ctrl+C. Completed segments and their verified "
            "submissions are saved.",
            flush=True,
        )
        candidate_path = CASE_RESULTS_DIR / f"{args.case}_min_best.npz"
        with np.load(candidate_path, allow_pickle=False) as saved:
            candidate = np.asarray(saved["x"], dtype=np.float64)
        write_submission_if_better(args.case)


if __name__ == "__main__":
    main()
