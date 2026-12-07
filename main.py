"""Run an ESA case optimizer and update its submission when the score improves."""

import argparse
import importlib.util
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
    recovery_configuration as auto_recovery_configuration,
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
    "balanced-genetic",
    "satellite-grid-sweep",
    "hybrid",
    "heuristic",
    "lp-grid",
    "multisat-grid",
    "alns",
    "autonomous-hybrid",
    "cell-basin",
    "fcmaes-bite",
    "satellite-state-search",
    "trajectory-pair-search",
    "constructive-greedy",
    "incumbent-trajectory-sweep",
    "medium-bottleneck-exchange",
)
DEFAULT_ALGORITHMS = {
    "easy": "coordinate-search",
    "medium": "de",
    "hard": "incumbent-trajectory-sweep",
}
SEARCH_CYCLES = {
    "easy": (
        "coordinate-search",
        "de",
        "genetic",
        "balanced-genetic",
        "satellite-grid-sweep",
        "heuristic",
        "lp-grid",
        "multisat-grid",
    ),
    "medium": (
        "de",
        "coordinate-search",
        "genetic",
        "balanced-genetic",
        "satellite-grid-sweep",
        "heuristic",
        "lp-grid",
        "multisat-grid",
        "satellite-state-search",
        "trajectory-pair-search",
    ),
    "hard": (
        "incumbent-trajectory-sweep",
        "de",
        "coordinate-search",
        "genetic",
        "balanced-genetic",
        "satellite-grid-sweep",
        "heuristic",
        "lp-grid",
        "multisat-grid",
        "satellite-state-search",
        "trajectory-pair-search",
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
            "auto rotates through the configured case algorithms each segment"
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
        "--recovery-stage-cycles",
        type=int,
        default=3,
        help="stagnant complete auto cycles per recovery stage",
    )
    parser.add_argument(
        "--shared-archive",
        action="store_true",
        help="share a diverse candidate archive across population-search segments",
    )
    parser.add_argument("--lp-limit", type=int, default=50_000)
    parser.add_argument("--lp-improvements", type=int, default=1)
    parser.add_argument("--lp-epsilon", type=float, default=1e-5)
    parser.add_argument("--multisat-beam-width", type=int, default=16)
    parser.add_argument("--multisat-candidate-limit", type=int, default=6)
    parser.add_argument("--multisat-compound-limit", type=int, default=1024)
    parser.add_argument("--multisat-max-move-arity", type=int, default=3)
    parser.add_argument(
        "--multisat-lp-candidates-per-satellite", type=int, default=1
    )
    parser.add_argument(
        "--trajectory-candidates",
        type=int,
        default=50_000,
        help="grid-pair trajectories to test per satellite for incumbent sweeps",
    )
    parser.add_argument(
        "--pair-pool-size",
        type=int,
        default=32,
        help="single-satellite alternatives retained for coordinated pair sweeps",
    )
    parser.add_argument(
        "--triple-samples",
        type=int,
        default=1_000,
        help="three-satellite blocks sampled after pair search stalls",
    )
    parser.add_argument(
        "--triple-alternatives",
        type=int,
        default=12,
        help="replacement trajectories tested per satellite in each triple",
    )
    parser.add_argument(
        "--quadruple-samples",
        type=int,
        default=1_000,
        help="four-satellite blocks sampled after triple search stalls",
    )
    parser.add_argument(
        "--quadruple-alternatives",
        type=int,
        default=6,
        help="replacement trajectories tested per satellite in each quadruple",
    )
    parser.add_argument("--k-exchange-trajectories", type=int, default=20_000)
    parser.add_argument("--k-exchange-pool-size", type=int, default=32)
    parser.add_argument("--k-exchange-minimum-block", type=int, default=1)
    parser.add_argument("--k-exchange-maximum-block", type=int, default=40)
    parser.add_argument("--k-exchange-stagnation-evals", type=int, default=500_000)
    parser.add_argument("--constructive-build-candidates", type=int, default=512)
    parser.add_argument("--constructive-local-candidates", type=int, default=512)
    parser.add_argument("--constructive-local-passes", type=int, default=4)
    parser.add_argument("--constructive-beam-width", type=int, default=4)
    parser.add_argument("--constructive-children-per-parent", type=int, default=2)
    parser.add_argument("--alns-candidate-count", type=int, default=512)
    parser.add_argument("--alns-alternatives-per-satellite", type=int, default=12)
    parser.add_argument("--alns-greedy-fraction", type=float, default=0.6)
    parser.add_argument("--alns-minimum-destroy-size", type=int, default=3)
    parser.add_argument("--alns-maximum-destroy-size", type=int, default=16)
    parser.add_argument("--alns-initial-temperature", type=float, default=None)
    parser.add_argument("--alns-cooling-rate", type=float, default=0.995)
    parser.add_argument("--alns-stagnation-threshold", type=int, default=50)
    parser.add_argument("--alns-elite-archive-size", type=int, default=12)
    parser.add_argument("--alns-checkpoint-every", type=int, default=25)
    parser.add_argument("--alns-lp-candidates-per-satellite", type=int, default=1)
    parser.add_argument("--alns-resume", type=Path, default=None)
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
    parser.add_argument(
        "--balanced-weight",
        type=float,
        default=0.25,
        help="balanced-genetic only: weight mean observation quality during population selection",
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
    if current_algorithm not in cycle:
        return cycle[0]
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
    if args.algorithm == "fcmaes-bite" and importlib.util.find_spec("fcmaes") is None:
        raise SystemExit(
            "fcmaes-bite requires fcmaes. Install it with: "
            "python -m pip install -r requirements-fcmaes.txt"
        )


def build_search_command(
    args,
    algorithm=None,
    segment_number=1,
    budget_override=None,
    recovery_stage=0,
    recovery_strategy=None,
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
    greedy_de_search = selected_algorithm == "autonomous-hybrid"
    balanced_genetic_search = selected_algorithm == "balanced-genetic"
    satellite_grid_search = selected_algorithm == "satellite-grid-sweep"
    cell_basin_search = selected_algorithm == "cell-basin"
    alns_search = selected_algorithm == "alns"
    fcmaes_bite_search = selected_algorithm == "fcmaes-bite"
    satellite_state_search = selected_algorithm == "satellite-state-search"
    trajectory_pair_search = selected_algorithm == "trajectory-pair-search"
    constructive_greedy_search = selected_algorithm == "constructive-greedy"
    incumbent_trajectory_sweep = (
        selected_algorithm == "incumbent-trajectory-sweep"
    )
    medium_bottleneck_exchange = (
        selected_algorithm == "medium-bottleneck-exchange"
    )
    if medium_bottleneck_exchange and args.case != "medium":
        raise ValueError("medium-bottleneck-exchange only supports --medium.")
    if args.rng_jump < 0:
        raise ValueError("rng-jump must be non-negative.")
    if args.iterations is not None and args.iterations <= 0:
        raise ValueError("iterations must be positive.")
    if (
        (
            coordinate_search
            or lp_grid_search
            or multisat_grid_search
            or alns_search
            or greedy_de_search
            or cell_basin_search
            or constructive_greedy_search
            or incumbent_trajectory_sweep
            or medium_bottleneck_exchange
        )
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
    elif alns_search or greedy_de_search or cell_basin_search:
        budget = 100_000
    elif fcmaes_bite_search:
        budget = 5_000_000
    elif satellite_state_search or trajectory_pair_search:
        budget = 5_000_000
    elif constructive_greedy_search:
        budget = 5_000_000
    elif incumbent_trajectory_sweep:
        budget = 5_000_000
    elif medium_bottleneck_exchange:
        budget = 5_000_000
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
        elif args.case == "hard" and balanced_genetic_search:
            population_size = 8192
        elif selected_algorithm == "hybrid":
            dimension = 6 * get_case(args.case)["n_sat"]
            population_size = default_population_size(dimension)
        else:
            population_size = 256

    if medium_bottleneck_exchange:
        seed = (args.seed if args.seed is not None else 20261285) + segment_number - 1
        command = [
            sys.executable,
            "-u",
            "-m",
            "benchmarks.run_medium_bottleneck_exchange",
            "--case",
            "medium",
            "--evaluations",
            str(budget),
            "--batch-size",
            str(min(512, args.batch_size)),
            "--trajectory-candidates",
            str(args.k_exchange_trajectories),
            "--pool-size",
            str(args.k_exchange_pool_size),
            "--minimum-block",
            str(args.k_exchange_minimum_block),
            "--maximum-block",
            str(args.k_exchange_maximum_block),
            "--stagnation-evals",
            str(args.k_exchange_stagnation_evals),
            "--seed",
            str(seed),
            "--target-score",
            str(args.target_score if args.target_score is not None else -1e9),
        ]
    elif incumbent_trajectory_sweep:
        seed = (args.seed if args.seed is not None else 20261230) + segment_number - 1
        command = [
            sys.executable,
            "-u",
            "-m",
            "benchmarks.run_incumbent_trajectory_sweep",
            "--case",
            args.case,
            "--evaluations",
            str(budget),
            "--trajectory-candidates",
            str(args.trajectory_candidates),
            "--pair-pool-size",
            str(args.pair_pool_size),
            "--triple-samples",
            str(args.triple_samples),
            "--triple-alternatives",
            str(args.triple_alternatives),
            "--quadruple-samples",
            str(args.quadruple_samples),
            "--quadruple-alternatives",
            str(args.quadruple_alternatives),
            "--batch-size",
            str(min(1024, args.batch_size)),
            "--seed",
            str(seed),
            "--target-score",
            str(args.target_score if args.target_score is not None else -1e9),
        ]
    elif constructive_greedy_search:
        seed = (args.seed if args.seed is not None else 20261209) + segment_number - 1
        command = [
            sys.executable,
            "-u",
            "-m",
            "benchmarks.run_constructive_search",
            "--case",
            args.case,
            "--evaluations",
            str(budget),
            "--build-candidates",
            str(args.constructive_build_candidates),
            "--local-candidates",
            str(args.constructive_local_candidates),
            "--local-passes",
            str(args.constructive_local_passes),
            "--beam-width",
            str(args.constructive_beam_width),
            "--children-per-parent",
            str(args.constructive_children_per_parent),
            "--seed",
            str(seed),
            "--target-score",
            str(args.target_score if args.target_score is not None else -1e9),
        ]
    elif satellite_state_search:
        command = [
            sys.executable,
            "-u",
            "-m",
            "benchmarks.run_satellite_state_search",
            "--case",
            args.case,
            "--evaluations",
            str(budget),
            "--trials-per-satellite",
            "8192",
            "--batch-size",
            str(min(1024, args.batch_size)),
            "--seed",
            str((args.seed if args.seed is not None else 20261217) + segment_number - 1),
            "--target-score",
            str(args.target_score if args.target_score is not None else -1e9),
        ]
        if segment_number > 1:
            command.append("--resume")
    elif trajectory_pair_search:
        command = [
            sys.executable,
            "-u",
            "-m",
            "benchmarks.run_trajectory_pair_search",
            "--case",
            args.case,
            "--evaluations",
            str(budget),
            "--samples-per-satellite",
            "4096",
            "--top-k",
            "16",
            "--move-arity",
            "2",
            "--batch-size",
            str(min(1024, args.batch_size)),
            "--seed",
            str((args.seed if args.seed is not None else 20261219) + segment_number - 1),
            "--target-score",
            str(args.target_score if args.target_score is not None else -1e9),
        ]
    elif fcmaes_bite_search:
        seed = args.seed if args.seed is not None else 20261213
        seed += segment_number - 1
        command = [
            sys.executable,
            "-u",
            "-m",
            "benchmarks.run_fcmaes_bite",
            "--case",
            args.case,
            "--iterations",
            str(budget),
            "--seed",
            str(seed),
        ]
        if args.target_score is not None:
            command.extend(["--target-score", str(args.target_score)])
    elif coordinate_search:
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
            str(
                args.anneal_temperature
                * (1.0 + 0.15 * recovery_stage)
            ),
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
            str(
                args.lp_epsilon
                / {"wide": 1, "basin": 2, "satellite": 4}.get(
                    recovery_strategy, 1
                )
            ),
            "--output",
            str(output_path),
            "--promote",
        ]
        if args.target_score is not None:
            command.append(f"--target-score={args.target_score}")
    elif multisat_grid_search:
        strategy_offset = {
            "wide": 101,
            "basin": 211,
            "satellite": 307,
        }.get(recovery_strategy, 0)
        seed = (
            (args.seed if args.seed is not None else 239817)
            + segment_number
            - 1
            + recovery_stage * 1009
            + strategy_offset
        )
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
            "--beam-width",
            str(args.multisat_beam_width),
            "--candidate-limit",
            str(args.multisat_candidate_limit),
            "--compound-limit",
            str(args.multisat_compound_limit),
            "--max-move-arity",
            str(args.multisat_max_move_arity),
            "--lp-candidates-per-satellite",
            str(args.multisat_lp_candidates_per_satellite),
        ]
        if args.target_score is not None:
            command.append(f"--target-score={args.target_score}")
    elif greedy_de_search:
        command = [sys.executable, "-u", "-m", "benchmarks.run_greedy_de", "--case", args.case, "--seed", str(args.seed if args.seed is not None else 239817)]
    elif cell_basin_search:
        command = [
            sys.executable,
            "-u",
            "-m",
            "benchmarks.run_cell_basin",
            "--case",
            args.case,
            "--evaluations",
            str(budget),
            "--batch-size",
            str(min(512, max(1, args.batch_size))),
            "--seed",
            str(args.seed if args.seed is not None else 239817),
            "--checkpoint-every",
            str(max(1_000, args.checkpoint_every)),
            "--stagnation-evaluations",
            "500000",
        ]
        if args.target_score is not None:
            command.append(f"--target-score={args.target_score}")
        if segment_number > 1:
            command.append("--resume")
    elif satellite_grid_search:
        command = [
            sys.executable,
            "-u",
            "-m",
            "benchmarks.run_satellite_grid_sweep",
            "--case",
            args.case,
            "--evaluations",
            str(budget),
            "--batch-size",
            str(args.batch_size),
            "--seed",
            str(args.seed if args.seed is not None else 239817),
            "--target-score",
            str(args.target_score if args.target_score is not None else -1.6),
            "--resume",
        ]
    elif alns_search:
        resume_path = getattr(args, "alns_resume", None)
        if resume_path is not None and args.iterations is None:
            from benchmarks.alns_search import read_checkpoint

            _, saved_metadata = read_checkpoint(resume_path)
            budget = int(saved_metadata["evaluation_budget"])
        command = [
            sys.executable,
            "-u",
            "-m",
            "benchmarks.run_alns",
            "--case",
            args.case,
            "--evaluations",
            str(budget),
            "--batch-size",
            str(args.batch_size),
            "--candidate-count",
            str(getattr(args, "alns_candidate_count", 512)),
            "--alternatives-per-satellite",
            str(getattr(args, "alns_alternatives_per_satellite", 12)),
            "--greedy-fraction",
            str(getattr(args, "alns_greedy_fraction", 0.6)),
            "--minimum-destroy-size",
            str(getattr(args, "alns_minimum_destroy_size", 3)),
            "--maximum-destroy-size",
            str(getattr(args, "alns_maximum_destroy_size", 16)),
            "--cooling-rate",
            str(getattr(args, "alns_cooling_rate", 0.995)),
            "--stagnation-threshold",
            str(getattr(args, "alns_stagnation_threshold", 50)),
            "--elite-archive-size",
            str(getattr(args, "alns_elite_archive_size", 12)),
            "--checkpoint-every",
            str(getattr(args, "alns_checkpoint_every", 25)),
            "--lp-candidates-per-satellite",
            str(getattr(args, "alns_lp_candidates_per_satellite", 1)),
            "--promote",
        ]
        if args.alns_initial_temperature is not None:
            command.extend(
                ["--initial-temperature", str(args.alns_initial_temperature)]
            )
        if args.seed is not None and resume_path is None:
            command.extend(["--seed", str(args.seed)])
        if resume_path is not None:
            command.extend(["--resume", str(resume_path)])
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
            "genetic" if balanced_genetic_search else selected_algorithm,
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
        if balanced_genetic_search:
            if not 0.0 <= args.balanced_weight < 1.0:
                raise ValueError("balanced-weight must be in [0, 1).")
            command.extend(["--balanced-weight", str(args.balanced_weight)])
        if recovery_stage:
            command.extend(
                [
                    "--recovery-stage",
                    str(recovery_stage),
                    "--recovery-strategy",
                    recovery_strategy or "wide",
                ]
            )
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
        "alns": "--evaluations",
        "autonomous-hybrid": "--evaluations",
        "cell-basin": "--evaluations",
        "satellite-grid-sweep": "--evaluations",
        "satellite-state-search": "--evaluations",
        "trajectory-pair-search": "--evaluations",
        "constructive-greedy": "--evaluations",
        "incumbent-trajectory-sweep": "--evaluations",
        "medium-bottleneck-exchange": "--evaluations",
    }.get(algorithm, "--iterations")
    return int(command[command.index(option) + 1])


def evaluations_from_log(log_path, algorithm, fallback):
    text = log_path.read_text(encoding="utf-8", errors="replace")
    if algorithm == "lp-grid":
        matches = re.findall(r"LP calls ([0-9,]+)", text)
    elif algorithm == "multisat-grid":
        matches = re.findall(r"evaluations ([0-9,]+)", text)
    elif algorithm == "alns":
        matches = re.findall(
            r"(?:([0-9,]+)/[0-9,]+|ALNS complete:.*?([0-9,]+)) "
            r"unique full-objective evaluations",
            text,
        )
    elif algorithm == "cell-basin":
        matches = re.findall(
            r"(?:progress |complete; exact evaluations=)([0-9,]+)",
            text,
        )
    elif algorithm == "satellite-grid-sweep":
        matches = re.findall(
            r"(?:progress evals=|segment complete; evaluations=)([0-9,]+)",
            text,
        )
    elif algorithm == "satellite-state-search":
        matches = re.findall(r"segment complete; evals=([0-9,]+)", text)
    elif algorithm == "trajectory-pair-search":
        matches = re.findall(r"(?:evals=|evals: )([0-9,]+)", text)
    elif algorithm == "constructive-greedy":
        matches = re.findall(r"segment complete; constructions=[0-9,]+; evals=([0-9,]+)", text)
    elif algorithm == "incumbent-trajectory-sweep":
        matches = re.findall(r"segment complete; sweeps=[0-9,]+; evals=([0-9,]+)", text)
    elif algorithm == "coordinate-search":
        matches = re.findall(r"progress ([0-9,]+)/[0-9,]+", text)
    else:
        matches = re.findall(r"^Evaluations: ([0-9,]+)$", text, re.MULTILINE)
    if not matches:
        return fallback
    if matches and isinstance(matches[0], tuple):
        values = (value for match in matches for value in match if value)
    else:
        values = iter(matches)
    return max(int(value.replace(",", "")) for value in values)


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
                timeout = (
                    60
                    if algorithm in ("lp-grid", "multisat-grid", "alns")
                    else 10
                )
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
    auto_mode = args.algorithm == "auto"
    adaptive_budgets = (
        auto_mode
        and args.iterations is None
        and not args.fixed_auto_budgets
    )
    auto_budget_state = None
    base_budgets = {}
    budget_state_path = CASE_RESULTS_DIR / f"{args.case}_auto_budget_state.json"
    if auto_mode:
        if args.recovery_stage_cycles <= 0:
            raise SystemExit("--recovery-stage-cycles must be positive.")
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
            recovery_stage, recovery_strategy = (0, None)
            if auto_mode:
                recovery_stage, recovery_strategy = auto_recovery_configuration(
                    auto_budget_state, args.recovery_stage_cycles
                )
            command = build_search_command(
                args,
                active_algorithm,
                segment_number=segment_number,
                budget_override=budget_override,
                recovery_stage=recovery_stage,
                recovery_strategy=recovery_strategy,
            )
            if recovery_stage:
                print(
                    f"Global recovery stage {recovery_stage}: "
                    f"{recovery_strategy} diversification "
                    f"after {auto_budget_state['global_stagnant_cycles']} "
                    "stagnant complete cycles.",
                    flush=True,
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
            if auto_mode:
                run_metrics = record_auto_segment(
                    auto_budget_state,
                    active_algorithm,
                    base_budget=base_budgets[active_algorithm],
                    budget=budget_override or base_budgets[active_algorithm],
                    improved=segment_result["improved"],
                    score_before=segment_result["score_before"],
                    score_after=segment_result["score_after"],
                    evaluations=segment_result["evaluations"],
                    elapsed_seconds=segment_result["elapsed_seconds"],
                    cycle_algorithms=SEARCH_CYCLES[args.case],
                    recovery_stage_interval=args.recovery_stage_cycles,
                    recovery_stage=recovery_stage,
                    recovery_strategy=recovery_strategy,
                )
                save_auto_budget_state(budget_state_path, auto_budget_state)
                throughput = (
                    run_metrics["evaluations"]
                    / max(run_metrics["elapsed_seconds"], 1e-12)
                )
                if run_metrics["global_cycle"] and run_metrics["global_cycle"]["completed"]:
                    cycle_result = run_metrics["global_cycle"]
                    print(
                        f"Global cycle {cycle_result['cycle']} complete; "
                        f"stagnant cycles: "
                        f"{cycle_result['global_stagnant_cycles']}; "
                        f"next recovery stage: {cycle_result['recovery_stage']}.",
                        flush=True,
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
