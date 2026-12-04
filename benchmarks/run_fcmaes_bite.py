"""Search a case segment from its shared best checkpoint with fcmaes BiteOpt.

This is a separate experimental optimizer. It scores candidates with the
shipped hard CPU evaluator and only saves candidates that pass the existing
strict observation bounds check.
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds

# Running this file directly puts only benchmarks/ on sys.path on Windows.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmarks.build_submission import save_candidate_progress
from src.evaluation.cases import make_reference_problem
from src.evaluation.constraints import (
    is_inside_observation_bounds,
    observation_position_maps,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("easy", "medium", "hard"), default="hard")
    parser.add_argument("--hard", action="store_true", help="select the hard case")
    parser.add_argument("--target-score", type=float, default=None)
    parser.add_argument("--iterations", type=int, default=5_000_000)
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--log-dir", type=Path, default=Path("results/logs"))
    return parser.parse_args(argv)


def run(args):
    if args.iterations <= 0:
        raise ValueError("iterations must be positive")

    case = "hard" if args.hard else args.case
    udp = make_reference_problem(case)
    n_sat = int(udp.n_sat)
    maps = observation_position_maps(udp.stms, udp.inflation_factor)
    lower, upper = (np.asarray(v, dtype=np.float64) for v in udp.get_bounds())
    best_path = Path("results/cases") / f"{case}_min_best.npz"
    if not best_path.is_file():
        raise FileNotFoundError(f"Missing shared best checkpoint: {best_path}")

    # Load heyoka first: fcmaes changes NumPy's print-format setting at import
    # time, which can prevent heyoka from loading in this project's NumPy 1.x.
    print_options = np.get_printoptions()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from fcmaes.optimizer import Bite_cpp
    np.set_printoptions(**print_options)

    args.log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    log_path = args.log_dir / f"{case}_fcmaes-bite_{stamp}.log"
    started = time.perf_counter()
    rng = np.random.default_rng(args.seed)

    def emit(log, message):
        print(message, flush=True)
        log.write(message + "\n")
        log.flush()

    with log_path.open("a", encoding="utf-8", buffering=1) as log:
        # Every main.py segment reloads the shared checkpoint. This lets later
        # algorithms and later BiteOpt segments build on the same global best.
        with np.load(best_path, allow_pickle=False) as saved:
            best_x = np.asarray(saved["x"], dtype=np.float64).copy()
            saved_f = float(saved["fitness"])
        best_f = float(udp.fitness(best_x.tolist())[0])
        if not np.isclose(saved_f, best_f, rtol=1e-8, atol=1e-10):
            raise RuntimeError("Shared best checkpoint disagrees with CPU evaluator")
        if not is_inside_observation_bounds(best_x, maps, n_sat):
            raise RuntimeError("Shared best checkpoint fails observation bounds")
        emit(log, f"fcmaes-bite; case={case}; start={best_f:.12g}; seed={args.seed}")
        evals = 0
        last_report = time.perf_counter()

        def objective(candidate):
            nonlocal evals, best_x, best_f, last_report
            x = np.asarray(candidate, dtype=np.float64)
            evals += 1
            # Keep the optimizer away from invalid regions. Such points are
            # never saved or treated as incumbents.
            if not np.isfinite(x).all() or not is_inside_observation_bounds(
                x, maps, n_sat
            ):
                fitness = 0.0
            else:
                fitness = float(udp.fitness(x.tolist())[0])
                if fitness < best_f:
                    verified = float(udp.fitness(x.tolist())[0])
                    if not np.isclose(fitness, verified, rtol=1e-8, atol=1e-10):
                        raise RuntimeError("Repeated CPU evaluation was inconsistent")
                    if verified < best_f:
                        save_candidate_progress(
                            case,
                            x,
                            verified,
                            algorithm="fcmaes-bite",
                            evaluations=evals,
                            seed=args.seed,
                        )
                        best_x, best_f = x.copy(), verified
                        emit(log, f"IMPROVEMENT score={best_f:.12g} evals={evals:,}")
            now = time.perf_counter()
            if now - last_report >= 15:
                emit(
                    log,
                    f"progress evals={evals:,}/{args.iterations:,} current={fitness:.9g} "
                    f"best={best_f:.12g} elapsed={now - started:.0f}s",
                )
                last_report = now
            return fitness

        optimizer = Bite_cpp(
            max_evaluations=args.iterations,
            guess=best_x,
            stop_fitness=(
                args.target_score if args.target_score is not None else -np.inf
            ),
        )
        candidate, reported_f, used = optimizer.minimize(
            objective,
            Bounds(lower, upper),
            guess=best_x,
            rg=rng,
        )
        candidate = np.asarray(candidate, dtype=np.float64)
        if is_inside_observation_bounds(candidate, maps, n_sat):
            candidate_f = float(udp.fitness(candidate.tolist())[0])
            if candidate_f < best_f:
                save_candidate_progress(
                    case,
                    candidate,
                    candidate_f,
                    algorithm="fcmaes-bite",
                    evaluations=evals,
                    seed=args.seed,
                )
                best_x, best_f = candidate.copy(), candidate_f
        emit(
            log,
            f"Evaluations: {used:,}; reported={reported_f:.12g}; "
            f"verified_best={best_f:.12g}; elapsed={time.perf_counter() - started:.1f}s",
        )
        return best_f


if __name__ == "__main__":
    args = parse_args()
    try:
        run(args)
    except KeyboardInterrupt:
        print("Stopped by user; the best verified checkpoint was preserved.", flush=True)
