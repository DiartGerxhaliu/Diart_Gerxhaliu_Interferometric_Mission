"""Search a case segment using fcmaes CR-FM-NES followed by BiteOpt.

This is a separate optimizer. It scores candidates with the case's supplied CPU
evaluator and only saves candidates inside its decision-vector bounds.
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


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("easy", "medium", "hard"), default="hard")
    parser.add_argument("--hard", action="store_true", help="select the hard case")
    parser.add_argument("--target-score", type=float, default=None)
    parser.add_argument("--iterations", type=int, default=5_000_000)
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--log-dir", type=Path, default=Path("results/logs"))
    return parser.parse_args(argv)


def evaluation_budgets(iterations, seed):
    """Reproducibly split the segment budget between the two optimizers."""
    if iterations < 2:
        raise ValueError("fcmaes-bite requires at least two evaluations")
    budget_seed, _ = np.random.SeedSequence(seed).spawn(2)
    fraction = float(np.random.default_rng(budget_seed).uniform(0.1, 0.5))
    first = min(iterations - 1, max(1, int(fraction * iterations)))
    return first, iterations - first


def run(args):
    if args.iterations <= 0:
        raise ValueError("iterations must be positive")

    case = "hard" if args.hard else args.case
    udp = make_reference_problem(case)
    n_sat = int(udp.n_sat)
    lower, upper = (np.asarray(v, dtype=np.float64) for v in udp.get_bounds())
    best_path = Path("results/cases") / f"{case}_min_best.npz"
    if not best_path.is_file():
        raise FileNotFoundError(f"Missing shared best checkpoint: {best_path}")

    # Load heyoka first: fcmaes changes NumPy's print-format setting at import
    # time, which can prevent heyoka from loading in this project's NumPy 1.x.
    print_options = np.get_printoptions()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from fcmaes.optimizer import crfmnes_bite
    np.set_printoptions(**print_options)

    args.log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    log_path = args.log_dir / f"{case}_fcmaes-bite_{stamp}.log"
    started = time.perf_counter()
    # fcmaes currently uses NumPy's legacy global RNG in a few internal
    # helpers despite accepting an explicit Generator. Seed both sources and
    # split streams for its optimizer and this segment's budget allocation.
    np.random.seed(args.seed)
    _, optimizer_seed = np.random.SeedSequence(args.seed).spawn(2)
    rng = np.random.default_rng(optimizer_seed)
    crfmnes_budget, bite_budget = evaluation_budgets(args.iterations, args.seed)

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
        if np.any(best_x < lower) or np.any(best_x > upper):
            raise RuntimeError("Shared best checkpoint violates ESA input bounds")
        emit(
            log,
            f"fcmaes-crfmnes-bite; case={case}; start={best_f:.12g}; seed={args.seed}",
        )
        evals = 0
        last_report = time.perf_counter()

        def objective(candidate):
            nonlocal evals, best_x, best_f, last_report
            x = np.asarray(candidate, dtype=np.float64)
            evals += 1
            # Keep the optimizer away from invalid regions. Such points are
            # never saved or treated as incumbents.
            if (
                not np.isfinite(x).all()
                or x.shape != lower.shape
                or np.any(x < lower)
                or np.any(x > upper)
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

        optimizer = crfmnes_bite(
            max_evaluations=args.iterations,
            popsize=31,
            stop_fitness=(
                args.target_score if args.target_score is not None else -np.inf
            ),
            crfm_max_evals=crfmnes_budget,
            bite_max_evals=bite_budget,
        )
        emit(
            log,
            f"evaluation split: CR-FM-NES={crfmnes_budget:,}; "
            f"BiteOpt={bite_budget:,}",
        )
        candidate, reported_f, used = optimizer.minimize(
            objective,
            Bounds(lower, upper),
            guess=best_x,
            rg=rng,
        )
        candidate = np.asarray(candidate, dtype=np.float64)
        if (
            candidate.shape == lower.shape
            and np.isfinite(candidate).all()
            and np.all(candidate >= lower)
            and np.all(candidate <= upper)
        ):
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
