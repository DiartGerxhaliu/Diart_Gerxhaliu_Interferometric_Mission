"""Run official-model coverage-ranked grid best response with LP feasibility."""

import argparse
from datetime import datetime
from pathlib import Path
import tempfile
import time

import numpy as np

from benchmarks.build_submission import save_candidate_progress
from benchmarks.lp_grid_search import ALGORITHM, FormationState, LPGridProblem, search
from benchmarks.run_optimization import export_and_load_reference, verify_on_cpu
from src.evaluation.cases import CASE_ORDER, get_case


ROOT = Path(__file__).resolve().parents[1]


def _make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASE_ORDER, default="hard")
    parser.add_argument("--start", type=Path)
    parser.add_argument("--improvements", type=int, default=1)
    parser.add_argument("--lp-limit", type=int, default=50000)
    parser.add_argument("--epsilon", type=float, default=1e-5)
    parser.add_argument("--target-score", type=float)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--promote", action="store_true")
    return parser


def _save_checkpoint(path, case_id, best, stats):
    temporary = path.with_name(f"{path.stem}.tmp.npz")
    try:
        np.savez_compressed(
            temporary,
            case_id=case_id,
            x=np.asarray(best.x, dtype=np.float64),
            fitness=best.key[0],
            algorithm=ALGORITHM,
            phase=str(stats.get("phase", "starting")),
            lp_calls=int(stats.get("lp_calls", 0)),
        )
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def run_search(args):
    if args.improvements < 1:
        raise ValueError("improvements must be positive.")
    if args.lp_limit < 1:
        raise ValueError("lp-limit must be positive.")
    if (
        not np.isfinite(args.epsilon)
        or not 0 < args.epsilon < 1 / (4 * get_case(args.case)["grid_size"])
    ):
        raise ValueError("epsilon must be positive and smaller than 1/(4*grid_size).")

    start_path = args.start or ROOT / "results" / "cases" / f"{args.case}_min_best.npz"
    if not start_path.is_file():
        raise FileNotFoundError(f"Initial candidate not found: {start_path}")
    with np.load(start_path, allow_pickle=False) as saved:
        initial_candidate = np.asarray(saved["x"], dtype=np.float64).copy()
        saved_fitness = float(saved["fitness"])
        if "case_id" in saved.files and str(saved["case_id"]) != args.case:
            raise ValueError("Initial candidate belongs to a different case.")

    output = args.output or ROOT / "results" / "experiments" / (
        f"{args.case}_lp_grid_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.npz"
    )
    checkpoint = output.with_name(f"{output.stem}.checkpoint.npz")
    if output.exists() or checkpoint.exists():
        raise FileExistsError(f"Refusing to overwrite an existing LP search output: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    latest_best = None
    latest_stats = {"phase": "starting", "lp_calls": 0}
    interrupted = False
    with tempfile.TemporaryDirectory(prefix="esa_lp_grid_") as temporary:
        temporary_path = Path(temporary)
        n_sat, lower, upper, _, _, reference = export_and_load_reference(
            args.case, temporary_path
        )
        if n_sat != reference.n_sat:
            raise RuntimeError("Official reference satellite count is inconsistent.")
        problem = LPGridProblem(reference, lower, upper)
        initial = FormationState(problem, initial_candidate)
        latest_best = initial
        if not np.isclose(initial.key[0], saved_fitness, rtol=1e-10, atol=1e-12):
            raise ValueError(
                f"Saved fitness {saved_fitness} does not match official-grid "
                f"fitness {initial.key[0]}."
            )
        _save_checkpoint(checkpoint, args.case, initial, latest_stats)

        def progress(best, stats):
            nonlocal latest_best, latest_stats
            latest_best, latest_stats = best, dict(stats)
            _save_checkpoint(checkpoint, args.case, best, stats)
            if stats["phase"] == "improved":
                cpu_fitness, _, difference = verify_on_cpu(
                    args.case,
                    np.asarray(best.x, dtype=np.float64),
                    best.key[0],
                    temporary_path,
                )
                if args.promote:
                    save_candidate_progress(
                        args.case,
                        best.x,
                        cpu_fitness,
                        objective="min",
                        algorithm="lp-grid",
                        lp_calls=stats["lp_calls"],
                        cpu_verified=True,
                    )
                print(
                    f"Official CPU verified improvement: {cpu_fitness:.12g}; "
                    f"CPU difference {difference:.3g}",
                    flush=True,
                )
                print(
                    f"evaluation {stats['lp_calls']:,}: best {cpu_fitness:.12g}",
                    flush=True,
                )
            elif stats["lp_calls"] % 1000 == 0:
                print(
                    f"LP progress {stats['lp_calls']:,}/{args.lp_limit}; "
                    f"best {best.key[0]:.12g}",
                    flush=True,
                )

        search_started = time.perf_counter()
        try:
            result = search(
                problem,
                initial_candidate,
                max_improvements=args.improvements,
                max_lp_calls=args.lp_limit,
                epsilon=args.epsilon,
                target_score=args.target_score,
                progress=progress,
            )
        except KeyboardInterrupt:
            interrupted = True
            result = {
                "x": latest_best.x[:],
                "fitness": latest_best.key[0],
                "initial_best": initial.key[0],
                "history": [initial.key[0], latest_best.key[0]]
                if latest_best.key[0] != initial.key[0]
                else [initial.key[0]],
                "algorithm": ALGORITHM,
                "evaluations": 0,
                "verification_evaluations": 1,
                "lp_grid_search": {
                    "lp_calls": int(latest_stats.get("lp_calls", 0)),
                    "max_lp_calls": args.lp_limit,
                    "max_improvements": args.improvements,
                    "epsilon": args.epsilon,
                    "target_score": args.target_score,
                    "stop_reason": "interrupted",
                },
            }
        search_elapsed = time.perf_counter() - search_started
        verification_started = time.perf_counter()
        cpu_fitness, observation_scores, difference = verify_on_cpu(
            args.case,
            np.asarray(result["x"], dtype=np.float64),
            float(result["fitness"]),
            temporary_path,
        )
        verification_elapsed = time.perf_counter() - verification_started

    if args.promote:
        save_candidate_progress(
            args.case,
            result["x"],
            cpu_fitness,
            objective="min",
            algorithm="lp-grid",
            lp_calls=result["lp_grid_search"]["lp_calls"],
            cpu_verified=True,
        )
    np.savez_compressed(
        output,
        case_id=args.case,
        x=np.asarray(result["x"], dtype=np.float64),
        fitness=cpu_fitness,
        observation_scores=observation_scores,
        algorithm="lp-grid",
        initial_fitness=result["initial_best"],
        lp_calls=result["lp_grid_search"]["lp_calls"],
        max_lp_calls=args.lp_limit,
        improvements=len(result["lp_grid_search"].get("changes", [])),
        stop_reason=result["lp_grid_search"]["stop_reason"],
        search_elapsed_seconds=search_elapsed,
        verification_elapsed_seconds=verification_elapsed,
        elapsed_seconds=time.perf_counter() - started,
        interrupted=interrupted,
    )
    print(
        f"LP grid search {args.case}: {cpu_fitness:.12g}; "
        f"LP calls {result['lp_grid_search']['lp_calls']:,}; "
        f"stop {result['lp_grid_search']['stop_reason']}; "
        f"search {search_elapsed:.2f}s; CPU verification "
        f"{verification_elapsed:.2f}s; difference {difference:.3g}",
        flush=True,
    )
    print(f"Saved experiment: {output}", flush=True)
    return output


def main(argv=None):
    parser = _make_parser()
    args = parser.parse_args(argv)
    try:
        return run_search(args)
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
