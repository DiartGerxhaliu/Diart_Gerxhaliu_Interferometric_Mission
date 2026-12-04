"""Run the adaptive multi-satellite grid optimizer continuously."""

import time
from pathlib import Path

from benchmarks.run_grid_pair_search import _make_parser, run_search


def main(argv=None):
    parser = _make_parser()
    parser.set_defaults(
        evaluations=None,
        seed=None,
        continuous=True,
        promote=True,
        output=None,
    )
    args = parser.parse_args(argv)
    if args.evaluations is not None and args.evaluations < 1:
        parser.error("--evaluations must be positive when supplied.")

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    log_path = Path("results/logs") / (
        f"{args.case}_multisat-grid_{timestamp}.log"
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8", buffering=1) as log_handle:
        log_handle.write(f"Multi-satellite grid log: {log_path}\n")
        log_handle.flush()
        run_search(args, continuous=True, log_handle=log_handle)


if __name__ == "__main__":
    main()
