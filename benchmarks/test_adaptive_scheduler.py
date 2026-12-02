import tempfile
import unittest
from pathlib import Path

from benchmarks.adaptive_scheduler import (
    load_state,
    next_budget,
    recommended_budget,
    record_segment,
    save_state,
)


class AdaptiveSchedulerTests(unittest.TestCase):
    def test_budget_contracts_after_stagnation_and_expands_after_improvement(self):
        self.assertEqual(next_budget(100, 100, False), 50)
        self.assertEqual(next_budget(100, 50, False), 25)
        self.assertEqual(next_budget(100, 10, False), 10)
        self.assertEqual(next_budget(100, 10, True), 100)
        self.assertEqual(next_budget(100, 100, True), 150)
        self.assertEqual(
            next_budget(100, 100, True, better_efficiency=False), 125
        )
        self.assertEqual(
            next_budget(100, 100, False, evaluated_fraction=0.2), 20
        )
        self.assertEqual(next_budget(100, 200, True), 200)

    def test_bootstrap_uses_recent_completed_logs_and_ignores_interrupts(self):
        with tempfile.TemporaryDirectory() as directory:
            log_dir = Path(directory) / "logs"
            log_dir.mkdir()
            name = "hard_de_segment"
            outcomes = ("yes", "no", "no", "no")
            for index, outcome in enumerate(outcomes):
                (log_dir / f"{name}{index:04d}.log").write_text(
                    f"Improved saved best this run: {outcome}\n",
                    encoding="utf-8",
                )
            (log_dir / f"{name}9999.log").write_text(
                "Interrupted by user before this segment completed.\n",
                encoding="utf-8",
            )
            state = load_state(
                Path(directory) / "state.json",
                "hard",
                log_dir,
                {"de": 100},
            )

        self.assertEqual(recommended_budget(state, "de", 100), 19)
        self.assertEqual(
            state["algorithms"]["de"]["consecutive_stagnant"], 3
        )

    def test_segment_metrics_persist_the_next_budget_and_efficiency(self):
        state = {"version": 1, "case": "hard", "algorithms": {}}
        run = record_segment(
            state,
            "de",
            base_budget=100,
            budget=50,
            improved=True,
            score_before=-1.0,
            score_after=-1.1,
            evaluations=48,
            elapsed_seconds=12.0,
        )
        self.assertEqual(run["next_budget"], 100)
        self.assertAlmostEqual(run["seconds_per_evaluation"], 0.25)
        self.assertAlmostEqual(run["evaluations_per_second"], 4.0)
        self.assertAlmostEqual(run["score_gain"], 0.1)
        self.assertAlmostEqual(run["score_gain_per_second"], 0.1 / 12.0)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.json"
            save_state(path, state)
            restored = load_state(path, "hard", directory, {"de": 100})
        self.assertEqual(recommended_budget(restored, "de", 100), 100)


if __name__ == "__main__":
    unittest.main()
