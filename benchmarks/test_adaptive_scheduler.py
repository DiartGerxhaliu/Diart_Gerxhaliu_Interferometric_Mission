import json
import tempfile
import unittest
from pathlib import Path

from benchmarks.adaptive_scheduler import (
    load_state,
    next_budget,
    recovery_configuration,
    recommended_budget,
    record_segment,
    save_state,
)


class AdaptiveSchedulerTests(unittest.TestCase):
    def test_stagnation_preserves_budget_and_improvements_expand_it(self):
        self.assertEqual(next_budget(100, 100, False), 100)
        self.assertEqual(next_budget(100, 150, False), 150)
        self.assertEqual(next_budget(100, 10, False), 100)
        self.assertEqual(next_budget(100, 10, True), 100)
        self.assertEqual(next_budget(100, 100, True), 150)
        self.assertEqual(
            next_budget(100, 100, True, better_efficiency=False), 125
        )
        self.assertEqual(next_budget(100, 100, False, evaluated_fraction=0.2), 100)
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

        self.assertEqual(recommended_budget(state, "de", 100), 150)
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

    def test_budgets_remain_meaningful_after_many_stagnant_cycles(self):
        algorithms = (
            "coordinate-search",
            "de",
            "genetic",
            "heuristic",
            "lp-grid",
            "multisat-grid",
        )
        base_budgets = {algorithm: 100 for algorithm in algorithms}
        state = load_state(
            Path("missing-state.json"), "hard", Path("."), base_budgets
        )
        for _ in range(100):
            for algorithm in algorithms:
                record_segment(
                    state,
                    algorithm,
                    base_budget=100,
                    budget=recommended_budget(state, algorithm, 100),
                    improved=False,
                    score_before=-1.0,
                    score_after=-1.0,
                    evaluations=100,
                    elapsed_seconds=1.0,
                    cycle_algorithms=algorithms,
                )
        self.assertEqual(state["global_cycles"], 100)
        self.assertEqual(state["global_stagnant_cycles"], 100)
        for algorithm in algorithms:
            self.assertGreaterEqual(
                recommended_budget(state, algorithm, 100), 100
            )

    def test_global_cycle_counts_only_after_every_algorithm_completes(self):
        algorithms = ("de", "coordinate-search", "genetic")
        state = {"version": 1, "case": "hard", "algorithms": {}}
        for algorithm in algorithms[:-1]:
            result = record_segment(
                state,
                algorithm,
                base_budget=100,
                budget=100,
                improved=False,
                score_before=-1.0,
                score_after=-1.0,
                evaluations=100,
                elapsed_seconds=1.0,
                cycle_algorithms=algorithms,
            )
            self.assertFalse(result["global_cycle"]["completed"])
        self.assertEqual(state["global_cycles"], 0)

        result = record_segment(
            state,
            algorithms[-1],
            base_budget=100,
            budget=100,
            improved=False,
            score_before=-1.0,
            score_after=-1.0,
            evaluations=100,
            elapsed_seconds=1.0,
            cycle_algorithms=algorithms,
        )
        self.assertTrue(result["global_cycle"]["completed"])
        self.assertEqual(state["global_cycles"], 1)
        self.assertEqual(state["global_stagnant_cycles"], 1)

    def test_recovery_escalates_rotates_after_failures_and_resets_on_improvement(self):
        algorithms = ("de", "coordinate-search")
        state = {"version": 1, "case": "hard", "algorithms": {}}

        def finish_cycle(improved=False, stage=0, strategy=None):
            for algorithm in algorithms:
                result = record_segment(
                    state,
                    algorithm,
                    base_budget=100,
                    budget=100,
                    improved=improved and algorithm == "de",
                    score_before=-1.0,
                    score_after=-1.1 if improved and algorithm == "de" else -1.0,
                    evaluations=100,
                    elapsed_seconds=1.0,
                    cycle_algorithms=algorithms,
                    recovery_stage_interval=2,
                    recovery_stage=stage,
                    recovery_strategy=strategy,
                )
            return result

        finish_cycle()
        finish_cycle()
        self.assertEqual(recovery_configuration(state, 2), (1, "wide"))
        finish_cycle(stage=1, strategy="wide")
        self.assertEqual(state["recovery_failure_streak"], 1)
        self.assertEqual(recovery_configuration(state, 2), (1, "basin"))
        finish_cycle(improved=True, stage=1, strategy="basin")
        self.assertEqual(state["global_stagnant_cycles"], 0)
        self.assertEqual(state["recovery_stage"], 0)
        self.assertEqual(state["recovery_failure_streak"], 0)
        self.assertTrue(state["recovery_history"][-1]["improved_global_best"])

    def test_global_recovery_state_survives_reload_and_legacy_state_loads(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.json"
            legacy = {
                "version": 1,
                "case": "hard",
                "algorithms": {
                    "de": {"next_budget": 10, "history": []},
                    "hybrid": {"next_budget": 80, "history": []},
                },
                "cycle": {
                    "completed_algorithms": ["de", "hybrid"],
                    "improved": False,
                },
            }
            path.write_text(json.dumps(legacy), encoding="utf-8")
            restored_legacy = load_state(
                path,
                "hard",
                directory,
                {"de": 100, "coordinate-search": 100},
            )
            self.assertEqual(recommended_budget(restored_legacy, "de", 100), 100)
            self.assertEqual(restored_legacy["global_stagnant_cycles"], 0)
            self.assertEqual(
                restored_legacy["cycle"]["completed_algorithms"], ["de"]
            )
            self.assertEqual(
                restored_legacy["algorithms"]["hybrid"]["next_budget"], 80
            )

            restored_legacy["global_stagnant_cycles"] = 9
            restored_legacy["recovery_failure_streak"] = 2
            restored_legacy["recovery_history"] = [
                {"cycle": 9, "strategy": "wide", "improved_global_best": False}
            ]
            save_state(path, restored_legacy)
            reloaded = load_state(
                path,
                "hard",
                directory,
                {"de": 100, "coordinate-search": 100},
            )
        self.assertEqual(reloaded["global_stagnant_cycles"], 9)
        self.assertEqual(recovery_configuration(reloaded, 3)[0], 3)
        self.assertEqual(len(reloaded["recovery_history"]), 1)


if __name__ == "__main__":
    unittest.main()
