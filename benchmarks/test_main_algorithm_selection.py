import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from benchmarks.cma_es import default_population_size
from main import (
    ALGORITHMS,
    build_search_command,
    command_budget,
    evaluations_from_log,
    next_search_algorithm,
    validate_auto_dependencies,
)
from src.evaluation.cases import get_case


class MainAlgorithmSelectionTests(unittest.TestCase):
    def auto_args(self):
        return SimpleNamespace(
            case="medium",
            algorithm="auto",
            rng_jump=0,
            batch_size=2048,
            iterations=None,
            lp_limit=50_000,
            lp_improvements=1,
            lp_epsilon=1e-5,
            population_size=None,
            seed=42,
            velocity_bound=10.0,
            restart_after=100,
            temperature=0.35,
            target_score=None,
            anneal_temperature=0.005,
            checkpoint_every=25,
            resume_rng=None,
            shared_archive=False,
        )

    def test_medium_auto_starts_with_de_then_cycles_to_coordinate_search(self):
        args = self.auto_args()
        command = build_search_command(args)
        algorithm_index = command.index("--algorithm")
        self.assertEqual(command[algorithm_index + 1], "de")
        self.assertEqual(next_search_algorithm("medium", "de"), "coordinate-search")

    def test_auto_uses_default_budgets_for_all_algorithm_segments(self):
        for algorithm in (
            "coordinate-search",
            "de",
            "genetic",
            "hybrid",
            "heuristic",
        ):
            command = build_search_command(self.auto_args(), algorithm)
            budget_argument = (
                "--evaluations" if algorithm == "coordinate-search" else "--iterations"
            )
            self.assertEqual(
                command[command.index(budget_argument) + 1], "5000000"
            )
        lp_command = build_search_command(self.auto_args(), "lp-grid")
        self.assertEqual(lp_command[lp_command.index("--lp-limit") + 1], "50000")
        multisat_command = build_search_command(self.auto_args(), "multisat-grid")
        self.assertEqual(
            multisat_command[multisat_command.index("--evaluations") + 1],
            "100000",
        )

    def test_auto_cycle_visits_all_seven_algorithms(self):
        algorithm = "de"
        visited = []
        for _ in range(7):
            algorithm = next_search_algorithm("hard", algorithm)
            visited.append(algorithm)

        self.assertEqual(
            visited,
            [
                "coordinate-search",
                "genetic",
                "hybrid",
                "heuristic",
                "lp-grid",
                "multisat-grid",
                "de",
            ],
        )

    def test_hybrid_uses_dimension_scaled_population(self):
        args = self.auto_args()
        command = build_search_command(args, "hybrid")
        expected = default_population_size(6 * get_case(args.case)["n_sat"])

        self.assertEqual(
            command[command.index("--population-size") + 1], str(expected)
        )

    def test_hybrid_command_runs_a_single_population_search(self):
        args = self.auto_args()
        command = build_search_command(args, "hybrid")

        self.assertEqual(command[command.index("--algorithm") + 1], "hybrid")
        self.assertNotIn("--anneal-temperature", command)

    def test_multisat_grid_is_selectable_from_main_with_a_100k_default(self):
        args = self.auto_args()
        args.algorithm = "multisat-grid"
        args.seed = 71211

        command = build_search_command(args)

        self.assertIn("multisat-grid", ALGORITHMS)
        self.assertEqual(command[command.index("-m") + 1], "benchmarks.run_grid_pair_search")
        self.assertEqual(command[command.index("--evaluations") + 1], "100000")
        self.assertEqual(command[command.index("--seed") + 1], "71211")
        self.assertIn("--promote", command)
        self.assertIn("--output", command)

    def test_multisat_grid_respects_an_explicit_evaluation_limit(self):
        args = self.auto_args()
        args.algorithm = "multisat-grid"
        args.iterations = 250_000

        command = build_search_command(args)

        self.assertEqual(command[command.index("--evaluations") + 1], "250000")

    def test_multisat_auto_segments_use_reproducible_distinct_seeds(self):
        args = self.auto_args()

        first = build_search_command(args, "multisat-grid", segment_number=7)
        next_cycle = build_search_command(args, "multisat-grid", segment_number=14)

        self.assertEqual(first[first.index("--seed") + 1], "48")
        self.assertEqual(next_cycle[next_cycle.index("--seed") + 1], "55")

    def test_auto_grid_segments_ignore_population_rng_checkpoint_options(self):
        args = self.auto_args()
        args.resume_rng = Path("population-rng.npz")
        args.rng_jump = 17

        lp_command = build_search_command(args, "lp-grid")
        multisat_command = build_search_command(args, "multisat-grid")

        self.assertIn("benchmarks.run_lp_grid_search", lp_command)
        self.assertIn("benchmarks.run_grid_pair_search", multisat_command)

    def test_auto_budget_override_routes_to_each_algorithm_limit(self):
        args = self.auto_args()
        for algorithm, option in (
            ("de", "--iterations"),
            ("coordinate-search", "--evaluations"),
            ("lp-grid", "--lp-limit"),
            ("multisat-grid", "--evaluations"),
        ):
            command = build_search_command(
                args, algorithm, budget_override=12_345
            )
            self.assertEqual(command[command.index(option) + 1], "12345")
            self.assertEqual(command_budget(command, algorithm), 12_345)

    def test_population_algorithms_can_opt_into_the_shared_archive(self):
        args = self.auto_args()
        args.shared_archive = True
        command = build_search_command(args, "hybrid")

        self.assertIn("--shared-archive", command)
        self.assertTrue(
            command[command.index("--shared-archive") + 1].endswith(
                "medium_shared_elite_archive.npz"
            )
        )

    def test_scheduler_uses_actual_grid_call_counts_and_coordinate_progress(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "segment.log"
            path.write_text(
                "LP grid search hard: LP calls 9,566; stop no_improvement\n",
                encoding="utf-8",
            )
            self.assertEqual(evaluations_from_log(path, "lp-grid", 50_000), 9_566)

            path.write_text(
                "progress 2,048/5,000,000; best -1\n"
                "progress 4,096/5,000,000; best -1\n",
                encoding="utf-8",
            )
            self.assertEqual(
                evaluations_from_log(path, "coordinate-search", 5_000_000),
                4_096,
            )

    def test_lp_grid_is_explicit_and_uses_its_lp_budget(self):
        args = self.auto_args()
        args.case = "hard"
        args.algorithm = "lp-grid"
        args.lp_limit = 12_345
        args.lp_improvements = 2

        command = build_search_command(args)

        self.assertIn("lp-grid", ALGORITHMS)
        self.assertEqual(
            command[command.index("-m") + 1], "benchmarks.run_lp_grid_search"
        )
        self.assertEqual(command[command.index("--lp-limit") + 1], "12345")
        self.assertEqual(command[command.index("--improvements") + 1], "2")
        self.assertIn("--promote", command)

    def test_lp_grid_uses_iterations_as_an_lp_budget_override(self):
        args = self.auto_args()
        args.algorithm = "lp-grid"
        args.iterations = 2_500

        command = build_search_command(args)

        self.assertEqual(command[command.index("--lp-limit") + 1], "2500")

    def test_lp_grid_forwards_target_score_in_auto(self):
        args = self.auto_args()
        args.target_score = -1.56

        command = build_search_command(args, "lp-grid")

        self.assertIn("--target-score=-1.56", command)

    def test_lp_grid_rejects_population_rng_options(self):
        args = self.auto_args()
        args.algorithm = "lp-grid"
        args.rng_jump = 1

        with self.assertRaisesRegex(ValueError, "apply only to population algorithms"):
            build_search_command(args)

    def test_auto_fails_fast_with_install_instructions_when_glop_is_missing(self):
        args = self.auto_args()

        with patch("main.glop_available", return_value=False):
            with self.assertRaisesRegex(SystemExit, "requirements-lp.txt"):
                validate_auto_dependencies(args)

    def test_multisat_grid_rejects_population_rng_options(self):
        args = self.auto_args()
        args.algorithm = "multisat-grid"
        args.rng_jump = 1

        with self.assertRaisesRegex(ValueError, "apply only to population algorithms"):
            build_search_command(args)

    def test_explicit_iteration_limit_overrides_population_and_coordinate_budgets(self):
        args = self.auto_args()
        args.iterations = 1_000_000_000

        for algorithm, option in (
            ("heuristic", "--iterations"),
            ("coordinate-search", "--evaluations"),
        ):
            command = build_search_command(args, algorithm)
            self.assertEqual(
                command[command.index(option) + 1], "1000000000"
            )

    def test_omitting_iterations_keeps_the_existing_two_million_default(self):
        args = self.auto_args()
        args.algorithm = "heuristic"

        command = build_search_command(args)

        self.assertEqual(command[command.index("--iterations") + 1], "2000000")

    def test_iteration_limit_must_be_positive(self):
        args = self.auto_args()
        args.iterations = 0

        with self.assertRaisesRegex(ValueError, "iterations must be positive"):
            build_search_command(args, "heuristic")

    def test_explicit_different_seed_starts_a_fresh_rng_stream(self):
        args = self.auto_args()
        args.case = "hard"
        args.algorithm = "genetic"
        args.seed = 239817
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_dir = Path(directory)
            np.savez(checkpoint_dir / "hard_optimizer_rng.npz", seed=43)
            with patch("main.CASE_RESULTS_DIR", checkpoint_dir):
                command = build_search_command(args)

        self.assertNotIn("--resume-rng", command)
        self.assertEqual(command[command.index("--seed") + 1], "239817")

    def test_matching_seed_continues_the_default_rng_stream(self):
        args = self.auto_args()
        args.case = "hard"
        args.algorithm = "genetic"
        args.seed = 43
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_dir = Path(directory)
            checkpoint = checkpoint_dir / "hard_optimizer_rng.npz"
            np.savez(checkpoint, seed=43)
            with patch("main.CASE_RESULTS_DIR", checkpoint_dir):
                command = build_search_command(args)

        self.assertIn("--resume-rng", command)
        self.assertEqual(
            command[command.index("--resume-rng") + 1], str(checkpoint)
        )


if __name__ == "__main__":
    unittest.main()
