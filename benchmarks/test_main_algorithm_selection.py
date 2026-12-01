import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from benchmarks.cma_es import default_population_size
from main import build_search_command, next_search_algorithm
from src.evaluation.cases import get_case


class MainAlgorithmSelectionTests(unittest.TestCase):
    def auto_args(self):
        return SimpleNamespace(
            case="medium",
            algorithm="auto",
            rng_jump=0,
            batch_size=2048,
            iterations=None,
            population_size=None,
            seed=42,
            velocity_bound=10.0,
            restart_after=100,
            temperature=0.35,
            target_score=None,
            anneal_temperature=0.005,
            checkpoint_every=25,
            resume_rng=None,
        )

    def test_medium_auto_starts_with_de_then_cycles_to_coordinate_search(self):
        args = self.auto_args()
        command = build_search_command(args)
        algorithm_index = command.index("--algorithm")
        self.assertEqual(command[algorithm_index + 1], "de")
        self.assertEqual(next_search_algorithm("medium", "de"), "coordinate-search")

    def test_auto_gives_every_algorithm_a_five_million_evaluation_segment(self):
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

    def test_auto_cycle_visits_all_five_algorithms(self):
        algorithm = "de"
        visited = []
        for _ in range(5):
            algorithm = next_search_algorithm("hard", algorithm)
            visited.append(algorithm)

        self.assertEqual(
            visited,
            [
                "coordinate-search",
                "genetic",
                "hybrid",
                "heuristic",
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
