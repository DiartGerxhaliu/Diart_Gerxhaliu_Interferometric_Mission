import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from benchmarks.cma_es import default_population_size
from main import (
    ALGORITHMS,
    SEARCH_CYCLES,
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
            multisat_beam_width=16,
            multisat_candidate_limit=6,
            multisat_compound_limit=1024,
            multisat_max_move_arity=3,
            multisat_lp_candidates_per_satellite=1,
            trajectory_candidates=50_000,
            pair_pool_size=32,
            triple_samples=1_000,
            triple_alternatives=12,
            quadruple_samples=1_000,
            quadruple_alternatives=6,
            k_exchange_trajectories=20_000,
            k_exchange_pool_size=32,
            k_exchange_minimum_block=4,
            k_exchange_maximum_block=24,
            k_exchange_stagnation_evals=300_000,
            alns_candidate_count=512,
            alns_alternatives_per_satellite=12,
            alns_greedy_fraction=0.6,
            alns_minimum_destroy_size=3,
            alns_maximum_destroy_size=16,
            alns_initial_temperature=None,
            alns_cooling_rate=0.995,
            alns_stagnation_threshold=50,
            alns_elite_archive_size=12,
            alns_checkpoint_every=25,
            alns_lp_candidates_per_satellite=1,
            alns_resume=None,
            population_size=None,
            seed=42,
            velocity_bound=10.0,
            restart_after=100,
            temperature=0.35,
            balanced_weight=0.25,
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
            "heuristic",
        ):
            command = build_search_command(self.auto_args(), algorithm)
            budget_argument = (
                "--evaluations" if algorithm == "coordinate-search" else "--iterations"
            )
            self.assertEqual(
                command[command.index(budget_argument) + 1], "5000000"
            )

    def test_coordinate_recovery_keeps_checkpoint_seed_and_scales_annealing(self):
        args = self.auto_args()
        args.case = "hard"
        args.seed = None
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "hard_boundary_checkpoint.npz"
            np.savez(checkpoint, case_id="hard", seed=239817)
            with patch("main.CASE_RESULTS_DIR", Path(directory)):
                command = build_search_command(
                    args,
                    "coordinate-search",
                    recovery_stage=1,
                    recovery_strategy="wide",
                )

        self.assertEqual(command[command.index("--seed") + 1], "239817")
        self.assertEqual(
            command[command.index("--anneal-temperature") + 1],
            str(args.anneal_temperature * 1.15),
        )
        lp_command = build_search_command(self.auto_args(), "lp-grid")
        self.assertEqual(lp_command[lp_command.index("--lp-limit") + 1], "50000")
        multisat_command = build_search_command(self.auto_args(), "multisat-grid")
        self.assertEqual(
            multisat_command[multisat_command.index("--evaluations") + 1],
            "100000",
        )

    def test_hard_auto_starts_with_incumbent_trajectory_sweep(self):
        args = self.auto_args()
        args.case = "hard"
        command = build_search_command(args)
        self.assertIn("benchmarks.run_incumbent_trajectory_sweep", command)
        self.assertEqual(next_search_algorithm("hard", "incumbent-trajectory-sweep"), "de")

    def test_auto_cycle_visits_eleven_non_hybrid_algorithms(self):
        algorithm = "incumbent-trajectory-sweep"
        visited = [algorithm]
        for _ in range(10):
            algorithm = next_search_algorithm("hard", algorithm)
            visited.append(algorithm)

        self.assertEqual(
            visited,
            [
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
            ],
        )
        self.assertTrue(all("hybrid" not in cycle for cycle in SEARCH_CYCLES.values()))
        self.assertIn("hybrid", ALGORITHMS)

    def test_state_and_block_searches_are_selectable_from_main(self):
        args = self.auto_args()
        for algorithm, module in (
            ("satellite-state-search", "benchmarks.run_satellite_state_search"),
            ("trajectory-pair-search", "benchmarks.run_trajectory_pair_search"),
        ):
            command = build_search_command(args, algorithm, segment_number=2)
            self.assertIn(module, command)
            self.assertEqual(command[command.index("--evaluations") + 1], "5000000")

    def test_constructive_greedy_is_selectable_from_main(self):
        args = self.auto_args()
        args.case = "hard"
        args.algorithm = "constructive-greedy"
        args.seed = 100

        command = build_search_command(args, segment_number=3)

        self.assertIn("constructive-greedy", ALGORITHMS)
        self.assertEqual(
            command[command.index("-m") + 1],
            "benchmarks.run_constructive_search",
        )
        self.assertEqual(command[command.index("--evaluations") + 1], "5000000")
        self.assertEqual(command[command.index("--local-candidates") + 1], "512")
        self.assertEqual(command[command.index("--local-passes") + 1], "4")
        self.assertEqual(command[command.index("--seed") + 1], "102")
        self.assertEqual(command[command.index("--beam-width") + 1], "4")
        self.assertEqual(command[command.index("--children-per-parent") + 1], "2")
        self.assertEqual(
            command_budget(command, "constructive-greedy"), 5_000_000
        )

    def test_incumbent_trajectory_sweep_is_selectable_from_main(self):
        args = self.auto_args()
        args.case = "hard"
        args.algorithm = "incumbent-trajectory-sweep"
        args.seed = 100

        command = build_search_command(args, segment_number=3)

        self.assertIn("incumbent-trajectory-sweep", ALGORITHMS)
        self.assertIn("benchmarks.run_incumbent_trajectory_sweep", command)
        self.assertEqual(command[command.index("--evaluations") + 1], "5000000")
        self.assertEqual(command[command.index("--trajectory-candidates") + 1], "50000")
        self.assertEqual(command[command.index("--pair-pool-size") + 1], "32")
        self.assertEqual(command[command.index("--triple-samples") + 1], "1000")
        self.assertEqual(command[command.index("--triple-alternatives") + 1], "12")
        self.assertEqual(command[command.index("--quadruple-samples") + 1], "1000")
        self.assertEqual(command[command.index("--quadruple-alternatives") + 1], "6")
        self.assertEqual(
            command[command.index("--target-score") + 1], "-1.605"
        )
        self.assertEqual(command[command.index("--seed") + 1], "102")
        self.assertEqual(
            command_budget(command, "incumbent-trajectory-sweep"), 5_000_000
        )

    def test_medium_bottleneck_exchange_is_selectable_from_main(self):
        args = self.auto_args()
        args.case = "medium"
        args.algorithm = "medium-bottleneck-exchange"
        args.seed = 321
        args.target_score = -1.923260

        command = build_search_command(args, segment_number=2)

        self.assertIn("medium-bottleneck-exchange", ALGORITHMS)
        self.assertIn("benchmarks.run_medium_bottleneck_exchange", command)
        self.assertEqual(command[command.index("--case") + 1], "medium")
        self.assertEqual(command[command.index("--evaluations") + 1], "5000000")
        self.assertEqual(command[command.index("--trajectory-candidates") + 1], "20000")
        self.assertEqual(command[command.index("--maximum-block") + 1], "24")
        self.assertEqual(command[command.index("--target-score") + 1], "-1.92326")
        self.assertEqual(command[command.index("--seed") + 1], "322")
        self.assertEqual(
            command_budget(command, "medium-bottleneck-exchange"), 5_000_000
        )

    def test_rotation_recovers_safely_from_a_removed_saved_algorithm(self):
        self.assertEqual(
            next_search_algorithm("hard", "hybrid"),
            "incumbent-trajectory-sweep",
        )

    def test_hybrid_uses_dimension_scaled_population(self):
        args = self.auto_args()
        command = build_search_command(args, "hybrid")
        expected = default_population_size(6 * get_case(args.case)["n_sat"])

        self.assertEqual(
            command[command.index("--population-size") + 1], str(expected)
        )

    def test_balanced_genetic_routes_through_genetic_runner_with_surrogate_weight(self):
        args = self.auto_args()
        args.case = "hard"
        args.algorithm = "balanced-genetic"
        args.iterations = 123_456

        command = build_search_command(args)

        self.assertEqual(command[command.index("--algorithm") + 1], "genetic")
        self.assertEqual(command[command.index("--balanced-weight") + 1], "0.25")
        self.assertEqual(command[command.index("--population-size") + 1], "8192")
        self.assertEqual(command[command.index("--iterations") + 1], "123456")

    def test_satellite_grid_sweep_is_selectable_and_targets_minus_1_6(self):
        args = self.auto_args()
        args.case = "hard"
        args.algorithm = "satellite-grid-sweep"
        args.iterations = 400_000

        command = build_search_command(args)

        self.assertIn("satellite-grid-sweep", ALGORITHMS)
        self.assertEqual(
            command[command.index("-m") + 1],
            "benchmarks.run_satellite_grid_sweep",
        )
        self.assertEqual(command[command.index("--evaluations") + 1], "400000")
        self.assertEqual(command[command.index("--target-score") + 1], "-1.6")
        self.assertIn("--resume", command)
        self.assertEqual(command_budget(command, "satellite-grid-sweep"), 400_000)

    def test_hybrid_command_runs_a_single_population_search(self):
        args = self.auto_args()
        args.algorithm = "hybrid"
        command = build_search_command(args)

        self.assertEqual(command[command.index("--algorithm") + 1], "hybrid")
        self.assertEqual(command[command.index("--iterations") + 1], "2000000")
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
        self.assertEqual(command[command.index("--beam-width") + 1], "16")
        self.assertEqual(command[command.index("--candidate-limit") + 1], "6")
        self.assertEqual(command[command.index("--max-move-arity") + 1], "3")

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

    def test_auto_recovery_profile_is_forwarded_to_population_search(self):
        command = build_search_command(
            self.auto_args(),
            "de",
            recovery_stage=4,
            recovery_strategy="satellite",
        )

        self.assertEqual(command[command.index("--recovery-stage") + 1], "4")
        self.assertEqual(
            command[command.index("--recovery-strategy") + 1], "satellite"
        )

    def test_global_recovery_diversifies_grid_algorithms_reproducibly(self):
        args = self.auto_args()
        first = build_search_command(
            args, "multisat-grid", segment_number=7,
            recovery_stage=2, recovery_strategy="wide",
        )
        repeated = build_search_command(
            args, "multisat-grid", segment_number=7,
            recovery_stage=2, recovery_strategy="wide",
        )
        different = build_search_command(
            args, "multisat-grid", segment_number=7,
            recovery_stage=3, recovery_strategy="basin",
        )

        self.assertEqual(
            first[first.index("--seed") + 1],
            repeated[repeated.index("--seed") + 1],
        )
        self.assertNotEqual(
            first[first.index("--seed") + 1],
            different[different.index("--seed") + 1],
        )
        lp = build_search_command(
            args, "lp-grid", recovery_stage=2, recovery_strategy="basin"
        )
        self.assertEqual(
            lp[lp.index("--epsilon") + 1], str(args.lp_epsilon / 2)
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

    def test_alns_is_manually_selectable_but_not_in_automatic_rotation(self):
        args = self.auto_args()
        args.algorithm = "alns"
        args.iterations = 12_345
        args.seed = 987

        command = build_search_command(args)

        self.assertIn("alns", ALGORITHMS)
        self.assertTrue(
            all("alns" not in cycle for cycle in SEARCH_CYCLES.values())
        )
        self.assertEqual(
            command[command.index("-m") + 1], "benchmarks.run_alns"
        )
        self.assertEqual(command[command.index("--evaluations") + 1], "12345")
        self.assertEqual(command[command.index("--seed") + 1], "987")
        self.assertIn("--promote", command)
        self.assertEqual(
            command[command.index("--candidate-count") + 1], "512"
        )

    def test_alns_evaluation_count_is_parsed_from_run_logs(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "alns.log"
            path.write_text(
                "ALNS progress 2 iterations; "
                "2,048/100,000 unique full-objective evaluations; current -1\n"
                "ALNS complete: -1; 2,400 unique full-objective evaluations\n",
                encoding="utf-8",
            )
            self.assertEqual(
                evaluations_from_log(path, "alns", 100_000), 2_400
            )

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
