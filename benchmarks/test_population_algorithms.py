import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from benchmarks.run_optimization import (
    DUAL_ANNEAL_INITIAL_TEMPERATURE,
    adapt_cma_restart,
    adapt_de_step_multiplier,
    adapt_genetic_step_multiplier,
    adapt_population_restart_interval,
    balanced_minimax_ranking,
    apply_recovery_profile,
    dual_annealing_acceptance_mask,
    dual_annealing_temperature,
    diversity_based_refresh_size,
    make_dual_annealing_proposals,
    make_de_offspring,
    make_hybrid_proposals,
    make_offspring,
    load_diverse_archive,
    make_restart_candidates,
    mutate_candidates,
    parent_improvement_rate,
    population_diversity,
    random_candidates,
    rank_fitnesses,
    sample_de_indices,
    schedule_hybrid_annealing,
    should_report_progress,
    update_de_population,
)


class PopulationAlgorithmTests(unittest.TestCase):
    def setUp(self):
        self.n_sat = 8
        self.lower = np.full(6 * self.n_sat, -1.0)
        self.upper = np.full(6 * self.n_sat, 1.0)
        self.mutation_map = np.random.default_rng(7).normal(size=(6, 6)) * 0.01

    def test_hybrid_progress_is_reported_every_5000_evaluations(self):
        self.assertFalse(
            should_report_progress("hybrid", 249, 4_980, 0, 5_000_000)
        )
        self.assertTrue(
            should_report_progress("hybrid", 250, 5_000, 0, 5_000_000)
        )
        self.assertFalse(
            should_report_progress("hybrid", 375, 7_500, 5_000, 5_000_000)
        )
        self.assertTrue(
            should_report_progress("hybrid", 500, 10_000, 5_000, 5_000_000)
        )
        self.assertTrue(
            should_report_progress("hybrid", 251, 5_020, 5_000, 5_020)
        )
        self.assertFalse(
            should_report_progress("hybrid", 24, 480, 0, 5_000_000)
        )

    def test_other_algorithms_keep_their_25_generation_progress_cadence(self):
        self.assertFalse(should_report_progress("de", 24, 480, 0, 5_000_000))
        self.assertTrue(should_report_progress("de", 25, 500, 0, 5_000_000))

    def test_balanced_ranking_prefers_candidates_with_stronger_mean_at_equal_minimum(self):
        fitness = np.array([-1.5, -1.5])
        observation_sums = np.array([4.5, 4.8])

        ranking = balanced_minimax_ranking(fitness, observation_sums, 0.25)

        self.assertLess(ranking[1], ranking[0])
        # The exact score remains untouched for promotion.
        np.testing.assert_array_equal(fitness, [-1.5, -1.5])

    def test_balanced_ranking_rejects_invalid_weight(self):
        with self.assertRaisesRegex(ValueError, "mean_weight"):
            balanced_minimax_ranking(np.array([1.0]), np.array([3.0]), 1.0)

    def test_recovery_profiles_increase_diversification_by_strategy(self):
        wide = SimpleNamespace(
            recovery_stage=4,
            recovery_strategy="wide",
            restart_after=100,
            velocity_bound=10.0,
            temperature=0.35,
        )
        wide_intensity = apply_recovery_profile(wide)
        self.assertGreater(wide.velocity_bound, 10.0)
        self.assertLess(wide.restart_after, 100)

        basin = SimpleNamespace(
            recovery_stage=4,
            recovery_strategy="basin",
            restart_after=100,
            velocity_bound=10.0,
            temperature=0.35,
        )
        apply_recovery_profile(basin)
        self.assertGreater(basin.temperature, 0.35)
        self.assertEqual(basin.velocity_bound, 10.0)

        satellite = SimpleNamespace(
            recovery_stage=4,
            recovery_strategy="satellite",
            restart_after=100,
            velocity_bound=10.0,
            temperature=0.35,
        )
        satellite_intensity = apply_recovery_profile(satellite)
        self.assertEqual(satellite_intensity, wide_intensity)
        self.assertGreater(satellite_intensity, 1.0)

    def test_genetic_mutation_uses_satellite_state_matrix(self):
        parents = np.zeros((4, 6 * self.n_sat))
        children = mutate_candidates(
            parents,
            self.lower,
            self.upper,
            self.n_sat,
            self.mutation_map,
            np.random.default_rng(8),
        )

        self.assertEqual(children.shape, parents.shape)
        self.assertTrue(np.isfinite(children).all())
        self.assertTrue(np.any(children != 0.0))
        self.assertTrue(np.all(children >= self.lower))
        self.assertTrue(np.all(children <= self.upper))

    def test_random_candidates_cover_more_of_the_velocity_bounds(self):
        lower = self.lower.copy()
        upper = self.upper.copy()
        lower[3 * self.n_sat :] = -10.0
        upper[3 * self.n_sat :] = 10.0
        candidates = random_candidates(
            1024, lower, upper, self.n_sat, 10.0, np.random.default_rng(18)
        )

        velocity_coverage = np.mean(
            np.abs(candidates[:, 3 * self.n_sat :]) / 10.0
        )
        self.assertGreater(velocity_coverage, 0.29)

    def test_diverse_archive_loader_checks_case_and_bounds_candidates(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "archive.npz"
            candidates = np.zeros((2, 6 * self.n_sat), dtype=np.float64)
            candidates[1] = 2.0
            np.savez(path, case_id="hard", x=candidates)

            loaded = load_diverse_archive(
                path,
                "hard",
                self.n_sat,
                self.lower,
                self.upper,
            )

        self.assertEqual(loaded.shape, (2, 6 * self.n_sat))
        self.assertTrue(np.all(loaded <= self.upper))
        self.assertTrue(np.all(loaded >= self.lower))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "wrong_case.npz"
            np.savez(path, case_id="medium", x=np.zeros((1, 6 * self.n_sat)))
            with self.assertRaisesRegex(ValueError, "does not match case"):
                load_diverse_archive(
                    path, "hard", self.n_sat, self.lower, self.upper
                )

    def test_population_restart_preserves_and_explores_archived_basins(self):
        rng = np.random.default_rng(1031)
        archive = np.repeat(
            np.arange(4, dtype=np.float64)[:, None] * 0.01,
            6 * self.n_sat,
            axis=1,
        )

        refreshed, guided_count = make_restart_candidates(
            64,
            np.zeros(6 * self.n_sat),
            archive,
            np.full(6 * self.n_sat, -2.0),
            np.full(6 * self.n_sat, 2.0),
            self.n_sat,
            1.0,
            self.mutation_map,
            rng,
        )

        np.testing.assert_array_equal(refreshed[:3], archive[:3])
        self.assertGreater(guided_count, len(archive))
        self.assertTrue(np.all(refreshed >= -2.0))
        self.assertTrue(np.all(refreshed <= 2.0))

    def test_genetic_mutations_change_broader_satellite_subsets(self):
        parents = np.zeros((1024, 6 * self.n_sat))
        children = mutate_candidates(
            parents,
            np.full(6 * self.n_sat, -100.0),
            np.full(6 * self.n_sat, 100.0),
            self.n_sat,
            np.eye(6) * 0.01,
            np.random.default_rng(19),
        )
        states_changed = np.any(children.reshape(-1, 6, self.n_sat) != 0, axis=1)

        self.assertGreater(states_changed.sum(axis=1).mean() / self.n_sat, 0.30)

    def test_mutation_map_must_match_reference_state_matrix(self):
        with self.assertRaisesRegex(ValueError, r"shape \(6, 6\)"):
            mutate_candidates(
                np.zeros((1, 6 * self.n_sat)),
                self.lower,
                self.upper,
                self.n_sat,
                np.zeros((6 * self.n_sat, 9)),
                np.random.default_rng(12),
            )

    def test_genetic_and_dual_annealing_proposals_are_bounded(self):
        population = np.zeros((8, 6 * self.n_sat))
        population[4:] = 0.25
        fitnesses = np.arange(8, dtype=np.float64)
        rng = np.random.default_rng(9)

        children, _, _ = make_offspring(
            population,
            fitnesses,
            4,
            self.lower,
            self.upper,
            self.n_sat,
            1.0,
            self.mutation_map,
            rng,
            0.35,
            1.0,
        )
        proposals = make_dual_annealing_proposals(
            population[:4],
            self.lower,
            self.upper,
            self.n_sat,
            self.mutation_map,
            rng,
            DUAL_ANNEAL_INITIAL_TEMPERATURE,
        )

        for candidates in (children, proposals):
            self.assertEqual(candidates.shape, (4, 6 * self.n_sat))
            self.assertTrue(np.isfinite(candidates).all())
            self.assertTrue(np.all(candidates >= self.lower))
            self.assertTrue(np.all(candidates <= self.upper))

    def test_hybrid_combines_cma_samples_with_annealed_visits(self):
        rng = np.random.default_rng(312)
        cma_candidates = random_candidates(
            32, self.lower, self.upper, self.n_sat, 1.0, rng
        )
        proposals = make_hybrid_proposals(
            cma_candidates,
            self.lower,
            self.upper,
            self.n_sat,
            self.mutation_map,
            rng,
            DUAL_ANNEAL_INITIAL_TEMPERATURE,
        )

        self.assertEqual(proposals.shape, cma_candidates.shape)
        self.assertTrue(np.isfinite(proposals).all())
        self.assertTrue(np.all(proposals >= self.lower))
        self.assertTrue(np.all(proposals <= self.upper))
        self.assertTrue(np.any(proposals != cma_candidates))

    def test_differential_evolution_generates_small_batches(self):
        population = np.random.default_rng(10).uniform(
            self.lower, self.upper, size=(4, 6 * self.n_sat)
        )
        children, targets, immigrants = make_de_offspring(
            population,
            1,
            self.lower,
            self.upper,
            self.n_sat,
            1.0,
            np.random.default_rng(11),
            1.0,
            population[0],
        )

        self.assertEqual(children.shape, (1, 6 * self.n_sat))
        self.assertEqual(targets.shape, (1,))
        self.assertEqual(len(immigrants), 1)

    def test_differential_evolution_accepts_pbest_guidance(self):
        population = np.random.default_rng(102).uniform(
            self.lower, self.upper, size=(32, 6 * self.n_sat)
        )
        population_fitness = np.arange(32, dtype=np.float64)

        children, targets, immigrants = make_de_offspring(
            population,
            16,
            self.lower,
            self.upper,
            self.n_sat,
            1.0,
            np.random.default_rng(103),
            1.0,
            population[0],
            population_fitness=population_fitness,
        )

        self.assertEqual(children.shape, (16, 6 * self.n_sat))
        self.assertTrue(np.isfinite(children).all())
        self.assertTrue(np.all(children >= self.lower))
        self.assertTrue(np.all(children <= self.upper))

    def test_de_samples_four_distinct_indices_per_trial(self):
        indices = sample_de_indices(256, 4, np.random.default_rng(13))

        self.assertEqual(indices.shape, (4, 256))
        self.assertTrue(
            all(np.unique(indices[:, column]).size == 4 for column in range(256))
        )

    def test_de_keeps_only_the_best_improving_trial_per_target(self):
        population = np.zeros((4, 2))
        population_fitness = np.zeros(4)
        children = np.asarray([[1, 0], [2, 0], [3, 0], [4, 0], [5, 0]])
        child_fitness = np.asarray([-1.0, -2.0, 1.0, -1.0, -2.0])
        target_indices = np.asarray([1, 1, 1, 3, 3])

        update_de_population(
            population,
            population_fitness,
            children,
            child_fitness,
            target_indices,
            np.random.default_rng(14),
        )

        np.testing.assert_array_equal(population[1], children[1])
        np.testing.assert_array_equal(population[3], children[4])
        np.testing.assert_array_equal(population[[0, 2]], np.zeros((2, 2)))
        np.testing.assert_array_equal(population_fitness, [0.0, -2.0, 0.0, -2.0])

    def test_de_can_drift_to_a_novel_candidate_on_a_fitness_plateau(self):
        population = np.zeros((2, 2))
        children = np.asarray([[1.0, 0.0]])
        population_fitness = np.zeros(2)
        child_fitness = np.zeros(1)

        update_de_population(
            population,
            population_fitness,
            children,
            child_fitness,
            np.asarray([0]),
            np.random.default_rng(15),
            neutral_acceptance=1.0,
        )

        np.testing.assert_array_equal(population[0], children[0])

    def test_de_prefers_secondary_gain_when_official_fitness_is_tied(self):
        population = np.zeros((1, 2))
        population_fitness = np.zeros(1)
        population_secondary = np.asarray([1.0])
        children = np.asarray([[1.0, 0.0]])
        child_fitness = np.zeros(1)
        child_secondary = np.asarray([2.0])

        update_de_population(
            population,
            population_fitness,
            children,
            child_fitness,
            np.asarray([0]),
            np.random.default_rng(151),
            neutral_acceptance=0.0,
            population_secondary=population_secondary,
            child_secondary=child_secondary,
        )

        np.testing.assert_array_equal(population[0], children[0])
        np.testing.assert_array_equal(population_secondary, [2.0])

    def test_equal_fitnesses_receive_randomized_genetic_ranks(self):
        fitnesses = np.ones(32)
        first = rank_fitnesses(fitnesses, np.random.default_rng(16))
        second = rank_fitnesses(fitnesses, np.random.default_rng(17))

        np.testing.assert_array_equal(np.sort(first), np.arange(len(fitnesses)))
        self.assertFalse(np.array_equal(first, second))

    def test_secondary_scores_rank_candidates_only_when_official_scores_tie(self):
        fitnesses = np.asarray([-1.0, -1.0, -0.5])
        secondary = np.asarray([1.0, 2.0, 100.0])

        order = rank_fitnesses(
            fitnesses, np.random.default_rng(161), secondary
        )

        np.testing.assert_array_equal(order, [1, 0, 2])

    def test_secondary_gain_counts_as_parent_improvement(self):
        self.assertEqual(
            parent_improvement_rate(
                [0.0],
                [0.0],
                child_secondary=[2.0],
                parent_secondary=[1.0],
            ),
            1.0,
        )

    def test_adaptive_mutation_scales_stay_bounded_on_plateaus(self):
        de_scale = 1.0
        genetic_scale = 1.0
        for _ in range(500):
            de_scale = adapt_de_step_multiplier(de_scale, 0.0)
            genetic_scale = adapt_genetic_step_multiplier(genetic_scale, 0.0)
        self.assertLessEqual(de_scale, 2.0)
        self.assertLessEqual(genetic_scale, 2.0)

        for _ in range(500):
            de_scale = adapt_de_step_multiplier(de_scale, 1.0)
            genetic_scale = adapt_genetic_step_multiplier(genetic_scale, 1.0)
        self.assertGreaterEqual(de_scale, 0.25)
        self.assertGreaterEqual(genetic_scale, 0.5)

    def test_cma_restart_interval_and_sigma_follow_restart_effectiveness(self):
        interval, sigma = adapt_cma_restart(
            2_000, 0.2, improved_since_restart=False, minimum_interval=2_000
        )
        self.assertEqual(interval, 4_000)
        self.assertAlmostEqual(sigma, 0.3)

        interval, sigma = adapt_cma_restart(
            interval, sigma, improved_since_restart=True, minimum_interval=2_000
        )
        self.assertEqual(interval, 3_000)
        self.assertAlmostEqual(sigma, 0.2)

        interval, sigma = adapt_cma_restart(
            16_000, 1.0, improved_since_restart=False, minimum_interval=2_000
        )
        self.assertEqual((interval, sigma), (16_000, 1.0))

    def test_population_restart_intervals_adapt_to_improvement_history(self):
        self.assertEqual(adapt_population_restart_interval(100, 100, False), 200)
        self.assertEqual(adapt_population_restart_interval(800, 100, False), 800)
        self.assertEqual(adapt_population_restart_interval(400, 100, True), 300)
        self.assertEqual(adapt_population_restart_interval(100, 100, True), 100)

    def test_restart_replaces_more_population_after_diversity_collapse(self):
        self.assertEqual(diversity_based_refresh_size(100, 0.2, 1.0), 75)
        self.assertEqual(diversity_based_refresh_size(100, 0.4, 1.0), 50)
        self.assertEqual(diversity_based_refresh_size(100, 0.8, 1.0), 25)

    def test_hybrid_batches_preserve_requested_annealing_share(self):
        credit = 0.0
        annealing_batches = 0
        for _ in range(10):
            use_annealing, credit = schedule_hybrid_annealing(credit, 0.4)
            annealing_batches += use_annealing
        self.assertEqual(annealing_batches, 4)
        self.assertAlmostEqual(credit, 0.0)

    def test_population_diversity_is_normalized_to_search_bounds(self):
        collapsed = np.zeros((4, self.lower.size))
        self.assertEqual(
            population_diversity(collapsed, self.lower, self.upper), 0.0
        )

        spread = np.tile(np.linspace(-1.0, 1.0, 4)[:, None], (1, self.lower.size))
        self.assertAlmostEqual(
            population_diversity(spread, self.lower, self.upper),
            np.std(np.linspace(0.0, 1.0, 4)),
        )

    def test_dual_annealing_temperature_cools_then_restarts(self):
        initial = dual_annealing_temperature(1, 100)
        cooled = dual_annealing_temperature(20, 100)
        restarted = dual_annealing_temperature(101, 100)

        self.assertGreater(initial, cooled)
        self.assertEqual(initial, restarted)

    def test_dual_annealing_accepts_improvements_and_plateau_moves(self):
        accepted = dual_annealing_acceptance_mask(
            np.asarray([-1.0, 0.0, 0.0, 0.1]),
            np.asarray([0.0, 0.0, 0.0, 0.0]),
            np.asarray([0.0, 2.0, 1.0, 0.0]),
            np.asarray([0.0, 1.0, 1.0, 0.0]),
            temperature=0.001,
            rng=np.random.default_rng(211),
        )

        np.testing.assert_array_equal(accepted, [True, True, True, False])

    def test_no_eligible_parent_trials_have_zero_improvement_rate(self):
        self.assertEqual(parent_improvement_rate([-2.0], [-1.0], [0]), 0.0)
        self.assertEqual(parent_improvement_rate([-2.0], [-1.0]), 1.0)
        self.assertAlmostEqual(
            parent_improvement_rate(
                [0.0], [0.0], neutral_acceptance=0.2
            ),
            0.2,
        )


if __name__ == "__main__":
    unittest.main()
