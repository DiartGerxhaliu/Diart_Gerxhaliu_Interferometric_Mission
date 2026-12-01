import unittest

import numpy as np

from benchmarks.cma_es import CMAES, default_population_size, reflect_to_unit_box


class CMAESTests(unittest.TestCase):
    def test_full_covariance_sampling_and_update(self):
        rng = np.random.default_rng(21)
        strategy = CMAES(np.zeros(12), 8, sigma=0.2)

        directions = strategy.ask(rng)
        strategy.tell(
            directions,
            np.arange(8, dtype=np.float64),
            rng,
        )

        self.assertEqual(strategy.covariance.shape, (12, 12))
        self.assertEqual(strategy.generation, 1)
        self.assertTrue(np.isfinite(strategy.mean).all())
        self.assertTrue(np.isfinite(strategy.covariance).all())
        self.assertTrue(np.isfinite(strategy.sigma))
        self.assertGreater(strategy.sigma, 0.0)

    def test_better_ranked_steps_move_the_mean(self):
        strategy = CMAES(np.zeros(6), 4, sigma=0.2)
        directions = np.zeros((4, 6))
        directions[:2, 0] = 1.0

        strategy.tell(
            directions,
            np.asarray([0.0, 0.0, 1.0, 2.0]),
            np.random.default_rng(22),
        )

        self.assertGreater(strategy.mean[0], 0.0)
        np.testing.assert_array_equal(strategy.mean[1:], np.zeros(5))

    def test_secondary_scores_guide_official_score_ties(self):
        strategy = CMAES(np.zeros(6), 4, sigma=0.2)
        directions = np.zeros((4, 6))
        directions[:2, 0] = 1.0

        strategy.tell(
            directions,
            np.ones(4),
            np.random.default_rng(23),
            secondary_scores=np.asarray([4.0, 3.0, 2.0, 1.0]),
        )

        self.assertGreater(strategy.mean[0], 0.0)

    def test_strategy_improves_a_smooth_objective(self):
        rng = np.random.default_rng(42)
        strategy = CMAES(np.full(12, 0.8), 12, sigma=0.4)
        initial_score = float(np.dot(strategy.mean, strategy.mean))
        best_score = initial_score

        for _ in range(100):
            directions = strategy.ask(rng)
            candidates = reflect_to_unit_box(strategy.mean + strategy.sigma * directions)
            scores = np.sum(candidates * candidates, axis=1)
            best_score = min(best_score, float(scores.min()))
            effective_directions = (candidates - strategy.mean) / strategy.sigma
            strategy.tell(effective_directions, scores, rng)

        self.assertLess(best_score, initial_score * 1e-4)

    def test_restart_resets_full_covariance_and_reflection_respects_bounds(self):
        strategy = CMAES(np.ones(6), 4, sigma=0.2)
        strategy.path_c.fill(1.0)
        strategy.path_sigma.fill(1.0)
        strategy.generation = 5

        strategy.restart(np.zeros(6), 0.3)
        reflected = reflect_to_unit_box(np.asarray([-5.0, -1.0, 0.0, 1.0, 5.0]))

        np.testing.assert_array_equal(strategy.mean, np.zeros(6))
        np.testing.assert_array_equal(strategy.covariance, np.eye(6))
        np.testing.assert_array_equal(strategy.path_c, np.zeros(6))
        np.testing.assert_array_equal(strategy.path_sigma, np.zeros(6))
        self.assertEqual(strategy.sigma, 0.3)
        self.assertEqual(strategy.generation, 0)
        self.assertTrue(np.all(reflected >= -1.0))
        self.assertTrue(np.all(reflected <= 1.0))

    def test_population_size_scales_with_dimension(self):
        self.assertGreaterEqual(default_population_size(240), 4)

    def test_requires_multiple_parents(self):
        with self.assertRaisesRegex(ValueError, "population-size >= 4"):
            CMAES(np.zeros(6), 3)


if __name__ == "__main__":
    unittest.main()
