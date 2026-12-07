import unittest

import numpy as np

from benchmarks.run_constructive_search import (
    CoverageState,
    choose_balanced,
    sample_trajectory_bank,
)
from src.evaluation.cases import make_reference_problem
from src.evaluation.constraints import observation_position_maps


class ConstructiveSearchTests(unittest.TestCase):
    def test_incremental_baselines_match_a_hand_calculated_pair(self):
        coverage = CoverageState(3)
        trajectories = np.asarray(
            [
                [[0, 0, 0]] * 3,
                [[1, 0, 0]] * 3,
            ],
            dtype=np.int16,
        )

        np.testing.assert_array_equal(
            coverage.marginal_counts(trajectories),
            np.asarray([[3, 3, 3], [3, 3, 3]]),
        )
        coverage.add(trajectories[0])
        np.testing.assert_array_equal(
            coverage.marginal_counts(trajectories[1:]),
            np.asarray([[4, 4, 4]]),
        )
        coverage.add(trajectories[1])
        np.testing.assert_array_equal(coverage.counts, np.asarray([7, 7, 7]))

    def test_selection_prioritizes_the_weakest_observation(self):
        scores = np.asarray(
            [
                [1.0, 1.0, 1.0],
                [1.1, 1.1, 0.9],
            ]
        )
        self.assertEqual(choose_balanced(scores, np.random.default_rng(1)), 0)

    def test_sum_breaks_ties_in_the_minimum_observation(self):
        scores = np.asarray(
            [
                [1.0, 1.1, 1.0],
                [1.0, 1.4, 1.0],
            ]
        )
        self.assertEqual(choose_balanced(scores, np.random.default_rng(1)), 1)

    def test_exact_ties_are_reproducible_for_a_seed(self):
        scores = np.ones((4, 3))
        first = choose_balanced(scores, np.random.default_rng(73))
        second = choose_balanced(scores, np.random.default_rng(73))
        self.assertEqual(first, second)

    def test_targeted_trajectories_hit_two_epochs_and_stay_inside_input_bounds(self):
        udp = make_reference_problem("hard")
        maps = observation_position_maps(udp.stms, udp.inflation_factor)
        lower = np.asarray([-1.0] * 3 + [-10.0] * 3)
        upper = -lower
        states = sample_trajectory_bank(
            64, maps, udp.grid_size, lower, upper, np.random.default_rng(91)
        )

        positions = np.einsum("tij,nj->nti", maps, states)
        self.assertEqual(states.shape, (64, 6))
        self.assertTrue(np.all(states >= lower))
        self.assertTrue(np.all(states <= upper))
        self.assertTrue(np.all(np.abs(positions) < 1.0))


if __name__ == "__main__":
    unittest.main()
