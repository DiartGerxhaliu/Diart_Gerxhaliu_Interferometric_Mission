import unittest

import numpy as np

from benchmarks.run_incumbent_trajectory_sweep import sample_pair_trajectories
from src.evaluation.cases import make_reference_problem
from src.evaluation.constraints import observation_position_maps


class IncumbentTrajectorySweepTests(unittest.TestCase):
    def test_pair_targeted_paths_respect_bounds_and_hit_two_grids(self):
        udp = make_reference_problem("hard")
        maps = observation_position_maps(udp.stms, udp.inflation_factor)
        n_sat = int(udp.n_sat)
        lower, upper = (
            np.asarray(v).reshape(6, n_sat)[:, 0] for v in udp.get_bounds()
        )

        states = sample_pair_trajectories(
            30,
            maps,
            udp.grid_size,
            lower,
            upper,
            np.random.default_rng(27),
        )

        self.assertEqual(states.ndim, 2)
        self.assertEqual(states.shape[1], 6)
        self.assertTrue(np.all(states >= lower))
        self.assertTrue(np.all(states <= upper))
        positions = np.einsum("tij,nj->nti", maps, states)
        inside = np.all((positions > -1.0) & (positions < 1.0), axis=2)
        self.assertTrue(np.all(inside.sum(axis=1) >= 2))


if __name__ == "__main__":
    unittest.main()
