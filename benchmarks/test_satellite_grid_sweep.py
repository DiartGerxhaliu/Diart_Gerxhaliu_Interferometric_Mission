import unittest

import numpy as np

from benchmarks.run_satellite_grid_sweep import (
    feasible_satellite_cells,
    grid_cell_centers,
)


class SatelliteGridSweepTests(unittest.TestCase):
    def test_cell_centers_map_one_to_one_to_all_grid_cells(self):
        grid_size = 21
        centers = grid_cell_centers(grid_size)
        center = grid_size // 2
        cells = (centers * grid_size / 2 + center).astype(int)
        expected = np.stack(
            np.meshgrid(
                np.arange(grid_size),
                np.arange(grid_size),
                np.arange(grid_size),
                indexing="ij",
            ),
            axis=-1,
        ).reshape(-1, 3)

        self.assertEqual(centers.shape, (grid_size**3, 3))
        self.assertTrue(np.all(np.abs(centers) < 1.0))
        np.testing.assert_array_equal(cells, expected)

    def test_identity_observation_maps_keep_every_cell_feasible(self):
        cells = grid_cell_centers(11)
        maps = np.zeros((3, 3, 6), dtype=np.float64)
        for observation in range(3):
            maps[observation, :, :3] = np.eye(3)

        feasible = feasible_satellite_cells(cells, np.zeros(3), maps)

        self.assertEqual(feasible.shape, (len(cells),))
        self.assertTrue(feasible.all())

    def test_velocity_can_make_a_cell_fail_a_later_observation_bound(self):
        cells = grid_cell_centers(21)
        maps = np.zeros((3, 3, 6), dtype=np.float64)
        for observation in range(3):
            maps[observation, :, :3] = np.eye(3)
        maps[1, :, 3:] = np.eye(3)

        feasible = feasible_satellite_cells(cells, np.array([0.5, 0.0, 0.0]), maps)

        self.assertFalse(feasible.all())
        self.assertTrue(feasible.any())


if __name__ == "__main__":
    unittest.main()
