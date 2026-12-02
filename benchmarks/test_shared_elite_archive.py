import tempfile
import unittest
from pathlib import Path

import numpy as np

from benchmarks.shared_elite_archive import update_shared_archive


class SharedEliteArchiveTests(unittest.TestCase):
    def test_archive_merges_strong_diverse_candidates_and_keeps_case_isolated(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "shared.npz"
            candidates = np.asarray(
                [
                    [-0.8, 0.0],
                    [-0.2, 0.0],
                    [0.2, 0.0],
                    [0.8, 0.0],
                ]
            )
            x, fitness, secondary = update_shared_archive(
                path,
                "hard",
                candidates,
                [-4.0, -3.0, -2.0, -1.0],
                [1.0, 1.0, 1.0, 1.0],
                -np.ones(2),
                np.ones(2),
                max_size=3,
                minimum_distance=0.25,
            )

            self.assertEqual(len(fitness), 3)
            self.assertIn(-4.0, fitness)
            self.assertEqual(len(np.unique(x, axis=0)), 3)
            self.assertEqual(secondary.shape, (3,))

            with self.assertRaisesRegex(ValueError, "does not match"):
                update_shared_archive(
                    path,
                    "medium",
                    candidates[:1],
                    [-5.0],
                    [1.0],
                    -np.ones(2),
                    np.ones(2),
                )


if __name__ == "__main__":
    unittest.main()
