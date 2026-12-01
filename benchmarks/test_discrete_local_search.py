import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from benchmarks.discrete_local_search import (
    DiscreteFormation,
    make_boundary_actions,
    make_coverage_guided_actions,
    save_best_checkpoint,
)
from src.evaluation.objectives import observation_scores


class DiscreteLocalSearchTests(unittest.TestCase):
    def make_problem(self):
        rng = np.random.default_rng(601)
        n_sat = 8
        grid_size = 11
        position_maps = np.zeros((3, 3, 6), dtype=np.float64)
        position_maps[0, :, :3] = np.eye(3)
        position_maps[1, :, :3] = np.eye(3) * 0.8
        position_maps[1, :, 3:] = np.eye(3) * 0.1
        position_maps[2, :, :3] = np.eye(3) * 0.6
        position_maps[2, :, 3:] = np.eye(3) * -0.15
        stms = np.zeros((3, 6, 6), dtype=np.float64)
        stms[:, :3] = position_maps
        stms[:, 3:, 3:] = np.eye(3)
        problem = SimpleNamespace(
            n_sat=n_sat,
            grid_size=grid_size,
            n_meas=3,
            scaling_factor=1.0,
            inflation_factor=1.0,
            stms=stms,
        )
        states = rng.uniform(-0.45, 0.45, size=(n_sat, 6))
        candidate = states.T.reshape(-1)
        lower = np.full(candidate.size, -1.0)
        upper = np.full(candidate.size, 1.0)
        return problem, position_maps, candidate, lower, upper

    def make_formation(self):
        problem, maps, candidate, lower, upper = self.make_problem()
        return (
            problem,
            maps,
            DiscreteFormation(candidate, maps, problem.grid_size, lower, upper),
        )

    def test_exact_difference_sets_match_cpu_objective(self):
        problem, maps, formation = self.make_formation()

        np.testing.assert_allclose(
            formation.observation_scores,
            observation_scores(formation.candidate, problem),
            atol=1e-12,
            rtol=0.0,
        )

    def test_single_and_pair_replacements_match_cpu_objective(self):
        problem, maps, formation = self.make_formation()
        rng = np.random.default_rng(602)
        replacements = (
            (2, rng.uniform(-0.8, 0.8, size=6)),
            (6, rng.uniform(-0.8, 0.8, size=6)),
        )
        evaluation = formation.evaluate_replacements(replacements)

        candidate = formation.candidate.reshape(6, formation.n_sat)
        for satellite, state in evaluation.replacements:
            candidate[:, satellite] = state
        expected = observation_scores(candidate.reshape(-1), problem)

        np.testing.assert_allclose(
            evaluation.observation_scores, expected, atol=1e-12, rtol=0.0
        )
        self.assertAlmostEqual(evaluation.fitness, -float(expected.min()))

    def test_committing_moves_preserves_incremental_difference_counts(self):
        _, maps, formation = self.make_formation()
        rng = np.random.default_rng(603)
        evaluation = formation.evaluate_replacements(
            (
                (1, rng.uniform(-0.7, 0.7, size=6)),
                (4, rng.uniform(-0.7, 0.7, size=6)),
            )
        )

        formation.commit(evaluation)
        rebuilt = DiscreteFormation(
            formation.candidate,
            maps,
            formation.grid_size,
            formation.lower,
            formation.upper,
        )

        np.testing.assert_array_equal(
            formation.occupancy_counts, rebuilt.occupancy_counts
        )
        np.testing.assert_array_equal(
            formation.difference_counts, rebuilt.difference_counts
        )
        np.testing.assert_allclose(
            formation.observation_scores, rebuilt.observation_scores
        )

    def test_equivalent_continuous_state_uses_cached_grid_score(self):
        problem, maps, candidate, lower, upper = self.make_problem()
        maps[:, :, 5] = 0.0
        problem.stms[:, :3, 5] = 0.0
        formation = DiscreteFormation(
            candidate, maps, problem.grid_size, lower, upper
        )
        changed_state = formation.states[0].copy()
        changed_state[5] += 0.25

        evaluation = formation.evaluate_replacements(((0, changed_state),))

        self.assertTrue(evaluation.cache_hit)
        self.assertEqual(evaluation.fitness, formation.fitness)

    def test_boundary_actions_cross_discrete_cells(self):
        _, maps, formation = self.make_formation()
        actions = make_boundary_actions(
            formation,
            3,
            np.eye(6) * 0.05,
            np.random.default_rng(604),
        )

        self.assertTrue(actions)
        current_cells = formation.cells[:, 3, :]
        for action in actions:
            self.assertTrue(np.all(action >= formation.lower.reshape(6, -1)[:, 3]))
            self.assertTrue(np.all(action <= formation.upper.reshape(6, -1)[:, 3]))
            self.assertFalse(
                np.array_equal(formation._cells_for_state(action), current_cells)
            )

    def test_coverage_guided_actions_change_projected_cells(self):
        _, _, formation = self.make_formation()
        actions = make_coverage_guided_actions(
            formation,
            3,
            np.eye(6) * 0.05,
            np.random.default_rng(605),
            target_limit=2,
        )

        self.assertTrue(actions)
        current_cells = formation.cells[:, 3, :]
        for action in actions:
            self.assertFalse(
                np.array_equal(formation._cells_for_state(action), current_cells)
            )

    def test_best_checkpoint_is_atomically_saved_with_search_metadata(self):
        candidate = np.arange(12, dtype=np.float64)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "best.checkpoint.npz"
            save_best_checkpoint(
                path,
                "hard",
                candidate,
                -1.6,
                71213,
                603137,
                550000,
                53137,
            )

            self.assertTrue(path.is_file())
            self.assertFalse(path.with_name("best.checkpoint.tmp.npz").exists())
            with np.load(path, allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved["x"], candidate)
                self.assertEqual(float(saved["fitness"]), -1.6)
                self.assertEqual(str(saved["algorithm"]), "multisat-grid")
                self.assertEqual(int(saved["iterations"]), 603137)


if __name__ == "__main__":
    unittest.main()
