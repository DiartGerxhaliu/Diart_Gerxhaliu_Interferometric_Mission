import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from benchmarks.discrete_local_search import (
    DiscreteFormation,
    MoveEvaluation,
    coordinated_beam_search,
    make_boundary_actions,
    make_coverage_guided_actions,
    make_satellite_actions,
    select_diverse_beam,
    save_best_checkpoint,
    update_global_incumbent,
)
from src.evaluation.constraints import is_inside_observation_bounds
from src.evaluation.gpu import gpu_fitness_batch
from src.evaluation.objectives import observation_scores


class SyntheticFormation:
    def __init__(self, n_sat=4):
        self.n_sat = n_sat
        self.states = np.zeros((n_sat, 6), dtype=np.float64)

    @staticmethod
    def _cells_for_states(states):
        marker = np.rint(states[:, 0]).astype(np.int16)
        return np.stack((marker, np.zeros_like(marker), np.zeros_like(marker)), axis=-1)[None]

    def prepare_replacements(self, replacements):
        candidate = np.zeros(6 * self.n_sat, dtype=np.float64)
        genes = candidate.reshape(6, self.n_sat)
        normalized = tuple(
            (int(satellite), np.asarray(state, dtype=np.float64).copy())
            for satellite, state in replacements
        )
        for satellite, state in normalized:
            genes[:, satellite] = state
        cells = self._cells_for_states(genes.T)
        return candidate, normalized, cells.tobytes()


def synthetic_evaluation(replacements, fitness, secondary):
    return MoveEvaluation(
        float(fitness),
        np.asarray([secondary], dtype=np.float64),
        tuple(replacements),
        0,
        False,
    )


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

    def make_synthetic_actions(self, formation):
        actions = {}
        singles = []
        for satellite in range(formation.n_sat):
            state = np.zeros(6, dtype=np.float64)
            state[0] = satellite + 1
            evaluation = synthetic_evaluation(((satellite, state),), 0.0, 1.0)
            singles.append(evaluation)
            actions[satellite] = [evaluation]
        return singles, actions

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

    def test_coordinated_pair_can_improve_when_both_single_moves_are_neutral(self):
        formation = SyntheticFormation()
        singles, actions = self.make_synthetic_actions(formation)

        def score_moves(specs):
            scored = []
            for replacements in specs:
                selected = {satellite for satellite, _ in replacements}
                fitness = -1.0 if selected == {0, 1} else 0.0
                scored.append(
                    synthetic_evaluation(replacements, fitness, len(selected))
                )
            return scored

        compounds = coordinated_beam_search(
            singles,
            actions,
            formation,
            score_moves,
            beam_width=8,
            candidate_limit=1,
            max_arity=2,
            compound_limit=32,
            satellite_order=np.arange(formation.n_sat),
        )

        self.assertTrue(any(item.fitness < 0 for item in compounds))

    def test_pairs_are_scored_even_when_a_single_move_improves(self):
        formation = SyntheticFormation()
        singles, actions = self.make_synthetic_actions(formation)
        singles = [
            synthetic_evaluation(
                item.replacements, -0.1, item.secondary_score
            )
            for item in singles
        ]
        scored_arities = []

        def score_moves(specs):
            scored_arities.extend(len(spec) for spec in specs)
            return [
                synthetic_evaluation(spec, 0.0, len(spec))
                for spec in specs
            ]

        coordinated_beam_search(
            singles,
            actions,
            formation,
            score_moves,
            beam_width=4,
            candidate_limit=1,
            max_arity=2,
            compound_limit=16,
            satellite_order=np.arange(formation.n_sat),
        )

        self.assertIn(2, scored_arities)

    def test_coordinated_three_satellite_move_crosses_neutral_pair_intermediate(self):
        formation = SyntheticFormation()
        singles, actions = self.make_synthetic_actions(formation)

        def score_moves(specs):
            scored = []
            for replacements in specs:
                selected = {satellite for satellite, _ in replacements}
                fitness = -1.0 if selected == {0, 1, 2} else 0.0
                scored.append(
                    synthetic_evaluation(replacements, fitness, len(selected))
                )
            return scored

        compounds = coordinated_beam_search(
            singles,
            actions,
            formation,
            score_moves,
            beam_width=8,
            candidate_limit=1,
            max_arity=3,
            compound_limit=64,
            satellite_order=np.arange(formation.n_sat),
        )

        self.assertTrue(any(len(item.replacements) == 3 for item in compounds))
        self.assertTrue(any(item.fitness < 0 for item in compounds))

    def test_beam_deduplicates_grid_states_and_keeps_diverse_moves(self):
        formation = SyntheticFormation()
        singles, _ = self.make_synthetic_actions(formation)
        duplicate = synthetic_evaluation(
            ((0, np.asarray([1.0, 0, 0, 0, 0, 0.5])),), 0.0, 1.0
        )
        beam = select_diverse_beam(
            singles + [duplicate], formation, width=3
        )

        self.assertEqual(len(beam), 3)
        signatures = [
            formation.prepare_replacements(item.replacements)[2]
            for item in beam
        ]
        self.assertEqual(len(set(signatures)), len(signatures))
        changed_satellites = {
            item.replacements[0][0] for item in beam
        }
        self.assertEqual(len(changed_satellites), 3)

    def test_worse_exploration_does_not_replace_global_incumbent_or_formation(self):
        formation = SyntheticFormation()
        singles, actions = self.make_synthetic_actions(formation)
        original = formation.states.copy()
        incumbent_fitness = -0.5

        def score_moves(specs):
            return [
                synthetic_evaluation(replacements, 0.25, 4.0)
                for replacements in specs
            ]

        compounds = coordinated_beam_search(
            singles,
            actions,
            formation,
            score_moves,
            beam_width=4,
            candidate_limit=1,
            max_arity=3,
            compound_limit=24,
            satellite_order=np.arange(formation.n_sat),
        )

        self.assertTrue(all(item.fitness >= 0.0 for item in compounds))
        best_after_search = min(
            [incumbent_fitness] + [item.fitness for item in compounds]
        )
        self.assertEqual(best_after_search, incumbent_fitness)
        np.testing.assert_array_equal(formation.states, original)
        incumbent = np.arange(6, dtype=np.float64)
        retained, retained_fitness = update_global_incumbent(
            incumbent, incumbent_fitness, np.full(6, 9.0), 0.25
        )
        np.testing.assert_array_equal(retained, incumbent)
        self.assertEqual(retained_fitness, incumbent_fitness)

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
            candidate = formation.candidate.reshape(6, formation.n_sat)
            candidate[:, 3] = action
            self.assertTrue(
                is_inside_observation_bounds(
                    candidate.reshape(-1),
                    formation.position_maps,
                    formation.n_sat,
                )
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

    def test_satellite_action_generation_uses_protected_lp_cells(self):
        _, _, formation = self.make_formation()
        satellite = 3
        state = make_boundary_actions(
            formation,
            satellite,
            np.eye(6) * 0.05,
            np.random.default_rng(606),
        )[0]

        class FakeLP:
            def __init__(self):
                self.protected = []
                self.targets = []

            def protect_cells(self, cells):
                self.protected.append(cells.copy())

            def solve(self, cell, reference):
                self.targets.append(cell)
                return None

        models = [FakeLP() for _ in range(formation.n_observations)]
        with patch(
            "benchmarks.discrete_local_search.make_coverage_guided_actions",
            return_value=[state],
        ), patch(
            "benchmarks.discrete_local_search.make_boundary_actions",
            return_value=[],
        ):
            actions = make_satellite_actions(
                formation,
                satellite,
                np.eye(6) * 0.05,
                np.random.default_rng(607),
                candidate_limit=2,
                lp_models=models,
                lp_candidates_per_satellite=1,
            )

        self.assertTrue(actions)
        self.assertTrue(any(model.targets for model in models))
        self.assertLessEqual(
            sum(len(model.targets) for model in models), 1
        )
        for epoch, model in enumerate(models):
            for protected in model.protected:
                self.assertNotIn(epoch, protected)
                self.assertEqual(len(protected), formation.n_observations - 1)

    def test_replacements_are_kept_strictly_inside_observation_bounds(self):
        _, maps, formation = self.make_formation()
        evaluation = formation.evaluate_replacements(
            ((3, np.full(6, 5.0, dtype=np.float64)),)
        )
        candidate = formation.candidate.reshape(6, formation.n_sat)
        for satellite, state in evaluation.replacements:
            candidate[:, satellite] = state

        self.assertTrue(
            is_inside_observation_bounds(
                candidate.reshape(-1), maps, formation.n_sat
            )
        )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for GPU agreement")
    def test_gpu_fitness_matches_cpu_objective(self):
        problem, _, formation = self.make_formation()
        expected_observations = observation_scores(formation.candidate, problem)
        fitness, observations = gpu_fitness_batch(
            formation.candidate,
            problem,
            return_observation_scores=True,
        )

        np.testing.assert_allclose(
            observations.detach().cpu().numpy()[0],
            expected_observations,
            atol=1e-12,
            rtol=0.0,
        )
        self.assertAlmostEqual(
            float(fitness.detach().cpu().numpy()[0]),
            -float(expected_observations.min()),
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
