from types import SimpleNamespace
import unittest

import numpy as np

from benchmarks.lp_grid_search import (
    CellFeasibilityLP,
    FormationState,
    LPGridProblem,
    search,
)

try:
    from ortools.linear_solver import pywraplp
except ImportError:
    pywraplp = None


def small_problem():
    reference = SimpleNamespace(
        stms=np.repeat(np.eye(6, dtype=np.float64)[None, :, :], 1, axis=0),
        n_sat=1,
        n_meas=1,
        grid_size=3,
        inflation_factor=1.23,
    )
    return LPGridProblem(
        reference,
        np.full(6, -10.0, dtype=np.float64),
        np.full(6, 10.0, dtype=np.float64),
    )


class LPGridSearchTests(unittest.TestCase):
    def test_formation_score_uses_official_projection_difference_support(self):
        formation = FormationState(small_problem(), np.zeros(6))

        self.assertAlmostEqual(formation.key[0], -3 / 25)
        self.assertEqual(formation.totals, [3 / 25])

    @unittest.skipIf(pywraplp is None, "Optional OR-Tools LP solver is not installed")
    def test_cell_solver_recovers_the_requested_official_grid_cell(self):
        problem = small_problem()
        solver = CellFeasibilityLP(problem, 0)

        state = solver.solve((1, 1, 1), reference=[0.2, 0.2, 0.2, 0, 0, 0])

        self.assertIsNotNone(state)
        self.assertEqual(FormationState(problem, state).cells[0][0], (1, 1, 1))

    @unittest.skipIf(pywraplp is None, "Optional OR-Tools LP solver is not installed")
    def test_lp_budget_exhaustion_preserves_incumbent(self):
        problem = small_problem()
        incumbent = np.zeros(6).tolist()

        result = search(problem, incumbent, max_lp_calls=1)

        self.assertEqual(result["x"], incumbent)
        self.assertEqual(result["fitness"], problem.fitness(incumbent)[0])
        self.assertEqual(result["lp_grid_search"]["lp_calls"], 1)
        self.assertEqual(result["lp_grid_search"]["stop_reason"], "lp_limit")

    def test_target_score_stops_search_without_lp_calls_when_already_met(self):
        problem = small_problem()
        incumbent = np.zeros(6).tolist()

        result = search(problem, incumbent, target_score=-0.1)

        self.assertEqual(result["x"], incumbent)
        self.assertEqual(result["lp_grid_search"]["lp_calls"], 0)
        self.assertEqual(result["lp_grid_search"]["stop_reason"], "target_reached")


if __name__ == "__main__":
    unittest.main()
