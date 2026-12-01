"""Coverage-ranked grid best response with linear-programming feasibility."""

from collections import Counter
from itertools import product
import math

import numpy as np


ALGORITHM = "lp-guided-grid-best-response-v1"
PLANES = ((0, 1), (0, 2), (1, 2))


class LPGridProblem:
    """Expose the official ESA model through the LP search interface."""

    def __init__(self, reference, lower, upper):
        self.stms = np.asarray(reference.stms, dtype=np.float64)
        self.n_sat = int(reference.n_sat)
        self.n_meas = int(reference.n_meas)
        self.grid_size = int(reference.grid_size)
        self.inflation_factor = float(reference.inflation_factor)
        self.lower = np.asarray(lower, dtype=np.float64)
        self.upper = np.asarray(upper, dtype=np.float64)
        if self.stms.shape != (self.n_meas, 6, 6):
            raise ValueError("Official state-transition matrices have an invalid shape.")
        if self.lower.shape != (6 * self.n_sat,) or self.upper.shape != self.lower.shape:
            raise ValueError("Official decision bounds have an invalid shape.")
        if (
            not np.isfinite(self.stms).all()
            or not np.isfinite(self.lower).all()
            or not np.isfinite(self.upper).all()
            or np.any(self.upper <= 0)
            or not np.allclose(self.lower, -self.upper)
        ):
            raise ValueError("LP grid search requires finite, symmetric official bounds.")

    def get_bounds(self):
        return self.lower.tolist(), self.upper.tolist()

    def decode(self, x):
        values = np.asarray(x, dtype=np.float64)
        if values.shape != (6 * self.n_sat,) or not np.isfinite(values).all():
            raise ValueError("Candidate must contain six finite values per satellite.")
        return values.reshape(6, self.n_sat).T.tolist()

    def fitness(self, x):
        return (FormationState(self, x).key[0],)


def _geometry(problem):
    rows = []
    for epoch, matrix in enumerate(problem.stms):
        scale = 1.0 if epoch == 0 else problem.inflation_factor
        rows.extend([[float(value) / scale for value in row] for row in matrix[:3]])
    _, upper = problem.get_bounds()
    for component in range(6):
        row = [0.0] * 6
        row[component] = 1.0 / upper[component * problem.n_sat]
        rows.append(row)

    gram = [
        [sum(row[i] * row[j] for row in rows) for j in range(6)]
        for i in range(6)
    ]
    lower = [[0.0] * 6 for _ in range(6)]
    for i in range(6):
        for j in range(i + 1):
            value = gram[i][j] - sum(lower[i][k] * lower[j][k] for k in range(j))
            if i == j:
                lower[i][j] = math.sqrt(max(value, 1e-12))
            else:
                lower[i][j] = value / lower[j][j]
    return rows, lower


class CellFeasibilityLP:
    """Find a feasible continuous state for one exact observation-grid cell."""

    def __init__(self, problem, epoch, epsilon=1e-5):
        if type(epoch) is not int or not 0 <= epoch < problem.n_meas:
            raise ValueError("Invalid observation epoch.")
        if (
            not math.isfinite(epsilon)
            or not 0 < epsilon < 1 / (4 * problem.grid_size)
        ):
            raise ValueError("epsilon must be positive and smaller than 1/(4*grid_size).")
        try:
            from ortools.linear_solver import pywraplp
        except ImportError as error:
            raise ImportError(
                "LP grid search requires: python -m pip install -r requirements-lp.txt"
            ) from error

        self.problem, self.epoch, self.epsilon = problem, epoch, epsilon
        self.rows, lower = _geometry(problem)
        inverse = [[0.0] * 6 for _ in range(6)]
        for j in range(6):
            for i in range(5, -1, -1):
                inverse[i][j] = (
                    (i == j)
                    - sum(lower[k][i] * inverse[k][j] for k in range(i + 1, 6))
                ) / lower[i][i]
        self.inverse = inverse
        transformed = [
            [sum(row[k] * inverse[k][j] for k in range(6)) for j in range(6)]
            for row in self.rows
        ]
        self.solver = pywraplp.Solver.CreateSolver("GLOP")
        if self.solver is None:
            raise RuntimeError("The installed OR-Tools does not provide GLOP.")
        self.optimal = pywraplp.Solver.OPTIMAL
        infinity = self.solver.infinity()
        self.variables = [
            self.solver.NumVar(-infinity, infinity, f"u{i}") for i in range(6)
        ]
        distance = self.solver.NumVar(0.0, infinity, "distance")
        self.targets, self.proximity = [], []

        def row_constraint(row, lo, hi):
            constraint = self.solver.RowConstraint(lo, hi, "")
            for variable, value in zip(self.variables, row):
                constraint.SetCoefficient(variable, value)
            return constraint

        self.domain_constraints = [
            row_constraint(row, -1 + epsilon, 1 - epsilon)
            for row in transformed
        ]
        self.protected_cells = {}
        for row in transformed[3 * epoch : 3 * epoch + 3]:
            self.targets.append(row_constraint(row, -1.0, 1.0))
        for index, row in enumerate(transformed[: 3 * problem.n_meas]):
            if index // 3 == epoch:
                continue
            pair = []
            for sign in (1, -1):
                constraint = row_constraint([sign * value for value in row], -infinity, infinity)
                constraint.SetCoefficient(distance, -1.0)
                pair.append(constraint)
            self.proximity.append((index, pair))
        self.solver.Objective().SetCoefficient(distance, 1.0)
        self.solver.Objective().SetMinimization()
        self.calls = 0
        self.rejected_recoveries = 0
        self.statuses = Counter()

    def protect_cells(self, cells_by_epoch):
        for epoch, cell in cells_by_epoch.items():
            if (
                type(epoch) is not int
                or not 0 <= epoch < self.problem.n_meas
                or epoch == self.epoch
            ):
                raise ValueError("Protect only valid non-target observation epochs.")
            if len(cell) != 3 or any(
                type(value) is not int
                or not 0 <= value < self.problem.grid_size
                for value in cell
            ):
                raise ValueError("Protected cells must contain three grid indices.")

        size, center = self.problem.grid_size, self.problem.grid_size // 2
        for epoch in range(self.problem.n_meas):
            for axis in range(3):
                lo, hi = -1 + self.epsilon, 1 - self.epsilon
                if epoch in cells_by_epoch:
                    index = cells_by_epoch[epoch][axis]
                    lo = lo if index == 0 else 2 * (index - center) / size + self.epsilon
                    hi = min(hi, 2 * (index + 1 - center) / size - self.epsilon)
                self.domain_constraints[3 * epoch + axis].SetBounds(lo, hi)
        self.protected_cells = {
            epoch: tuple(cell) for epoch, cell in cells_by_epoch.items()
        }

    def solve(self, cell, reference=None):
        if len(cell) != 3 or any(
            type(value) is not int or not 0 <= value < self.problem.grid_size
            for value in cell
        ):
            raise ValueError("Expected three grid cell indices.")
        if reference is not None and (
            len(reference) != 6
            or not all(math.isfinite(value) for value in reference)
        ):
            raise ValueError("Reference state must contain six finite values.")

        size, center = self.problem.grid_size, self.problem.grid_size // 2
        for constraint, index in zip(self.targets, cell):
            lo = -1 + self.epsilon if index == 0 else 2 * (index - center) / size + self.epsilon
            hi = min(1 - self.epsilon, 2 * (index + 1 - center) / size - self.epsilon)
            constraint.SetBounds(lo, hi)
        for index, pair in self.proximity:
            value = (
                sum(a * b for a, b in zip(self.rows[index], reference))
                if reference is not None
                else None
            )
            pair[0].SetUb(value if value is not None else self.solver.infinity())
            pair[1].SetUb(-value if value is not None else self.solver.infinity())

        self.calls += 1
        status = self.solver.Solve()
        self.statuses[status] += 1
        if status != self.optimal:
            return None

        values = [variable.solution_value() for variable in self.variables]
        state = [sum(a * b for a, b in zip(row, values)) for row in self.inverse]
        projected = [sum(a * b for a, b in zip(row, state)) for row in self.rows]
        if not all(math.isfinite(value) and abs(value) < 1 for value in projected):
            self.rejected_recoveries += 1
            return None
        point = projected[3 * self.epoch : 3 * self.epoch + 3]
        recovered = tuple(int(value * size / 2 + center) for value in point)
        if recovered != tuple(cell):
            self.rejected_recoveries += 1
            return None
        for epoch, expected in self.protected_cells.items():
            actual = tuple(
                int(value * size / 2 + center)
                for value in projected[3 * epoch : 3 * epoch + 3]
            )
            if actual != expected:
                self.rejected_recoveries += 1
                return None
        return state


class FormationState:
    """Incrementally score directed projected-baseline supports."""

    def __init__(self, problem, x):
        self.problem = problem
        self.x = list(x)
        self.states = problem.decode(x)
        self.cells = [
            [self._cell(state, epoch) for state in self.states]
            for epoch in range(problem.n_meas)
        ]
        self.counts = []
        for cells in self.cells:
            planes = []
            for a, b in PLANES:
                points = [(cell[a], cell[b]) for cell in cells if cell is not None]
                planes.append(
                    Counter(
                        (p[0] - q[0], p[1] - q[1])
                        for p in points
                        for q in points
                    )
                )
            self.counts.append(planes)
        self._score()

    def _cell(self, state, epoch):
        scale = 1.0 if epoch == 0 else self.problem.inflation_factor
        point = [
            sum(row[j] * state[j] for j in range(6)) / scale
            for row in self.problem.stms[epoch][:3]
        ]
        if not all(-1 < value < 1 for value in point):
            return None
        size = self.problem.grid_size
        return tuple(int(value * size / 2 + size // 2) for value in point)

    def _score(self):
        denominator = (2 * self.problem.grid_size - 1) ** 2
        self.totals = [
            sum(len(counts) / denominator for counts in planes)
            for planes in self.counts
        ]
        self.key = -min(self.totals), -sum(self.totals)

    @staticmethod
    def _adjust(counts, difference, delta):
        value = counts.get(difference, 0) + delta
        if value:
            counts[difference] = value
        else:
            counts.pop(difference, None)

    def replace(self, x):
        states = self.problem.decode(x)
        changed = [
            index
            for index, (old, new) in enumerate(zip(self.states, states))
            if old != new
        ]
        if not changed:
            return self
        if len(changed) == 2:
            result = self
            for satellite in changed:
                intermediate = result.x[:]
                for component in range(6):
                    intermediate[component * self.problem.n_sat + satellite] = x[
                        component * self.problem.n_sat + satellite
                    ]
                result = result.replace(intermediate)
            return result
        if len(changed) != 1:
            return FormationState(self.problem, x)

        satellite = changed[0]
        result = FormationState.__new__(FormationState)
        result.problem, result.x, result.states = self.problem, list(x), states
        result.cells, result.counts = [], []
        for epoch, cells in enumerate(self.cells):
            old, new = cells[satellite], self._cell(states[satellite], epoch)
            updated_cells = cells[:]
            updated_cells[satellite] = new
            result.cells.append(updated_cells)
            if old == new:
                result.counts.append(self.counts[epoch])
                continue
            planes = []
            for plane, (a, b) in enumerate(PLANES):
                counts = self.counts[epoch][plane].copy()
                for point, delta in ((old, -1), (new, 1)):
                    if point is None:
                        continue
                    self._adjust(counts, (0, 0), delta)
                    for index, other in enumerate(cells):
                        if index == satellite or other is None:
                            continue
                        difference = point[a] - other[a], point[b] - other[b]
                        self._adjust(counts, difference, delta)
                        self._adjust(counts, (-difference[0], -difference[1]), delta)
                planes.append(counts)
            result.counts.append(planes)
        result._score()
        return result


def _remove(state, satellites):
    result = FormationState.__new__(FormationState)
    result.problem, result.x, result.states = state.problem, state.x[:], state.states[:]
    result.cells = [cells[:] for cells in state.cells]
    result.counts = [
        [counts.copy() for counts in planes] for planes in state.counts
    ]
    for satellite in satellites:
        for epoch, cells in enumerate(result.cells):
            point = cells[satellite]
            if point is None:
                continue
            for counts, (a, b) in zip(result.counts[epoch], PLANES):
                result._adjust(counts, (0, 0), -1)
                for index, other in enumerate(cells):
                    if index == satellite or other is None:
                        continue
                    difference = point[a] - other[a], point[b] - other[b]
                    result._adjust(counts, difference, -1)
                    result._adjust(counts, (-difference[0], -difference[1]), -1)
            cells[satellite] = None
    result._score()
    return result


def _insert(partial, satellite, state):
    if any(cells[satellite] is not None for cells in partial.cells):
        raise ValueError("Satellite must be removed before insertion.")
    result = FormationState.__new__(FormationState)
    result.problem = partial.problem
    result.x, result.states = partial.x[:], partial.states[:]
    result.states[satellite] = list(state)
    for component, value in enumerate(state):
        result.x[component * result.problem.n_sat + satellite] = value
    result.cells = [cells[:] for cells in partial.cells]
    result.counts = [
        [counts.copy() for counts in planes] for planes in partial.counts
    ]
    for epoch, cells in enumerate(result.cells):
        point = result._cell(state, epoch)
        if point is None:
            continue
        for counts, (a, b) in zip(result.counts[epoch], PLANES):
            result._adjust(counts, (0, 0), 1)
            for other in cells:
                if other is not None:
                    difference = point[a] - other[a], point[b] - other[b]
                    result._adjust(counts, difference, 1)
                    result._adjust(counts, (-difference[0], -difference[1]), 1)
        cells[satellite] = point
    result._score()
    return result


def _plane_tables(partial, epoch):
    points = [point for point in partial.cells[epoch] if point is not None]
    size = partial.problem.grid_size
    tables = []
    for plane, (a, b) in enumerate(PLANES):
        base = set(partial.counts[epoch][plane])
        table = {}
        for x in range(size):
            for y in range(size):
                additions = {(0, 0)}
                for point in points:
                    dx, dy = x - point[a], y - point[b]
                    additions.update(((dx, dy), (-dx, -dy)))
                table[x, y] = len(base | additions)
        tables.append(table)
    return tables


class _BudgetExhausted(Exception):
    pass


def search(
    problem,
    incumbent,
    *,
    max_improvements=1,
    max_lp_calls=50000,
    epsilon=1e-5,
    target_score=None,
    progress=None,
):
    for name, value in (
        ("max_improvements", max_improvements),
        ("max_lp_calls", max_lp_calls),
    ):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if target_score is not None and (
        type(target_score) not in (int, float)
        or not math.isfinite(target_score)
        or target_score > 0
    ):
        raise ValueError("target_score must be finite and nonpositive.")

    best = FormationState(problem, incumbent)
    initial_best = best.key[0]
    history, changes = [best.key[0]], []
    models, catalogs = {}, {}
    lp_calls, formation_scores, satellites_tested = 0, 1, 0
    reason = (
        "target_reached"
        if target_score is not None and best.key[0] <= target_score
        else "improvement_limit"
    )

    def query(model, cell, reference=None):
        nonlocal lp_calls
        if lp_calls >= max_lp_calls:
            raise _BudgetExhausted
        lp_calls += 1
        return model.solve(cell, reference)

    try:
        while len(changes) < max_improvements and (
            target_score is None or best.key[0] > target_score
        ):
            epoch = min(range(problem.n_meas), key=best.totals.__getitem__)
            if epoch not in catalogs:
                model = CellFeasibilityLP(problem, epoch, epsilon)
                models[epoch] = model
                catalog = {}
                for cell in product(range(problem.grid_size), repeat=3):
                    state = query(model, cell)
                    if state is not None:
                        catalog[cell] = state
                    if progress is not None and lp_calls % 1000 == 0:
                        progress(best, {"phase": "catalog", "lp_calls": lp_calls, "epoch": epoch})
                catalogs[epoch] = catalog

            model, catalog = models[epoch], catalogs[epoch]
            minimum_count = min(
                sum(len(counts) for counts in planes) for planes in best.counts
            )
            improved = False
            for satellite in range(problem.n_sat):
                satellites_tested += 1
                partial = _remove(best, [satellite])
                tables = _plane_tables(partial, epoch)
                ranked = sorted(
                    (
                        (
                            tables[0][x, y] + tables[1][x, z] + tables[2][y, z],
                            (x, y, z),
                        )
                        for x, y, z in catalog
                    ),
                    reverse=True,
                )
                for score, cell in ranked:
                    if score <= minimum_count:
                        break
                    closest = query(model, cell, best.states[satellite])
                    for moved in (closest, catalog[cell]):
                        if moved is None:
                            continue
                        trial = best.x[:]
                        for component, value in enumerate(moved):
                            trial[component * problem.n_sat + satellite] = value
                        candidate = best.replace(trial)
                        formation_scores += 1
                        if sum(len(counts) for counts in candidate.counts[epoch]) != score:
                            raise RuntimeError(
                                "Grid insertion table disagrees with the formation score."
                            )
                        if candidate.key[0] < best.key[0] - 1e-12:
                            if problem.fitness(trial)[0] != candidate.key[0]:
                                raise RuntimeError("LP candidate failed full score verification.")
                            best = candidate
                            history.append(best.key[0])
                            changes.append(
                                {
                                    "satellite": satellite,
                                    "epoch": epoch,
                                    "cell": list(cell),
                                    "fitness": best.key[0],
                                    "lp_calls": lp_calls,
                                }
                            )
                            improved = True
                            if progress is not None:
                                progress(
                                    best,
                                    {
                                        "phase": "improved",
                                        "lp_calls": lp_calls,
                                        "satellite": satellite,
                                        "epoch": epoch,
                                    },
                                )
                            break
                    if improved:
                        break
                if improved:
                    break
            if not improved:
                reason = "no_improvement_in_catalog"
                break
            if target_score is not None and best.key[0] <= target_score:
                reason = "target_reached"
                break
    except _BudgetExhausted:
        reason = "lp_limit"

    if problem.fitness(best.x)[0] != best.key[0]:
        raise RuntimeError("LP search archive failed full score verification.")
    return {
        "x": best.x[:],
        "fitness": best.key[0],
        "initial_best": initial_best,
        "history": history,
        "algorithm": ALGORITHM,
        "evaluations": formation_scores,
        "verification_evaluations": 1 + len(changes),
        "lp_grid_search": {
            "lp_calls": lp_calls,
            "max_lp_calls": max_lp_calls,
            "max_improvements": max_improvements,
            "epsilon": epsilon,
            "target_score": target_score,
            "satellites_tested": satellites_tested,
            "changes": changes,
            "catalog_sizes": {str(epoch): len(catalog) for epoch, catalog in catalogs.items()},
            "rejected_recoveries": sum(
                model.rejected_recoveries for model in models.values()
            ),
            "stop_reason": reason,
        },
    }
