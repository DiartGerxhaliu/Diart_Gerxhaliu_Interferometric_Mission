"""Full-covariance CMA-ES for bounded, normalized search vectors."""

import numpy as np


def default_population_size(dimension):
    if dimension < 1:
        raise ValueError("Dimension must be positive.")
    return max(4, 4 + int(3 * np.log(dimension)))


def reflect_to_unit_box(candidates):
    values = np.asarray(candidates, dtype=np.float64)
    folded = np.remainder(values + 1.0, 4.0)
    return np.where(folded <= 2.0, folded - 1.0, 3.0 - folded)


class CMAES:
    """Rank-one and rank-mu CMA-ES with a full covariance matrix."""

    def __init__(self, mean, population_size, sigma=0.15):
        mean = np.asarray(mean, dtype=np.float64)
        if mean.ndim != 1 or mean.size == 0 or not np.isfinite(mean).all():
            raise ValueError("Mean must be a non-empty finite vector.")
        if population_size < 4:
            raise ValueError("CMA-ES requires population-size >= 4.")
        if not np.isfinite(sigma) or sigma <= 0:
            raise ValueError("Sigma must be positive and finite.")

        self.mean = mean.copy()
        self.dimension = mean.size
        self.population_size = int(population_size)
        self.parent_count = self.population_size // 2
        raw_weights = np.log(self.parent_count + 0.5) - np.log(
            np.arange(1, self.parent_count + 1)
        )
        self.weights = raw_weights / raw_weights.sum()
        self.effective_parents = 1.0 / np.sum(self.weights**2)

        dimension = self.dimension
        mu_eff = self.effective_parents
        self.cc = (4.0 + mu_eff / dimension) / (
            dimension + 4.0 + 2.0 * mu_eff / dimension
        )
        self.cs = (mu_eff + 2.0) / (dimension + mu_eff + 5.0)
        self.c1 = 2.0 / ((dimension + 1.3) ** 2 + mu_eff)
        self.cmu = min(
            1.0 - self.c1,
            2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((dimension + 2.0) ** 2 + mu_eff),
        )
        # Reflected steps shorten the effective path near box boundaries;
        # slightly lower damping avoids shrinking too slowly in bounded runs.
        self.damps = 0.95 * (
            1.0
            + self.cs
            + 2.0
            * max(0.0, np.sqrt((mu_eff - 1.0) / (dimension + 1.0)) - 1.0)
        )
        self.expected_norm = np.sqrt(dimension) * (
            1.0 - 1.0 / (4.0 * dimension) + 1.0 / (21.0 * dimension**2)
        )

        self.sigma = float(sigma)
        self.covariance = np.eye(dimension, dtype=np.float64)
        self.path_c = np.zeros(dimension, dtype=np.float64)
        self.path_sigma = np.zeros(dimension, dtype=np.float64)
        self.generation = 0
        self.eigensystem_interval = max(
            1, int(1.0 / (10.0 * dimension * (self.c1 + self.cmu)))
        )
        self._refresh_eigensystem()

    def _refresh_eigensystem(self):
        self.covariance = (self.covariance + self.covariance.T) * 0.5
        eigenvalues, basis = np.linalg.eigh(self.covariance)
        if not np.isfinite(eigenvalues).all() or not np.isfinite(basis).all():
            raise FloatingPointError("CMA-ES covariance eigensystem is not finite.")
        floor = max(float(eigenvalues.max()) * 1e-14, 1e-20)
        eigenvalues = np.maximum(eigenvalues, floor)
        self.basis = basis
        self.axis_scales = np.sqrt(eigenvalues)
        self.transform = basis * self.axis_scales[None, :]
        self.inverse_transform = basis / self.axis_scales[None, :]
        self.last_eigensystem_update = self.generation

    def ask(self, rng, count=None):
        count = self.population_size if count is None else int(count)
        if count < 1 or count > self.population_size:
            raise ValueError("Sample count must be between 1 and population-size.")
        z = rng.standard_normal((count, self.dimension))
        return z @ self.transform.T

    def tell(self, directions, fitnesses, rng, secondary_scores=None):
        expected_shape = (self.population_size, self.dimension)
        directions = np.asarray(directions, dtype=np.float64)
        fitnesses = np.asarray(fitnesses, dtype=np.float64)
        if directions.shape != expected_shape:
            raise ValueError(f"Directions must have shape {expected_shape}.")
        if fitnesses.shape != (self.population_size,):
            raise ValueError(
                f"Fitnesses must have shape ({self.population_size},)."
            )
        if not np.isfinite(directions).all() or not np.isfinite(fitnesses).all():
            raise ValueError("Directions and fitnesses must be finite.")
        if secondary_scores is None:
            secondary_scores = np.zeros(self.population_size, dtype=np.float64)
        else:
            secondary_scores = np.asarray(secondary_scores, dtype=np.float64)
            if secondary_scores.shape != (self.population_size,):
                raise ValueError(
                    f"Secondary scores must have shape ({self.population_size},)."
                )
            if not np.isfinite(secondary_scores).all():
                raise ValueError("Secondary scores must be finite.")

        if np.all(fitnesses == fitnesses[0]) and np.all(
            secondary_scores == secondary_scores[0]
        ):
            self.generation += 1
            return

        order = np.lexsort(
            (rng.random(self.population_size), -secondary_scores, fitnesses)
        )
        selected = order[: self.parent_count]
        selected_directions = directions[selected]
        whitened = directions @ self.inverse_transform
        selected_whitened = whitened[selected]
        y_weighted = self.weights @ selected_directions
        z_weighted = self.weights @ selected_whitened

        self.mean = reflect_to_unit_box(self.mean + self.sigma * y_weighted)
        self.path_sigma = (
            (1.0 - self.cs) * self.path_sigma
            + np.sqrt(self.cs * (2.0 - self.cs) * self.effective_parents)
            * z_weighted
        )
        path_norm = np.linalg.norm(self.path_sigma)
        correction = np.sqrt(
            1.0 - (1.0 - self.cs) ** (2.0 * (self.generation + 1))
        )
        h_sigma = float(
            path_norm / max(correction, 1e-12)
            < (1.4 + 2.0 / (self.dimension + 1.0)) * self.expected_norm
        )
        self.path_c = (
            (1.0 - self.cc) * self.path_c
            + h_sigma
            * np.sqrt(self.cc * (2.0 - self.cc) * self.effective_parents)
            * y_weighted
        )

        rank_mu = np.einsum(
            "i,ij,ik->jk",
            self.weights,
            selected_directions,
            selected_directions,
        )
        covariance_decay = (
            1.0
            - self.c1
            - self.cmu
            + self.c1 * (1.0 - h_sigma) * self.cc * (2.0 - self.cc)
        )
        self.covariance = (
            covariance_decay * self.covariance
            + self.c1 * np.outer(self.path_c, self.path_c)
            + self.cmu * rank_mu
        )
        self.sigma = float(
            np.clip(
                self.sigma
                * np.exp(
                    np.clip(
                        (self.cs / self.damps)
                        * (path_norm / self.expected_norm - 1.0),
                        -50.0,
                        50.0,
                    )
                ),
                1e-8,
                2.0,
            )
        )
        self.generation += 1
        if self.generation - self.last_eigensystem_update >= self.eigensystem_interval:
            self._refresh_eigensystem()

    def restart(self, mean, sigma):
        mean = np.asarray(mean, dtype=np.float64)
        if mean.shape != (self.dimension,) or not np.isfinite(mean).all():
            raise ValueError("Restart mean must be finite and match the dimension.")
        if not np.isfinite(sigma) or sigma <= 0:
            raise ValueError("Restart sigma must be positive and finite.")
        self.mean = reflect_to_unit_box(mean)
        self.sigma = float(np.clip(sigma, 1e-8, 2.0))
        self.covariance = np.eye(self.dimension, dtype=np.float64)
        self.path_c.fill(0.0)
        self.path_sigma.fill(0.0)
        self.generation = 0
        self._refresh_eigensystem()
