"""NSGA-II with self-adaptive Gaussian mutation and no crossover (MOO/BP-free).

NSGA-II's selection (non-dominated sorting and crowding distance) with variation made for
network weights: every child is a copy of one parent with all its weights moved by
``sigma * N(0, I)``, and each individual adapts its own ``sigma``
(``src/optimizers/bp_free/weight_space.py``). This is the no-crossover control for
``nsga2_sa_align``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.crossover import Crossover

from src.optimizers.base import Budget, RunResult
from src.optimizers.bp_free.init import INIT_HIGH, INIT_LOW
from src.optimizers.bp_free.moo._pymoo_loop import run_pymoo
from src.optimizers.bp_free.weight_space import (
    CopyParent,
    SelfAdaptiveGaussianMutation,
    layer_scale,
    linear_layers,
)


@dataclass
class NSGA2SAGMWithoutXOptimizer:
    """``sigma_init``: starting step size. ``tau``: its learning rate (default
    ``1 / sqrt(2 n)``). ``layer_scaled``: scale the steps of each layer by
    ``1 / sqrt(fan_in)`` (root mean square 1 over all weights)."""

    name: str = "nsga2_sa_gm_without_x"
    seed: int = 0
    init_low: float = INIT_LOW
    init_high: float = INIT_HIGH
    sigma_init: float = 0.01
    tau: float | None = None
    layer_scaled: bool = False

    def crossover(self, fitness: Any, n_var: int) -> Crossover:
        return CopyParent(sigma_init=self.sigma_init)

    def mutation(self, fitness: Any, n_var: int) -> SelfAdaptiveGaussianMutation:
        scale = layer_scale(linear_layers(fitness), n_var) if self.layer_scaled else None
        return SelfAdaptiveGaussianMutation(
            sigma_init=self.sigma_init, tau=self.tau, scale=scale
        )

    def minimize(self, fitness: Any, x0: np.ndarray, budget: Budget) -> RunResult:
        n_var = int(np.asarray(x0).size)
        algorithm = NSGA2(
            pop_size=budget.population_size,
            # pymoo types these parameters by their SBX and PM defaults.
            crossover=cast(Any, self.crossover(fitness, n_var)),
            mutation=cast(Any, self.mutation(fitness, n_var)),
        )
        return run_pymoo(
            name=self.name,
            algorithm=algorithm,
            fitness=fitness,
            x0=x0,
            budget=budget,
            seed=self.seed,
            init_low=self.init_low,
            init_high=self.init_high,
        )
