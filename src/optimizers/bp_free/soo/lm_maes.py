"""LM-MA-ES (limited-memory matrix adaptation ES) via evosax (SOO/BP-free)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from evosax.algorithms import LM_MA_ES

from src.optimizers.base import Budget, RunResult
from src.optimizers.bp_free.init import INIT_HIGH, INIT_LOW
from src.optimizers.bp_free.soo._evosax_loop import run_distribution_based


class RankedLMMAES(LM_MA_ES):
    """evosax LM-MA-ES with direction vectors that depend on the fitness.

    evosax 0.3.2 gives the recombination weights to the samples in the order they were
    drawn instead of by rank, so the direction vectors ``M`` are noise. ``fitness`` here is
    the weight of each sample by its rank, as in the mean and step-size updates.
    """

    def _tell(
        self, key: jax.Array, population: Any, fitness: jax.Array, state: Any, params: Any
    ) -> Any:
        new_state = super()._tell(key, population, fitness, state, params)
        M = self.update_M(state.M, state.z, params.replace(weights=fitness))
        return new_state.replace(M=M)


@dataclass
class LMMAESOptimizer:
    """LM-MA-ES stores ``m = 4 + floor(3 ln d)`` direction vectors, O(pop * m * d) per generation.

    evosax's ``c_c = pop / (4^i d)`` exceeds 2 when ``pop > 2 d``, which makes
    ``sqrt(c_c (2 - c_c))`` NaN. ``c_c`` is clipped to ``max_c_c`` to avoid that. For the
    20 x 3 network (d = 921) with pop = 128, ``c_c <= 0.14`` so the clip changes nothing.

    - ``sigma_init``: starting step size.
    - ``max_c_c``: upper bound on the evolution-path rates (must be below 2).
    """

    name: str = "lm_maes"

    seed: int = 0
    init_low: float = INIT_LOW
    init_high: float = INIT_HIGH

    sigma_init: float = 0.1
    max_c_c: float = 1.0

    def minimize(self, fitness: Any, x0: np.ndarray, budget: Budget) -> RunResult:
        es = RankedLMMAES(population_size=budget.population_size, solution=np.asarray(x0))
        default = es.default_params
        params = default.replace(
            std_init=self.sigma_init,
            c_c=jnp.minimum(default.c_c, self.max_c_c),
        )
        return run_distribution_based(
            name=self.name,
            es=es,
            fitness_fn=fitness,
            x0=x0,
            budget=budget,
            seed=self.seed,
            init_low=self.init_low,
            init_high=self.init_high,
            es_params=params,
        )
