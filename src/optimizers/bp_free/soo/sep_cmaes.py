"""Separable CMA-ES via evosax (SOO/BP-free)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax.numpy as jnp
import numpy as np
from evosax.algorithms import Sep_CMA_ES

from src.optimizers.base import Budget, RunResult
from src.optimizers.bp_free.init import INIT_HIGH, INIT_LOW
from src.optimizers.bp_free.soo._evosax_loop import run_distribution_based


@dataclass
class SepCMAESOptimizer:
    """CMA-ES with a diagonal covariance, O(pop * d) per generation.

    - ``sigma_init``: starting step size.
    - ``cov_lr_power``: the covariance learning rates ``c_1`` and ``c_mu`` are multiplied
      by ``((d + 2) / 3) ** cov_lr_power``. 0 keeps evosax's full-CMA-ES values; 1 is the
      factor of Ros and Hansen (2008) for the diagonal case, which is what makes
      Sep-CMA-ES fast. The setting does not depend on the network size ``d``.
    """

    name: str = "sep_cmaes"

    seed: int = 0
    init_low: float = INIT_LOW
    init_high: float = INIT_HIGH

    sigma_init: float = 0.1
    cov_lr_power: float = 0.0

    def minimize(self, fitness: Any, x0: np.ndarray, budget: Budget) -> RunResult:
        es = Sep_CMA_ES(population_size=budget.population_size, solution=np.asarray(x0))
        default = es.default_params
        scale = ((es.num_dims + 2) / 3) ** self.cov_lr_power
        c_1 = default.c_1 * scale
        c_mu = jnp.minimum(default.c_mu * scale, 1.0 - c_1 - 1e-8)
        params = default.replace(std_init=self.sigma_init, c_1=c_1, c_mu=c_mu)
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
