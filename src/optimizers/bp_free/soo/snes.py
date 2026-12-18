"""SNES (separable natural evolution strategy) via evosax (SOO/BP-free)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import optax
from evosax.algorithms import SNES

from src.optimizers.base import Budget, RunResult
from src.optimizers.bp_free.init import INIT_HIGH, INIT_LOW
from src.optimizers.bp_free.soo._evosax_loop import run_distribution_based


@dataclass
class SNESOptimizer:
    """SNES adapts one std per weight (diagonal covariance), O(pop * d) per generation.

    - ``sigma_init``: starting std of every weight.
    - ``learning_rate_mean``: SGD learning rate on the mean (evosax default 1.0).
    - ``std_lr_scale``: factor on evosax's step-size learning rate
      ``(3 + ln d) / (5 sqrt(d))`` (1.0 keeps it).
    """

    name: str = "snes"

    seed: int = 0
    init_low: float = INIT_LOW
    init_high: float = INIT_HIGH

    sigma_init: float = 0.1
    learning_rate_mean: float = 1.0
    std_lr_scale: float = 1.0

    def minimize(self, fitness: Any, x0: np.ndarray, budget: Budget) -> RunResult:
        es = SNES(
            population_size=budget.population_size,
            solution=np.asarray(x0),
            optimizer=optax.sgd(self.learning_rate_mean),
        )
        default = es.default_params
        params = default.replace(
            std_init=self.sigma_init,
            lr_std_init=default.lr_std_init * self.std_lr_scale,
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
