"""PGPE (policy gradients with parameter-based exploration) via evosax (SOO/BP-free)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from evosax.algorithms import PGPE
from evosax.core.optimizer import clipup

from src.optimizers.base import Budget, RunResult
from src.optimizers.bp_free.init import INIT_HIGH, INIT_LOW
from src.optimizers.bp_free.soo._evosax_loop import run_distribution_based


@dataclass
class PGPEOptimizer:
    """PGPE: antithetic sampling, centered-rank fitness, ClipUp on the mean, per-weight std.

    The population size must be even (antithetic pairs).

    - ``sigma_init``: starting std of every weight.
    - ``learning_rate``, ``max_velocity``: ClipUp step size and the cap on the norm of a
      single mean update (evosax defaults 0.01 and 0.02).
    - ``std_lr``: learning rate of the std (evosax default 0.1).
    - ``std_max_change``: largest relative std change per generation (default 0.2).
    """

    name: str = "pgpe"

    seed: int = 0
    init_low: float = INIT_LOW
    init_high: float = INIT_HIGH

    sigma_init: float = 0.1
    learning_rate: float = 0.01
    max_velocity: float = 0.02
    std_lr: float = 0.1
    std_max_change: float = 0.2

    def minimize(self, fitness: Any, x0: np.ndarray, budget: Budget) -> RunResult:
        if budget.population_size % 2:
            raise ValueError(f"PGPE needs an even population size, got {budget.population_size}")
        es = PGPE(
            population_size=budget.population_size,
            solution=np.asarray(x0),
            optimizer=clipup(learning_rate=self.learning_rate, max_velocity=self.max_velocity),
        )
        params = es.default_params.replace(
            std_init=self.sigma_init,
            std_lr=self.std_lr,
            std_max_change=self.std_max_change,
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
