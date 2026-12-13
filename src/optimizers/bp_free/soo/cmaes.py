"""CMA-ES via evosax (SOO/BP-free)."""



from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from evosax.algorithms import CMA_ES

from src.optimizers.base import Budget, RunResult
from src.optimizers.bp_free.init import INIT_HIGH, INIT_LOW
from src.optimizers.bp_free.soo._evosax_loop import run_distribution_based


@dataclass

class CMAESOptimizer:

    name: str = "cmaes"

    seed: int = 0
    init_low: float = INIT_LOW
    init_high: float = INIT_HIGH

    sigma_init: float = 0.1



    def minimize(self, fitness: Any, x0: np.ndarray, budget: Budget) -> RunResult:

        es = CMA_ES(population_size=budget.population_size, solution=np.asarray(x0))

        params = es.default_params.replace(std_init=self.sigma_init)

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


