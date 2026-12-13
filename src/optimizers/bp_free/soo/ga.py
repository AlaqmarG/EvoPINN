"""Simple Genetic Algorithm via evosax (SOO/BP-free)."""



from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import optax
from evosax.algorithms import SimpleGA

from src.optimizers.base import Budget, RunResult
from src.optimizers.bp_free.init import INIT_HIGH, INIT_LOW
from src.optimizers.bp_free.soo._evosax_loop import run_population_based


@dataclass

class GAOptimizer:

    name: str = "ga"

    seed: int = 0
    init_low: float = INIT_LOW
    init_high: float = INIT_HIGH

    sigma_init: float = 0.1

    cr_prob: float = 0.5



    def minimize(self, fitness: Any, x0: np.ndarray, budget: Budget) -> RunResult:

        es = SimpleGA(

            population_size=budget.population_size,

            solution=np.asarray(x0),

            std_schedule=optax.constant_schedule(self.sigma_init),

        )

        params = es.default_params.replace(crossover_rate=self.cr_prob)

        return run_population_based(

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


