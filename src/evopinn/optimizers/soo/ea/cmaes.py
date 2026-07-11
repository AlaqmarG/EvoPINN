"""CMA-ES via evosax (SOO/EA)."""



from __future__ import annotations



from dataclasses import dataclass

from typing import Any



import numpy as np

from evosax.algorithms import CMA_ES



from evopinn.optimizers.base import Budget, RunResult

from evopinn.optimizers.soo.ea._evosax_loop import run_distribution_based





@dataclass

class CMAESOptimizer:

    name: str = "cmaes"

    seed: int = 0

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

            es_params=params,

        )


