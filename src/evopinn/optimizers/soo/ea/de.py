"""Differential Evolution via evosax (SOO/EA)."""



from __future__ import annotations



from dataclasses import dataclass

from typing import Any



import numpy as np

from evosax.algorithms import DifferentialEvolution



from evopinn.optimizers.base import Budget, RunResult

from evopinn.optimizers.soo.ea._evosax_loop import run_population_based





@dataclass

class DEOptimizer:

    name: str = "de"

    seed: int = 0

    sigma_init: float = 0.1

    cr_prob: float = 0.9

    diff_weight: float = 0.8

    elitism: bool = True

    num_diff: int = 1



    def minimize(self, fitness: Any, x0: np.ndarray, budget: Budget) -> RunResult:

        es = DifferentialEvolution(

            population_size=budget.population_size,

            solution=np.asarray(x0),

            num_diff=self.num_diff,

        )

        params = es.default_params.replace(

            crossover_rate=self.cr_prob,

            differential_weight=self.diff_weight,

            elitism=self.elitism,

        )

        return run_population_based(

            name=self.name,

            es=es,

            fitness_fn=fitness,

            x0=x0,

            budget=budget,

            seed=self.seed,

            sigma_init=self.sigma_init,

            es_params=params,

        )


