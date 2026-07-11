"""Particle Swarm Optimization via evosax (SOO/EA)."""



from __future__ import annotations



from dataclasses import dataclass

from typing import Any



import numpy as np

from evosax.algorithms import PSO



from evopinn.optimizers.base import Budget, RunResult

from evopinn.optimizers.soo.ea._evosax_loop import run_population_based





@dataclass

class PSOOptimizer:

    name: str = "pso"

    seed: int = 0

    sigma_init: float = 0.1

    inertia: float = 0.75

    cognitive: float = 1.5

    social: float = 2.0



    def minimize(self, fitness: Any, x0: np.ndarray, budget: Budget) -> RunResult:

        es = PSO(population_size=budget.population_size, solution=np.asarray(x0))

        params = es.default_params.replace(

            inertia_coeff=self.inertia,

            cognitive_coeff=self.cognitive,

            social_coeff=self.social,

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


