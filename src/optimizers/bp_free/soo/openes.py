"""OpenAI-ES via evosax (SOO/BP-free)."""



from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import optax
from evosax.algorithms import Open_ES

from src.optimizers.base import Budget, RunResult
from src.optimizers.bp_free.init import INIT_HIGH, INIT_LOW
from src.optimizers.bp_free.soo._evosax_loop import run_distribution_based
from src.optimizers.bp_free.soo._optax_factory import build_optax_optimizer


@dataclass

class OpenESOptimizer:

    name: str = "openes"

    seed: int = 0
    init_low: float = INIT_LOW
    init_high: float = INIT_HIGH

    sigma_init: float = 0.1

    learning_rate: float = 1e-3

    optimizer: str = "sgd"

    use_antithetic_sampling: bool = True



    def minimize(self, fitness: Any, x0: np.ndarray, budget: Budget) -> RunResult:

        es = Open_ES(

            population_size=budget.population_size,

            solution=np.asarray(x0),

            optimizer=build_optax_optimizer(self.optimizer, self.learning_rate),

            std_schedule=optax.constant_schedule(self.sigma_init),

            use_antithetic_sampling=self.use_antithetic_sampling,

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

        )


