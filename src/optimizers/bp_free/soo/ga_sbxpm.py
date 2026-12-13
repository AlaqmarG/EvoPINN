"""Real-coded GA with SBX crossover and polynomial mutation (pymoo, SOO/BP-free)."""



from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from pymoo.algorithms.soo.nonconvex.ga import GA
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM

from src.optimizers.base import Budget, RunResult
from src.optimizers.bp_free.init import INIT_HIGH, INIT_LOW
from src.optimizers.bp_free.moo._pymoo_loop import run_pymoo_soo


@dataclass

class GASBXPMOptimizer:

    name: str = "ga_sbxpm"

    seed: int = 0

    xl: float = -2.0

    xu: float = 2.0
    init_low: float = INIT_LOW
    init_high: float = INIT_HIGH

    crossover_prob: float = 0.9

    crossover_eta: float = 15.0

    mutation_prob: float = 0.9

    mutation_eta: float = 20.0



    def minimize(self, fitness: Any, x0: np.ndarray, budget: Budget) -> RunResult:

        algorithm = GA(

            pop_size=budget.population_size,

            crossover=SBX(eta=self.crossover_eta, prob_var=self.crossover_prob),

            mutation=PM(eta=self.mutation_eta, prob=self.mutation_prob),

        )

        return run_pymoo_soo(

            name=self.name,

            algorithm=algorithm,

            fitness=fitness,

            x0=x0,

            budget=budget,

            seed=self.seed,

            xl=self.xl,

            xu=self.xu,

            init_low=self.init_low,
            init_high=self.init_high,

        )


