"""Differential Evolution via evosax (SOO/BP-free)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from evosax.algorithms import DifferentialEvolution

from src.optimizers.base import Budget, RunResult
from src.optimizers.bp_free.init import INIT_HIGH, INIT_LOW
from src.optimizers.bp_free.soo._evosax_loop import run_population_based


@dataclass
class DEOptimizer:
    name: str = "de"
    seed: int = 0
    init_low: float = INIT_LOW
    init_high: float = INIT_HIGH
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
            init_low=self.init_low,
            init_high=self.init_high,
            es_params=params,
        )
