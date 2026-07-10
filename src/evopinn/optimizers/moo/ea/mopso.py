"""MOPSO-CD multi-objective PINN training (pymoo)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from pymoo.algorithms.moo.mopso_cd import MOPSO_CD

from evopinn.optimizers.base import Budget, RunResult
from evopinn.optimizers.moo.ea._pymoo_loop import run_pymoo


@dataclass
class MOPSOOptimizer:
    name: str = "mopso"
    seed: int = 0
    xl: float = -2.0
    xu: float = 2.0
    archive_size: int = 80
    sigma_init: float = 0.1
    inertia: float = 0.6
    cognitive: float = 2.0
    social: float = 2.0
    max_velocity_rate: float = 0.5

    def minimize(self, fitness: Any, x0: np.ndarray, budget: Budget) -> RunResult:
        algorithm = MOPSO_CD(
            pop_size=budget.population_size,
            archive_size=self.archive_size,
            w=self.inertia,
            c1=self.cognitive,
            c2=self.social,
            max_velocity_rate=self.max_velocity_rate,
        )
        return run_pymoo(
            name=self.name,
            algorithm=algorithm,
            fitness=fitness,
            x0=x0,
            budget=budget,
            seed=self.seed,
            xl=self.xl,
            xu=self.xu,
            sigma_init=self.sigma_init,
        )
