"""MOO/GD: parallel SGD runs with weighted-sum scalarization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from evopinn.optimizers.base import Budget, RunResult
from evopinn.optimizers.moo.gd._parallel_gd_loop import run_parallel_weighted_gd
import torch


@dataclass
class SGDMOOOptimizer:
    name: str = "sgd"
    learning_rate: float = 1e-2
    seed: int = 0
    verbose: bool = False

    def minimize(self, fitness: Any, x0: np.ndarray, budget: Budget) -> RunResult:
        _ = self.verbose

        def factory(params):
            return torch.optim.SGD(params, lr=float(self.learning_rate))

        return run_parallel_weighted_gd(
            name=self.name,
            fitness=fitness,
            x0=x0,
            budget=budget,
            optimizer_factory=factory,
            seed=self.seed,
        )
