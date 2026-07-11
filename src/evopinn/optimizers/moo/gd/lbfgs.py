"""MOO/GD: parallel L-BFGS runs with weighted-sum scalarization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from evopinn.optimizers.base import Budget, RunResult
from evopinn.optimizers.moo.gd._parallel_gd_loop import run_parallel_weighted_gd


@dataclass
class LBFGSMOOOptimizer:
    name: str = "lbfgs"
    learning_rate: float = 1.0
    history_size: int = 10
    seed: int = 0
    verbose: bool = False

    def minimize(self, fitness: Any, x0: np.ndarray, budget: Budget) -> RunResult:
        _ = self.verbose

        def factory(params):
            return torch.optim.LBFGS(
                params,
                lr=float(self.learning_rate),
                max_iter=1,
                history_size=int(self.history_size),
                line_search_fn="strong_wolfe",
            )

        return run_parallel_weighted_gd(
            name=self.name,
            fitness=fitness,
            x0=x0,
            budget=budget,
            optimizer_factory=factory,
            seed=self.seed,
            lbfgs=True,
        )
