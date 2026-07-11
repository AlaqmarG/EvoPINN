"""L-BFGS quasi-Newton training via PINA + PyTorch."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from evopinn.optimizers.base import Budget, RunResult
from evopinn.optimizers.soo.gd._torch_loop import run_torch_gd
from evopinn.problems.base import ProblemBundle


@dataclass
class LBFGSOptimizer:
    """L-BFGS on PINA physics-informed losses."""

    name: str = "lbfgs"
    learning_rate: float = 1.0
    history_size: int = 10
    verbose: bool = False

    def minimize_problem(
        self,
        problem: ProblemBundle,
        budget: Budget,
        seed: int | None = None,
    ) -> RunResult:
        _ = seed, self.verbose
        weights = np.ones(len(problem.objective_names), dtype=np.float64)

        def factory(params):
            return torch.optim.LBFGS(
                params,
                lr=float(self.learning_rate),
                max_iter=1,
                history_size=int(self.history_size),
                line_search_fn="strong_wolfe",
            )

        return run_torch_gd(
            name=self.name,
            problem=problem,
            budget=budget,
            optimizer_factory=factory,
            weights=weights,
            lbfgs=True,
        )

    def minimize(self, fitness: Any, x0: np.ndarray, budget: Budget) -> RunResult:
        problem = fitness.problem
        return self.minimize_problem(problem, budget, seed=problem.config.seed + 17)
