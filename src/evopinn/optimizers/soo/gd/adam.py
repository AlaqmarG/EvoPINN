"""Gradient-based Adam training via PINA + PyTorch."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from evopinn.optimizers.base import Budget, RunResult
from evopinn.optimizers.soo.gd._torch_loop import run_torch_gd
from evopinn.problems.base import ProblemBundle


@dataclass
class AdamOptimizer:
    """Adam (PyTorch) on PINA physics-informed losses."""

    name: str = "adam"
    learning_rate: float = 1e-3
    print_loss_every: int | None = None
    verbose: bool = False

    def minimize_problem(
        self,
        problem: ProblemBundle,
        budget: Budget,
        seed: int | None = None,
    ) -> RunResult:
        _ = seed, self.print_loss_every, self.verbose
        weights = np.ones(len(problem.objective_names), dtype=np.float64)

        def factory(params):
            return torch.optim.Adam(params, lr=float(self.learning_rate))

        return run_torch_gd(
            name=self.name,
            problem=problem,
            budget=budget,
            optimizer_factory=factory,
            weights=weights,
        )

    def minimize(self, fitness: Any, x0: np.ndarray, budget: Budget) -> RunResult:
        """Prefer ``minimize_problem``; this path reuses a frozen-batch fitness."""
        problem = fitness.problem
        return self.minimize_problem(problem, budget, seed=problem.config.seed + 17)
