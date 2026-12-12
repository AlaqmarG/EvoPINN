"""MOO/GD optimizers: parallel weighted-sum scalarization with Optax inner optimizers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import optax

from evopinn.optimizers.base import Budget, RunResult
from evopinn.optimizers.moo.gd._parallel_gd_loop import run_parallel_weighted_gd


@dataclass
class AdamMOOOptimizer:
    name: str = "adam"
    learning_rate: float = 1e-3
    seed: int = 0
    verbose: bool = False

    def minimize(self, fitness: Any, x0: np.ndarray, budget: Budget) -> RunResult:
        return run_parallel_weighted_gd(
            name=self.name, fitness=fitness, x0=x0, budget=budget, seed=self.seed,
            make_transform=lambda: optax.adam(float(self.learning_rate)),
        )


@dataclass
class SGDMOOOptimizer:
    name: str = "sgd"
    learning_rate: float = 1e-2
    seed: int = 0
    verbose: bool = False

    def minimize(self, fitness: Any, x0: np.ndarray, budget: Budget) -> RunResult:
        return run_parallel_weighted_gd(
            name=self.name, fitness=fitness, x0=x0, budget=budget, seed=self.seed,
            make_transform=lambda: optax.sgd(float(self.learning_rate)),
        )


@dataclass
class SGDNesterovMOOOptimizer:
    name: str = "sgd_nesterov"
    learning_rate: float = 1e-2
    momentum: float = 0.9
    seed: int = 0
    verbose: bool = False

    def minimize(self, fitness: Any, x0: np.ndarray, budget: Budget) -> RunResult:
        return run_parallel_weighted_gd(
            name=self.name, fitness=fitness, x0=x0, budget=budget, seed=self.seed,
            make_transform=lambda: optax.sgd(
                float(self.learning_rate), momentum=float(self.momentum), nesterov=True
            ),
        )


@dataclass
class LBFGSMOOOptimizer:
    """L-BFGS with Optax's zoom (strong-Wolfe) line search, one iteration per step."""

    name: str = "lbfgs"
    learning_rate: float = 1.0
    history_size: int = 10
    seed: int = 0
    verbose: bool = False

    def minimize(self, fitness: Any, x0: np.ndarray, budget: Budget) -> RunResult:
        return run_parallel_weighted_gd(
            name=self.name, fitness=fitness, x0=x0, budget=budget, seed=self.seed,
            make_transform=lambda: optax.lbfgs(
                learning_rate=float(self.learning_rate), memory_size=int(self.history_size)
            ),
            uses_linesearch=True,
        )
