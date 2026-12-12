"""Gradient optimizers (Optax) for both SOO/GD and MOO/GD.

``mode="soo"`` trains one network on the unweighted loss sum; ``mode="moo"`` trains
a population on sampled loss weightings (see ``_loop.run_weighted_gd``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import optax

from src.optimizers.base import Budget, RunResult
from src.optimizers.gd._loop import run_weighted_gd


@dataclass
class AdamOptimizer:
    name: str = "adam"
    learning_rate: float = 1e-3
    mode: str = "soo"
    seed: int = 0
    verbose: bool = False

    def minimize(self, fitness: Any, x0: np.ndarray, budget: Budget) -> RunResult:
        return run_weighted_gd(
            name=self.name, fitness=fitness, x0=x0, budget=budget, seed=self.seed, mode=self.mode,
            make_transform=lambda: optax.adam(float(self.learning_rate)),
        )


@dataclass
class SGDOptimizer:
    name: str = "sgd"
    learning_rate: float = 1e-2
    mode: str = "soo"
    seed: int = 0
    verbose: bool = False

    def minimize(self, fitness: Any, x0: np.ndarray, budget: Budget) -> RunResult:
        return run_weighted_gd(
            name=self.name, fitness=fitness, x0=x0, budget=budget, seed=self.seed, mode=self.mode,
            make_transform=lambda: optax.sgd(float(self.learning_rate)),
        )


@dataclass
class SGDNesterovOptimizer:
    name: str = "sgd_nesterov"
    learning_rate: float = 1e-2
    momentum: float = 0.9
    mode: str = "soo"
    seed: int = 0
    verbose: bool = False

    def minimize(self, fitness: Any, x0: np.ndarray, budget: Budget) -> RunResult:
        return run_weighted_gd(
            name=self.name, fitness=fitness, x0=x0, budget=budget, seed=self.seed, mode=self.mode,
            make_transform=lambda: optax.sgd(
                float(self.learning_rate), momentum=float(self.momentum), nesterov=True
            ),
        )


@dataclass
class LBFGSOptimizer:
    """L-BFGS with Optax's zoom (strong-Wolfe) line search, one iteration per step."""

    name: str = "lbfgs"
    learning_rate: float = 1.0
    history_size: int = 10
    mode: str = "soo"
    seed: int = 0
    verbose: bool = False

    def minimize(self, fitness: Any, x0: np.ndarray, budget: Budget) -> RunResult:
        return run_weighted_gd(
            name=self.name, fitness=fitness, x0=x0, budget=budget, seed=self.seed, mode=self.mode,
            make_transform=lambda: optax.lbfgs(
                learning_rate=float(self.learning_rate), memory_size=int(self.history_size)
            ),
            uses_linesearch=True,
        )
