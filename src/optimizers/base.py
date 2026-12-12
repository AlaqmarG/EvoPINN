"""Optimizer protocols and shared result types."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

import numpy as np

StepCallback = Callable[[int, dict[str, float]], None]


@dataclass
class Budget:
    """Shared training budget for fair comparisons."""

    max_evals: int | None = None
    max_steps: int | None = None  # steps of population methods (BP-free, MOO/BP)
    max_seconds: float | None = None
    population_size: int = 64
    n_steps: int | None = None  # SOO/BP steps (one network)
    step_callback: StepCallback | None = field(default=None, repr=False, compare=False)
    mo_random_reference: np.ndarray | None = field(default=None, repr=False, compare=False)
    # Pareto-front snapshots during training (src.metrics.front_history.FrontRecorder).
    front_recorder: Any = field(default=None, repr=False, compare=False)

    def resolved_steps(self) -> int:
        if self.max_steps is not None:
            return int(self.max_steps)
        if self.max_evals is not None:
            return max(1, int(self.max_evals) // max(1, self.population_size))
        return 50

    def resolved_grad_steps(self) -> int:
        if self.n_steps is not None:
            return int(self.n_steps)
        if self.max_evals is not None:
            return int(self.max_evals)
        return 1000


@dataclass
class RunResult:
    """Standardized optimizer output."""

    best_theta: np.ndarray
    best_fitness: float | np.ndarray
    history: dict[str, list] = field(default_factory=dict)
    n_evals: int = 0
    wall_time_s: float = 0.0
    extras: dict[str, Any] = field(default_factory=dict)
    optimizer_name: str = ""
    mode: str = "soo"  # soo | moo


class Optimizer(Protocol):
    name: str

    def minimize(self, fitness: Any, x0: np.ndarray, budget: Budget) -> RunResult: ...
