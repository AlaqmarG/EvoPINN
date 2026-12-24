"""Optimizer protocols and shared result types."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

import numpy as np

StepCallback = Callable[[int, dict[str, float]], None]


DEFAULT_STEPS = 1000
DEFAULT_POPULATION_SIZE = 128
DEFAULT_ARCHIVE_SIZE = 9
LOGGED_STEPS = 1000  # per-step metrics are logged about this many times per run


@dataclass
class Budget:
    """Shared training budget: the same number of iterations for every family.

    - SOO/BP: one network, ``max_steps`` optimizer steps.
    - MOO/BP: ``population_size`` networks (one weighting each), ``max_steps`` steps.
    - SOO/BP-free and MOO/BP-free: ``population_size`` individuals, ``max_steps``
      generations.

    MOO runs are scored on a Pareto archive of at most ``archive_size`` members,
    taken from the current population; the algorithms never see it. Evaluations and
    wall time are recorded but do not limit the run (``max_seconds`` is an optional
    safety stop).
    """

    max_steps: int | None = None
    population_size: int = DEFAULT_POPULATION_SIZE
    archive_size: int | None = None  # MOO only; defaults to DEFAULT_ARCHIVE_SIZE
    max_seconds: float | None = None
    log_every: int | None = None  # steps between logged metrics; default steps / 1000
    step_callback: StepCallback | None = field(default=None, repr=False, compare=False)
    mo_random_reference: np.ndarray | None = field(default=None, repr=False, compare=False)
    # Pareto-front snapshots during training (src.metrics.front_history.FrontRecorder).
    front_recorder: Any = field(default=None, repr=False, compare=False)
    # Called as probe(step, solution) at step 0 and after each step of a SOO run
    # (src.metrics.forgetting.ForgettingProbe).
    probe: Any = field(default=None, repr=False, compare=False)

    def resolved_steps(self) -> int:
        return int(self.max_steps) if self.max_steps is not None else DEFAULT_STEPS

    def resolved_archive_size(self) -> int:
        return int(self.archive_size) if self.archive_size is not None else DEFAULT_ARCHIVE_SIZE

    def resolved_log_every(self) -> int:
        if self.log_every is not None:
            return max(1, int(self.log_every))
        return max(1, self.resolved_steps() // LOGGED_STEPS)

    def time_is_up(self, t_start: float) -> bool:
        import time

        return self.max_seconds is not None and time.perf_counter() - t_start >= self.max_seconds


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
