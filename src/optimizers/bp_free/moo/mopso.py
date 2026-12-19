"""MOPSO-CD multi-objective PINN training (pymoo, with a personal-best fix).

Two changes from pymoo's defaults, both for network weights:

- ``max_velocity_rate`` is 0.05, not 0.5: pymoo caps each step at
  ``rate * (xu - xl)``, which with the ``[-2, 2]`` box is ±2 per weight at 0.5. Weights
  start within about ±0.7, so particles overshoot and leave the useful region (NHV 0 on
  the Burgers runs); at 0.05 a step is at most ±0.2.
- The personal-best update is fixed (``MOPSOCD``): when the new position and the
  personal best do not dominate each other, pymoo compares their crowding distance
  over just those two points, which is always ``(inf, inf)``, so the new position is
  never taken. As in the original MOPSO-CD (Raquel & Naval, 2005), the tie is broken at
  random instead.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from pymoo.algorithms.moo.mopso_cd import MOPSO_CD

from src.optimizers.base import Budget, RunResult
from src.optimizers.bp_free.init import INIT_HIGH, INIT_LOW
from src.optimizers.bp_free.moo._pymoo_loop import run_pymoo


class MOPSOCD(MOPSO_CD):
    """pymoo's MOPSO-CD with the personal-best tie broken at random."""

    def _update_pbest(self, new_pop):
        pbest, pbest_f, rng = self.pbest, self.pbest_f, self.random_state
        if pbest is None or pbest_f is None or rng is None:
            raise RuntimeError("personal bests are updated only after the swarm is set up")
        for i in range(len(new_pop)):
            f_new, f_old = new_pop[i].F, pbest_f[i]
            if self._dominates(f_old, f_new):
                continue  # the personal best dominates: keep it
            # The new position dominates, or neither dominates (coin flip).
            if self._dominates(f_new, f_old) or rng.random() < 0.5:
                pbest[i] = new_pop[i].copy()
                pbest_f[i] = f_new.copy()


@dataclass
class MOPSOOptimizer:
    name: str = "mopso"
    seed: int = 0
    xl: float = -2.0
    xu: float = 2.0
    archive_size: int = 80
    init_low: float = INIT_LOW
    init_high: float = INIT_HIGH
    inertia: float = 0.6
    cognitive: float = 2.0
    social: float = 2.0
    max_velocity_rate: float = 0.05

    def minimize(self, fitness: Any, x0: np.ndarray, budget: Budget) -> RunResult:
        algorithm = MOPSOCD(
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
            init_low=self.init_low,
            init_high=self.init_high,
        )
