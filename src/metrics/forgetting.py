"""Forgetting probe: losses of the current solution on the points it trained on earlier.

Every ``every`` steps the probe keeps the interior points the solution is training on and
scores the solution on every set kept so far, and on one set of points it never trains on.
Row ``i`` of ``seen`` holds the losses at probe ``i`` on the sets kept at probes
``0..i`` (later columns are NaN), as in the accuracy matrix of continual learning. A loss
on an old set that rises after the set is left is forgetting; a loss on the trained points
far below ``unseen`` is overfitting.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import jax
import numpy as np

from src.sampling import UniformPoints

# Seeds the probe's unseen points, apart from the training and test points.
PROBE_STREAM = 13


class ForgettingProbe:
    def __init__(self, objectives: Any, every: int, seed: int) -> None:
        if int(every) < 1:
            raise ValueError("probe every must be at least 1")
        self.objectives = objectives
        self.every = int(every)
        n = objectives.batch.domain_batch.shape[0]
        region = objectives.problem.interior_region()
        points = UniformPoints().draw(
            np.random.default_rng([seed, PROBE_STREAM]), n, region
        )
        self.unseen = objectives.with_domain(points)
        self.losses = jax.jit(objectives.loss_vector)
        self.kept: list[Any] = []
        self.steps: list[int] = []
        self.seen: list[list[np.ndarray]] = []
        self.unseen_losses: list[np.ndarray] = []

    def __call__(self, step: int, theta: Any) -> None:
        """Score ``theta`` on every kept batch and the unseen points if ``step`` is a
        multiple of ``every``. Step 0 is before training."""
        if step % self.every:
            return
        self.kept.append(self.objectives.batch)
        self.steps.append(int(step))
        self.seen.append([np.asarray(self.losses(theta, b)) for b in self.kept])
        self.unseen_losses.append(np.asarray(self.losses(theta, self.unseen)))

    def save(self, path: Path) -> None:
        n, k = len(self.steps), self.objectives.n_objectives()
        seen = np.full((n, n, k), np.nan)
        for i, row in enumerate(self.seen):
            seen[i, : len(row)] = row
        np.savez(
            path,
            steps=np.asarray(self.steps),
            seen=seen,
            unseen=np.asarray(self.unseen_losses).reshape(n, k),
            objectives=np.asarray(self.objectives.objective_names),
        )
