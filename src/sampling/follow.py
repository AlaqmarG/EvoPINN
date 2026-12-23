"""Puts the interior points a ``Sampling`` gives into a training batch as training goes."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

# Stream of the keys that draw new interior points, apart from the optimizer's own keys.
POINTS_STREAM = 7


def point_follower(
    objectives: Any, sampling: Any, seed: int
) -> Callable[[int, Any], None] | None:
    """``follow(step, theta)``, which puts step ``step``'s interior points into
    ``objectives.batch`` as ``sampling`` gives them, or None if the points stay.

    ``theta`` is the current solution, used only by adaptive samplings.
    """
    if sampling is None or not sampling.changes:
        return None
    rng = np.random.default_rng([seed, POINTS_STREAM])
    region = objectives.problem.interior_region()
    residual_at = jax.jit(
        objectives.residuals
    )  # compiled on first use, by adaptive ones
    current = {"points": np.asarray(objectives.batch.domain_batch)}

    def follow(step: int, theta: Any) -> None:
        residual = None
        if sampling.adaptive:
            residual = lambda x: np.asarray(residual_at(theta, jnp.asarray(x)))
        new = sampling.update(rng, step, current["points"], region, residual=residual)
        if new is not None:
            current["points"] = new
            objectives.batch = objectives.with_domain(new)

    return follow
