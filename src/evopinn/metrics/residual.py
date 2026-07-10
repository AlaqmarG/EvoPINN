"""Residual diagnostics on a collocation grid."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np


def residual_on_grid(problem: Any, params: Any, n_t: int = 20, n_x: int = 50) -> dict[str, float]:
    """Evaluate loss terms on a fresh batch (proxy for residual strength)."""
    data, batch = problem.data.get_batch()
    problem.data = data
    total, terms = problem.loss.evaluate(params, batch=batch)

    def _s(v):
        if v is None:
            return 0.0
        if isinstance(v, tuple):
            return float(sum(np.asarray(x).sum() for x in v))
        return float(np.asarray(v).sum())

    return {
        "total": float(total),
        "dyn_loss": _s(getattr(terms, "dyn_loss", None)),
        "initial_condition": _s(getattr(terms, "initial_condition", None)),
        "boundary_loss": _s(getattr(terms, "boundary_loss", None)),
    }
