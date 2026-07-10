"""Knee-point solution selection from a Pareto front."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np

from evopinn.metrics.pareto import pick_min_total
from evopinn.metrics.residual import residual_on_grid
from evopinn.metrics.solution_error import relative_l2_error


def evaluate_knee_solution(
    problem: Any,
    fitness: Any,
    pareto_X: np.ndarray,
    pareto_F: np.ndarray,
) -> dict[str, Any]:
    """Pick the minimum-$L_\\mathrm{total}$ point on ``pareto_F`` and evaluate residuals / $L_2$."""
    F = np.asarray(pareto_F, dtype=float)
    X = np.asarray(pareto_X, dtype=float)
    if F.ndim == 1:
        F = F.reshape(1, -1)
        X = X.reshape(1, -1)
    knee_idx = pick_min_total(F)
    theta = X[knee_idx]

    params = fitness.params_from_vector(jnp.asarray(theta))
    problem.params = params
    residuals = residual_on_grid(problem, params)
    out: dict[str, Any] = {
        "selection": "min_total",
        "objectives": np.asarray(F[knee_idx], dtype=float).tolist(),
        "residuals": residuals,
    }
    if problem.u_ref is not None:
        t_grid = jnp.linspace(problem.domain["tmin"], problem.domain["tmax"], 40)
        x_grid = jnp.linspace(problem.domain["xmin"], problem.domain["xmax"], 80)

        def predict_fn(z):
            return problem.u(z, params)

        out["relative_l2"] = float(
            relative_l2_error(predict_fn, problem.u_ref, t_grid, x_grid)
        )
    return out
