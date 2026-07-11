"""Relative L2 solution error vs reference."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np


def relative_l2_error(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    u_ref: Callable[[np.ndarray], np.ndarray],
    t_grid: np.ndarray,
    x_grid: np.ndarray,
) -> float:
    """Compute ||u_hat - u_ref||_2 / ||u_ref||_2 on a tensor-product grid."""
    tt, xx = np.meshgrid(t_grid, x_grid, indexing="ij")
    t_x = np.stack([tt.ravel(), xx.ravel()], axis=-1)

    u_hat = np.asarray([float(np.asarray(predict_fn(z)).reshape(())) for z in t_x])
    u_true = np.asarray([float(np.asarray(u_ref(z)).reshape(())) for z in t_x])
    num = np.linalg.norm(u_hat - u_true)
    den = np.linalg.norm(u_true) + 1e-12
    return float(num / den)
