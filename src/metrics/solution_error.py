"""Relative L2 solution error vs reference."""

from __future__ import annotations

from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np


def relative_l2_error(
    predict_fn: Callable[[jnp.ndarray], jnp.ndarray],
    u_ref: Callable[[jnp.ndarray], jnp.ndarray],
    t_grid: Any,
    x_grid: Any,
) -> float:
    """Compute ||u_hat - u_ref||_2 / ||u_ref||_2 on a tensor-product grid.

    The network predicts in the run's precision. The reference and the error are in
    float64, as Raissi, Perdikaris and Karniadakis (2019) scored their float32 network.
    """
    tt, xx = np.meshgrid(np.asarray(t_grid, float), np.asarray(x_grid, float), indexing="ij")
    t_x = np.stack([tt.ravel(), xx.ravel()], axis=-1)

    def values(fn: Callable[[jnp.ndarray], jnp.ndarray], z: jnp.ndarray) -> np.ndarray:
        return np.asarray(jax.vmap(lambda p: jnp.asarray(fn(p)).reshape(()))(z), dtype=float)

    u_hat = values(predict_fn, jnp.asarray(t_x))
    with jax.enable_x64(True):
        u_true = values(u_ref, jnp.asarray(t_x, dtype=jnp.float64))
    return float(np.linalg.norm(u_hat - u_true) / (np.linalg.norm(u_true) + 1e-12))
