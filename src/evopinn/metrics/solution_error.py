"""Relative L2 solution error vs reference."""

from __future__ import annotations

from typing import Any, Callable

import jax
import jax.numpy as jnp


def relative_l2_error(
    predict_fn: Callable[[jnp.ndarray], jnp.ndarray],
    u_ref: Callable[[jnp.ndarray], jnp.ndarray],
    t_grid: jnp.ndarray,
    x_grid: jnp.ndarray,
) -> float:
    """Compute ||u_hat - u_ref||_2 / ||u_ref||_2 on a tensor-product grid."""
    tt, xx = jnp.meshgrid(t_grid, x_grid, indexing="ij")
    t_x = jnp.stack([tt.ravel(), xx.ravel()], axis=-1)

    def _pred(z):
        return jnp.asarray(predict_fn(z)).reshape(())

    u_hat = jax.vmap(_pred)(t_x)
    u_true = jax.vmap(lambda z: jnp.asarray(u_ref(z)).reshape(()))(t_x)
    num = jnp.linalg.norm(u_hat - u_true)
    den = jnp.linalg.norm(u_true) + 1e-12
    return float(num / den)
