"""Flatten / unflatten jinns neural-network parameter PyTrees."""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree


def flatten_params(nn_params: Any) -> tuple[jnp.ndarray, Any]:
    """Return a 1-D parameter vector and an unflatten callable."""
    flat, unravel = ravel_pytree(nn_params)
    return jnp.asarray(flat), unravel


def unflatten_params(vec: jnp.ndarray, unravel: Any) -> Any:
    """Rebuild nn_params from a flat vector using the stored unravel fn."""
    return unravel(jnp.asarray(vec))


def replace_nn_params(params: Any, nn_params: Any) -> Any:
    """Return a copy of jinns ``Params`` with updated ``nn_params``."""
    return eqx.tree_at(lambda p: p.nn_params, params, nn_params)


def count_params(nn_params: Any) -> int:
    flat, _ = flatten_params(nn_params)
    return int(flat.size)


def tree_l2(a: Any, b: Any) -> jnp.ndarray:
    """L2 distance between two PyTrees with matching structure."""
    leaves_a = jax.tree_util.tree_leaves(a)
    leaves_b = jax.tree_util.tree_leaves(b)
    return jnp.sqrt(
        sum(jnp.sum((x - y) ** 2) for x, y in zip(leaves_a, leaves_b, strict=True))
    )
