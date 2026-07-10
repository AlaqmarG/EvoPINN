"""Tests for flatten / unflatten of PINN parameters."""

from __future__ import annotations

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from evopinn.nn.params import count_params, flatten_params, unflatten_params
from evopinn.problems.base import ProblemConfig, build_problem


def test_flatten_roundtrip_burgers():
    key = jax.random.PRNGKey(0)
    problem = build_problem(
        "burgers1d",
        ProblemConfig(seed=0, width=8, depth=2, n_domain=32, n_boundary=16, n_initial=16),
        key,
    )
    flat, unravel = flatten_params(problem.params.nn_params)
    assert flat.ndim == 1
    assert count_params(problem.params.nn_params) == flat.size
    rebuilt = unflatten_params(flat, unravel)
    flat2, _ = flatten_params(rebuilt)
    assert jnp.allclose(flat, flat2)
