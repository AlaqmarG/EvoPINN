"""Tests for flatten / unflatten of PINN parameters."""

from __future__ import annotations

import numpy as np

from evopinn.nn.params import count_params, flatten_params, unflatten_params
from evopinn.problems.base import ProblemConfig, build_problem


def test_flatten_roundtrip_burgers():
    problem = build_problem(
        "burgers1d",
        ProblemConfig(seed=0, width=8, depth=2, n_domain=32, n_boundary=16, n_initial=16),
        seed=0,
    )
    flat, unravel = flatten_params(problem.model)
    assert flat.ndim == 1
    assert count_params(problem.model) == flat.size
    rebuilt = unflatten_params(flat, unravel)
    flat2, _ = flatten_params(rebuilt)
    assert np.allclose(flat, flat2)
