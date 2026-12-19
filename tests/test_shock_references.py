"""Entropy solutions of the two shock problems, checked against independent calculations."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from src.problems.base import ProblemConfig, build_problem
from src.problems.buckley_leverett1d import buckley_leverett_exact, fractional_flow, shock_state
from src.problems.inviscid_burgers1d import inviscid_burgers_exact

jax.config.update("jax_enable_x64", True)


def _points(t, x):
    return jnp.stack([jnp.full_like(x, t), x], axis=-1)


def _burgers_godunov(t_end, n=2000):
    edges = np.linspace(-1.0, 1.0, n + 1)
    dx = edges[1] - edges[0]
    x = 0.5 * (edges[1:] + edges[:-1])
    u, t = -np.sin(np.pi * x), 0.0
    while t < t_end:
        dt = min(0.5 * dx, t_end - t)
        left, right = np.append(0.0, u), np.append(u, 0.0)
        flux = np.maximum(np.maximum(left, 0.0) ** 2, np.minimum(right, 0.0) ** 2) / 2
        u, t = u - dt / dx * np.diff(flux), t + dt
    return x, u


def _buckley_upwind(t_end, m, n=2000):
    dx = 1.0 / n
    x = (np.arange(n) + 0.5) * dx
    s, t = np.zeros(n), 0.0
    while t < t_end:
        dt = min(0.3 * dx, t_end - t)
        s = s - dt / dx * np.diff(np.asarray(fractional_flow(jnp.asarray(np.append(1.0, s)), m)))
        t += dt
    return x, s


@pytest.mark.parametrize("t", [0.2, 0.5, 1.0])
def test_burgers_matches_a_godunov_scheme(t):
    x, u = _burgers_godunov(t)
    exact = np.asarray(inviscid_burgers_exact(_points(t, jnp.asarray(x))))[:, 0]
    assert np.mean(np.abs(u - exact)) < 2e-3


def test_burgers_start_symmetry_and_implicit_relation():
    x = jnp.linspace(-1.0, 1.0, 80)
    np.testing.assert_allclose(
        inviscid_burgers_exact(_points(0.0, x))[:, 0], -jnp.sin(jnp.pi * x), atol=1e-12
    )
    for t in (0.25, 0.9):
        u = inviscid_burgers_exact(_points(t, x))[:, 0]
        np.testing.assert_allclose(u, -u[::-1], atol=1e-12)
        np.testing.assert_allclose(u, -jnp.sin(jnp.pi * (x - u * t)), atol=1e-9)


@pytest.mark.parametrize("m, speed", [(0.5, 1.112), (1.0, 1.207), (2.0, 1.366), (5.0, 1.725)])
def test_buckley_front_speed_is_the_published_one(m, speed):
    # Exact speeds in Table 4 of Coutinho et al. 2023.
    assert float(shock_state(m)[1]) == pytest.approx(speed, abs=1e-3)


@pytest.mark.parametrize("t", [0.2, 0.5])
def test_buckley_matches_an_upwind_scheme(t):
    x, s = _buckley_upwind(t, 2.0)
    exact = np.asarray(buckley_leverett_exact(_points(t, jnp.asarray(x)), 2.0))[:, 0]
    assert np.mean(np.abs(s - exact)) < 5e-3


def test_buckley_water_volume_and_edges():
    x = (jnp.arange(20_000) + 0.5) / 20_000
    # f(1) = 1 flows in, so the water in place equals t until the front leaves.
    assert float(buckley_leverett_exact(_points(0.5, x), 2.0).mean()) == pytest.approx(0.5, abs=1e-4)
    corner = buckley_leverett_exact(jnp.array([[0.0, 0.0], [0.0, 0.3], [0.7, 0.0]]), 2.0)
    np.testing.assert_allclose(corner[:, 0], [1.0, 0.0, 1.0], atol=1e-9)


@pytest.mark.parametrize("name", ["inviscid_burgers1d", "buckley_leverett1d"])
def test_reference_ignores_added_viscosity_and_is_finite(name):
    refs = []
    for nu in (0.0, 1e-3):
        cfg = ProblemConfig(width=4, depth=1, n_domain=16, n_boundary=8, n_initial=8, extra={"nu": nu})
        problem = build_problem(name, cfg)
        assert float(problem.loss.dynamic_loss[0].nu) == nu
        d = problem.domain
        t, x = jnp.meshgrid(
            jnp.linspace(d["tmin"], d["tmax"], 40), jnp.linspace(d["xmin"], d["xmax"], 80), indexing="ij"
        )
        grid = jnp.stack([t.ravel(), x.ravel()], axis=-1)
        assert problem.u_ref is not None
        refs.append(np.asarray(jax.vmap(problem.u_ref)(grid)))
    assert np.all(np.isfinite(refs[0]))
    np.testing.assert_array_equal(*refs)


@pytest.mark.parametrize("name, t, x", [("inviscid_burgers1d", 0.6, 0.4), ("buckley_leverett1d", 0.5, 0.3)])
def test_reference_satisfies_the_coded_equation_without_viscosity(name, t, x):
    problem = build_problem(name, ProblemConfig(width=4, depth=1, n_domain=16, n_boundary=8, n_initial=8))
    h = 1e-5
    ref = problem.u_ref
    assert ref is not None
    at = lambda a, b: float(ref(jnp.array([a, b]))[0])
    u = at(t, x)
    u_t = (at(t + h, x) - at(t - h, x)) / (2 * h)
    u_x = (at(t, x + h) - at(t, x - h)) / (2 * h)

    class Plane:  # a network with this value and these slopes at (t, x)
        slice_solution = jnp.s_[:]

        def __call__(self, z, params):
            return (u + u_t * (z[0] - t) + u_x * (z[1] - x))[None]

    r = problem.loss.dynamic_loss[0].equation(jnp.array([t, x]), Plane(), None)
    assert abs(float(r[0])) < 1e-6
    assert abs(u_x) > 0.1
