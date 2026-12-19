"""The reaction reference solution must solve the reaction problem."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

jax.config.update("jax_enable_x64", True)

from src.problems.base import ProblemConfig
from src.problems.reaction1d import Reaction1D, reaction_initial

RHO = 5.0
TWO_PI = 2.0 * float(jnp.pi)


class ExactNet:
    """Stands in for the network with the exact solution, for jinns' dynamic loss."""

    slice_solution = slice(None)

    def __init__(self, u_ref):
        self.u_ref = u_ref

    def __call__(self, t_x, params):
        return self.u_ref(t_x).reshape(1)


@pytest.fixture(scope="module")
def problem():
    return Reaction1D().build(ProblemConfig(width=8, depth=2), jax.random.PRNGKey(0))


@pytest.fixture(scope="module")
def interior_points():
    kt, kx = jax.random.split(jax.random.PRNGKey(1))
    t = jax.random.uniform(kt, (64,), minval=0.0, maxval=1.0)
    x = jax.random.uniform(kx, (64,), minval=0.0, maxval=TWO_PI)
    return jnp.stack([t, x], axis=-1)


def test_reference_satisfies_pde(problem, interior_points):
    u = lambda t, x: problem.u_ref(jnp.array([t, x])).reshape(())
    u_t = jax.vmap(jax.grad(u, argnums=0))(interior_points[:, 0], interior_points[:, 1])
    uu = jax.vmap(u)(interior_points[:, 0], interior_points[:, 1])
    residual = u_t - RHO * uu * (1.0 - uu)
    assert float(jnp.max(jnp.abs(residual))) < 1e-10
    assert float(jnp.max(jnp.abs(u_t))) > 0.1


def test_reference_initial_and_boundary(problem):
    xs = jnp.linspace(0.0, TWO_PI, 25)
    u0 = problem.u_ref(jnp.stack([jnp.zeros_like(xs), xs], axis=-1))
    expected = jnp.exp(-((xs - jnp.pi) ** 2) / (2.0 * (jnp.pi / 4.0) ** 2))
    assert float(jnp.max(jnp.abs(u0[:, 0] - expected))) < 1e-12
    ts = jnp.linspace(0.0, 1.0, 25)
    left = problem.u_ref(jnp.stack([ts, jnp.zeros_like(ts)], axis=-1))
    right = problem.u_ref(jnp.stack([ts, jnp.full_like(ts, TWO_PI)], axis=-1))
    assert float(jnp.max(jnp.abs(left - right))) < 1e-12


def test_initial_condition_is_periodic_in_value_only():
    """h(0) = h(2 pi) = exp(-8) exactly in value, but the slopes are +-16/pi * exp(-8)."""
    h0, h1 = reaction_initial(0.0), reaction_initial(TWO_PI)
    assert float(h0) == pytest.approx(float(jnp.exp(-8.0)), rel=1e-12)
    assert float(h0) == pytest.approx(float(h1), rel=1e-12)
    slope = float(jax.grad(reaction_initial)(0.0))
    assert slope == pytest.approx(16.0 / float(jnp.pi) * float(jnp.exp(-8.0)), rel=1e-9)
    assert float(jax.grad(reaction_initial)(TWO_PI)) == pytest.approx(-slope, rel=1e-9)


def test_boundary_class_accepts_reference(problem):
    _, batch = problem.data.get_batch()
    bc = problem.loss.boundary_condition
    net = ExactNet(problem.u_ref)
    for pair in batch.border_batch:
        eval_u = bc.equation_u(pair, net, problem.params)
        eval_f = bc.equation_f(pair, problem.params)
        assert float(jnp.abs(eval_f[0] - eval_u[0])[0]) < 1e-12


def test_problem_builds_and_loss_is_finite(problem):
    assert problem.name == "reaction1d"
    assert problem.domain == {"xmin": 0.0, "xmax": TWO_PI, "tmin": 0.0, "tmax": 1.0}
    _, batch = problem.data.get_batch()
    total, terms = problem.loss.evaluate(problem.params, batch=batch)
    assert bool(jnp.isfinite(total))
    for name in problem.objective_names:
        assert getattr(terms, name) is not None


def test_jinns_dynamic_loss_is_zero_for_exact_solution(problem, interior_points):
    dyn = problem.loss.dynamic_loss[0]
    net = ExactNet(problem.u_ref)
    res = jax.vmap(lambda z: dyn.evaluate(z, net, problem.params))(interior_points)
    assert float(jnp.max(jnp.abs(res))) < 1e-10
    # The same solution with a different rate must not pass.
    h = lambda x: reaction_initial(x)
    wrong = ExactNet(
        lambda z: h(z[1:2])
        * jnp.exp(4.0 * z[0:1])
        / (h(z[1:2]) * jnp.exp(4.0 * z[0:1]) + 1.0 - h(z[1:2]))
    )
    res_wrong = jax.vmap(lambda z: dyn.evaluate(z, wrong, problem.params))(interior_points)
    assert float(jnp.max(jnp.abs(res_wrong))) > 1e-3


def test_rho_override():
    p = Reaction1D().build(
        ProblemConfig(width=8, depth=2, extra={"rho": 2.0}), jax.random.PRNGKey(0)
    )
    z = jnp.array([0.5, 3.0])
    assert p.u_ref is not None
    h = float(reaction_initial(3.0))
    expected = h * float(jnp.exp(1.0)) / (h * float(jnp.exp(1.0)) + 1.0 - h)
    assert float(p.u_ref(z)[0]) == pytest.approx(expected, rel=1e-12)
    assert float(p.loss.dynamic_loss[0].rho) == 2.0
