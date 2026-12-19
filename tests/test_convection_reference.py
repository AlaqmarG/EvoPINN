"""The convection reference solution must solve the convection problem."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

jax.config.update("jax_enable_x64", True)

from src.problems.base import ProblemConfig
from src.problems.convection1d import Convection1D

BETA = 30.0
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
    return Convection1D().build(ProblemConfig(width=8, depth=2), jax.random.PRNGKey(0))


@pytest.fixture(scope="module")
def interior_points():
    kt, kx = jax.random.split(jax.random.PRNGKey(1))
    t = jax.random.uniform(kt, (64,), minval=0.0, maxval=1.0)
    x = jax.random.uniform(kx, (64,), minval=0.0, maxval=TWO_PI)
    return jnp.stack([t, x], axis=-1)


def test_reference_satisfies_pde(problem, interior_points):
    u = lambda t, x: problem.u_ref(jnp.array([t, x])).reshape(())
    u_t = jax.vmap(jax.grad(u, argnums=0))(interior_points[:, 0], interior_points[:, 1])
    u_x = jax.vmap(jax.grad(u, argnums=1))(interior_points[:, 0], interior_points[:, 1])
    residual = u_t + BETA * u_x
    assert float(jnp.max(jnp.abs(residual))) < 1e-10
    # The terms are large, so a zero residual is not trivial.
    assert float(jnp.max(jnp.abs(u_t))) > 1.0


def test_reference_initial_and_periodic_boundary(problem):
    xs = jnp.linspace(0.0, TWO_PI, 25)
    u0 = problem.u_ref(jnp.stack([jnp.zeros_like(xs), xs], axis=-1))
    assert float(jnp.max(jnp.abs(u0[:, 0] - jnp.sin(xs)))) < 1e-12
    ts = jnp.linspace(0.0, 1.0, 25)
    left = problem.u_ref(jnp.stack([ts, jnp.zeros_like(ts)], axis=-1))
    right = problem.u_ref(jnp.stack([ts, jnp.full_like(ts, TWO_PI)], axis=-1))
    assert float(jnp.max(jnp.abs(left - right))) < 1e-12


def test_boundary_class_accepts_reference(problem):
    """The periodic BC residual of the exact solution is zero on the sampled border."""
    _, batch = problem.data.get_batch()
    bc = problem.loss.boundary_condition
    net = ExactNet(problem.u_ref)
    for pair in batch.border_batch:  # one (t, x) point per facet: (2, n_facet)
        eval_u = bc.equation_u(pair, net, problem.params)
        eval_f = bc.equation_f(pair, problem.params)
        assert float(jnp.abs(eval_f[0] - eval_u[0])[0]) < 1e-12
        assert float(pair[0, 0]) == float(pair[0, 1])  # both facets share t
        assert float(pair[1, 0]) == 0.0 and float(pair[1, 1]) == pytest.approx(TWO_PI)


def test_problem_builds_and_loss_is_finite(problem):
    assert problem.name == "convection1d"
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
    # A wrong speed must not pass: the check can fail.
    wrong = ExactNet(lambda z: jnp.sin(z[1:2] - (BETA - 1.0) * z[0:1]))
    res_wrong = jax.vmap(lambda z: dyn.evaluate(z, wrong, problem.params))(interior_points)
    assert float(jnp.max(jnp.abs(res_wrong))) > 0.1


def test_beta_override():
    p = Convection1D().build(
        ProblemConfig(width=8, depth=2, extra={"beta": 10.0}), jax.random.PRNGKey(0)
    )
    z = jnp.array([0.4, 1.3])
    assert p.u_ref is not None
    assert float(p.u_ref(z)[0]) == pytest.approx(float(jnp.sin(1.3 - 4.0)), abs=1e-12)
    assert float(p.loss.dynamic_loss[0].beta) == 10.0
