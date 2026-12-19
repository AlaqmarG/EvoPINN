"""The steady convection-diffusion reference must solve the problem (Sung et al. 2023)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

jax.config.update("jax_enable_x64", True)

from src.metrics.solution_error import relative_l2_error
from src.objectives import PINNObjectives
from src.problems.base import ProblemConfig
from src.problems.convection_diffusion1d import ConvectionDiffusion1D

V, K = 6.0, 1.0


class ExactNet:
    """Stands in for the steady network (input x only) with the exact solution."""

    slice_solution = slice(None)

    def __init__(self, u_ref):
        self.u_ref = u_ref

    def __call__(self, x, params):
        return self.u_ref(jnp.concatenate([jnp.zeros(1), x])).reshape(1)


@pytest.fixture(scope="module")
def problem():
    return ConvectionDiffusion1D().build(ProblemConfig(width=8, depth=2), jax.random.PRNGKey(0))


@pytest.fixture(scope="module")
def interior_x():
    return jax.random.uniform(jax.random.PRNGKey(1), (64,), minval=0.0, maxval=1.0)


def test_reference_satisfies_ode(problem, interior_x):
    u = lambda x: problem.u_ref(jnp.array([0.0, x])).reshape(())
    u_x = jax.vmap(jax.grad(u))(interior_x)
    u_xx = jax.vmap(jax.grad(jax.grad(u)))(interior_x)
    residual = V * u_x - K * u_xx
    assert float(jnp.max(jnp.abs(residual))) < 1e-9
    assert float(jnp.max(jnp.abs(u_xx))) > 1.0  # the terms are not trivially small


def test_reference_boundary_values_and_time_independence(problem):
    assert float(problem.u_ref(jnp.array([0.0, 0.0]))[0]) == pytest.approx(0.0, abs=1e-12)
    assert float(problem.u_ref(jnp.array([0.0, 1.0]))[0]) == pytest.approx(1.0, abs=1e-12)
    a = problem.u_ref(jnp.array([0.0, 0.37]))
    b = problem.u_ref(jnp.array([0.9, 0.37]))
    assert float(a[0]) == float(b[0])
    # Batched input keeps the (..., 1) shape.
    assert problem.u_ref(jnp.zeros((5, 2))).shape == (5, 1)


def test_boundary_class_accepts_reference(problem):
    _, batch = problem.data.get_batch()
    bc = problem.loss.boundary_condition
    net = ExactNet(problem.u_ref)
    pair = batch.border_batch.reshape(1, 2)  # one x per facet: (dim, n_facet)
    eval_u = bc.equation_u(pair, net, problem.params)
    eval_f = bc.equation_f(pair, problem.params)
    assert float(pair[0, 0]) == 0.0 and float(pair[0, 1]) == 1.0
    for f, got in zip(eval_f, eval_u):
        assert float(jnp.abs(f - got)[0]) < 1e-12


def test_problem_builds_and_loss_is_finite(problem):
    assert problem.name == "convection_diffusion1d"
    # A steady problem: PDE and boundary losses only.
    assert problem.objective_names == ("dyn_loss", "boundary_loss")
    # The scoring code builds a (t, x) grid from these keys.
    assert problem.domain == {"xmin": 0.0, "xmax": 1.0, "tmin": 0.0, "tmax": 1.0}
    _, batch = problem.data.get_batch()
    total, terms = problem.loss.evaluate(problem.params, batch=batch)
    assert bool(jnp.isfinite(total))
    assert terms.dyn_loss is not None and terms.boundary_loss is not None
    # No time, so no initial condition, and no objective for it.
    assert not hasattr(terms, "initial_condition")
    objectives = PINNObjectives.from_problem(problem)
    losses = objectives.loss_vector(objectives.initial_vector())
    assert losses.shape == (2,) and bool(jnp.all(losses > 0.0))


def test_bundle_u_takes_t_x_and_ignores_t(problem):
    z = jnp.array([0.2, 0.6])
    out = problem.u(z, problem.params)
    assert out.shape == (1,)
    assert float(out[0]) == float(problem.u(jnp.array([0.9, 0.6]), problem.params)[0])
    # The same call the runner's relative L2 score makes.
    err = relative_l2_error(
        lambda t_x: problem.u(t_x, problem.params),
        problem.u_ref,
        jnp.linspace(0.0, 1.0, 5),
        jnp.linspace(0.0, 1.0, 9),
    )
    assert jnp.isfinite(err)


def test_jinns_dynamic_loss_is_zero_for_exact_solution(problem, interior_x):
    dyn = problem.loss.dynamic_loss[0]
    net = ExactNet(problem.u_ref)
    res = jax.vmap(lambda x: dyn.evaluate(x[None], net, problem.params))(interior_x)
    assert float(jnp.max(jnp.abs(res))) < 1e-9
    # A different convection speed must not pass.
    wrong = ExactNet(lambda z: jnp.expm1(5.0 * z[1:2]) / jnp.expm1(5.0))
    res_wrong = jax.vmap(lambda x: dyn.evaluate(x[None], wrong, problem.params))(interior_x)
    assert float(jnp.max(jnp.abs(res_wrong))) > 0.1


def test_v_k_override():
    p = ConvectionDiffusion1D().build(
        ProblemConfig(width=8, depth=2, extra={"v": 3.0, "k": 0.5}), jax.random.PRNGKey(0)
    )
    assert p.u_ref is not None
    x = 0.4
    expected = (float(jnp.exp(6.0 * x)) - 1.0) / (float(jnp.exp(6.0)) - 1.0)
    assert float(p.u_ref(jnp.array([0.0, x]))[0]) == pytest.approx(expected, rel=1e-12)
    assert float(p.loss.dynamic_loss[0].v) == 3.0
    assert float(p.loss.dynamic_loss[0].k) == 0.5
