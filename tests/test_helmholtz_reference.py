"""The Helmholtz reference solution must solve the Helmholtz problem."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from src.metrics.solution_error import relative_l2_error
from src.objectives import PINNObjectives
from src.problems.base import ProblemConfig
from src.problems.helmholtz2d import (
    Helmholtz2D,
    HelmholtzEquation,
    helmholtz_exact,
    helmholtz_source,
)

CASES = [(1.0, 4.0, 1.0), (2.0, 3.0, 2.5)]


def _build(**kwargs):
    cfg = ProblemConfig(width=8, depth=2, n_domain=64, n_boundary=32, **kwargs)
    return Helmholtz2D().build(cfg, jax.random.PRNGKey(0))


NO_PARAMS: Any = None  # the stand-in network has no weights


class _Exact:
    """Stand-in network that returns the exact solution."""

    slice_solution = slice(None)

    def __init__(self, a1, a2):
        self.a1, self.a2 = a1, a2

    def __call__(self, z, params):
        return helmholtz_exact(z, self.a1, self.a2)


@pytest.mark.parametrize("a1, a2, k", CASES)
def test_exact_solution_has_zero_residual(a1, a2, k):
    eq = HelmholtzEquation(a1=a1, a2=a2, k=k)
    u: Any = _Exact(a1, a2)  # a stand-in network, not a jinns PINN
    for x in (-0.8, -0.1, 0.35, 0.9):
        for y in (-0.6, 0.0, 0.45, 0.95):
            res = eq.equation(jnp.array([x, y]), u, NO_PARAMS)
            assert res.shape == (1,)
            assert abs(float(res[0])) < 1e-9


@pytest.mark.parametrize("a1, a2, k", CASES)
def test_source_matches_autodiff_of_exact(a1, a2, k):
    def u(z):
        return helmholtz_exact(z, a1, a2).reshape(())

    for z in (jnp.array([0.2, -0.7]), jnp.array([-0.55, 0.31])):
        hess = jax.hessian(u)(z)
        lhs = hess[0, 0] + hess[1, 1] + k**2 * u(z)
        rhs = helmholtz_source(z, a1, a2, k).reshape(())
        assert float(lhs) == pytest.approx(float(rhs), abs=1e-9)


def test_exact_solution_is_zero_on_boundary():
    s = jnp.linspace(-1.0, 1.0, 41)
    one = jnp.ones_like(s)
    edges = [
        jnp.stack([-one, s], axis=-1),
        jnp.stack([one, s], axis=-1),
        jnp.stack([s, -one], axis=-1),
        jnp.stack([s, one], axis=-1),
    ]
    for pts in edges:
        assert float(jnp.max(jnp.abs(helmholtz_exact(pts, 1.0, 4.0)))) < 1e-12


def test_problem_builds_with_expected_fields():
    problem = _build()
    assert problem.name == "helmholtz2d"
    assert problem.objective_names == ("dyn_loss", "boundary_loss")  # steady
    assert problem.domain == {"xmin": -1.0, "xmax": 1.0, "tmin": -1.0, "tmax": 1.0}
    assert problem.u_ref is not None
    assert problem.u.eq_type == "PDEStatio"


def test_reference_shapes():
    problem = _build()
    assert problem.u_ref is not None
    assert problem.u_ref(jnp.array([0.3, -0.2])).shape == (1,)
    assert problem.u_ref(jnp.zeros((5, 2))).shape == (5, 1)
    assert problem.predict(jnp.array([0.3, -0.2])).shape == (1,)


def test_loss_vector_has_the_pde_and_boundary_losses():
    problem = _build()
    fit = PINNObjectives.from_problem(problem)
    vec = np.asarray(fit(fit.initial_vector()))
    assert vec.shape == (2,)
    assert np.all(np.isfinite(vec)) and np.all(vec > 0.0)
    terms = fit.evaluate_terms(fit.initial_vector())
    assert "initial_condition" not in terms
    assert terms["total"] == pytest.approx(vec.sum(), rel=1e-12)


def test_loss_vector_is_differentiable():
    fit = PINNObjectives.from_problem(_build())
    fit = fit.with_weights(jnp.ones(fit.n_objectives()))
    grad = jax.grad(fit)(fit.initial_vector())
    assert grad.shape == fit.initial_vector().shape
    assert bool(jnp.all(jnp.isfinite(grad)))


def test_u_ref_works_with_relative_l2_error():
    problem = _build()
    assert problem.u_ref is not None
    t = jnp.linspace(problem.domain["tmin"], problem.domain["tmax"], 17)
    x = jnp.linspace(problem.domain["xmin"], problem.domain["xmax"], 23)
    assert relative_l2_error(problem.u_ref, problem.u_ref, t, x) == pytest.approx(0.0, abs=1e-12)

    def zero(z):
        return jnp.zeros((1,))

    assert relative_l2_error(zero, problem.u_ref, t, x) == pytest.approx(1.0, abs=1e-9)

    def network(z):
        return problem.u(z, problem.params)

    assert np.isfinite(relative_l2_error(network, problem.u_ref, t, x))


def test_extra_changes_the_reference():
    problem = _build(extra={"a1": 2.0, "a2": 3.0, "k": 2.5})
    assert problem.u_ref is not None
    z = jnp.array([0.2, 0.1])
    expected = jnp.sin(2.0 * jnp.pi * 0.2) * jnp.sin(3.0 * jnp.pi * 0.1)
    assert float(problem.u_ref(z)[0]) == pytest.approx(float(expected), abs=1e-12)


def test_boundary_batch_uses_four_sides():
    problem = _build()
    _, batch = problem.data.get_batch()
    assert batch.domain_batch.shape == (64, 2)
    # 32 boundary points over 4 sides: 8 per side, shape (per side, coordinates, sides).
    assert batch.border_batch.shape == (8, 2, 4)


def test_default_config_sizes_work():
    # configs use n_boundary 128 and set no border_batch_size
    cfg = ProblemConfig(width=8, depth=2, n_domain=256, n_boundary=128, n_initial=128)
    problem = Helmholtz2D().build(cfg, jax.random.PRNGKey(0))
    _, batch = problem.data.get_batch()
    assert batch.border_batch.shape == (32, 2, 4)


def test_boundary_size_must_be_multiple_of_four():
    with pytest.raises(ValueError, match="multiple"):
        Helmholtz2D().build(
            ProblemConfig(width=8, depth=2, n_domain=64, n_boundary=30), jax.random.PRNGKey(0)
        )


def test_border_batch_size_larger_than_a_side_is_rejected():
    with pytest.raises(ValueError, match="facets"):
        Helmholtz2D().build(
            ProblemConfig(width=8, depth=2, n_domain=64, n_boundary=32, border_batch_size=16),
            jax.random.PRNGKey(0),
        )


def test_registered_under_its_name():
    from src.problems import PROBLEM_REGISTRY

    assert PROBLEM_REGISTRY["helmholtz2d"] is Helmholtz2D
