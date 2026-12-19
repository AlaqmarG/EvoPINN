"""The reference solution must have (almost) zero loss in the loss that is trained.

The other reference tests write the PDE by hand. Here the network inside each problem's own
loss is replaced by the reference, so a wrong sign, parameter, initial or boundary condition
in ``build`` shows up.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

jax.config.update("jax_enable_x64", True)

from src.objectives.objectives import _scalarize_term
from src.problems import PROBLEM_REGISTRY
from src.problems.base import ProblemConfig, build_problem
from src.problems.hjb import hjb_exact

# The inviscid Burgers reference comes from bisection, which has no derivative; its equation
# is checked with finite differences in test_shock_references.py.
CASES = [(name, {}) for name in sorted(PROBLEM_REGISTRY) if name != "inviscid_burgers1d"] + [
    ("burgers1d", {"tmax": 0.5}),
    ("burgers1d", {"tmax": 2.0}),
    ("burgers1d", {"extra": {"nu": 0.05}}),
    ("convection1d", {"tmax": 2.0, "extra": {"beta": 7.0}}),
    ("reaction1d", {"tmax": 2.0, "extra": {"rho": 2.0}}),
    ("helmholtz2d", {"extra": {"a1": 2.0, "a2": 3.0, "k": 2.5}}),
    ("convection_diffusion1d", {"extra": {"v": 3.0, "k": 0.5}}),
]


def losses_of_reference(name, settings):
    """Every loss term of the problem with ``u_ref`` in place of its network."""
    cfg = ProblemConfig(width=8, depth=2, n_domain=512, n_boundary=64, n_initial=64, **settings)
    problem = build_problem(name, cfg, jax.random.PRNGKey(3))
    net = problem.loss.u
    # An HJB problem's u_ref is its solution on a line through space, for the plots.
    u_ref = hjb_exact if name.startswith("hjb") else problem.u_ref
    assert u_ref is not None

    class Reference(type(net)):  # jinns only accepts its own network classes
        def __call__(self, z, params, *args, **kwargs):
            z = jnp.atleast_1d(z)
            if problem.in_size == 1:  # steady 1-D problem: u_ref takes (t, x), t unused
                z = jnp.concatenate([jnp.zeros(1), z])
            return u_ref(z).reshape(1)

    reference = object.__new__(Reference)
    for field in net.__dataclass_fields__:
        if hasattr(net, field):
            object.__setattr__(reference, field, getattr(net, field))
    loss = eqx.tree_at(lambda tree: tree.u, problem.loss, reference, is_leaf=lambda x: x is net)
    _, batch = problem.data.get_batch()
    _, terms = loss.evaluate(problem.params, batch=batch)
    return {k: float(_scalarize_term(getattr(terms, k, None))) for k in problem.objective_names}


@pytest.mark.parametrize("name, settings", CASES)
def test_reference_has_zero_loss(name, settings):
    for term, value in losses_of_reference(name, settings).items():
        # About 6e-13 for Allen-Cahn, whose reference is a stored numerical solution, and
        # below 1e-25 for the others.
        assert value < 1e-10, (term, value)
