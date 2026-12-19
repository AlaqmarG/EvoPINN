"""Each problem class trains on its own loss terms and reports its own solution metrics."""

from __future__ import annotations

import dataclasses

import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from src.objectives import PINNObjectives
from src.problems import (
    PROBLEM_REGISTRY,
    EvolutionProblem,
    SteadyProblem,
    TerminalValueProblem,
)
from src.problems.base import ProblemConfig, build_problem

EXPECTED = {
    EvolutionProblem: ("dyn_loss", "initial_condition", "boundary_loss"),
    SteadyProblem: ("dyn_loss", "boundary_loss"),
    TerminalValueProblem: ("dyn_loss", "terminal_condition"),
}
CLASS_OF = {
    "burgers1d": EvolutionProblem,
    "inviscid_burgers1d": EvolutionProblem,
    "allen_cahn1d": EvolutionProblem,
    "convection1d": EvolutionProblem,
    "reaction1d": EvolutionProblem,
    "buckley_leverett1d": EvolutionProblem,
    "helmholtz2d": SteadyProblem,
    "convection_diffusion1d": SteadyProblem,
    "hjb2d": TerminalValueProblem,
    "hjb10d": TerminalValueProblem,
}


def _build(name: str):
    cfg = ProblemConfig(width=8, depth=2, n_domain=64, n_boundary=32, n_initial=32)
    return build_problem(name, cfg, jax.random.PRNGKey(0))


def test_every_problem_has_a_class():
    assert set(CLASS_OF) == set(PROBLEM_REGISTRY)


@pytest.mark.parametrize("name", sorted(PROBLEM_REGISTRY))
def test_objectives_follow_the_problem_class(name):
    cls = CLASS_OF[name]
    assert issubclass(PROBLEM_REGISTRY[name], cls)
    problem = _build(name)
    assert problem.objective_names == EXPECTED[cls]
    assert isinstance(problem.definition, cls)


@pytest.mark.parametrize("name", sorted(PROBLEM_REGISTRY))
def test_objectives_hold_the_whole_loss_and_none_is_empty(name):
    problem = _build(name)
    fit = PINNObjectives.from_problem(problem)
    theta = fit.initial_vector()
    vec = np.asarray(fit.loss_vector(theta))
    assert vec.shape == (len(problem.objectives),)
    # A random network leaves every term of the problem nonzero.
    assert np.all(np.isfinite(vec)) and np.all(vec > 0.0)
    # Unit weights: the jinns total is the sum of the objectives, so no term is left out.
    terms = fit.evaluate_terms(theta)
    assert terms["total"] == pytest.approx(float(vec.sum()), rel=1e-12)


def test_terminal_condition_is_jinns_initial_term():
    """Time runs backwards in HJB, so jinns holds the terminal condition as its initial one."""
    problem = _build("hjb2d")
    fit = PINNObjectives.from_problem(problem)
    theta = fit.initial_vector()
    _, terms = problem.loss.evaluate(fit.params_from_vector(theta), batch=fit.batch)
    vec = np.asarray(fit.loss_vector(theta))
    assert vec[1] == pytest.approx(float(np.sum(terms.initial_condition)), rel=1e-12)


def test_solution_metrics_are_the_problems_own():
    burgers = _build("burgers1d")
    assert set(burgers.solution_metrics(burgers.params)) == {"relative_l2"}
    hjb = _build("hjb2d")
    errors = hjb.solution_metrics(hjb.params)
    assert {"relative_l2", "relative_l1", "relative_w11", "max_abs_error"} <= set(errors)
    assert all(np.isfinite(v) for v in errors.values())


def test_a_bundle_without_a_definition_has_no_objectives():
    bundle = dataclasses.replace(_build("burgers1d"), definition=None)
    with pytest.raises(ValueError, match="no problem definition"):
        _ = bundle.objectives
