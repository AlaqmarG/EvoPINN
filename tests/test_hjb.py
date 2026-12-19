"""HJB: exact solution, sampling, the paper's error scores and the adversarial method."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from src.objectives import PINNObjectives
from src.optimizers import create_optimizer
from src.optimizers.base import Budget
from src.problems.base import ProblemConfig, build_problem
from src.problems.hjb import HJBEquation, hjb_exact, relative_errors, terminal_cost

jax.config.update("jax_enable_x64", True)


def _config(**kw):
    sizes = {"width": 6, "depth": 2, "n_domain": 64, "n_boundary": 8, "n_initial": 32, **kw}
    return ProblemConfig(**sizes)


NO_PARAMS: Any = None  # the stand-in network has no weights


class _Exact:
    slice_solution = jnp.s_[:]

    def __call__(self, z, params=None):
        return hjb_exact(z)


@pytest.mark.parametrize("dim", [2, 10])
def test_exact_solution_solves_the_equation(dim):
    x = jax.random.normal(jax.random.PRNGKey(0), (20, dim))
    tau = jnp.linspace(0.05, 1.0, 20)[:, None]
    pts = jnp.concatenate([tau, x], axis=1)
    exact: Any = _Exact()  # a stand-in network, not a jinns PINN
    r = jax.vmap(lambda z: HJBEquation().equation(z, exact, NO_PARAMS))(pts)
    assert float(jnp.abs(r).max()) < 1e-9
    at_start = hjb_exact(pts.at[:, 0].set(0.0))
    np.testing.assert_allclose(at_start, terminal_cost(x), atol=1e-12)


def test_exact_solution_matches_the_papers_expectation():
    # Eq. 13: u = -ln E[exp(-g(x - sqrt(2 (T - t)) y))], by plain Monte Carlo.
    y = np.random.default_rng(0).normal(size=(400_000, 10))
    x, tau = np.linspace(0.0, 1.0, 10), 0.7
    g = np.asarray(terminal_cost(jnp.asarray(x - np.sqrt(2 * tau) * y)))
    exact = float(hjb_exact(jnp.concatenate([jnp.array([tau]), jnp.asarray(x)]))[0])
    assert -np.log(np.mean(np.exp(-g))) == pytest.approx(exact, abs=3e-3)


def test_points_are_gaussian_and_used():
    p = build_problem("hjb10d", _config(n_domain=4096, n_initial=1024))
    _, batch = p.data.get_batch()
    assert batch.domain_batch.shape == (4096, 11) and batch.initial_batch.shape == (1024, 10)
    assert batch.border_batch is None
    tau, x = batch.domain_batch[:, 0], batch.domain_batch[:, 1:]
    assert 0.0 <= float(tau.min()) and float(tau.max()) <= 1.0
    assert abs(float(x.mean())) < 0.02 and abs(float(x.std()) - 1.0) < 0.02


def test_scores_are_zero_for_the_exact_solution():
    scores = relative_errors(_Exact(), None, 2, 1.0)
    assert max(scores.values()) < 1e-12
    shifted = relative_errors(lambda z, p: 1.1 * hjb_exact(z), None, 2, 1.0)
    for k in ("relative_l1", "relative_l2", "relative_w11"):
        assert shifted[k] == pytest.approx(0.1)





def test_adversarial_training_lowers_the_error():
    problem = build_problem("hjb2d", _config(width=16))
    fitness = PINNObjectives.from_problem(problem)
    x0 = np.asarray(fitness.initial_vector())
    opt = create_optimizer("adam_adversarial", inner_steps=5, inner_step_size=0.2, learning_rate=5e-3)
    res = opt.minimize(fitness, x0, Budget(max_steps=400))
    before = relative_errors(problem.loss.u, fitness.params_from_vector(jnp.asarray(x0)), 2, 1.0)["relative_l2"]
    after = relative_errors(problem.loss.u, fitness.params_from_vector(jnp.asarray(res.best_theta)), 2, 1.0)["relative_l2"]
    assert after < 0.3 * before
    assert res.n_evals == 400 * 6 and len(res.history["total_loss"]) == 400


def test_adversarial_needs_a_problem_that_draws_points():
    fitness = PINNObjectives.from_problem(build_problem("burgers1d", _config()))
    with pytest.raises(ValueError, match="cannot draw"):
        create_optimizer("adam_adversarial").minimize(
            fitness, fitness.initial_vector(), Budget(max_steps=2)
        )
