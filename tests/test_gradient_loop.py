"""A gradient run returns the best network it saw, not the last one."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

jax.config.update("jax_enable_x64", True)

from src.optimizers.base import Budget
from src.optimizers.bp._loop import run_weighted_gd


def test_soo_gradient_run_returns_the_best_iterate():
    """Plain gradient descent that diverges: the best point is an early one."""

    class Parabola:
        def n_objectives(self):
            return 3

        def loss_vector(self, x):
            # The minimum is passed on the way, then the steps blow up along x[1].
            return jnp.stack([x[0] ** 2, 10.0 * x[1] ** 2, jnp.zeros(())])

    fit, x0 = Parabola(), np.array([1.0, 1e-3])
    result = run_weighted_gd(
        name="sgd",
        fitness=fit,
        x0=x0,
        budget=Budget(max_steps=40),
        make_transform=lambda: optax.sgd(0.12),
    )
    history = result.history["total_loss"]
    assert result.extras["final_fitness"] > 1.5 * min(history)
    assert float(result.best_fitness) == pytest.approx(min(history), rel=1e-12)
    assert float(fit.loss_vector(jnp.asarray(result.best_theta)).sum()) == pytest.approx(
        min(history), rel=1e-12
    )
    assert result.extras["best_objectives"].sum() == pytest.approx(min(history), rel=1e-12)


def test_soo_gradient_run_returns_the_start_when_the_loss_turns_nan():
    class Cliff:
        def n_objectives(self):
            return 3

        def loss_vector(self, x):
            return jnp.stack([jnp.sum(jnp.sqrt(x)), jnp.zeros(()), jnp.zeros(())])

    result = run_weighted_gd(
        name="sgd",
        fitness=Cliff(),
        x0=np.array([0.01]),
        budget=Budget(max_steps=5),
        make_transform=lambda: optax.sgd(1.0),
    )
    assert np.isnan(result.extras["final_fitness"])
    assert float(result.best_fitness) == pytest.approx(0.1)
    np.testing.assert_array_equal(result.best_theta, [0.01])
