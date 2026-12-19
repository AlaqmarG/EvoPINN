"""Adam on adversarially moved points: the L-infinity training of Wang et al. 2022.

Algorithm 1 of "Is L2 Physics-Informed Loss Always Suitable for Training Physics-Informed
Neural Network?". Every step draws new points, moves them ``inner_steps`` times by
``inner_step_size`` in the sign direction that raises their squared residual, and then takes
one Adam step on the mean squared residual at the moved points. The learning rate falls
linearly to 0. Their defaults: 100 interior and 100 terminal points, 20 steps of 0.05, 7e-4.

The points change at every step, so losses of different steps are not comparable and the last
weights are returned, as in the paper (the other methods return the best ones).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from src.optimizers.base import Budget, RunResult
from src.train.history import (
    append_objectives_to_history,
    emit_training_step,
    empty_loss_history,
    log_step_due,
)

# Terms it can score on the points it draws: interior points and initial (or terminal) ones.
RESAMPLED_TERMS = ("dyn_loss", "initial_condition")


@dataclass
class AdversarialAdamOptimizer:
    """Min-max training with Adam outside and signed gradient ascent on the points inside."""

    name: str = "adam_adversarial"
    learning_rate: float = 7e-4
    inner_steps: int = 20
    inner_step_size: float = 0.05
    n_domain: int = 100
    n_initial: int = 100
    mode: str = "soo"
    seed: int = 0
    verbose: bool = False

    def minimize(self, fitness: Any, x0: np.ndarray, budget: Budget) -> RunResult:
        problem = fitness.problem
        if problem.sample_points is None:
            raise ValueError(f"{self.name}: {problem.name} cannot draw new points")
        if int(self.inner_steps) < 1:
            raise ValueError("inner_steps must be at least 1")
        objectives = problem.objectives
        other = [o.key for o in objectives if o.term not in RESAMPLED_TERMS]
        if other:
            raise ValueError(
                f"{self.name}: it moves interior and initial points only, so it cannot "
                f"train {problem.name}'s objectives {other}"
            )
        tmax = float(problem.domain["tmax"])
        n_steps = budget.resolved_steps()
        tx = optax.adam(optax.linear_schedule(float(self.learning_rate), 0.0, n_steps))

        def terms(theta, points):
            """Mean squared residual of each objective (PDE, initial or terminal condition)."""
            batch = eqx.tree_at(
                lambda b: (b.domain_batch, b.initial_batch), fitness.batch, points
            )
            r = problem.loss.evaluate_per_sample(fitness.params_from_vector(theta), batch)
            return jnp.stack(
                [
                    sum(jnp.mean(jnp.sum(a**2, axis=-1)) for a in jax.tree.leaves(term))
                    for term in (getattr(r, o.term) for o in objectives)
                ]
            )

        def harder(theta, points):
            def ascend(_, pts):
                g_dom, g_ini = jax.grad(lambda p: terms(theta, p).sum())(pts)
                dom = pts[0] + self.inner_step_size * jnp.sign(g_dom)
                # x is free; only time has limits.
                dom = dom.at[:, 0].set(jnp.clip(dom[:, 0], 0.0, tmax))
                return dom, pts[1] + self.inner_step_size * jnp.sign(g_ini)

            return jax.lax.fori_loop(0, int(self.inner_steps), ascend, points)

        @jax.jit
        def step(theta, state, key):
            key, sub = jax.random.split(key)
            drawn = problem.sample_points(sub, int(self.n_domain), int(self.n_initial))
            points = jax.lax.stop_gradient(harder(theta, drawn))
            grad, losses = jax.grad(
                lambda t: (lambda v: (v.sum(), v))(terms(t, points)), has_aux=True
            )(theta)
            updates, state = tx.update(grad, state, theta)
            return optax.apply_updates(theta, updates), state, key, losses

        theta = jnp.asarray(x0, dtype=jnp.float64)
        state, key = tx.init(theta), jax.random.PRNGKey(int(self.seed))
        history = empty_loss_history(tuple(o.key for o in objectives))
        t0 = time.perf_counter()
        n_done = 0
        for _ in range(n_steps):
            theta, state, key, losses = step(theta, state, key)
            n_done += 1
            append_objectives_to_history(history, np.asarray(losses, dtype=float))
            if log_step_due(budget, n_done):
                emit_training_step(budget, history)
            if budget.time_is_up(t0):
                break

        theta = np.asarray(theta)
        # Reported on the fixed training points, with the same loss as the other methods.
        objectives = np.asarray(jax.jit(fitness.loss_vector)(jnp.asarray(theta)), dtype=float)
        n_evals = n_done * (int(self.inner_steps) + 1)  # on few points, not the fixed set
        return RunResult(
            best_theta=theta,
            best_fitness=float(objectives.sum()),
            history=history,
            n_evals=n_evals,
            wall_time_s=time.perf_counter() - t0,
            optimizer_name=self.name,
            mode="soo",
            extras={
                "best_objectives": objectives,
                "final_theta": theta,
                "final_fitness": float(objectives.sum()),
                "steps": n_done,
                "n_loss_evals": n_evals,
                "points_per_eval": int(self.n_domain) + int(self.n_initial),
            },
        )
