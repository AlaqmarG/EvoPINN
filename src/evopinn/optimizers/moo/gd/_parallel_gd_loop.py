"""Parallel weighted-sum gradient descent for MOO (JAX).

``population_size`` networks start from the same initial parameters ``x0``. Member
``k`` minimizes its own scalarization ``w_k @ (L_pde, L_ic, L_bc)`` with an Optax
optimizer; all members are updated in one ``jax.vmap``-ed, jit-compiled step. The
final non-dominated set of the members' objective vectors is the returned front.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax

from evopinn.metrics.pareto import mo_front_metrics, nondominated_front, pick_min_total
from evopinn.optimizers.base import Budget, RunResult
from evopinn.optimizers.moo.gd.weights import sample_scalar_weights
from evopinn.viz.loss_history import emit_training_step, empty_loss_history
from evopinn.viz.objective_space import DEFAULT_TRAJECTORY_STRIDE, build_trajectory


def _match_rows(F: np.ndarray, front: np.ndarray) -> np.ndarray:
    """Row index in ``F`` of each point of ``front``."""
    idx = []
    for p in front:
        hits = np.where(np.all(np.isclose(F, p, rtol=1e-9, atol=1e-12), axis=1))[0]
        idx.append(int(hits[0]))
    return np.asarray(idx, dtype=int)


def run_parallel_weighted_gd(
    *,
    name: str,
    fitness: Any,
    x0: np.ndarray,
    budget: Budget,
    make_transform: Callable[[], optax.GradientTransformation],
    seed: int = 0,
    uses_linesearch: bool = False,
) -> RunResult:
    """Train ``budget.population_size`` scalarized copies of the PINN for ``max_steps`` steps.

    ``fitness.loss_vector(theta)`` must return the objective vector on a fixed batch.
    Each member takes one optimizer step per training step, so the budget is
    ``population_size * steps`` gradient evaluations (L-BFGS line-search evaluations
    are not counted separately).
    """
    n_members = int(budget.population_size)
    n_steps = int(budget.resolved_steps())
    n_obj = int(fitness.n_objectives())
    weights = sample_scalar_weights(n_members, n_obj, seed)
    loss_vector = fitness.loss_vector
    tx = make_transform()

    def member_step(theta, state, w):
        def scalarized(t):
            return jnp.dot(w, loss_vector(t))

        def value_and_aux(t):
            objs = loss_vector(t)
            return jnp.dot(w, objs), objs

        (value, objs), grad = jax.value_and_grad(value_and_aux, has_aux=True)(theta)
        if uses_linesearch:
            updates, state = tx.update(
                grad, state, theta, value=value, grad=grad, value_fn=scalarized
            )
        else:
            updates, state = tx.update(grad, state, theta)
        return optax.apply_updates(theta, updates), state, objs

    step = jax.jit(jax.vmap(member_step))
    objectives_of = jax.jit(jax.vmap(loss_vector))

    thetas = jnp.tile(jnp.asarray(x0, dtype=jnp.float64)[None, :], (n_members, 1))
    states = jax.vmap(tx.init)(thetas)
    w_arr = jnp.asarray(weights, dtype=jnp.float64)

    history = empty_loss_history()
    fronts_per_step: list[np.ndarray] = []
    random_ref = getattr(budget, "mo_random_reference", None)
    t0 = time.perf_counter()

    for _ in range(n_steps):
        # ``objs`` are the members' objectives at the parameters before this update.
        thetas, states, objs = step(thetas, states, w_arr)
        F_step = np.asarray(objs, dtype=float)
        front = nondominated_front(F_step)
        fronts_per_step.append(front)
        best = F_step[pick_min_total(F_step)]
        history["dyn_loss"].append(float(best[0]))
        history["initial_condition"].append(float(best[1]))
        history["boundary_loss"].append(float(best[2]))
        history["total_loss"].append(float(best.sum()))
        extra = mo_front_metrics(front, random_ref) if random_ref is not None and front.size else None
        emit_training_step(budget, history, extra_metrics=extra)

    # Objectives at the final parameters.
    F = np.asarray(objectives_of(thetas), dtype=float)
    thetas_np = np.asarray(thetas)
    pareto_F = nondominated_front(F)
    pareto_X = thetas_np[_match_rows(F, pareto_F)]
    best_idx = pick_min_total(pareto_F)
    trajectory, step_indices = build_trajectory(fronts_per_step, stride=DEFAULT_TRAJECTORY_STRIDE)
    wall = time.perf_counter() - t0

    return RunResult(
        best_theta=np.asarray(pareto_X[best_idx]),
        best_fitness=np.asarray(pareto_F[best_idx]),
        history=history,
        n_evals=int(n_members * max(n_steps, 1)),
        wall_time_s=wall,
        optimizer_name=name,
        mode="moo",
        extras={
            "pareto_X": pareto_X,
            "pareto_F": pareto_F,
            "population_F": F,
            "population_size": n_members,
            "steps": n_steps,
            "scalar_weights": weights,
            "objective_trajectory": trajectory,
            "objective_trajectory_steps": step_indices,
        },
    )
