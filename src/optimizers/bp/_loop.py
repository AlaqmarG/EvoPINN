"""Weighted-sum gradient descent shared by SOO/BP and MOO/BP (JAX).

One loop serves both modes, so SOO and MOO runs of the same optimizer differ only
in the networks trained and their loss weights:

- ``soo``: one network minimizing the unweighted sum ``L_pde + L_ic + L_bc``
  for ``max_steps`` steps.
- ``moo``: ``population_size`` networks from the same ``x0``; member ``k``
  minimizes its own scalarization ``w_k @ (L_pde, L_ic, L_bc)`` for ``max_steps``
  steps. The members' final objectives are the population; the runner scores its
  Pareto archive.

All members are updated in one ``jax.vmap``-ed, jit-compiled step.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax

from src.metrics.front_history import front_snapshot_due, record_front_snapshot
from src.metrics.pareto import nondominated_front, pick_min_total
from src.optimizers.base import Budget, RunResult
from src.optimizers.bp.weights import sample_scalar_weights
from src.train.history import (
    emit_training_step,
    empty_loss_history,
    log_step_due,
    moo_step_metrics,
)


def _match_rows(F: np.ndarray, front: np.ndarray) -> np.ndarray:
    """Row index in ``F`` of each point of ``front``."""
    idx = []
    for p in front:
        hits = np.where(np.all(np.isclose(F, p, rtol=1e-9, atol=1e-12), axis=1))[0]
        idx.append(int(hits[0]))
    return np.asarray(idx, dtype=int)


def run_weighted_gd(
    *,
    name: str,
    fitness: Any,
    x0: np.ndarray,
    budget: Budget,
    make_transform: Callable[[], optax.GradientTransformation],
    mode: str = "soo",
    seed: int = 0,
    uses_linesearch: bool = False,
) -> RunResult:
    """Train the PINN with an Optax optimizer on weighted sums of its loss terms.

    ``fitness.loss_vector(theta)`` must return the objective vector on a fixed batch.
    Each member takes one optimizer step per training step; ``n_evals`` counts
    ``members * steps`` gradient evaluations (L-BFGS line-search evaluations are not
    counted separately).
    """
    if mode not in ("soo", "moo"):
        raise ValueError(f"mode must be 'soo' or 'moo', got {mode!r}")
    moo = mode == "moo"
    n_obj = int(fitness.n_objectives())
    n_steps = int(budget.resolved_steps())
    if moo:
        n_members = int(budget.population_size)
        weights = sample_scalar_weights(n_members, n_obj, seed)
    else:
        n_members = 1
        weights = np.ones((1, n_obj), dtype=np.float64)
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
    t0 = time.perf_counter()

    n_done = 0
    for t in range(n_steps):
        # ``objs`` are the members' objectives at the parameters before this update.
        thetas_before = thetas
        thetas, states, objs = step(thetas, states, w_arr)
        n_done = t + 1
        F_step = np.asarray(objs, dtype=float)
        if front_snapshot_due(budget, t):
            record_front_snapshot(
                budget, step=t, evals=n_members * t, F=F_step, params=np.asarray(thetas_before)
            )
        best = F_step[pick_min_total(F_step)]
        history["dyn_loss"].append(float(best[0]))
        history["initial_condition"].append(float(best[1]))
        history["boundary_loss"].append(float(best[2]))
        history["total_loss"].append(float(best.sum()))
        if log_step_due(budget, len(history["total_loss"])):
            extra = moo_step_metrics(budget, F_step) if moo else None
            emit_training_step(budget, history, extra_metrics=extra)
        if budget.time_is_up(t0):
            break

    # Objectives at the final parameters.
    F = np.asarray(objectives_of(thetas), dtype=float)
    thetas_np = np.asarray(thetas)
    wall = time.perf_counter() - t0

    if not moo:
        return RunResult(
            best_theta=thetas_np[0],
            best_fitness=np.asarray(F[0].sum()),
            history=history,
            n_evals=int(n_done),
            wall_time_s=wall,
            optimizer_name=name,
            mode="soo",
            extras={"final_objectives": F[0], "steps": n_done},
        )

    pareto_F = nondominated_front(F)
    pareto_params = thetas_np[_match_rows(F, pareto_F)]
    best_idx = pick_min_total(pareto_F)

    return RunResult(
        best_theta=np.asarray(pareto_params[best_idx]),
        best_fitness=np.asarray(pareto_F[best_idx]),
        history=history,
        n_evals=int(n_members * n_done),
        wall_time_s=wall,
        optimizer_name=name,
        mode="moo",
        extras={
            "pareto_params": pareto_params,
            "pareto_F": pareto_F,
            "population_F": F,
            "population_params": thetas_np,
            "population_size": n_members,
            "steps": n_done,
            "scalar_weights": weights,
        },
    )
