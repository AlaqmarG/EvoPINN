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

A ``soo`` run returns the best network it evaluated, as the BP-free methods do: a gradient
run can end on a loss spike, and its last iterate would then depend on the step count. The
last iterate is kept in ``extras`` (``final_theta``, ``final_fitness``).

If ``fitness.sampling`` changes the interior points (``problem.sampling``), each step is
taken on its own points. Losses of different steps are then not comparable, so a ``soo``
run returns the last network, scored on the starting points, as the distribution ES do.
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
from src.sampling.follow import point_follower
from src.train.history import (
    append_objectives_to_history,
    emit_training_step,
    empty_loss_history,
    log_step_due,
    moo_step_metrics,
    objective_keys_of,
)


def _match_rows(F: np.ndarray, front: np.ndarray) -> np.ndarray:
    """Row index in ``F`` of each point of ``front``."""
    idx = []
    for p in front:
        hits = np.where(np.all(np.isclose(F, p, rtol=1e-9, atol=1e-12), axis=1))[0]
        idx.append(int(hits[0]))
    return np.asarray(idx, dtype=int)


def _linesearch_trials(state: Any) -> jnp.ndarray:
    """Trials of the last line search, from the (nested) Optax state."""
    found = optax.tree_utils.tree_get_all_with_path(state, "num_linesearch_steps")
    if len(found) != 1:
        raise RuntimeError(f"expected one line-search state, found {len(found)}")
    return found[0][1]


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
    count_linesearch: bool = False,
    step_offset: int = 0,
    eval_offset: int = 0,
) -> RunResult:
    """Train the PINN with an Optax optimizer on weighted sums of its loss terms.

    ``fitness.loss_vector(theta)`` must return the objective vector on a fixed batch.
    Each member takes one optimizer step per training step; ``n_evals`` counts
    ``members * steps`` gradient evaluations. Line-search trials are added to it, and
    listed per step in ``extras["linesearch_trials"]``, only with ``count_linesearch``.

    ``step_offset`` and ``eval_offset`` are the steps and evaluations of an earlier phase of
    the same run. They shift the logged steps and the front snapshots, not the result.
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
    tx = make_transform()
    fixed_batch = getattr(fitness, "batch", None)
    follow = point_follower(fitness, getattr(fitness, "sampling", None), seed)
    if follow is not None and (moo or uses_linesearch):
        raise ValueError(f"{name}: only SOO runs without a line search can follow new points")

    def loss_vector(t, batch=None):
        return fitness.loss_vector(t) if batch is None else fitness.loss_vector(t, batch)

    def member_step(theta, state, w, batch):
        def scalarized(t):
            return jnp.dot(w, loss_vector(t, batch))

        def value_and_aux(t):
            objs = loss_vector(t, batch)
            return jnp.dot(w, objs), objs

        (value, objs), grad = jax.value_and_grad(value_and_aux, has_aux=True)(theta)
        if uses_linesearch:
            # L-BFGS already takes extra arguments, so this returns it unchanged.
            updates, state = optax.with_extra_args_support(tx).update(
                grad, state, theta, value=value, grad=grad, value_fn=scalarized
            )
        else:
            updates, state = tx.update(grad, state, theta)
        trials = _linesearch_trials(state) if count_linesearch else None
        return optax.apply_updates(theta, updates), state, objs, trials

    step = jax.jit(jax.vmap(member_step, in_axes=(0, 0, 0, None)))
    objectives_of = jax.jit(jax.vmap(loss_vector))

    thetas = jnp.tile(jnp.asarray(x0, dtype=float)[None, :], (n_members, 1))
    states = jax.vmap(tx.init)(thetas)
    w_arr = jnp.asarray(weights, dtype=float)

    history = empty_loss_history(objective_keys_of(fitness))
    trials: list[int] = []  # line-search trials of each step, all members together
    best_theta, best_total = thetas[0], np.inf  # best network of a ``soo`` run
    t0 = time.perf_counter()

    probe = None if moo else budget.probe
    if probe is not None and step_offset == 0:
        probe(0, thetas[0])
    n_done = 0
    for t in range(n_steps):
        # ``objs`` are the members' objectives at the parameters before this update.
        thetas_before = thetas
        if follow is not None:
            follow(t, thetas[0])
        thetas, states, objs, step_trials = step(
            thetas, states, w_arr, None if follow is None else fitness.batch
        )
        n_done = t + 1
        if probe is not None:
            probe(t + 1 + step_offset, thetas[0])
        F_step = np.asarray(objs, dtype=float)
        if front_snapshot_due(budget, t + step_offset):
            record_front_snapshot(
                budget,
                step=t + step_offset,
                evals=eval_offset + n_members * t + sum(trials),
                F=F_step,
                params=np.asarray(thetas_before),
            )
        if step_trials is not None:
            trials.append(int(np.asarray(step_trials).sum()))
        if not moo and follow is None and F_step[0].sum() < best_total:  # NaN is never better
            best_theta, best_total = thetas_before[0], F_step[0].sum()
        best = F_step[pick_min_total(F_step)]
        append_objectives_to_history(history, best)
        if log_step_due(budget, len(history["total_loss"]) + step_offset):
            extra = moo_step_metrics(budget, F_step) if moo else None
            emit_training_step(budget, history, extra_metrics=extra, step_offset=step_offset)
        if budget.time_is_up(t0):
            break

    if follow is not None:
        fitness.batch = fixed_batch
    # Objectives at the final parameters.
    F = np.asarray(objectives_of(thetas), dtype=float)
    thetas_np = np.asarray(thetas)
    n_evals = int(n_members * n_done + sum(trials))
    trial_extras = {"linesearch_trials": trials} if count_linesearch else {}
    wall = time.perf_counter() - t0

    if not moo:
        # The best iterate, unless the last one (not seen by the loop) is at least as good.
        best_objs = F[0]
        if F[0].sum() <= best_total or not np.isfinite(best_total):
            best_theta = thetas[0]
        else:
            best_objs = np.asarray(objectives_of(best_theta[None, :]), dtype=float)[0]
        return RunResult(
            best_theta=np.asarray(best_theta),
            best_fitness=np.asarray(best_objs.sum()),
            history=history,
            n_evals=n_evals,
            wall_time_s=wall,
            optimizer_name=name,
            mode="soo",
            extras={
                "best_objectives": best_objs,
                "final_theta": thetas_np[0],
                "final_fitness": float(F[0].sum()),
                "steps": n_done,
                **trial_extras,
            },
        )

    pareto_F = nondominated_front(F)
    pareto_params = thetas_np[_match_rows(F, pareto_F)]
    best_idx = pick_min_total(pareto_F)

    return RunResult(
        best_theta=np.asarray(pareto_params[best_idx]),
        best_fitness=np.asarray(pareto_F[best_idx]),
        history=history,
        n_evals=n_evals,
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
            **trial_extras,
        },
    )
