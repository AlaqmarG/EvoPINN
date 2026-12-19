"""Per-step loss history of a run, and streaming each step to the logger."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike

TOTAL_KEY = "total_loss"


def empty_loss_history(objective_keys: Sequence[str]) -> dict[str, list]:
    """Empty history: one list per objective (in order), then the total."""
    keys = tuple(objective_keys)
    if TOTAL_KEY in keys:
        raise ValueError(f"{TOTAL_KEY!r} is not an objective: {keys}")
    return {**{k: [] for k in keys}, TOTAL_KEY: []}


def objective_keys_of(fitness: Any) -> tuple[str, ...]:
    """Objectives a fitness records: its problem's (``objective_names``), else ``f0, f1,
    ...`` for a plain vector function with ``n_objectives()``, else none (total only)."""
    names = getattr(fitness, "objective_names", None)
    if names:
        return tuple(names)
    if callable(getattr(fitness, "n_objectives", None)):
        return tuple(f"f{i}" for i in range(int(fitness.n_objectives())))
    return ()


def history_objective_keys(history: dict[str, list]) -> list[str]:
    """The objectives a history records, in order (every key but the total)."""
    return [k for k in history if k != TOTAL_KEY]


def _soo_front_metrics_from_losses(
    budget: Any,
    payload: dict[str, float],
    objective_keys: Sequence[str],
) -> dict[str, float]:
    """HV/NHV for a SOO iterate treated as a 1-point front of its objectives."""
    if "hypervolume" in payload or "normalized_hypervolume" in payload:
        return {}
    random_ref = getattr(budget, "mo_random_reference", None)
    if random_ref is None:
        return {}
    try:
        f = [float(payload[k]) for k in objective_keys]
    except (KeyError, TypeError, ValueError):
        return {}
    if not f or not all(np.isfinite(f)):
        return {}
    from src.metrics.pareto import mo_front_metrics

    return mo_front_metrics(np.asarray([f], dtype=float), random_ref)


def append_terms_to_history(history: dict[str, list], terms: dict[str, float]) -> None:
    """Append one step of component losses (best individual / current iterate).

    ``terms`` holds every objective of the history; the total is ``terms["total_loss"]``
    (or ``terms["total"]``), else their sum.
    """
    keys = history_objective_keys(history)
    values = [float(terms[k]) for k in keys]
    total = terms.get(TOTAL_KEY)
    if total is None:
        total = terms.get("total")
    if total is None:
        total = sum(values)
    for k, v in zip(keys, values):
        history[k].append(v)
    history[TOTAL_KEY].append(float(total))


def append_objectives_to_history(history: dict[str, list], objectives: ArrayLike) -> None:
    """Append one objective vector, ordered as the history's objectives."""
    obj = np.asarray(objectives, dtype=float).reshape(-1)
    keys = history_objective_keys(history)
    if obj.size != len(keys):
        raise ValueError(f"{obj.size} objective values for {len(keys)} objectives {keys}")
    append_terms_to_history(
        history, {**dict(zip(keys, obj.tolist())), TOTAL_KEY: float(np.sum(obj))}
    )


def emit_history(budget: Any, history: dict[str, list]) -> None:
    """Emit every row in ``history`` through ``budget.step_callback`` (jinns NGD/ssBFGS post-solve)."""
    cb = getattr(budget, "step_callback", None)
    if cb is None or not history.get(TOTAL_KEY):
        return
    n = len(history[TOTAL_KEY])
    keys = history_objective_keys(history)
    for step in range(1, n + 1):
        if not log_step_due(budget, step):
            continue
        payload = {
            k: float(history[k][step - 1])
            for k in (*keys, TOTAL_KEY)
            if history.get(k) and len(history[k]) >= step
        }
        if payload:
            payload.update(_soo_front_metrics_from_losses(budget, payload, keys))
            cb(step, payload)


def moo_step_metrics(budget: Any, F: np.ndarray) -> dict[str, float] | None:
    """Front metrics (NHV, ...) of the Pareto archive of population objectives ``F``."""
    random_ref = getattr(budget, "mo_random_reference", None)
    F = np.asarray(F, dtype=float)
    if random_ref is None or F.size == 0:
        return None
    from src.metrics.archive import hv_archive_mask
    from src.metrics.pareto import mo_front_metrics, nadir_point

    F = F.reshape(len(F), -1)
    size = budget.resolved_archive_size() if hasattr(budget, "resolved_archive_size") else len(F)
    mask = hv_archive_mask(F, nadir_point(random_ref), size)
    return mo_front_metrics(F[mask], random_ref)


def log_step_due(budget: Any, step: int) -> bool:
    """Whether 1-based history row ``step`` is logged: the first, then every
    ``budget.resolved_log_every()`` steps (per-step metrics are not needed at all
    64,000 steps)."""
    if getattr(budget, "step_callback", None) is None:
        return False
    every = budget.resolved_log_every() if hasattr(budget, "resolved_log_every") else 1
    return int(step) == 1 or int(step) % every == 0


def emit_training_step(
    budget: Any,
    history: dict[str, list],
    *,
    extra_metrics: dict[str, float] | None = None,
    step_offset: int = 0,
) -> None:
    """Invoke ``budget.step_callback`` with the latest history row (1-based step index),
    on logged steps only (``log_step_due``). ``step_offset`` counts the steps done before
    this history started (a run made of two phases)."""
    cb = getattr(budget, "step_callback", None)
    if cb is None or not history.get(TOTAL_KEY):
        return
    row = len(history[TOTAL_KEY])
    step = row + step_offset
    if not log_step_due(budget, step):
        return
    keys = history_objective_keys(history)
    payload = {
        k: float(history[k][-1])
        for k in (*keys, TOTAL_KEY)
        if history.get(k) and len(history[k]) >= row
    }
    if extra_metrics:
        payload.update({k: float(v) for k, v in extra_metrics.items()})
    if payload:
        payload.update(_soo_front_metrics_from_losses(budget, payload, keys))
        cb(step, payload)


def record_best_in_population(
    history: dict[str, list],
    fitness: Any,
    population: jnp.ndarray | np.ndarray,
    fitness_vals: jnp.ndarray | np.ndarray,
) -> None:
    """Track component losses of the best-scoring member in a population."""
    fit = np.asarray(fitness_vals, dtype=float).reshape(-1)
    pop = np.asarray(population)
    best_idx = int(np.argmin(fit))
    theta = pop[best_idx]
    if hasattr(fitness, "loss_vector"):
        from src.objectives import member_objectives

        append_objectives_to_history(history, member_objectives(fitness, theta))
    else:
        append_terms_to_history(
            history,
            {
                **{k: float("nan") for k in history_objective_keys(history)},
                TOTAL_KEY: float(fit[best_idx]),
            },
        )
