"""Per-step loss history of a run, and streaming each step to the logger."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np

LOSS_HISTORY_KEYS = ("dyn_loss", "initial_condition", "boundary_loss", "total_loss")

def empty_loss_history() -> dict[str, list]:
    return {k: [] for k in LOSS_HISTORY_KEYS}


def _soo_front_metrics_from_losses(
    budget: Any,
    payload: dict[str, float],
) -> dict[str, float]:
    """HV/NHV for a SOO iterate treated as a 1-point front ``(L_pde, L_ic, L_bc)``."""
    if "hypervolume" in payload or "normalized_hypervolume" in payload:
        return {}
    random_ref = getattr(budget, "mo_random_reference", None)
    if random_ref is None:
        return {}
    try:
        dyn = float(payload["dyn_loss"])
        ic = float(payload["initial_condition"])
        bc = float(payload["boundary_loss"])
    except (KeyError, TypeError, ValueError):
        return {}
    if not all(np.isfinite([dyn, ic, bc])):
        return {}
    from src.metrics.pareto import mo_front_metrics

    return mo_front_metrics(np.asarray([[dyn, ic, bc]], dtype=float), random_ref)


def append_terms_to_history(history: dict[str, list], terms: dict[str, float]) -> None:
    """Append one step of component losses (best individual / current iterate)."""
    dyn = float(terms["dyn_loss"])
    ic = float(terms["initial_condition"])
    bc = float(terms["boundary_loss"])
    total = terms.get("total_loss")
    if total is None:
        total = terms.get("total")
    if total is None:
        total = dyn + ic + bc
    history["dyn_loss"].append(dyn)
    history["initial_condition"].append(ic)
    history["boundary_loss"].append(bc)
    history["total_loss"].append(float(total))


def append_objectives_to_history(history: dict[str, list], objectives: np.ndarray) -> None:
    """Append MOO objective vector ``(L_pde, L_ic, L_bc)`` as loss history."""
    obj = np.asarray(objectives, dtype=float).reshape(-1)
    append_terms_to_history(
        history,
        {
            "dyn_loss": float(obj[0]),
            "initial_condition": float(obj[1]),
            "boundary_loss": float(obj[2]),
            "total_loss": float(np.sum(obj)),
        },
    )


def emit_history(budget: Any, history: dict[str, list]) -> None:
    """Emit every row in ``history`` through ``budget.step_callback`` (jinns NGD/ssBFGS post-solve)."""
    cb = getattr(budget, "step_callback", None)
    if cb is None or not history.get("total_loss"):
        return
    n = len(history["total_loss"])
    for step in range(1, n + 1):
        if not log_step_due(budget, step):
            continue
        payload = {
            k: float(history[k][step - 1])
            for k in LOSS_HISTORY_KEYS
            if history.get(k) and len(history[k]) >= step
        }
        if payload:
            payload.update(_soo_front_metrics_from_losses(budget, payload))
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
    if cb is None or not history.get("total_loss"):
        return
    row = len(history["total_loss"])
    step = row + step_offset
    if not log_step_due(budget, step):
        return
    payload = {
        k: float(history[k][-1])
        for k in LOSS_HISTORY_KEYS
        if history.get(k) and len(history[k]) >= row
    }
    if extra_metrics:
        payload.update({k: float(v) for k, v in extra_metrics.items()})
    if payload:
        payload.update(_soo_front_metrics_from_losses(budget, payload))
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
                "dyn_loss": float("nan"),
                "initial_condition": float("nan"),
                "boundary_loss": float("nan"),
                "total_loss": float(fit[best_idx]),
            },
        )
