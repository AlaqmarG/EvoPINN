"""Objective-space fronts and trajectories for MOO / population SOO runs."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from evopinn.metrics.pareto import nondominated_front

DEFAULT_TRAJECTORY_STRIDE = 10

OBJECTIVE_AXIS_LABELS = (
    r"$\mathcal{L}_{\mathrm{pde}}$",
    r"$\mathcal{L}_{\mathrm{ic}}$",
    r"$\mathcal{L}_{\mathrm{bc}}$",
)


def population_objectives(fitness: Any, population: jnp.ndarray | np.ndarray) -> np.ndarray:
    """Return ``(n_pop, 3)`` objective matrix for a population."""
    if not hasattr(fitness, "loss_vector"):
        raise TypeError("fitness must expose loss_vector for objective-space plots")
    eval_vec = jax.jit(jax.vmap(fitness.loss_vector))
    return np.asarray(eval_vec(jnp.asarray(population)), dtype=float)


def nondominated_population_objectives(
    fitness: Any, population: jnp.ndarray | np.ndarray
) -> np.ndarray:
    return nondominated_front(population_objectives(fitness, population))


def nondominated_from_objectives(F: np.ndarray) -> np.ndarray:
    F = np.asarray(F, dtype=float)
    if F.size == 0:
        return F.reshape(0, 3)
    if F.ndim == 1:
        F = F.reshape(1, -1)
    return nondominated_front(F)


def build_trajectory(
    fronts_per_step: list[np.ndarray],
    stride: int = DEFAULT_TRAJECTORY_STRIDE,
) -> tuple[list[np.ndarray], list[int]]:
    """Subsample per-step fronts every ``stride`` steps (always include the last step)."""
    if not fronts_per_step:
        return [], []
    stride = max(1, int(stride))
    indices = list(range(0, len(fronts_per_step), stride))
    if indices[-1] != len(fronts_per_step) - 1:
        indices.append(len(fronts_per_step) - 1)
    steps = [i + 1 for i in indices]
    return [fronts_per_step[i] for i in indices], steps


def objectives_from_loss_history(history: dict[str, list]) -> np.ndarray:
    """Stack per-step component losses into ``(n_steps, 3)`` objective matrix."""
    keys = ("dyn_loss", "initial_condition", "boundary_loss")
    if not all(history.get(k) for k in keys):
        return np.empty((0, 3), dtype=float)
    n = min(len(history[k]) for k in keys)
    return np.column_stack([np.asarray(history[k][:n], dtype=float) for k in keys])
