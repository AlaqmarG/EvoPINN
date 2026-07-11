"""Residual diagnostics on frozen PINA collocation batches."""

from __future__ import annotations

from typing import Any


def residual_on_grid(problem: Any, params: Any = None) -> dict[str, float]:
    """Evaluate loss terms on the frozen training batch."""
    _ = params
    terms = problem.evaluate_terms()
    return {
        "total": float(terms["total"]),
        "dyn_loss": float(terms["dyn_loss"]),
        "initial_condition": float(terms["initial_condition"]),
        "boundary_loss": float(terms["boundary_loss"]),
    }
