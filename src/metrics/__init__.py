"""Evaluation metrics for trained PINNs."""

from __future__ import annotations

from .pareto import (
    build_reference_front,
    hypervolume_2d_approx,
    hypervolume_nd,
    hypervolume_ref_point,
    inverted_generational_distance,
    mo_front_metrics,
    nadir_point,
    normalize_objectives_by_nadir,
    normalized_hypervolume,
    pick_compromise,
    pick_knee_point,
    pick_min_total,
    relative_hypervolume,
    sample_random_network_objectives,
    spacing_metric,
)
from .residual import residual_on_grid
from .solution_error import relative_l2_error

__all__ = [
    "build_reference_front",
    "hypervolume_2d_approx",
    "hypervolume_nd",
    "hypervolume_ref_point",
    "inverted_generational_distance",
    "mo_front_metrics",
    "nadir_point",
    "normalize_objectives_by_nadir",
    "normalized_hypervolume",
    "pick_compromise",
    "pick_knee_point",
    "pick_min_total",
    "relative_hypervolume",
    "relative_l2_error",
    "residual_on_grid",
    "sample_random_network_objectives",
    "spacing_metric",
]
