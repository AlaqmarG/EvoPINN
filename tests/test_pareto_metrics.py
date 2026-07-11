"""Tests for Pareto quality indicators."""

from __future__ import annotations

import numpy as np

from evopinn.metrics.pareto import (
    build_reference_front,
    hypervolume_nd,
    inverted_generational_distance,
    nadir_point,
    normalize_objectives_by_nadir,
    normalized_hypervolume,
    mo_front_metrics,
    pick_min_total,
    spacing_metric,
)


def test_pick_min_total():
    F = np.array([[1.0, 5.0, 5.0], [5.0, 1.0, 5.0], [2.0, 2.0, 2.0]])
    idx = pick_min_total(F)
    assert idx == 2


def test_reference_front_and_igd():
    f1 = np.array([[1.0, 2.0, 3.0], [2.0, 1.0, 4.0]])
    f2 = np.array([[1.5, 1.5, 3.5]])
    ref = build_reference_front([f1, f2])
    assert ref.shape[0] >= 2
    igd = inverted_generational_distance(f2, ref)
    assert igd >= 0.0
    hv = hypervolume_nd(f1, ref_point=np.array([3.0, 3.0, 5.0]))
    assert hv > 0.0
    sp = spacing_metric(f1)
    assert sp >= 0.0


def test_normalized_hypervolume_uses_nadir_and_unit_reference():
    front = np.array([[1.0, 2.0, 3.0], [2.0, 1.0, 4.0]])
    random_ref = np.array([[3.0, 3.0, 5.0], [2.5, 3.5, 4.5]])
    nhv = normalized_hypervolume(front, random_ref)
    nadir = nadir_point(random_ref)
    front_norm = normalize_objectives_by_nadir(front, nadir)
    ref_point = np.ones(3)
    assert nhv == hypervolume_nd(front_norm, ref_point=ref_point)
    assert nhv > 0.0


def test_mo_front_metrics_matches_end_of_run_helpers():
    front = np.array([[1.0, 2.0, 3.0], [2.0, 1.0, 4.0]])
    random_ref = np.array([[3.0, 3.0, 5.0], [2.5, 3.5, 4.5]])
    out = mo_front_metrics(front, random_ref)
    assert out["pareto_size"] == 2.0
    assert out["hypervolume"] > 0.0
    assert out["normalized_hypervolume"] > 0.0
    assert out["spacing"] >= 0.0


def test_mo_front_metrics_works_for_soo_single_point():
    front = np.array([[1.0, 2.0, 3.0]])
    random_ref = np.array([[3.0, 3.0, 5.0], [2.5, 3.5, 4.5]])
    out = mo_front_metrics(front, random_ref)
    assert out["pareto_size"] == 1.0
    assert out["hypervolume"] > 0.0
    assert out["normalized_hypervolume"] > 0.0
