"""Pareto archive by hypervolume contribution."""

from __future__ import annotations

import numpy as np

from src.metrics.archive import hv_archive_mask, hv_contributions
from src.metrics.pareto import hypervolume_nd, nondominated_mask

NADIR = np.array([2.0, 4.0, 8.0])


def _front(n, seed=0):
    rng = np.random.default_rng(seed)
    P = rng.dirichlet([1, 1, 1], size=4 * n)
    P = P[nondominated_mask(P)][:n]
    return P * NADIR  # in the box F / nadir <= 1


def test_small_front_keeps_all_nondominated_members():
    F = np.vstack([_front(5), [[3.0, 5.0, 9.0]]])  # last row is dominated
    mask = hv_archive_mask(F, NADIR, 9)
    assert mask[:5].all() and not mask[5]


def test_archive_has_size_members_and_drops_least_contributors():
    F = _front(40)
    mask = hv_archive_mask(F, NADIR, 9)
    assert mask.sum() == 9
    # Greedy removal gives a larger HV than keeping the 9 best single contributors.
    P = F / NADIR
    top = np.argsort(-hv_contributions(P, np.ones(3)))[:9]
    hv = lambda idx: hypervolume_nd(P[idx], ref_point=np.ones(3))
    assert hv(np.flatnonzero(mask)) >= hv(top) - 1e-12


def test_members_outside_the_box_go_first_and_ties_are_deterministic():
    inside = _front(9)
    outside = np.array([[0.01, 0.01, 9.0], [0.02, 9.0, 0.02], [5.0, 0.03, 0.03]])  # beyond nadir
    F = np.vstack([inside, outside])
    mask = hv_archive_mask(F, NADIR, 9)
    assert mask[:9].all() and not mask[9:].any()
    np.testing.assert_array_equal(mask, hv_archive_mask(F, NADIR, 9))


def test_duplicates_count_once():
    F = np.vstack([_front(9), _front(9)[:3]])
    assert hv_archive_mask(F, NADIR, 9).sum() == 9
