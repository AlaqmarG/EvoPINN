"""Pareto archive for scoring MOO runs: at most ``size`` members of the current population.

The archive is built only for evaluation (metrics, snapshots, the selected solution);
the optimizers never see it. It is taken from the current population, not the best
seen so far. It holds the population's non-dominated members; if there are more than
``size``, the member with the smallest hypervolume contribution is removed, one at a
time, until ``size`` remain. Contributions are exclusive hypervolume in the
nadir-normalized space ``F / nadir`` with reference point ``(1, 1, 1)``, the space NHV is
measured in. Members outside that box contribute nothing; ties are broken by removing
the member farthest from the origin first (largest worst normalized loss, then the
largest sum).
"""

from __future__ import annotations

import numpy as np

from src.metrics.pareto import (
    UNIT_HV_REFERENCE,
    nondominated_mask,
    normalize_objectives_by_nadir,
)


def hv_contributions(F_norm: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Exclusive hypervolume contribution of each row (minimization)."""
    import moocore

    F_norm = np.asarray(F_norm, dtype=float)
    if len(F_norm) == 0:
        return np.zeros(0)
    return np.asarray(moocore.hv_contributions(F_norm, ref=ref), dtype=float)


def hv_archive_mask(F: np.ndarray, nadir: np.ndarray, size: int) -> np.ndarray:
    """Boolean mask over the rows of ``F`` marking the archive members."""
    F = np.asarray(F, dtype=float)
    if F.ndim == 1:
        F = F.reshape(1, -1)
    mask = np.zeros(len(F), dtype=bool)
    if len(F) == 0 or size <= 0:
        return mask
    keep = np.flatnonzero(nondominated_mask(F))
    if len(keep) > size:
        F_norm = normalize_objectives_by_nadir(F, nadir)
        ref = np.full(F.shape[1], UNIT_HV_REFERENCE)
        while len(keep) > size:
            P = F_norm[keep]
            contrib = hv_contributions(P, ref)
            # Smallest contribution first; ties: largest worst coordinate, then largest sum.
            order = np.lexsort((-P.sum(axis=1), -P.max(axis=1), contrib))
            keep = np.delete(keep, order[0])
    mask[keep] = True
    return mask
