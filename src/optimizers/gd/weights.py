"""Scalarization weight vectors for parallel weighted-sum MOO/GD."""

from __future__ import annotations

import numpy as np


def sample_scalar_weights(n_members: int, n_objectives: int, seed: int) -> np.ndarray:
    """Sample ``n_members`` weight vectors whose entries sum to ``n_objectives``.

    The corners come first (each puts all weight on one objective); the remaining
    rows are drawn uniformly with a Dirichlet(1, ..., 1) distribution. Rows are
    scaled to sum to ``n_objectives`` so the centre weighting is (1, ..., 1), the
    unweighted sum that SOO/GD minimizes: SOO then matches the MOO member at the
    centre, with the same loss scale (which matters for SGD's step size).
    """
    n_members = max(1, int(n_members))
    n_objectives = max(1, int(n_objectives))
    scale = float(n_objectives)
    anchors = scale * np.eye(n_objectives, dtype=np.float64)
    n_anchors = min(n_members, n_objectives)
    if n_members <= n_anchors:
        return anchors[:n_members].copy()
    rng = np.random.default_rng(int(seed))
    extra = scale * rng.dirichlet(np.ones(n_objectives), size=n_members - n_anchors)
    return np.vstack([anchors[:n_anchors], extra]).astype(np.float64)
