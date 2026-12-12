"""Scalarization weight vectors for parallel weighted-sum MOO/GD."""

from __future__ import annotations

import numpy as np


def sample_scalar_weights(n_members: int, n_objectives: int, seed: int) -> np.ndarray:
    """Sample ``n_members`` weight vectors on the probability simplex (rows sum to 1).

    The unit corners come first (each emphasizes one objective); the remaining rows
    are drawn uniformly on the simplex with a Dirichlet(1, ..., 1) distribution.
    """
    n_members = max(1, int(n_members))
    n_objectives = max(1, int(n_objectives))
    anchors = np.eye(n_objectives, dtype=np.float64)
    n_anchors = min(n_members, n_objectives)
    if n_members <= n_anchors:
        return anchors[:n_members].copy()
    rng = np.random.default_rng(int(seed))
    extra = rng.dirichlet(np.ones(n_objectives), size=n_members - n_anchors)
    return np.vstack([anchors[:n_anchors], extra]).astype(np.float64)
