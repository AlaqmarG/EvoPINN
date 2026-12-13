"""Shared starting point for every BP-free method.

Member 0 is ``x0``, the run's default-initialized network (equinox ``Linear`` init,
``U(-1/sqrt(fan_in), 1/sqrt(fan_in))``, the same as PyTorch's ``nn.Linear``), which is
also where the BP methods start. Every weight of the other members is drawn uniformly
from ``[init_low, init_high]`` (default ``[-0.5, 0.5]``) with NumPy's generator and the
run seed. Population-based methods (DE, GA, PSO, GA SBX, NSGA-II, NSGA-III, MOPSO-CD)
start from that population, so with the same seed and population size they all start
from the same networks. Distribution-based methods (CMA-ES, Open-ES) have no population
and centre their search distribution on member 0, ``x0``.
"""

from __future__ import annotations

import numpy as np

INIT_LOW = -0.5
INIT_HIGH = 0.5


def uniform_population(
    seed: int,
    n: int,
    dim: int,
    low: float = INIT_LOW,
    high: float = INIT_HIGH,
) -> np.ndarray:
    """``(n, dim)`` flat weight vectors drawn uniformly from ``[low, high]``."""
    if not low < high:
        raise ValueError(f"init_low ({low}) must be below init_high ({high})")
    rng = np.random.default_rng(int(seed))
    return rng.uniform(float(low), float(high), size=(int(n), int(dim)))


def initial_population(
    x0: np.ndarray,
    seed: int,
    n: int,
    low: float = INIT_LOW,
    high: float = INIT_HIGH,
) -> np.ndarray:
    """``(n, dim)`` start population: row 0 is ``x0``, the rest uniform in ``[low, high]``."""
    x0 = np.asarray(x0, dtype=float).ravel()
    X = uniform_population(seed, n, x0.size, low, high)
    if n > 0:
        X[0] = x0
    return X
