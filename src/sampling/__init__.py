"""Collocation points: where the PDE residual is evaluated during training.

``points``: how a set is spread (uniform, Latin hypercube, Sobol, Halton).
``strategies``: when the set changes (fixed, resample), with room for residual-based
methods.
"""

from src.sampling.points import (
    POINT_SAMPLERS,
    HaltonPoints,
    LatinHypercube,
    PointSampler,
    Region,
    SobolPoints,
    UniformPoints,
    make_points,
)
from src.sampling.strategies import (
    SAMPLINGS,
    Fixed,
    Resample,
    Residual,
    Sampling,
    make_sampling,
)

__all__ = [
    "POINT_SAMPLERS",
    "SAMPLINGS",
    "Fixed",
    "HaltonPoints",
    "LatinHypercube",
    "PointSampler",
    "Region",
    "Resample",
    "Residual",
    "Sampling",
    "SobolPoints",
    "UniformPoints",
    "make_points",
    "make_sampling",
]
