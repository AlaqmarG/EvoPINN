"""Gradient optimizers: Adam, SGD, SGD+Nesterov and L-BFGS (SOO/BP and MOO/BP), and
Adam followed by L-BFGS (SOO/BP only).

Both modes use one weighted-sum loop: SOO trains a single network on the unweighted
sum of the loss terms; MOO trains a population, each member on its own weighting.
"""

from src.optimizers.bp.adam_lbfgs import AdamLBFGSOptimizer
from src.optimizers.bp.optimizers import (
    AdamOptimizer,
    LBFGSOptimizer,
    SGDNesterovOptimizer,
    SGDOptimizer,
)

__all__ = [
    "AdamLBFGSOptimizer",
    "AdamOptimizer",
    "LBFGSOptimizer",
    "SGDNesterovOptimizer",
    "SGDOptimizer",
]
