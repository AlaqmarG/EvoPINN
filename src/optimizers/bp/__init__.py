"""Gradient optimizers shared by SOO/BP and MOO/BP (Adam, SGD, SGD+Nesterov, L-BFGS).

Both modes use one weighted-sum loop: SOO trains a single network on the unweighted
sum of the loss terms; MOO trains a population, each member on its own weighting.
"""

from src.optimizers.bp.optimizers import (
    AdamOptimizer,
    LBFGSOptimizer,
    SGDNesterovOptimizer,
    SGDOptimizer,
)

__all__ = ["AdamOptimizer", "LBFGSOptimizer", "SGDNesterovOptimizer", "SGDOptimizer"]
