"""PINN problem definitions backed by jinns."""

from __future__ import annotations

from .allen_cahn1d import AllenCahn1D
from .base import ProblemConfig, ProblemBundle, build_problem
from .burgers1d import Burgers1D

PROBLEM_REGISTRY = {
    "burgers1d": Burgers1D,
    "allen_cahn1d": AllenCahn1D,
}

__all__ = [
    "AllenCahn1D",
    "Burgers1D",
    "PROBLEM_REGISTRY",
    "ProblemBundle",
    "ProblemConfig",
    "build_problem",
]
