"""PINN problem definitions backed by jinns."""

from __future__ import annotations

from .allen_cahn1d import AllenCahn1D
from .base import ProblemBundle, ProblemConfig, build_problem
from .burgers1d import Burgers1D
from .convection1d import Convection1D
from .convection_diffusion1d import ConvectionDiffusion1D
from .helmholtz2d import Helmholtz2D
from .reaction1d import Reaction1D

PROBLEM_REGISTRY = {
    "burgers1d": Burgers1D,
    "allen_cahn1d": AllenCahn1D,
    "convection1d": Convection1D,
    "reaction1d": Reaction1D,
    "helmholtz2d": Helmholtz2D,
    "convection_diffusion1d": ConvectionDiffusion1D,
}

__all__ = [
    "AllenCahn1D",
    "Burgers1D",
    "Convection1D",
    "ConvectionDiffusion1D",
    "Helmholtz2D",
    "PROBLEM_REGISTRY",
    "ProblemBundle",
    "ProblemConfig",
    "Reaction1D",
    "build_problem",
]
