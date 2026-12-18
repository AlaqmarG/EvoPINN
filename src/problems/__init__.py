"""PINN problem definitions backed by jinns."""

from __future__ import annotations

from .allen_cahn1d import AllenCahn1D
from .base import ProblemBundle, ProblemConfig, build_problem
from .buckley_leverett1d import BuckleyLeverett1D
from .burgers1d import Burgers1D
from .convection1d import Convection1D
from .convection_diffusion1d import ConvectionDiffusion1D
from .helmholtz2d import Helmholtz2D
from .hjb import HJB2D, HJB10D
from .inviscid_burgers1d import InviscidBurgers1D
from .reaction1d import Reaction1D

PROBLEM_REGISTRY = {
    "burgers1d": Burgers1D,
    "allen_cahn1d": AllenCahn1D,
    "convection1d": Convection1D,
    "reaction1d": Reaction1D,
    "helmholtz2d": Helmholtz2D,
    "convection_diffusion1d": ConvectionDiffusion1D,
    "inviscid_burgers1d": InviscidBurgers1D,
    "buckley_leverett1d": BuckleyLeverett1D,
    "hjb2d": HJB2D,
    "hjb10d": HJB10D,
}

__all__ = [
    "AllenCahn1D",
    "BuckleyLeverett1D",
    "Burgers1D",
    "Convection1D",
    "ConvectionDiffusion1D",
    "HJB10D",
    "HJB2D",
    "Helmholtz2D",
    "InviscidBurgers1D",
    "PROBLEM_REGISTRY",
    "ProblemBundle",
    "ProblemConfig",
    "Reaction1D",
    "build_problem",
]
