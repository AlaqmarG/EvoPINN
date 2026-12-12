"""Objectives: map flat NN weights to the PINN loss terms."""

from __future__ import annotations

from .objectives import PINNObjectives, population_objectives

__all__ = ["PINNObjectives", "population_objectives"]
