"""Optimizer taxonomy: SOO/MOO objective × GD/EA paradigm."""

from __future__ import annotations

from typing import Literal

import pandas as pd

Objective = Literal["soo", "moo"]
Paradigm = Literal["gd", "ea"]

# Gradient optimizers shared by SOO/GD and MOO/GD (one weighted-sum loop); the
# config's ``mode`` decides. NGD and ssBFGS (jinns) are SOO-only baselines.
SHARED_GD = frozenset({"adam", "sgd", "sgd_nesterov", "lbfgs"})
SOO_GD = SHARED_GD | {"ngd", "ssbfgs"}
SOO_EA = frozenset({"cmaes", "openes", "de", "ga", "ga_sbxpm", "pso"})
MOO_GD = SHARED_GD
MOO_EA = frozenset({"nsga2", "nsga3", "mopso"})

ALL_OPTIMIZERS = SOO_GD | SOO_EA | MOO_GD | MOO_EA

OPTIMIZER_DISPLAY_NAMES: dict[str, str] = {
    "adam": "Adam",
    "sgd": "SGD",
    "sgd_nesterov": "SGD+Nesterov",
    "lbfgs": "L-BFGS",
    "ngd": "NGD",
    "ssbfgs": "ssBFGS",
    "cmaes": "CMA-ES",
    "openes": "Open-ES",
    "de": "DE",
    "ga": "GA (UC+GM)",
    "ga_sbxpm": "GA (SBX+PM)",
    "pso": "PSO",
    "nsga2": "NSGA-II",
    "nsga3": "NSGA-III",
    "mopso": "MOPSO-CD",
}

PROBLEM_DISPLAY_NAMES: dict[str, str] = {
    "burgers1d": "Burgers 1D",
    "allen_cahn1d": "Allen--Cahn 1D",
}


def optimizer_display_name(optimizer: str) -> str:
    """Human-readable optimizer name with correct capitalization."""
    key = optimizer.lower().strip()
    return OPTIMIZER_DISPLAY_NAMES.get(key, optimizer)


def problem_display_name(problem: str) -> str:
    """Human-readable problem name with correct capitalization."""
    key = problem.lower().strip()
    return PROBLEM_DISPLAY_NAMES.get(key, problem)


def objective_type(optimizer: str, *, mode: str | None = None) -> Objective:
    """Return ``soo`` or ``moo`` for an optimizer name."""
    key = optimizer.lower().strip()
    if key in MOO_EA:
        return "moo"
    if key in SOO_EA:
        return "soo"
    # Gradient optimizers can run in either mode; an explicit mode decides.
    if mode in ("moo", "soo"):
        return mode
    if key in SOO_GD:
        return "soo"
    if key in MOO_GD:
        return "moo"
    return "soo"


def paradigm(optimizer: str, *, mode: str | None = None) -> Paradigm:
    """Return ``gd`` (gradient-based) or ``ea`` (evolutionary algorithm)."""
    key = optimizer.lower().strip()
    if key in SOO_GD | MOO_GD:
        return "gd"
    if key in SOO_EA | MOO_EA:
        return "ea"
    # Legacy metrics used mode="gradient" for GD single-objective runs.
    if mode == "gradient":
        return "gd"
    if mode == "moo":
        return "ea"
    return "gd"


def taxonomy_label(optimizer: str, *, mode: str | None = None) -> str:
    """Human-readable class, e.g. ``SOO/GD`` or ``MOO/EA``."""
    obj = objective_type(optimizer, mode=mode).upper()
    par = paradigm(optimizer, mode=mode).upper()
    return f"{obj}/{par}"


def annotate_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``objective``, ``paradigm``, and ``taxonomy`` columns."""
    out = df.copy()
    if out.empty:
        return out
    out["objective"] = out.apply(
        lambda r: objective_type(str(r["optimizer"]), mode=r.get("mode")),
        axis=1,
    )
    out["paradigm"] = out.apply(
        lambda r: paradigm(str(r["optimizer"]), mode=r.get("mode")),
        axis=1,
    )
    out["taxonomy"] = out.apply(
        lambda r: taxonomy_label(str(r["optimizer"]), mode=r.get("mode")),
        axis=1,
    )
    return out
