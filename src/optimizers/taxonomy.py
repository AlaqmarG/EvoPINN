"""Optimizer taxonomy: SOO/MOO objective × backprop-based (BP) / backprop-free paradigm.

- **BP**: updates use gradients obtained by backpropagation (Adam, SGD, L-BFGS, NGD, ...).
- **BP-free**: updates use loss values only (evolutionary and other zeroth-order methods).
"""

from __future__ import annotations

from typing import Literal

import pandas as pd

Objective = Literal["soo", "moo"]
Paradigm = Literal["bp", "bp_free"]

# Backprop optimizers shared by SOO/BP and MOO/BP (one weighted-sum loop); the
# config's ``mode`` decides. NGD and ssBFGS (jinns) and Adam+L-BFGS are SOO-only.
SHARED_BP = frozenset({"adam", "sgd", "sgd_nesterov", "lbfgs"})
SOO_BP = SHARED_BP | {"ngd", "ssbfgs", "adam_lbfgs", "adam_adversarial"}
SOO_BP_FREE = frozenset(
    {
        "cmaes",
        "xnes",
        "sep_cmaes",
        "snes",
        "openes",
        "pgpe",
        "lm_maes",
        "de",
        "ga",
        "ga_sbxpm",
        "pso",
        "random_search",
    }
)
MOO_BP = SHARED_BP
MOO_BP_FREE = frozenset(
    {"nsga2", "nsga2_sa_gm_without_x", "nsga2_sa_align", "nsga3", "mopso"}
)

ALL_OPTIMIZERS = SOO_BP | SOO_BP_FREE | MOO_BP | MOO_BP_FREE

PARADIGM_LABELS: dict[str, str] = {"bp": "BP", "bp_free": "BP-free"}

# Labels written by older runs and reports (GD/EA naming).
LEGACY_TAXONOMY_LABELS: dict[str, str] = {
    "SOO/GD": "SOO/BP",
    "SOO/EA": "SOO/BP-free",
    "MOO/GD": "MOO/BP",
    "MOO/EA": "MOO/BP-free",
}

OPTIMIZER_DISPLAY_NAMES: dict[str, str] = {
    "adam": "Adam",
    "sgd": "SGD",
    "sgd_nesterov": "SGD+Nesterov",
    "lbfgs": "L-BFGS",
    "ngd": "NGD",
    "ssbfgs": "ssBFGS",
    "adam_lbfgs": "Adam+L-BFGS",
    "adam_adversarial": "Adversarial Adam",
    "cmaes": "CMA-ES",
    "xnes": "xNES",
    "sep_cmaes": "Sep-CMA-ES",
    "snes": "SNES",
    "openes": "Open-ES",
    "pgpe": "PGPE",
    "lm_maes": "LM-MA-ES",
    "de": "DE",
    "ga": "GA (UC+GM)",
    "ga_sbxpm": "GA (SBX+PM)",
    "pso": "PSO",
    "random_search": "Random search",
    "nsga2": "NSGA-II",
    "nsga2_sa_gm_without_x": "NSGA-II (SA-GM)",
    "nsga2_sa_align": "NSGA-II (AX+SA-GM)",
    "nsga3": "NSGA-III",
    "mopso": "MOPSO-CD",
}

PROBLEM_DISPLAY_NAMES: dict[str, str] = {
    "burgers1d": "Burgers 1D",
    "allen_cahn1d": "Allen--Cahn 1D",
    "convection1d": "Convection 1D",
    "reaction1d": "Reaction 1D",
    "helmholtz2d": "Helmholtz 2D",
    "convection_diffusion1d": "Convection--Diffusion 1D",
    "inviscid_burgers1d": "Inviscid Burgers 1D",
    "buckley_leverett1d": "Buckley--Leverett 1D",
    "hjb2d": "HJB 2D",
    "hjb10d": "HJB 10D",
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
    if key in MOO_BP_FREE:
        return "moo"
    if key in SOO_BP_FREE:
        return "soo"
    # Gradient optimizers can run in either mode; an explicit mode decides.
    if mode in ("moo", "soo"):
        return mode
    if key in SOO_BP:
        return "soo"
    if key in MOO_BP:
        return "moo"
    return "soo"


def paradigm(optimizer: str, *, mode: str | None = None) -> Paradigm:
    """Return ``bp`` (backprop-based) or ``bp_free`` (backprop-free)."""
    key = optimizer.lower().strip()
    if key in SOO_BP | MOO_BP:
        return "bp"
    if key in SOO_BP_FREE | MOO_BP_FREE:
        return "bp_free"
    # Legacy metrics used mode="gradient" for backprop single-objective runs.
    if mode == "gradient":
        return "bp"
    if mode == "moo":
        return "bp_free"
    return "bp"


def taxonomy_label(optimizer: str, *, mode: str | None = None) -> str:
    """Human-readable class: ``SOO/BP``, ``SOO/BP-free``, ``MOO/BP`` or ``MOO/BP-free``."""
    obj = objective_type(optimizer, mode=mode).upper()
    par = PARADIGM_LABELS[paradigm(optimizer, mode=mode)]
    return f"{obj}/{par}"


def canonical_taxonomy_label(label: str) -> str:
    """Map an old ``SOO/GD``-style label to the current one; other labels pass through."""
    return LEGACY_TAXONOMY_LABELS.get(str(label), str(label))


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
