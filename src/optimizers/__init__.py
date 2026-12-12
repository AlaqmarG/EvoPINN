"""Optimizer registry and factories."""

from __future__ import annotations

import inspect
from typing import Any

from src.optimizers.base import Budget, Optimizer, RunResult
from src.optimizers.gd import (
    AdamOptimizer,
    LBFGSOptimizer,
    SGDNesterovOptimizer,
    SGDOptimizer,
)
from src.optimizers.moo.ea.mopso import MOPSOOptimizer
from src.optimizers.moo.ea.nsga2 import NSGA2Optimizer
from src.optimizers.moo.ea.nsga3 import NSGA3Optimizer
from src.optimizers.soo.ea.cmaes import CMAESOptimizer
from src.optimizers.soo.ea.de import DEOptimizer
from src.optimizers.soo.ea.ga import GAOptimizer
from src.optimizers.soo.ea.ga_sbxpm import GASBXPMOptimizer
from src.optimizers.soo.ea.openes import OpenESOptimizer
from src.optimizers.soo.ea.pso import PSOOptimizer
from src.optimizers.soo.gd.second_order import SecondOrderOptimizer
from src.optimizers.taxonomy import (
    MOO_EA,
    MOO_GD,
    SOO_EA,
    SOO_GD,
    annotate_dataframe,
    objective_type,
    optimizer_display_name,
    paradigm,
    problem_display_name,
    taxonomy_label,
)

# Gradient optimizers that run in either mode (``mode: soo`` or ``mode: moo``).
GD_REGISTRY: dict[str, type] = {
    "adam": AdamOptimizer,
    "sgd": SGDOptimizer,
    "sgd_nesterov": SGDNesterovOptimizer,
    "lbfgs": LBFGSOptimizer,
}

# Single-objective only: jinns' NGD/ssBFGS and the EAs.
SOO_REGISTRY: dict[str, type] = {
    "ngd": SecondOrderOptimizer,
    "ssbfgs": SecondOrderOptimizer,
    "cmaes": CMAESOptimizer,
    "openes": OpenESOptimizer,
    "de": DEOptimizer,
    "ga": GAOptimizer,
    "ga_sbxpm": GASBXPMOptimizer,
    "pso": PSOOptimizer,
}

MOO_REGISTRY: dict[str, type] = {
    "nsga2": NSGA2Optimizer,
    "nsga3": NSGA3Optimizer,
    "mopso": MOPSOOptimizer,
}


def _filter_kwargs(cls: type, kwargs: dict[str, Any]) -> dict[str, Any]:
    sig = inspect.signature(cls)
    accepted = set(sig.parameters)
    return {k: v for k, v in kwargs.items() if k in accepted}


def _normalize_optimizer_kwargs(name: str, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Accept common aliases used in experiment YAMLs."""
    out = dict(kwargs)
    key = name.lower().strip()
    if key == "de":
        if "mut_rate" in out and "diff_weight" not in out:
            out["diff_weight"] = out.pop("mut_rate")
        if "crossover_rate" in out and "cr_prob" not in out:
            out["cr_prob"] = out.pop("crossover_rate")
    if key == "ga":
        if "crossover_rate" in out and "cr_prob" not in out:
            out["cr_prob"] = out.pop("crossover_rate")
        if "mut_std" in out and "sigma_init" not in out:
            out["sigma_init"] = out.pop("mut_std")
    if key == "openes" and "optimizer_type" in out and "optimizer" not in out:
        out["optimizer"] = out.pop("optimizer_type")
    return out


def create_optimizer(name: str, *, mode: str | None = None, **kwargs: Any) -> Any:
    """Build an optimizer; for gradient optimizers ``mode`` picks SOO/GD or MOO/GD."""
    key = name.lower().strip()
    kwargs = _normalize_optimizer_kwargs(key, kwargs)
    if key in GD_REGISTRY:
        cls = GD_REGISTRY[key]
        gd_mode = "moo" if (mode or "").lower().strip() == "moo" else "soo"
        return cls(**{**_filter_kwargs(cls, kwargs), "mode": gd_mode})
    if key in SOO_REGISTRY:
        cls = SOO_REGISTRY[key]
        if key in ("ngd", "ssbfgs"):
            kwargs = {**kwargs, "variant": key}
        return cls(**_filter_kwargs(cls, kwargs))
    if key in MOO_REGISTRY:
        cls = MOO_REGISTRY[key]
        return cls(**_filter_kwargs(cls, kwargs))
    known = sorted(set(GD_REGISTRY) | set(SOO_REGISTRY) | set(MOO_REGISTRY))
    raise KeyError(f"Unknown optimizer {name!r}. Known: {known}")


def is_moo(name: str, *, mode: str | None = None) -> bool:
    """True for MOO/EA optimizers, and for MOO/GD gradient optimizers when ``mode="moo"``."""
    key = name.lower().strip()
    if (mode or "").lower().strip() == "moo" and key in GD_REGISTRY:
        return True
    return key in MOO_REGISTRY


__all__ = [
    "Budget",
    "GD_REGISTRY",
    "MOO_REGISTRY",
    "MOO_EA",
    "MOO_GD",
    "Optimizer",
    "RunResult",
    "SOO_REGISTRY",
    "SOO_EA",
    "SOO_GD",
    "annotate_dataframe",
    "create_optimizer",
    "is_moo",
    "objective_type",
    "optimizer_display_name",
    "paradigm",
    "problem_display_name",
    "taxonomy_label",
]
