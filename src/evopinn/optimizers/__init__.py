"""Optimizer registry and factories."""

from __future__ import annotations

import inspect
from typing import Any

from evopinn.optimizers.base import Budget, Optimizer, RunResult
from evopinn.optimizers.moo.gd.adam import AdamMOOOptimizer
from evopinn.optimizers.moo.gd.lbfgs import LBFGSMOOOptimizer
from evopinn.optimizers.moo.gd.sgd import SGDMOOOptimizer
from evopinn.optimizers.moo.gd.sgd_nesterov import SGDNesterovMOOOptimizer
from evopinn.optimizers.moo.ea.mopso import MOPSOOptimizer
from evopinn.optimizers.moo.ea.nsga2 import NSGA2Optimizer
from evopinn.optimizers.moo.ea.nsga3 import NSGA3Optimizer
from evopinn.optimizers.soo.ea.cmaes import CMAESOptimizer
from evopinn.optimizers.soo.ea.de import DEOptimizer
from evopinn.optimizers.soo.ea.ga import GAOptimizer
from evopinn.optimizers.soo.ea.ga_sbxpm import GASBXPMOptimizer
from evopinn.optimizers.soo.ea.openes import OpenESOptimizer
from evopinn.optimizers.soo.ea.pso import PSOOptimizer
from evopinn.optimizers.soo.gd.adam import AdamOptimizer
from evopinn.optimizers.soo.gd.lbfgs import LBFGSOptimizer
from evopinn.optimizers.soo.gd.sgd import SGDOptimizer
from evopinn.optimizers.soo.gd.sgd_nesterov import SGDNesterovOptimizer
from evopinn.optimizers.taxonomy import (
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

SOO_REGISTRY: dict[str, type] = {
    "adam": AdamOptimizer,
    "sgd": SGDOptimizer,
    "sgd_nesterov": SGDNesterovOptimizer,
    "lbfgs": LBFGSOptimizer,
    "cmaes": CMAESOptimizer,
    "openes": OpenESOptimizer,
    "de": DEOptimizer,
    "ga": GAOptimizer,
    "ga_sbxpm": GASBXPMOptimizer,
    "pso": PSOOptimizer,
}

MOO_GD_REGISTRY: dict[str, type] = {
    "adam": AdamMOOOptimizer,
    "sgd": SGDMOOOptimizer,
    "sgd_nesterov": SGDNesterovMOOOptimizer,
    "lbfgs": LBFGSMOOOptimizer,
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
    key = name.lower().strip()
    kwargs = _normalize_optimizer_kwargs(key, kwargs)
    train_mode = (mode or "soo").lower().strip()
    if train_mode == "moo" and key in MOO_GD_REGISTRY:
        cls = MOO_GD_REGISTRY[key]
        return cls(**_filter_kwargs(cls, kwargs))
    if key in SOO_REGISTRY:
        cls = SOO_REGISTRY[key]
        return cls(**_filter_kwargs(cls, kwargs))
    if key in MOO_REGISTRY:
        cls = MOO_REGISTRY[key]
        return cls(**_filter_kwargs(cls, kwargs))
    known = sorted(set(SOO_REGISTRY) | set(MOO_REGISTRY) | set(MOO_GD_REGISTRY))
    raise KeyError(f"Unknown optimizer {name!r}. Known: {known}")


def is_moo(name: str, *, mode: str | None = None) -> bool:
    key = name.lower().strip()
    if (mode or "").lower().strip() == "moo" and key in MOO_GD_REGISTRY:
        return True
    return key in MOO_REGISTRY


__all__ = [
    "Budget",
    "MOO_GD_REGISTRY",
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
