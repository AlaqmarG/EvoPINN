"""Optimizer registry and factories."""

from __future__ import annotations

import inspect
from typing import Any

from src.optimizers.base import Budget, Optimizer, RunResult
from src.optimizers.bp import (
    AdamLBFGSOptimizer,
    AdamOptimizer,
    LBFGSOptimizer,
    SGDNesterovOptimizer,
    SGDOptimizer,
)
from src.optimizers.bp.adversarial import AdversarialAdamOptimizer
from src.optimizers.bp.second_order import SecondOrderOptimizer
from src.optimizers.bp_free.moo.mopso import MOPSOOptimizer
from src.optimizers.bp_free.moo.nsga2 import NSGA2Optimizer
from src.optimizers.bp_free.moo.nsga2_sa_align import NSGA2SAAlignOptimizer
from src.optimizers.bp_free.moo.nsga2_sa_gm_without_x import NSGA2SAGMWithoutXOptimizer
from src.optimizers.bp_free.moo.nsga3 import NSGA3Optimizer
from src.optimizers.bp_free.soo.cmaes import CMAESOptimizer
from src.optimizers.bp_free.soo.de import DEOptimizer
from src.optimizers.bp_free.soo.ga import GAOptimizer
from src.optimizers.bp_free.soo.ga_sbxpm import GASBXPMOptimizer
from src.optimizers.bp_free.soo.lm_maes import LMMAESOptimizer
from src.optimizers.bp_free.soo.openes import OpenESOptimizer
from src.optimizers.bp_free.soo.pgpe import PGPEOptimizer
from src.optimizers.bp_free.soo.pso import PSOOptimizer
from src.optimizers.bp_free.soo.random_search import RandomSearchOptimizer
from src.optimizers.bp_free.soo.sep_cmaes import SepCMAESOptimizer
from src.optimizers.bp_free.soo.snes import SNESOptimizer
from src.optimizers.bp_free.soo.xnes import XNESOptimizer
from src.optimizers.taxonomy import (
    MOO_BP,
    MOO_BP_FREE,
    SOO_BP,
    SOO_BP_FREE,
    annotate_dataframe,
    objective_type,
    optimizer_display_name,
    paradigm,
    problem_display_name,
    taxonomy_label,
)

# Gradient optimizers that run in either mode (``mode: soo`` or ``mode: moo``).
BP_REGISTRY: dict[str, type] = {
    "adam": AdamOptimizer,
    "sgd": SGDOptimizer,
    "sgd_nesterov": SGDNesterovOptimizer,
    "lbfgs": LBFGSOptimizer,
}

# Single-objective only: jinns' NGD/ssBFGS, Adam+L-BFGS, the EAs and random search.
SOO_REGISTRY: dict[str, type] = {
    "ngd": SecondOrderOptimizer,
    "ssbfgs": SecondOrderOptimizer,
    "adam_lbfgs": AdamLBFGSOptimizer,
    "adam_adversarial": AdversarialAdamOptimizer,
    "cmaes": CMAESOptimizer,
    "xnes": XNESOptimizer,
    "sep_cmaes": SepCMAESOptimizer,
    "snes": SNESOptimizer,
    "openes": OpenESOptimizer,
    "pgpe": PGPEOptimizer,
    "lm_maes": LMMAESOptimizer,
    "de": DEOptimizer,
    "ga": GAOptimizer,
    "ga_sbxpm": GASBXPMOptimizer,
    "pso": PSOOptimizer,
    "random_search": RandomSearchOptimizer,
}

MOO_REGISTRY: dict[str, type] = {
    "nsga2": NSGA2Optimizer,
    "nsga3": NSGA3Optimizer,
    "nsga2_sa_gm_without_x": NSGA2SAGMWithoutXOptimizer,
    "nsga2_sa_align": NSGA2SAAlignOptimizer,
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


# Run by ``run_distribution_based``: they score each generation on its own and return the
# mean of their search distribution, so they can train on new interior points every
# generation (``problem.resample_domain``).
RESAMPLING_OPTIMIZERS = frozenset(
    {"cmaes", "sep_cmaes", "xnes", "snes", "openes", "pgpe", "lm_maes"}
)


def create_optimizer(name: str, *, mode: str | None = None, **kwargs: Any) -> Any:
    """Build an optimizer; for gradient optimizers ``mode`` picks SOO/BP or MOO/BP."""
    key = name.lower().strip()
    kwargs = _normalize_optimizer_kwargs(key, kwargs)
    if key in BP_REGISTRY:
        cls = BP_REGISTRY[key]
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
    known = sorted(set(BP_REGISTRY) | set(SOO_REGISTRY) | set(MOO_REGISTRY))
    raise KeyError(f"Unknown optimizer {name!r}. Known: {known}")


def is_moo(name: str, *, mode: str | None = None) -> bool:
    """True for MOO/BP-free optimizers, and for MOO/BP gradient optimizers when ``mode="moo"``."""
    key = name.lower().strip()
    if (mode or "").lower().strip() == "moo" and key in BP_REGISTRY:
        return True
    return key in MOO_REGISTRY


__all__ = [
    "Budget",
    "BP_REGISTRY",
    "MOO_REGISTRY",
    "MOO_BP_FREE",
    "MOO_BP",
    "Optimizer",
    "RESAMPLING_OPTIMIZERS",
    "RunResult",
    "SOO_REGISTRY",
    "SOO_BP_FREE",
    "SOO_BP",
    "annotate_dataframe",
    "create_optimizer",
    "is_moo",
    "objective_type",
    "optimizer_display_name",
    "paradigm",
    "problem_display_name",
    "taxonomy_label",
]
