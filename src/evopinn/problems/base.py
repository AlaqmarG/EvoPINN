"""Problem protocol and factory for PINA-backed PINNs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

import numpy as np
import torch


@dataclass
class ProblemConfig:
    """Shared knobs for PDE problem construction."""

    seed: int = 0
    width: int = 32
    depth: int = 3
    n_domain: int = 256
    n_boundary: int = 128
    n_initial: int = 128
    domain_batch_size: int | None = None
    border_batch_size: int | None = None
    initial_batch_size: int | None = None
    tmax: float = 1.0
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class ProblemBundle:
    """Fully constructed PINA problem ready for training / fitness."""

    name: str
    pina_problem: Any
    model: Any
    solver: Any
    batches: dict[str, dict[str, Any]]
    condition_map: dict[str, str]
    config: ProblemConfig
    eq_param_names: tuple[str, ...] = ()
    objective_names: tuple[str, ...] = (
        "dyn_loss",
        "initial_condition",
        "boundary_loss",
    )
    u_ref: Callable[[np.ndarray], np.ndarray] | None = None
    domain: dict[str, float] = field(
        default_factory=lambda: {
            "xmin": -1.0,
            "xmax": 1.0,
            "tmin": 0.0,
            "tmax": 1.0,
        }
    )

    @property
    def params(self) -> Any:
        """Compatibility alias: PINA stores weights on ``model``."""
        return self.model

    @params.setter
    def params(self, value: Any) -> None:
        self.model = value

    def predict(self, t_x: np.ndarray) -> np.ndarray:
        from evopinn.problems.pina_common import predict_field

        out = predict_field(self.model, t_x)
        return np.asarray(out.detach().cpu().reshape(-1), dtype=float)

    def u(self, t_x: np.ndarray, params: Any | None = None) -> np.ndarray:
        model = self.model if params is None else params
        from evopinn.problems.pina_common import predict_field

        out = predict_field(model, t_x)
        return np.asarray(out.detach().cpu().reshape(-1), dtype=float)

    def evaluate_terms(self) -> dict[str, float]:
        from evopinn.problems.pina_common import evaluate_terms

        return evaluate_terms(self.solver, self.pina_problem, self.batches, self.condition_map)


class Problem(Protocol):
    name: str

    def build(self, config: ProblemConfig, seed: int | None = None) -> ProblemBundle: ...


def build_problem(
    name: str,
    config: ProblemConfig | None = None,
    seed: int | None = None,
) -> ProblemBundle:
    """Construct a registered problem by name."""
    from evopinn.problems import PROBLEM_REGISTRY

    if name not in PROBLEM_REGISTRY:
        known = ", ".join(sorted(PROBLEM_REGISTRY))
        raise KeyError(f"Unknown problem {name!r}. Known: {known}")
    cfg = config or ProblemConfig()
    resolved_seed = int(cfg.seed if seed is None else seed)
    return PROBLEM_REGISTRY[name]().build(cfg, resolved_seed)
