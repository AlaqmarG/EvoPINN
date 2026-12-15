"""Problem protocol and factory for jinns-backed PINNs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

import jax
import jax.numpy as jnp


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
    """Fully constructed PINN problem ready for training / fitness."""

    name: str
    u: Any
    params: Any
    data: Any
    loss: Any
    config: ProblemConfig
    eq_param_names: tuple[str, ...] = ()
    objective_names: tuple[str, ...] = (
        "dyn_loss",
        "initial_condition",
        "boundary_loss",
    )
    u_ref: Callable[[jnp.ndarray], jnp.ndarray] | None = None
    # Problems without a spatial box only: ``(key, n_domain, n_initial)`` -> new points.
    sample_points: Callable[..., tuple[jnp.ndarray, jnp.ndarray]] | None = None
    in_size: int = 2  # inputs of the network itself (1 for a steady 1-D problem)
    domain: dict[str, float] = field(
        default_factory=lambda: {
            "xmin": -1.0,
            "xmax": 1.0,
            "tmin": 0.0,
            "tmax": 1.0,
        }
    )

    def predict(self, t_x: jnp.ndarray, params: Any | None = None) -> jnp.ndarray:
        p = self.params if params is None else params
        return self.u(t_x, p)


class Problem(Protocol):
    name: str

    def build(self, config: ProblemConfig, key: jax.Array) -> ProblemBundle: ...


def build_problem(name: str, config: ProblemConfig | None = None, key: jax.Array | None = None) -> ProblemBundle:
    """Construct a registered problem by name."""
    from src.problems import PROBLEM_REGISTRY

    if name not in PROBLEM_REGISTRY:
        known = ", ".join(sorted(PROBLEM_REGISTRY))
        raise KeyError(f"Unknown problem {name!r}. Known: {known}")
    cfg = config or ProblemConfig()
    if key is None:
        key = jax.random.PRNGKey(cfg.seed)
    return PROBLEM_REGISTRY[name]().build(cfg, key)
