"""Problem classes, their objectives and metrics, and the factory for jinns-backed PINNs.

Every problem belongs to one class, which fixes the loss terms it is trained on:

- ``EvolutionProblem``: time-dependent on a bounded domain. PDE, initial and boundary
  conditions.
- ``SteadyProblem``: boundary-value problem without time. PDE and boundary condition.
- ``TerminalValueProblem``: on the whole space, with a terminal condition and no boundary.
  PDE and terminal condition.

The objective vector, its weights, the nadir, the hypervolume, the loss histories and the
test losses all follow ``objectives``. A problem adds its own measures of the solution
by overriding ``solution_metrics``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from src.sampling import Region, Sampling


@dataclass(frozen=True)
class Objective:
    """One loss term the optimizers minimize.

    ``key`` names it in loss histories, ``metrics.json``, W&B and ``loss_history.npz``.
    ``term`` is the field of jinns' loss terms that holds it. ``short`` names its test
    loss and report column, and ``label`` is its name in plots and tables.
    """

    key: str
    term: str
    short: str
    label: str


PDE = Objective("dyn_loss", "dyn_loss", "pde", "PDE")
IC = Objective("initial_condition", "initial_condition", "ic", "IC")
BC = Objective("boundary_loss", "boundary_loss", "bc", "BC")
# Time runs backwards in these problems, so jinns holds the terminal condition as its
# initial condition.
TC = Objective("terminal_condition", "initial_condition", "tc", "TC")

OBJECTIVES: dict[str, Objective] = {o.key: o for o in (PDE, IC, BC, TC)}

# Seeds the interior points of ``ProblemConfig.sampling``, with the run's seed.
SAMPLING_STREAM = 11
DTYPES = ("float32", "float64")


def precision(dtype: str) -> Any:
    """Context in which JAX makes ``dtype`` arrays by default: a run in ``dtype`` builds
    its problem and trains inside it."""
    if dtype not in DTYPES:
        raise ValueError(f"unknown dtype {dtype!r}. Known: {', '.join(DTYPES)}")
    return jax.enable_x64(dtype == "float64")


@dataclass
class ProblemConfig:
    """Shared knobs for PDE problem construction."""

    seed: int = 0
    width: int = 32
    depth: int = 3
    # Network: ``"default"`` (equinox) or ``"xavier"`` weights, and whether the inputs are
    # mapped from the problem's box to [-1, 1] (``src.networks.mlp.create_pinn_mlp``).
    weight_init: str = "default"
    scale_inputs: bool = False
    # Precision of the network and of training (``precision``). Solution errors are in
    # float64 either way.
    dtype: str = "float64"
    n_domain: int = 256
    n_boundary: int = 128
    n_initial: int = 128
    domain_batch_size: int | None = None
    border_batch_size: int | None = None
    initial_batch_size: int | None = None
    tmax: float = 1.0
    # How the interior (collocation) points are drawn and changed (``src.sampling``).
    # None keeps the points the problem draws itself (uniform, with the run's key).
    sampling: Sampling | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class ProblemBundle:
    """Fully constructed PINN problem ready for training / fitness.

    ``definition`` is the problem class instance that built it: it gives the objectives
    and the solution metrics.
    """

    name: str
    u: Any
    params: Any
    data: Any
    loss: Any
    config: ProblemConfig
    definition: PINNProblem | None = None
    eq_param_names: tuple[str, ...] = ()
    u_ref: Callable[[jnp.ndarray], jnp.ndarray] | None = None
    # Problems without a spatial box only: ``(key, n_domain, n_initial)`` -> new points.
    sample_points: Callable[..., tuple[jnp.ndarray, jnp.ndarray]] | None = None
    # Where the interior points live, for ``src.sampling``. None: the box of ``data``.
    region: Region | None = None
    in_size: int = 2  # inputs of the network itself (1 for a steady 1-D problem)
    domain: dict[str, float] = field(
        default_factory=lambda: {
            "xmin": -1.0,
            "xmax": 1.0,
            "tmin": 0.0,
            "tmax": 1.0,
        }
    )

    @property
    def objectives(self) -> tuple[Objective, ...]:
        if self.definition is None:
            raise ValueError(f"{self.name}: the bundle has no problem definition")
        return self.definition.objectives

    @property
    def objective_names(self) -> tuple[str, ...]:
        return tuple(o.key for o in self.objectives)

    def solution_metrics(self, params: Any) -> dict[str, float]:
        """The problem's measures of the solution ``params`` (empty without a reference)."""
        if self.definition is None:
            raise ValueError(f"{self.name}: the bundle has no problem definition")
        return self.definition.solution_metrics(self, params)

    def interior_region(self) -> Region:
        """Where the interior points live: ``region`` if set, else the box of the data
        generator, time first (if any) and then space, as jinns stores the points."""
        if self.region is not None:
            return self.region
        data = self.data
        if not hasattr(data, "min_pts"):
            raise ValueError(f"{self.name}: no region to draw interior points in")
        lo = [float(v) for v in data.min_pts]
        hi = [float(v) for v in data.max_pts]
        if hasattr(data, "tmin"):
            lo, hi = [float(data.tmin), *lo], [float(data.tmax), *hi]
        return Region.box(lo, hi, time_first=hasattr(data, "tmin"))

    @property
    def interior_points(self) -> jnp.ndarray:
        """The interior points of the data generator (jinns calls them ``omega`` in
        steady problems)."""
        return self.data.domain if hasattr(self.data, "domain") else self.data.omega

    def with_interior_points(self, points: Any) -> None:
        """Replace the interior points of the data generator (same number)."""
        old = self.interior_points
        new = jnp.asarray(points, dtype=old.dtype)
        if new.shape != old.shape:
            raise ValueError(f"{self.name}: {new.shape} interior points, expected {old.shape}")
        if hasattr(self.data, "domain"):
            self.data = eqx.tree_at(lambda d: d.domain, self.data, new)
        else:
            self.data = eqx.tree_at(lambda d: d.omega, self.data, new)

    def predict(self, t_x: jnp.ndarray, params: Any | None = None) -> jnp.ndarray:
        p = self.params if params is None else params
        return self.u(t_x, p)


class PINNProblem:
    """A PINN problem: builds its bundle and names its objectives and metrics."""

    name: str = ""
    objectives: tuple[Objective, ...] = ()

    def build(self, config: ProblemConfig, key: jax.Array) -> ProblemBundle:
        raise NotImplementedError

    def solution_metrics(self, bundle: ProblemBundle, params: Any) -> dict[str, float]:
        """Relative L2 error against the reference on a 40 x 80 grid of the (t, x) box.

        Steady problems are viewed as functions of (t, x) by their bundle (see their
        ``u``), so the same grid serves them.
        """
        if bundle.u_ref is None:
            return {}
        from src.metrics.solution_error import relative_l2_error

        t_grid = np.linspace(bundle.domain["tmin"], bundle.domain["tmax"], 40)
        x_grid = np.linspace(bundle.domain["xmin"], bundle.domain["xmax"], 80)
        rel_l2 = relative_l2_error(
            lambda z: bundle.u(z, params), bundle.u_ref, t_grid, x_grid
        )
        return {"relative_l2": float(rel_l2)}


class EvolutionProblem(PINNProblem):
    """Time-dependent problem on a bounded domain: PDE, initial and boundary conditions."""

    objectives = (PDE, IC, BC)


class SteadyProblem(PINNProblem):
    """Boundary-value problem without time: PDE and boundary condition."""

    objectives = (PDE, BC)


class TerminalValueProblem(PINNProblem):
    """Problem on the whole space with a terminal condition and no boundary."""

    objectives = (PDE, TC)


def objectives_from_keys(keys: Any) -> tuple[Objective, ...]:
    """Objectives named by ``keys`` (as stored in ``metrics.json``)."""
    unknown = [k for k in keys if k not in OBJECTIVES]
    if unknown:
        raise KeyError(f"Unknown objectives {unknown}. Known: {', '.join(OBJECTIVES)}")
    return tuple(OBJECTIVES[k] for k in keys)


def build_problem(name: str, config: ProblemConfig | None = None, key: jax.Array | None = None) -> ProblemBundle:
    """Construct a registered problem by name."""
    from src.problems import PROBLEM_REGISTRY

    if name not in PROBLEM_REGISTRY:
        known = ", ".join(sorted(PROBLEM_REGISTRY))
        raise KeyError(f"Unknown problem {name!r}. Known: {known}")
    cfg = config or ProblemConfig()
    if key is None:
        key = jax.random.PRNGKey(cfg.seed)
    bundle = PROBLEM_REGISTRY[name]().build(cfg, key)
    if cfg.sampling is not None:
        rng = np.random.default_rng([cfg.seed, SAMPLING_STREAM])
        n = int(bundle.interior_points.shape[0])
        bundle.with_interior_points(cfg.sampling.initial(rng, n, bundle.interior_region()))
    return bundle
