"""The collocation points of a run: how they are set before training and changed during it.

A ``Sampling`` draws the starting points with its ``PointSampler`` and, through
``update``, gives new points as training goes. With ``edges``, some of the points sit on
the edges of the domain, evenly spaced, and stay there. The PDE loss is a Monte Carlo estimate of
the residual's integral over the domain, so a fixed set is one frozen estimate the network
can fit while the residual stays large between the points, and new points give a fresh
estimate each time.

To add a method, subclass ``Sampling``, set ``name``, ``changes`` and ``adaptive``,
override ``update`` and add the class to ``SAMPLINGS``. Residual-based methods (RAR, RAD
and RAR-D, R3, importance sampling) set ``adaptive = True``: ``update`` then gets
``residual``, which gives |N[u](x)| of the current solution at any points.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, ClassVar

import numpy as np

from src.sampling.points import PointSampler, Region, make_points

Residual = Callable[[np.ndarray], np.ndarray]


class Sampling:
    """Base: draws the starting points and never changes them.

    ``changes``: whether ``update`` ever gives new points. Only optimizers that score
    each step on its own can follow them (``src.optimizers.RESAMPLING_OPTIMIZERS``).
    ``adaptive``: whether ``update`` uses the residual of the current solution.
    """

    name: ClassVar[str] = ""
    changes: ClassVar[bool] = False
    adaptive: ClassVar[bool] = False

    def __init__(
        self, points: str | PointSampler = "uniform", edges: dict[str, int] | None = None
    ) -> None:
        self.points = make_points(points)
        self.edges = _edge_counts(edges)

    def draw(self, rng: np.random.Generator, n: int, region: Region) -> np.ndarray:
        """``n`` points: those on the edges (``Region.edges``, fixed) and the rest spread
        by ``points``."""
        edge = region.edges(**self.edges) if self.edges else np.empty((0, region.dim))
        if len(edge) >= n:
            raise ValueError(f"{len(edge)} edge points leave none of the {n} collocation points")
        return np.concatenate([self.points.draw(rng, n - len(edge), region), edge])

    def initial(self, rng: np.random.Generator, n: int, region: Region) -> np.ndarray:
        """The ``n`` points training starts from (also those the result is scored on)."""
        return self.draw(rng, n, region)

    def update(
        self,
        rng: np.random.Generator,
        step: int,
        points: np.ndarray,
        region: Region,
        residual: Residual | None = None,
    ) -> np.ndarray | None:
        """Points for step ``step`` (from 0), or ``None`` to keep ``points``.

        ``residual(x)``, for adaptive methods only: |N[u](x)| of the current solution at
        the points ``x``, one value per point.
        """
        return None

    def describe(self) -> dict[str, Any]:
        edges = {"edges": dict(self.edges)} if self.edges else {}
        return {"name": self.name, "points": self.points.name, **edges}

    def __repr__(self) -> str:
        args = ", ".join(f"{k}={v!r}" for k, v in self.describe().items() if k != "name")
        return f"{type(self).__name__}({args})"


class Fixed(Sampling):
    """One set drawn before training and kept. With ``points="lhs"`` and ``edges`` this is
    the setup of Raissi, Perdikaris and Karniadakis (2019)."""

    name = "fixed"


class Resample(Sampling):
    """A new set every ``every`` steps, drawn like the first (random resampling, Random-R
    in Wu et al. 2023, and the Deep Galerkin Method with ``every=1``). Edge points stay."""

    name = "resample"
    changes = True

    def __init__(
        self,
        points: str | PointSampler = "uniform",
        every: int = 1,
        edges: dict[str, int] | None = None,
    ) -> None:
        super().__init__(points, edges)
        if int(every) < 1:
            raise ValueError("every must be at least 1")
        self.every = int(every)

    def update(
        self,
        rng: np.random.Generator,
        step: int,
        points: np.ndarray,
        region: Region,
        residual: Residual | None = None,
    ) -> np.ndarray | None:
        if step == 0 or step % self.every:
            return None
        return self.draw(rng, len(points), region)

    def describe(self) -> dict[str, Any]:
        return {**super().describe(), "every": self.every}


def _edge_counts(edges: dict[str, int] | None) -> dict[str, int]:
    counts = dict(edges or {})
    unknown = set(counts) - {"initial", "boundary"}
    if unknown:
        raise ValueError(f"edges takes initial and boundary, not {', '.join(sorted(unknown))}")
    if any(int(v) < 0 for v in counts.values()):
        raise ValueError("edge point counts must be at least 0")
    return {k: int(v) for k, v in counts.items() if int(v)}


SAMPLINGS: dict[str, type[Sampling]] = {cls.name: cls for cls in (Fixed, Resample)}


def make_sampling(spec: dict[str, Any] | Sampling | None) -> Sampling | None:
    """The sampling a config's ``problem.sampling`` asks for, ``None`` without one.

    ``spec`` is ``{"name": ..., "points": ..., **options}``. ``name`` defaults to
    ``"fixed"`` and ``points`` to ``"uniform"``.
    """
    if spec is None or isinstance(spec, Sampling):
        return spec
    options = dict(spec)
    name = options.pop("name", "fixed")
    if name not in SAMPLINGS:
        raise ValueError(f"unknown sampling {name!r}. Known: {', '.join(SAMPLINGS)}")
    try:
        return SAMPLINGS[name](**options)
    except TypeError as err:
        raise ValueError(f"sampling {name!r}: {err}") from None
