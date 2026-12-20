"""How a set of points is spread: over the unit cube, then mapped to a problem's domain.

A ``PointSampler`` spreads ``n`` points over [0, 1)^d. A ``Region`` maps the unit cube to
the domain of a problem: an affine map for a box, the inverse normal CDF for the Gaussian
space of the HJB problems. So every spread works for every problem.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from scipy.stats import qmc


@dataclass(frozen=True)
class Region:
    """Where points live: their dimension and the map from the unit cube.

    ``time_first``: coordinate 0 is time, as in jinns' evolution problems.
    ``bounded``: ``from_unit`` maps the faces of the cube to the edges of the domain (a box),
    so points can be put on them (``edges``).
    """

    dim: int
    from_unit: Callable[[np.ndarray], np.ndarray]
    time_first: bool = False
    bounded: bool = True

    @classmethod
    def box(cls, lo: Sequence[float], hi: Sequence[float], time_first: bool = False) -> Region:
        """The box ``[lo, hi]``, points spread as in the unit cube."""
        low, high = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
        if low.shape != high.shape or low.ndim != 1:
            raise ValueError("lo and hi must be 1-D and of the same length")
        return cls(int(low.size), lambda u: low + (high - low) * u, time_first=time_first)

    def edges(self, initial: int = 0, boundary: int = 0) -> np.ndarray:
        """Evenly spaced points, ends included, on the edges of a 2-D box: ``initial`` on
        the line at the first time (time-first regions only) and ``boundary`` on each line
        at either end of a space coordinate. Points at corners appear on both lines."""
        if not self.bounded:
            raise ValueError("edge points need a region with edges (a box)")
        if self.dim != 2:
            raise ValueError(f"edge points lie on lines, so they need a 2-D box, not {self.dim}-D")
        if initial and not self.time_first:
            raise ValueError("initial edge points need a region whose first coordinate is time")
        lines = [(0, 0.0, initial)] if initial else []
        space = range(1 if self.time_first else 0, self.dim)
        lines += [(axis, end, boundary) for axis in space for end in (0.0, 1.0) if boundary]
        rows = []
        for axis, end, n in lines:
            u = np.empty((n, 2))
            u[:, axis] = end
            u[:, 1 - axis] = np.linspace(0.0, 1.0, n)
            rows.append(u)
        if not rows:
            return np.empty((0, self.dim))
        return np.asarray(self.from_unit(np.concatenate(rows)), dtype=float)


class PointSampler(ABC):
    """Spreads points over the unit cube."""

    name: ClassVar[str]

    @abstractmethod
    def unit(self, rng: np.random.Generator, n: int, dim: int) -> np.ndarray:
        """``n`` points of [0, 1)^dim, shape ``(n, dim)``."""

    def draw(self, rng: np.random.Generator, n: int, region: Region) -> np.ndarray:
        """``n`` points of ``region``."""
        return np.asarray(region.from_unit(self.unit(rng, int(n), region.dim)), dtype=float)


class UniformPoints(PointSampler):
    """Independent uniform points (plain Monte Carlo)."""

    name = "uniform"

    def unit(self, rng: np.random.Generator, n: int, dim: int) -> np.ndarray:
        return rng.random((n, dim))


class LatinHypercube(PointSampler):
    """Latin hypercube: in every coordinate, one point in each of ``n`` equal slices.

    Raissi, Perdikaris and Karniadakis (2019) drew their collocation points this way.
    """

    name = "lhs"

    def unit(self, rng: np.random.Generator, n: int, dim: int) -> np.ndarray:
        return qmc.LatinHypercube(d=dim, rng=rng).random(n)


class SobolPoints(PointSampler):
    """Scrambled Sobol sequence, a new scramble at every draw. Most even when ``n`` is a
    power of 2 (scipy warns otherwise)."""

    name = "sobol"

    def unit(self, rng: np.random.Generator, n: int, dim: int) -> np.ndarray:
        return qmc.Sobol(d=dim, scramble=True, rng=rng).random(n)


class HaltonPoints(PointSampler):
    """Scrambled Halton sequence, a new scramble at every draw."""

    name = "halton"

    def unit(self, rng: np.random.Generator, n: int, dim: int) -> np.ndarray:
        return qmc.Halton(d=dim, scramble=True, rng=rng).random(n)


POINT_SAMPLERS: dict[str, type[PointSampler]] = {
    cls.name: cls for cls in (UniformPoints, LatinHypercube, SobolPoints, HaltonPoints)
}


def make_points(spec: str | PointSampler) -> PointSampler:
    """The point sampler named ``spec`` (or ``spec`` itself)."""
    if isinstance(spec, PointSampler):
        return spec
    if spec not in POINT_SAMPLERS:
        raise ValueError(f"unknown points {spec!r}. Known: {', '.join(POINT_SAMPLERS)}")
    return POINT_SAMPLERS[spec]()
