"""NSGA-II variation operators made for the weights of a network.

SBX and polynomial mutation treat the weights as a box of unrelated variables. Polynomial
mutation changes about one weight per child (probability 1/n each) by a step tied to the
box, which never shrinks. SBX recombines weight by weight, but two networks can compute
the same function with their hidden units in different orders, so it mixes units that do
different jobs. These operators replace both:

- ``SelfAdaptiveGaussianMutation`` moves every weight, ``x + sigma * N(0, I)``. Each
  individual carries its own ``sigma`` (the pymoo attribute ``"sigma"``), which is
  multiplied by ``exp(tau * N(0, 1))`` before each mutation and passed on to its children,
  so selection tunes the step size. Optionally the steps are scaled per layer by
  ``1 / sqrt(fan_in)``, the scale of the default initialization.
- ``CopyParent`` is the crossover of NSGA-II without recombination: each child is a copy
  of one parent with its ``sigma``. pymoo's ``NoCrossover`` returns the parents
  themselves, which the mutation would then change in place.
- ``AlignedCrossover`` first reorders the hidden units of the second parent to match the
  first (Hungarian matching on each unit's incoming weights, bias and outgoing weights,
  layer by layer, which leaves its function unchanged), then recombines whole units or
  averages the aligned parents (Uriot and Izzo 2020, "Safe crossover of neural networks
  through neuron alignment"; Ainsworth et al. 2023, "Git Re-Basin").

None of them clips to the problem's bounds.
"""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from pymoo.core.crossover import Crossover
from pymoo.core.mutation import Mutation
from pymoo.core.population import Population
from pymoo.util import default_random_state
from scipy.optimize import linear_sum_assignment

SIGMA_KEY = "sigma"
RECOMBINATIONS = ("units", "average")


@dataclass(frozen=True)
class LinearLayer:
    """Positions of one linear layer in the flat weight vector."""

    weight: np.ndarray  # (out, in)
    bias: np.ndarray | None  # (out,)

    @property
    def n_units(self) -> int:
        return int(self.weight.shape[0])

    @property
    def fan_in(self) -> int:
        return int(self.weight.shape[1])


def linear_layers(fitness: Any) -> list[LinearLayer]:
    """The linear layers of the network, input to output, as positions in the flat vector.

    Unflattening ``0, 1, ..., n - 1`` with the network's own structure puts each weight's
    flat position where the weight sits. Raises ``ValueError`` unless the network is a
    chain of linear layers holding every weight.
    """
    n = int(fitness.vector_dim())
    positions = fitness.unravel(jnp.arange(n, dtype=jnp.float64))
    modules = [
        leaf
        for leaf in jax.tree_util.tree_leaves(
            positions, is_leaf=lambda x: isinstance(x, eqx.nn.Linear)
        )
        if isinstance(leaf, eqx.nn.Linear)
    ]
    layers = [
        LinearLayer(
            weight=np.rint(np.asarray(m.weight)).astype(int),
            bias=None if m.bias is None else np.rint(np.asarray(m.bias)).astype(int),
        )
        for m in modules
    ]
    if not layers:
        raise ValueError("the network has no linear layers")
    for a, b in pairwise(layers):
        if a.n_units != b.fan_in:
            raise ValueError("the linear layers do not form a chain")
    covered = np.concatenate(
        [np.ravel(x) for lay in layers for x in (lay.weight, lay.bias) if x is not None]
    )
    if not np.array_equal(np.sort(covered), np.arange(n)):
        raise ValueError("the network has weights outside its linear layers")
    return layers


def layer_scale(layers: Sequence[LinearLayer], n: int) -> np.ndarray:
    """Per-weight step scale ``1 / sqrt(fan_in)`` of its layer, with root mean square 1."""
    scale = np.ones(int(n))
    for lay in layers:
        s = 1.0 / np.sqrt(lay.fan_in)
        scale[np.ravel(lay.weight)] = s
        if lay.bias is not None:
            scale[lay.bias] = s
    return scale / np.sqrt(np.mean(scale**2))


def _unit_features(
    x: np.ndarray,
    layers: Sequence[LinearLayer],
    k: int,
    rows_in: np.ndarray | None,
    rows_out: np.ndarray | None,
) -> np.ndarray:
    """Per unit of hidden layer ``k``: incoming weights (inputs in the order ``rows_in``),
    bias and, if ``rows_out`` is given, outgoing weights (next units in that order)."""
    lay, nxt = layers[k], layers[k + 1]
    w_in = x[lay.weight] if rows_in is None else x[lay.weight][:, rows_in]
    parts = [w_in]
    if lay.bias is not None:
        parts.append(x[lay.bias][:, None])
    if rows_out is not None:
        parts.append(x[nxt.weight][rows_out].T)
    return np.concatenate(parts, axis=1)


def _match(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``perm`` with row ``perm[i]`` of ``b`` assigned to row ``i`` of ``a`` (least
    squared distance in total)."""
    cost = ((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=-1)
    return linear_sum_assignment(cost)[1]


def unit_permutations(
    ref: np.ndarray, other: np.ndarray, layers: Sequence[LinearLayer], max_sweeps: int = 20
) -> list[np.ndarray]:
    """For each hidden layer, the order of ``other``'s units that best matches ``ref``'s.

    The weight matching of Git Re-Basin. A first pass from the input matches units on
    their incoming weights and bias. Then sweeps over the layers match each on incoming
    and outgoing weights and bias, with the neighbouring layers in their current order,
    until no order changes.
    """
    hidden = range(len(layers) - 1)
    perms: list[np.ndarray] = []
    for k in hidden:
        rows_in = perms[k - 1] if k > 0 else None
        perms.append(
            _match(
                _unit_features(ref, layers, k, None, None),
                _unit_features(other, layers, k, rows_in, None),
            )
        )
    identity_out = np.arange(layers[-1].n_units)
    for _ in range(max_sweeps):
        changed = False
        for k in hidden:
            rows_in = perms[k - 1] if k > 0 else None
            rows_out = perms[k + 1] if k + 1 < len(perms) else identity_out
            new = _match(
                _unit_features(ref, layers, k, None, np.arange(layers[k + 1].n_units)),
                _unit_features(other, layers, k, rows_in, rows_out),
            )
            if not np.array_equal(new, perms[k]):
                perms[k], changed = new, True
        if not changed:
            break
    return perms


def align_units(ref: np.ndarray, other: np.ndarray, layers: Sequence[LinearLayer]) -> np.ndarray:
    """``other`` with the hidden units of each layer reordered to match those of ``ref``
    (``unit_permutations``). Each unit keeps its incoming and outgoing weights, so the
    network computes the same function."""
    out = np.array(other, dtype=float, copy=True)
    for lay, nxt, perm in zip(layers[:-1], layers[1:], unit_permutations(ref, other, layers)):
        out[lay.weight] = out[lay.weight][perm]
        if lay.bias is not None:
            out[lay.bias] = out[lay.bias][perm]
        out[nxt.weight] = out[nxt.weight][:, perm]
    return out


def unit_index(layers: Sequence[LinearLayer], n: int) -> np.ndarray:
    """For each weight, the unit it feeds (its row of the weight matrix, or its bias),
    numbered across all layers."""
    owner = np.full(int(n), -1)
    first = 0
    for lay in layers:
        units = first + np.arange(lay.n_units)
        owner[lay.weight] = units[:, None]
        if lay.bias is not None:
            owner[lay.bias] = units
        first += lay.n_units
    return owner


def sigmas_of(pop: Population, default: float) -> np.ndarray:
    """Step size of each individual, ``default`` where none is set yet."""
    values = np.atleast_1d(np.asarray(pop.get(SIGMA_KEY), dtype=object))
    return np.array([default if v is None else float(v) for v in values], dtype=float)


def _rng(random_state: np.random.Generator | None) -> np.random.Generator:
    return random_state if random_state is not None else np.random.default_rng()


def _offspring(X: np.ndarray, sigma: np.ndarray) -> Population:
    off = Population.new("X", np.asarray(X, dtype=float))
    off.set(SIGMA_KEY, np.asarray(sigma, dtype=float))
    return off


class SelfAdaptiveGaussianMutation(Mutation):
    """``x + sigma * scale * N(0, I)`` on every weight, with a self-adapted ``sigma``.

    ``tau`` defaults to ``1 / sqrt(2 n)``. ``sigma`` stays within ``[sigma_min,
    sigma_max]``.
    """

    def __init__(
        self,
        sigma_init: float = 0.01,
        tau: float | None = None,
        scale: np.ndarray | None = None,
        sigma_min: float = 1e-8,
        sigma_max: float = 1.0,
    ) -> None:
        super().__init__(prob=1.0)
        if not 0 < sigma_min <= sigma_init <= sigma_max:
            raise ValueError("need 0 < sigma_min <= sigma_init <= sigma_max")
        self.sigma_init = float(sigma_init)
        self.tau = tau
        self.scale = None if scale is None else np.asarray(scale, dtype=float)
        self.sigma_min = float(sigma_min)
        self.sigma_max = float(sigma_max)

    @default_random_state
    def do(self, problem, pop, inplace=True, *args, random_state=None, **kwargs):
        rng = _rng(random_state)
        if not inplace:
            pop = deepcopy(pop)
        X = np.asarray(pop.get("X"), dtype=float).reshape(len(pop), -1)
        n = X.shape[1]
        tau = self.tau if self.tau is not None else 1.0 / np.sqrt(2.0 * n)
        sigma = sigmas_of(pop, self.sigma_init) * np.exp(tau * rng.normal(size=len(X)))
        sigma = np.clip(sigma, self.sigma_min, self.sigma_max)
        steps = rng.normal(size=X.shape)
        if self.scale is not None:
            steps = steps * self.scale
        pop.set("X", X + sigma[:, None] * steps)
        pop.set(SIGMA_KEY, sigma)
        return pop


class CopyParent(Crossover):
    """No recombination: each child is a new copy of one parent, with its ``sigma``."""

    def __init__(self, sigma_init: float = 0.01) -> None:
        super().__init__(n_parents=1, n_offsprings=1, prob=1.0)
        self.sigma_init = float(sigma_init)

    def do(self, problem, pop, parents=None, *args, random_state=None, **kwargs):
        if parents is not None:
            pop = [pop[mating] for mating in parents]
        chosen = Population.create(*[mating[0] for mating in pop])
        X = np.asarray(chosen.get("X"), dtype=float).reshape(len(chosen), -1)
        return _offspring(X, sigmas_of(chosen, self.sigma_init))


class AlignedCrossover(Crossover):
    """Two children from two parents whose hidden units are aligned first.

    ``recombination="units"`` gives each unit (its incoming weights and bias) of the first
    child to one parent at random and the same unit of the second child to the other.
    ``"average"`` blends them, ``a * p1 + (1 - a) * p2`` and ``(1 - a) * p1 + a * p2``
    with ``a ~ U(0, 1)``. Both children get the geometric mean of the parents' ``sigma``.
    A pair that does not cross (probability ``1 - prob``) gives copies of the parents.
    """

    def __init__(
        self,
        layers: Sequence[LinearLayer],
        n_var: int,
        recombination: str = "units",
        prob: float = 1.0,
        sigma_init: float = 0.01,
    ) -> None:
        super().__init__(n_parents=2, n_offsprings=2, prob=prob)
        if recombination not in RECOMBINATIONS:
            raise ValueError(f"recombination must be one of {RECOMBINATIONS}")
        self.layers = list(layers)
        self.owner = unit_index(self.layers, n_var)
        self.n_units = int(self.owner.max()) + 1
        self.recombination = recombination
        self.cross_prob = float(prob)
        self.sigma_init = float(sigma_init)

    def recombine(
        self, p1: np.ndarray, p2: np.ndarray, random_state: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        """Children of ``p1`` and ``p2``, after aligning ``p2`` to ``p1``."""
        p2 = align_units(p1, p2, self.layers)
        if self.recombination == "units":
            take = (random_state.random(self.n_units) < 0.5)[self.owner]
            return np.where(take, p1, p2), np.where(take, p2, p1)
        a = random_state.random()
        return a * p1 + (1 - a) * p2, (1 - a) * p1 + a * p2

    @default_random_state
    def do(self, problem, pop, parents=None, *args, random_state=None, **kwargs):
        if parents is not None:
            pop = [pop[mating] for mating in parents]
        rng = _rng(random_state)
        X, sigma = [], []
        for mating in pop:
            pair = Population.create(*mating)
            p = np.asarray(pair.get("X"), dtype=float).reshape(2, -1)
            s = sigmas_of(pair, self.sigma_init)
            if rng.random() < self.cross_prob:
                c1, c2 = self.recombine(p[0], p[1], rng)
                s = np.full(2, np.sqrt(s[0] * s[1]))
            else:
                c1, c2 = p[0].copy(), p[1].copy()
            X.extend([c1, c2])
            sigma.extend(s)
        return _offspring(np.asarray(X), np.asarray(sigma))
