"""Random search control (SOO/BP-free)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from evosax.algorithms.distribution_based.base import DistributionBasedAlgorithm, Params, State

from src.optimizers.base import Budget, RunResult
from src.optimizers.bp_free.init import INIT_HIGH, INIT_LOW, initial_population
from src.optimizers.bp_free.soo._evosax_loop import run_distribution_based


class UniformSampler(DistributionBasedAlgorithm):
    """Random search as an evosax strategy, so it runs in the same loop.

    The first generation is ``start``; every later one is a uniform draw from
    ``[low, high]``. evosax's base class keeps the best solution (NaN never counts).
    """

    def __init__(self, start: np.ndarray, low: float, high: float):
        super().__init__(population_size=len(start), solution=start[0])
        self.start = jnp.asarray(start)
        self.low, self.high = low, high

    @property
    def _default_params(self) -> Params:
        return Params()

    def _init(self, key: jax.Array, params: Params) -> State:
        return State(
            mean=self.start[0],
            best_solution=self.start[0],
            best_fitness=jnp.inf,
            generation_counter=0,
        )

    def _ask(self, key: jax.Array, state: State, params: Params) -> tuple[jax.Array, State]:
        fresh = jax.random.uniform(
            key, self.start.shape, self.start.dtype, minval=self.low, maxval=self.high
        )
        return jnp.where(state.generation_counter == 0, self.start, fresh), state

    def _tell(
        self, key: jax.Array, population: Any, fitness: jax.Array, state: State, params: Params
    ) -> State:
        return state


@dataclass
class RandomSearchOptimizer:
    """Draw ``population_size`` fresh networks per generation and keep the best ever.

    Control for the population methods. Generation 1 is the shared BP-free start
    (``x0`` plus uniform draws in ``[init_low, init_high]``, the same networks DE, GA and
    PSO start from). Every later generation is a new uniform draw from the same box, with
    no learning between generations. ``best_theta`` is the best network seen and
    ``best_fitness`` is its fitness. Evaluations: ``steps * population_size``, as for
    CMA-ES and Open-ES.
    """

    name: str = "random_search"

    seed: int = 0
    init_low: float = INIT_LOW
    init_high: float = INIT_HIGH

    def minimize(self, fitness: Any, x0: np.ndarray, budget: Budget) -> RunResult:
        start = initial_population(
            x0, self.seed, budget.population_size, self.init_low, self.init_high
        )
        return run_distribution_based(
            name=self.name,
            es=UniformSampler(start, self.init_low, self.init_high),
            fitness_fn=fitness,
            x0=x0,
            budget=budget,
            seed=self.seed,
            init_low=self.init_low,
            init_high=self.init_high,
        )
