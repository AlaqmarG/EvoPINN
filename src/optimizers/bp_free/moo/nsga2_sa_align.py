"""NSGA-II with neuron-aligned crossover and self-adaptive Gaussian mutation (MOO/BP-free).

``nsga2_sa_gm_without_x`` with recombination: the hidden units of the second parent are
first reordered to match the first, then whole units are exchanged
(``recombination="units"``) or the aligned parents are averaged (``"average"``), and the
children are mutated as in ``nsga2_sa_gm_without_x``
(``src/optimizers/bp_free/weight_space.py``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pymoo.core.crossover import Crossover

from src.optimizers.bp_free.moo.nsga2_sa_gm_without_x import NSGA2SAGMWithoutXOptimizer
from src.optimizers.bp_free.weight_space import AlignedCrossover, linear_layers


@dataclass
class NSGA2SAAlignOptimizer(NSGA2SAGMWithoutXOptimizer):
    """``crossover_prob``: probability that a pair recombines (otherwise both are
    copied). ``recombination``: ``"units"`` or ``"average"``."""

    name: str = "nsga2_sa_align"
    crossover_prob: float = 1.0
    recombination: str = "units"

    def crossover(self, fitness: Any, n_var: int) -> Crossover:
        return AlignedCrossover(
            linear_layers(fitness),
            n_var,
            recombination=self.recombination,
            prob=self.crossover_prob,
            sigma_init=self.sigma_init,
        )
