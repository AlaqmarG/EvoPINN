"""MOPSO-CD personal-best fix and defaults."""

from __future__ import annotations

import numpy as np
from pymoo.core.population import Population

from src.optimizers import create_optimizer
from src.optimizers.bp_free.moo.mopso import MOPSOCD


def _algo_with_pbest(F_old):
    a = MOPSOCD(pop_size=len(F_old))
    a.random_state = np.random.default_rng(0)
    a.pbest = Population.new("X", np.zeros((len(F_old), 2)), "F", np.asarray(F_old, float))
    a.pbest_f = np.asarray(F_old, float).copy()
    return a


def test_pbest_moves_when_new_dominates_and_stays_when_dominated():
    a = _algo_with_pbest([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]])
    new = Population.new("X", np.ones((2, 2)), "F", np.array([[0.5, 0.5, 0.5], [2.0, 2.0, 2.0]]))
    a._update_pbest(new)
    np.testing.assert_array_equal(a.pbest_f, [[0.5, 0.5, 0.5], [1.0, 1.0, 1.0]])


def test_pbest_takes_mutually_nondominated_positions_about_half_the_time():
    n = 400
    a = _algo_with_pbest(np.tile([1.0, 2.0, 3.0], (n, 1)))
    new = Population.new("X", np.ones((n, 2)), "F", np.tile([3.0, 2.0, 1.0], (n, 1)))
    a._update_pbest(new)
    assert a.pbest_f is not None
    taken = (a.pbest_f[:, 0] == 3.0).mean()
    assert 0.35 < taken < 0.65  # pymoo's own update never takes them


def test_mopso_default_velocity_rate():
    assert create_optimizer("mopso", seed=0).max_velocity_rate == 0.05
