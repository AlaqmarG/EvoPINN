"""All BP-free methods start from the same population: x0, then uniform draws."""

from __future__ import annotations

import numpy as np
import pytest

from src.optimizers.bp_free.init import (
    INIT_HIGH,
    INIT_LOW,
    initial_population,
    uniform_population,
)
from src.optimizers.bp_free.moo._pymoo_loop import _use_shared_init


def test_uniform_population_range_and_seed():
    X = uniform_population(3, 128, 50)
    assert X.shape == (128, 50)
    assert X.min() >= INIT_LOW and X.max() <= INIT_HIGH
    np.testing.assert_array_equal(X, uniform_population(3, 128, 50))
    assert not np.array_equal(X, uniform_population(4, 128, 50))
    # A smaller population is the first rows of a larger one (same seed).
    np.testing.assert_array_equal(uniform_population(3, 9, 50), X[:9])
    with pytest.raises(ValueError):
        uniform_population(0, 2, 2, low=0.5, high=0.5)


def test_initial_population_keeps_x0_as_member_0():
    x0 = np.full(50, 3.0)  # outside the uniform range, so it is easy to spot
    X = initial_population(x0, 3, 128)
    np.testing.assert_array_equal(X[0], x0)
    np.testing.assert_array_equal(X[1:], uniform_population(3, 128, 50)[1:])


@pytest.mark.parametrize("algo", ["nsga2", "nsga3", "mopso", "ga"])
def test_pymoo_algorithms_use_the_uniform_start(algo):
    from pymoo.core.problem import Problem

    if algo == "nsga2":
        from pymoo.algorithms.moo.nsga2 import NSGA2 as A
        a = A(pop_size=8)
    elif algo == "nsga3":
        from pymoo.algorithms.moo.nsga3 import NSGA3
        from pymoo.util.ref_dirs import get_reference_directions
        a = NSGA3(ref_dirs=get_reference_directions("das-dennis", 3, n_partitions=2), pop_size=8)
    elif algo == "mopso":
        from pymoo.algorithms.moo.mopso_cd import MOPSO_CD
        a = MOPSO_CD(pop_size=8)
    else:
        from pymoo.algorithms.soo.nonconvex.ga import GA
        a = GA(pop_size=8)

    x0 = np.linspace(-0.2, 0.2, 6)
    _use_shared_init(a, x0=x0, seed=5, low=INIT_LOW, high=INIT_HIGH)
    owner = getattr(a, "initialization", None) or a  # MOPSO-CD has no initialization
    sampling = getattr(owner, "sampling", None)
    assert sampling is not None
    prob = Problem(n_var=6, n_obj=1, xl=-2.0, xu=2.0)
    X = sampling(prob, 8).get("X")
    np.testing.assert_allclose(X, initial_population(x0, 5, 8))
    np.testing.assert_allclose(X[0], x0)
