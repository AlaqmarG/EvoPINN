"""Tests that YAML optimizer kwargs wire into optimizer instances."""

from __future__ import annotations

import pytest

from evopinn.optimizers import create_optimizer
from evopinn.optimizers.defaults import DEFAULT_OPTIMIZER_KWARGS, optimizer_kwargs
from evopinn.optimizers.soo.ea._optax_factory import build_optax_optimizer


def test_defaults_cover_all_registered_optimizers():
    from evopinn.optimizers import MOO_GD_REGISTRY, MOO_REGISTRY, SOO_REGISTRY

    registered = set(SOO_REGISTRY) | set(MOO_REGISTRY) | set(MOO_GD_REGISTRY)
    assert registered == set(DEFAULT_OPTIMIZER_KWARGS)


def test_create_optimizer_uses_yaml_kwargs():
    opt = create_optimizer("cmaes", seed=0, sigma_init=0.25)
    assert opt.sigma_init == 0.25

    opt = create_optimizer(
        "openes",
        seed=0,
        sigma_init=0.5,
        learning_rate=0.01,
        optimizer="adam",
        use_antithetic_sampling=False,
    )
    assert opt.sigma_init == 0.5
    assert opt.learning_rate == 0.01
    assert opt.optimizer == "adam"
    assert opt.use_antithetic_sampling is False

    opt = create_optimizer(
        "de",
        seed=0,
        cr_prob=0.7,
        mut_rate=0.5,
        elitism=False,
        num_diff=2,
    )
    assert opt.cr_prob == 0.7
    assert opt.diff_weight == 0.5
    assert opt.elitism is False
    assert opt.num_diff == 2

    opt = create_optimizer("ga", seed=0, cr_prob=0.8, sigma_init=0.2)
    assert opt.cr_prob == 0.8
    assert opt.sigma_init == 0.2

    opt = create_optimizer("pso", seed=0, inertia=0.6, cognitive=1.2, social=1.8)
    assert opt.inertia == 0.6
    assert opt.cognitive == 1.2
    assert opt.social == 1.8

    opt = create_optimizer("nsga2", seed=0, xl=-1.0, xu=1.0, sigma_init=0.2)
    assert opt.xl == -1.0
    assert opt.sigma_init == 0.2

    opt = create_optimizer(
        "nsga2",
        seed=0,
        crossover_prob=0.8,
        crossover_eta=12.0,
        mutation_prob=0.85,
        mutation_eta=18.0,
    )
    assert opt.crossover_prob == 0.8
    assert opt.mutation_eta == 18.0

    opt = create_optimizer("nsga3", seed=0, n_partitions=8, crossover_eta=25.0)
    assert opt.n_partitions == 8
    assert opt.crossover_eta == 25.0

    opt = create_optimizer("mopso", seed=0, inertia=0.7, archive_size=120)
    assert opt.inertia == 0.7
    assert opt.archive_size == 120

    opt = create_optimizer("adam", mode="moo", seed=0, learning_rate=0.01)
    assert opt.learning_rate == 0.01


def test_optimizer_kwargs_helper_matches_defaults():
    assert optimizer_kwargs("de")["cr_prob"] == 0.9
    assert optimizer_kwargs("ga")["cr_prob"] == 0.5
    assert optimizer_kwargs("openes")["optimizer"] == "sgd"
    assert optimizer_kwargs("cmaes") == {"sigma_init": 0.1}

    opt = create_optimizer("ga_sbxpm", seed=0, crossover_prob=0.8, mutation_eta=25.0)
    assert opt.crossover_prob == 0.8
    assert opt.mutation_eta == 25.0


def test_build_optax_optimizer_rejects_unknown():
    with pytest.raises(ValueError, match="Unknown Open-ES optimizer"):
        build_optax_optimizer("nesterov", 0.01)
