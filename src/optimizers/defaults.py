"""Default optimizer hyperparameters (written into generated YAML configs)."""

from __future__ import annotations

from typing import Any

from src.optimizers.bp_free.init import INIT_HIGH, INIT_LOW

# Keys match optimizer dataclass fields; override per run in configs/*/optimizer/kwargs.

DEFAULT_OPTIMIZER_KWARGS: dict[str, dict[str, Any]] = {

    "adam": {"learning_rate": 0.001, "verbose": False},

    "ngd": {"verbose": False},
    # Shared by SOO/BP and MOO/BP (with adam above).
    "sgd": {"learning_rate": 0.01, "verbose": False},
    "sgd_nesterov": {"learning_rate": 0.01, "momentum": 0.9, "verbose": False},
    "lbfgs": {"learning_rate": 1.0, "history_size": 10, "linesearch_steps": 20, "verbose": False},

    "ssbfgs": {"verbose": False},

    "adam_lbfgs": {
        "learning_rate": 0.001,
        "adam_fraction": 0.5,
        "lbfgs_learning_rate": 1.0,
        "history_size": 10,
        "verbose": False,
    },

    # Wang et al. 2022, Section 6.1.
    "adam_adversarial": {
        "learning_rate": 7e-4,
        "inner_steps": 20,
        "inner_step_size": 0.05,
        "n_domain": 100,
        "n_initial": 100,
        "verbose": False,
    },

    "cmaes": {
        "init_low": INIT_LOW,
        "init_high": INIT_HIGH,
        "sigma_init": 0.01,
    },

    "xnes": {
        "init_low": INIT_LOW,
        "init_high": INIT_HIGH,
        "sigma_init": 0.01,
        "learning_rate_mean": 1.0,
        "std_lr_scale": 1.0,
    },

    "sep_cmaes": {
        "init_low": INIT_LOW,
        "init_high": INIT_HIGH,
        "sigma_init": 0.01,
        "cov_lr_power": 0.0,
    },

    "snes": {
        "init_low": INIT_LOW,
        "init_high": INIT_HIGH,
        "sigma_init": 0.01,
        "learning_rate_mean": 1.0,
        "std_lr_scale": 1.0,
    },

    "pgpe": {
        "init_low": INIT_LOW,
        "init_high": INIT_HIGH,
        "sigma_init": 0.01,
        "learning_rate": 0.01,
        "max_velocity": 0.02,
        "std_lr": 0.1,
        "std_max_change": 0.2,
    },

    "lm_maes": {
        "init_low": INIT_LOW,
        "init_high": INIT_HIGH,
        "sigma_init": 0.01,
        "max_c_c": 1.0,
    },

    "openes": {
        "init_low": INIT_LOW,
        "init_high": INIT_HIGH,
        "sigma_init": 0.01,
        "learning_rate": 0.001,
        "optimizer": "sgd",
        "use_antithetic_sampling": True,

    },

    "de": {
        "init_low": INIT_LOW,
        "init_high": INIT_HIGH,
        "cr_prob": 0.9,
        "diff_weight": 0.8,
        "elitism": True,
        "num_diff": 1,

    },

    "ga": {
        "init_low": INIT_LOW,
        "init_high": INIT_HIGH,
        "sigma_init": 0.01,
        "cr_prob": 0.5,

    },

    "ga_sbxpm": {
        "init_low": INIT_LOW,
        "init_high": INIT_HIGH,
        "xl": -2.0,
        "xu": 2.0,
        "crossover_prob": 0.9,
        "crossover_eta": 15.0,
        "mutation_prob": 0.9,
        "mutation_eta": 20.0,

    },

    "pso": {
        "init_low": INIT_LOW,
        "init_high": INIT_HIGH,
        "inertia": 0.75,
        "cognitive": 1.5,
        "social": 2.0,

    },

    "random_search": {
        "init_low": INIT_LOW,
        "init_high": INIT_HIGH,
    },

    "nsga2": {
        "init_low": INIT_LOW,
        "init_high": INIT_HIGH,
        "xl": -2.0,
        "xu": 2.0,
        "crossover_prob": 1.0,
        "crossover_eta": 30.0,
        "mutation_prob": 0.9,
        "mutation_eta": 20.0,
    },

    # NSGA-II with variation for network weights (src/optimizers/bp_free/weight_space.py).
    "nsga2_sa_gm_without_x": {
        "init_low": INIT_LOW,
        "init_high": INIT_HIGH,
        "sigma_init": 0.01,
        "layer_scaled": False,
    },

    "nsga2_sa_align": {
        "init_low": INIT_LOW,
        "init_high": INIT_HIGH,
        "sigma_init": 0.01,
        "layer_scaled": False,
        "crossover_prob": 1.0,
        "recombination": "units",
    },

    "nsga3": {
        "init_low": INIT_LOW,
        "init_high": INIT_HIGH,
        "xl": -2.0,
        "xu": 2.0,
        "n_partitions": 12,
        "crossover_prob": 1.0,
        "crossover_eta": 30.0,
        "mutation_prob": 0.9,
        "mutation_eta": 20.0,
    },

    "mopso": {
        "init_low": INIT_LOW,
        "init_high": INIT_HIGH,
        "xl": -2.0,
        "xu": 2.0,
        "archive_size": 80,
        "inertia": 0.6,
        "cognitive": 2.0,
        "social": 2.0,
        "max_velocity_rate": 0.05,  # pymoo default 0.5 is too large for weights
    },

}

def optimizer_kwargs(name: str) -> dict[str, Any]:

    """Return a copy of default kwargs for ``name``."""

    return dict(DEFAULT_OPTIMIZER_KWARGS.get(name.lower().strip(), {}))

