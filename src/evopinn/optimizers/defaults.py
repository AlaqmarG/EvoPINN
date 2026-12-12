"""Default optimizer hyperparameters (written into generated YAML configs)."""



from __future__ import annotations



from typing import Any



# Keys match optimizer dataclass fields; override per run in configs/*/optimizer/kwargs.

DEFAULT_OPTIMIZER_KWARGS: dict[str, dict[str, Any]] = {

    "adam": {"learning_rate": 0.001, "verbose": False},

    "ngd": {"verbose": False},
    # MOO/GD inner optimizers (adam above is shared with SOO/GD).
    "sgd": {"learning_rate": 0.01, "verbose": False},
    "sgd_nesterov": {"learning_rate": 0.01, "momentum": 0.9, "verbose": False},
    "lbfgs": {"learning_rate": 1.0, "history_size": 10, "verbose": False},

    "ssbfgs": {"verbose": False},

    "cmaes": {"sigma_init": 0.1},

    "openes": {

        "sigma_init": 0.1,

        "learning_rate": 0.001,

        "optimizer": "sgd",

        "use_antithetic_sampling": True,

    },

    "de": {

        "sigma_init": 0.1,

        "cr_prob": 0.9,

        "diff_weight": 0.8,

        "elitism": True,

        "num_diff": 1,

    },

    "ga": {

        "sigma_init": 0.1,

        "cr_prob": 0.5,

    },

    "ga_sbxpm": {

        "sigma_init": 0.1,

        "xl": -2.0,

        "xu": 2.0,

        "crossover_prob": 0.9,

        "crossover_eta": 15.0,

        "mutation_prob": 0.9,

        "mutation_eta": 20.0,

    },

    "pso": {

        "sigma_init": 0.1,

        "inertia": 0.75,

        "cognitive": 1.5,

        "social": 2.0,

    },

    "nsga2": {
        "xl": -2.0,
        "xu": 2.0,
        "sigma_init": 0.1,
        "crossover_prob": 1.0,
        "crossover_eta": 30.0,
        "mutation_prob": 0.9,
        "mutation_eta": 20.0,
    },

    "nsga3": {
        "xl": -2.0,
        "xu": 2.0,
        "n_partitions": 12,
        "sigma_init": 0.1,
        "crossover_prob": 1.0,
        "crossover_eta": 30.0,
        "mutation_prob": 0.9,
        "mutation_eta": 20.0,
    },

    "mopso": {
        "xl": -2.0,
        "xu": 2.0,
        "archive_size": 80,
        "sigma_init": 0.1,
        "inertia": 0.6,
        "cognitive": 2.0,
        "social": 2.0,
        "max_velocity_rate": 0.5,
    },

}





def optimizer_kwargs(name: str) -> dict[str, Any]:

    """Return a copy of default kwargs for ``name``."""

    return dict(DEFAULT_OPTIMIZER_KWARGS.get(name.lower().strip(), {}))


