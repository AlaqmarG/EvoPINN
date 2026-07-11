"""Build Optax gradient transforms for Open-ES mean updates."""

from __future__ import annotations

import optax


def build_optax_optimizer(name: str, learning_rate: float) -> optax.GradientTransformation:
    key = name.lower().strip()
    builders: dict[str, optax.GradientTransformation] = {
        "sgd": optax.sgd(learning_rate),
        "adam": optax.adam(learning_rate),
        "adamw": optax.adamw(learning_rate),
        "rmsprop": optax.rmsprop(learning_rate),
        "adagrad": optax.adagrad(learning_rate),
    }
    if key not in builders:
        known = ", ".join(sorted(builders))
        raise ValueError(f"Unknown Open-ES optimizer {name!r}. Known: {known}")
    return builders[key]
