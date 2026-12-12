"""PINN MLP construction via jinns."""

from __future__ import annotations

from typing import Any, Sequence

import equinox as eqx
import jax
import jax.numpy as jnp


def default_eqx_list(
    in_size: int = 2,
    width: int = 32,
    depth: int = 3,
    out_size: int = 1,
    activation: Any = jax.nn.tanh,
) -> tuple:
    """Build an Equinox layer-spec tuple for ``jinns.nn.PINN_MLP.create``."""
    layers: list = []
    sizes = [in_size] + [width] * depth + [out_size]
    for i in range(len(sizes) - 1):
        layers.append((eqx.nn.Linear, sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append((activation,))
    return tuple(layers)


def create_pinn_mlp(
    key: jax.Array,
    *,
    eq_type: str = "PDENonStatio",
    in_size: int = 2,
    width: int = 32,
    depth: int = 3,
    out_size: int = 1,
    activation: Any = jax.nn.tanh,
    eqx_list: Sequence | None = None,
):
    """Create a jinns PINN MLP and its initial parameters."""
    import jinns

    if eqx_list is None:
        eqx_list = default_eqx_list(
            in_size=in_size,
            width=width,
            depth=depth,
            out_size=out_size,
            activation=activation,
        )
    u, init_nn_params = jinns.nn.PINN_MLP.create(
        key=key,
        eqx_list=eqx_list,
        eq_type=eq_type,
    )
    return u, init_nn_params
