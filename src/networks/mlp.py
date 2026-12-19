"""PINN MLP construction via jinns."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal, cast

import equinox as eqx
import jax
import jax.numpy as jnp

if TYPE_CHECKING:
    from jaxtyping import Array
    from jinns.nn import PINN, AbstractPINN
    from jinns.parameters import Params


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
    eq_type: Literal["ODE", "PDEStatio", "PDENonStatio"] = "PDENonStatio",
    in_size: int = 2,
    width: int = 32,
    depth: int = 3,
    out_size: int = 1,
    activation: Any = jax.nn.tanh,
    eqx_list: tuple | None = None,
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


def scalar_solution(u: AbstractPINN, params: Params[Array]) -> Callable[[Array], Array]:
    """``z -> u(z, params)`` as a scalar: the output entries jinns treats as the solution.

    jinns hands an equation its network as an ``AbstractPINN``, which does not declare
    ``slice_solution``. The networks here are jinns ``PINN`` objects, which do, and the
    stand-ins of the tests have the same two members.
    """
    net = cast("PINN", u)
    return lambda z: jnp.squeeze(net(z, params)[net.slice_solution])
