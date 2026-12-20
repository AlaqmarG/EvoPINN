"""PINN MLP construction via jinns."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Literal, cast

import equinox as eqx
import jax
import jax.numpy as jnp

if TYPE_CHECKING:
    from jaxtyping import Array
    from jinns.nn import PINN, AbstractPINN
    from jinns.parameters import Params


WEIGHT_INITS = ("default", "xavier")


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
    weight_init: str = "default",
    input_box: tuple[Sequence[float], Sequence[float]] | None = None,
):
    """Create a jinns PINN MLP and its initial parameters.

    ``weight_init``: ``"default"`` keeps equinox's ``U(-1/sqrt(fan_in), 1/sqrt(fan_in))``
    for weights and biases. ``"xavier"`` draws each weight from a normal with standard
    deviation ``sqrt(2 / (fan_in + fan_out))`` cut at 2 standard deviations and sets the
    biases to 0 (Raissi, Perdikaris and Karniadakis 2019).
    ``input_box``: ``(lo, hi)``, the box of the inputs, mapped to [-1, 1] before the first
    layer. None feeds the inputs as they are.
    """
    import jinns

    if weight_init not in WEIGHT_INITS:
        raise ValueError(f"unknown weight_init {weight_init!r}. Known: {', '.join(WEIGHT_INITS)}")

    if eqx_list is None:
        eqx_list = default_eqx_list(
            in_size=in_size,
            width=width,
            depth=depth,
            out_size=out_size,
            activation=activation,
        )
    input_transform = None
    if input_box is not None:
        lo, hi = (jnp.asarray(v, dtype=float) for v in input_box)
        input_transform = lambda z, _params: 2.0 * (z - lo) / (hi - lo) - 1.0
    u, init_nn_params = jinns.nn.PINN_MLP.create(
        key=key,
        eqx_list=eqx_list,
        eq_type=eq_type,
        input_transform=input_transform,
    )
    if weight_init == "xavier":
        init_nn_params = _xavier(jax.random.fold_in(key, 1), init_nn_params)
    return u, init_nn_params


def _xavier(key: jax.Array, params: Any) -> Any:
    def linears(tree: Any) -> list[eqx.nn.Linear]:
        leaves = jax.tree_util.tree_leaves(tree, is_leaf=lambda m: isinstance(m, eqx.nn.Linear))
        return [m for m in leaves if isinstance(m, eqx.nn.Linear)]

    layers = linears(params)
    weights = [
        jnp.sqrt(2.0 / sum(m.weight.shape))
        * jax.random.truncated_normal(k, -2.0, 2.0, m.weight.shape, m.weight.dtype)
        for k, m in zip(jax.random.split(key, len(layers)), layers)
    ]
    params = eqx.tree_at(lambda t: [m.weight for m in linears(t)], params, weights)
    return eqx.tree_at(
        lambda t: [m.bias for m in linears(t)],
        params,
        [jnp.zeros(m.out_features, m.weight.dtype) for m in layers],
    )


def scalar_solution(u: AbstractPINN, params: Params[Array]) -> Callable[[Array], Array]:
    """``z -> u(z, params)`` as a scalar: the output entries jinns treats as the solution.

    jinns hands an equation its network as an ``AbstractPINN``, which does not declare
    ``slice_solution``. The networks here are jinns ``PINN`` objects, which do, and the
    stand-ins of the tests have the same two members.
    """
    net = cast("PINN", u)
    return lambda z: jnp.squeeze(net(z, params)[net.slice_solution])
