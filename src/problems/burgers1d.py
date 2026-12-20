"""1-D viscous Burgers equation (forward PINN)."""

from __future__ import annotations

import warnings
from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import jinns
from jaxtyping import Array, Float

from src.networks.mlp import create_pinn_mlp, scalar_solution
from src.problems.base import EvolutionProblem, ProblemBundle, ProblemConfig


class BurgersEquation(jinns.loss.PDENonStatio):
    r"""Burgers dynamics with viscosity stored on the loss module.

    Time is not rescaled (the data samples t in [tmin, tmax]), so ``Tmax`` is not used.
    """

    nu: Float[Array, ""] = eqx.field(converter=jnp.asarray, default=0.01 / jnp.pi, kw_only=True)

    def equation(
        self,
        t_x: Float[Array, "1+dim"],
        u: jinns.nn.AbstractPINN,
        params: jinns.parameters.Params,
    ) -> Float[Array, "1"]:
        u_ = scalar_solution(u, params)
        du = jax.grad(u_)
        d2u_dx = jax.grad(lambda z: du(z)[1])
        du_vals = du(t_x)
        return du_vals[0:1] + u_(t_x) * du_vals[1:2] - self.nu * d2u_dx(t_x)[1:2]


def burgers_exact(
    t_x: jnp.ndarray, nu: float, tmax: float = 1.0, n_quad: int = 4001
) -> jnp.ndarray:
    r"""Exact solution for u(0, x) = -sin(pi x), by the Cole-Hopf transformation.

    With y = x - sqrt(4 nu t) s and f(y) = exp(-cos(pi y) / (2 pi nu)):

    .. math::

        u(t, x) = -\frac{\int \sin(\pi y) f(y) e^{-s^2} ds}{\int f(y) e^{-s^2} ds}

    ``t_x`` has shape ``(..., 2)`` and the result ``(..., 1)``. Needs float64.
    """
    t, x = t_x[..., 0:1], t_x[..., 1:2]
    # |u| <= 1, so y stays within t of x: at most sqrt(tmax / (4 nu)) in units of s.
    s_max = (tmax / (4.0 * nu)) ** 0.5 + 6.0
    s = jnp.linspace(-s_max, s_max, n_quad)
    y = x - jnp.sqrt(4.0 * nu * t) * s
    # softmax normalizes the weights without overflow (the exponents reach about 50).
    w = jax.nn.softmax(-jnp.cos(jnp.pi * y) / (2.0 * jnp.pi * nu) - s**2, axis=-1)
    return -jnp.sum(w * jnp.sin(jnp.pi * y), axis=-1, keepdims=True)


class Burgers1D(EvolutionProblem):
    """Burgers: u_t + u u_x - nu u_xx = 0 on [0,T] x [-1,1]."""

    name = "burgers1d"

    def reference(self, nu: float, tmax: float) -> Callable[[jnp.ndarray], jnp.ndarray] | None:
        """Reference for the solution error, or None (with a warning) when nu <= 0.

        The Cole-Hopf formula needs nu > 0. Without it the run would train in full and
        then fail while scoring, before anything is saved.
        """
        if nu <= 0.0:
            warnings.warn(
                f"burgers1d has no reference solution for nu={nu} (it needs nu > 0). "
                "Use inviscid_burgers1d for nu = 0. This run reports losses but no "
                "solution error.",
                stacklevel=3,
            )
            return None
        return lambda t_x: burgers_exact(t_x, nu, tmax)

    def build(self, config: ProblemConfig, key: jax.Array) -> ProblemBundle:
        nu = float(config.extra.get("nu", 0.01 / jnp.pi))
        tmax = float(config.tmax)
        xmin, xmax = -1.0, 1.0
        tmin = 0.0

        key, net_key, data_key = jax.random.split(key, 3)
        u, init_nn_params = create_pinn_mlp(
            net_key,
            eq_type="PDENonStatio",
            in_size=2,
            width=config.width,
            depth=config.depth,
            out_size=1,
            weight_init=config.weight_init,
            input_box=((tmin, xmin), (tmax, xmax)) if config.scale_inputs else None,
        )
        # Keep eq_params empty/shared so multiple PDE problems can coexist
        # in one process (jinns EqParams schema is process-global).
        params = jinns.parameters.Params(nn_params=init_nn_params, eq_params=None)

        n = config.n_domain
        nb = config.n_boundary
        ni = config.n_initial
        domain_batch_size = config.domain_batch_size or n
        border_batch_size = config.border_batch_size or max(nb // 2, 1)
        initial_batch_size = config.initial_batch_size or ni

        data = jinns.data.CubicMeshPDENonStatio(
            key=data_key,
            n=n,
            nb=nb,
            ni=ni,
            domain_batch_size=domain_batch_size,
            border_batch_size=border_batch_size,
            initial_batch_size=initial_batch_size,
            dim=1,
            min_pts=(xmin,),
            max_pts=(xmax,),
            tmin=tmin,
            tmax=tmax,
            method="uniform",
        )

        loss_weights = jinns.loss.LossWeightsPDENonStatio(
            dyn_loss=jnp.asarray(1.0),
            initial_condition=jnp.asarray(1.0),
            boundary_loss=jnp.asarray(1.0),
        )

        def u0(x):
            return -jnp.sin(jnp.pi * x)

        loss = jinns.loss.LossPDENonStatio(
            u=u,
            loss_weights=loss_weights,
            dynamic_loss=BurgersEquation(nu=jnp.asarray(nu)),
            boundary_condition=jinns.loss.Dirichlet(),
            initial_condition_fun=u0,
            params=params,
        )

        return ProblemBundle(
            name=self.name,
            u=u,
            params=params,
            data=data,
            loss=loss,
            config=config,
            definition=self,
            eq_param_names=(),
            u_ref=self.reference(nu, tmax),
            domain={"xmin": xmin, "xmax": xmax, "tmin": tmin, "tmax": tmax},
        )
