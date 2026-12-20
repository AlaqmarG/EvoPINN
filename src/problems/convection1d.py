"""1-D linear convection (transport) equation with periodic boundaries."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jinns
from jaxtyping import Array, Float

from src.networks.mlp import create_pinn_mlp, scalar_solution
from src.problems.base import EvolutionProblem, ProblemBundle, ProblemConfig

TWO_PI = 2.0 * float(jnp.pi)


class ConvectionEquation(jinns.loss.PDENonStatio):
    r"""Convection dynamics :math:`u_t + \beta u_x = 0`, with beta stored on the module.

    Time is not rescaled (the data samples t in [tmin, tmax]), so ``Tmax`` is not used.
    """

    beta: Float[Array, ""] = eqx.field(converter=jnp.asarray, default=30.0, kw_only=True)

    def equation(
        self,
        t_x: Float[Array, "1+dim"],
        u: jinns.nn.AbstractPINN,
        params: jinns.parameters.Params,
    ) -> Float[Array, "1"]:
        u_ = scalar_solution(u, params)
        du_vals = jax.grad(u_)(t_x)
        return du_vals[0:1] + self.beta * du_vals[1:2]


class PeriodicBoundary(jinns.loss.BoundaryConditionAbstract):
    """Periodic BC u(t, xmin) = u(t, xmax) (value only, no derivative matching)."""

    def equation_u(self, inputs, u, params):
        # inputs is (1+dim, n_facet) with facet 0 at xmin and facet 1 at xmax,
        # both facets sharing the same t.
        return (u(inputs[..., 0], params) - u(inputs[..., 1], params),)

    def equation_f(self, inputs, params, gridify: bool = False):
        return (jnp.zeros((1,)),)


def convection_exact(t_x: jnp.ndarray, beta: float) -> jnp.ndarray:
    r"""Exact solution :math:`u(t, x) = \sin(x - \beta t)` for u(0, x) = sin(x).

    ``t_x`` has shape ``(..., 2)`` and the result ``(..., 1)``.
    """
    t, x = t_x[..., 0:1], t_x[..., 1:2]
    return jnp.sin(x - beta * t)


class Convection1D(EvolutionProblem):
    """Convection: u_t + beta u_x = 0 on [0,T] x [0,2pi], u(0,x)=sin x, periodic in x.

    ``config.extra["beta"]`` sets beta (default 30, the hard case of Krishnapriyan
    et al. 2021, arXiv:2109.01050).
    """

    name = "convection1d"

    def build(self, config: ProblemConfig, key: jax.Array) -> ProblemBundle:
        beta = float(config.extra.get("beta", 30.0))
        tmax = float(config.tmax)
        xmin, xmax = 0.0, TWO_PI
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
        # eq_params stay empty so several PDE problems can coexist in one process.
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
            return jnp.sin(x)

        loss = jinns.loss.LossPDENonStatio(
            u=u,
            loss_weights=loss_weights,
            dynamic_loss=ConvectionEquation(beta=jnp.asarray(beta)),
            boundary_condition=PeriodicBoundary(),
            initial_condition_fun=u0,
            params=params,
        )

        def u_ref(t_x: jnp.ndarray) -> jnp.ndarray:
            return convection_exact(t_x, beta)

        return ProblemBundle(
            name=self.name,
            u=u,
            params=params,
            data=data,
            loss=loss,
            config=config,
            definition=self,
            eq_param_names=(),
            u_ref=u_ref,
            domain={"xmin": xmin, "xmax": xmax, "tmin": tmin, "tmax": tmax},
        )
