"""1-D logistic reaction equation with periodic boundaries."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jinns
from jaxtyping import Array, Float

from src.networks.mlp import create_pinn_mlp, scalar_solution
from src.problems.base import EvolutionProblem, ProblemBundle, ProblemConfig
from src.problems.convection1d import TWO_PI, PeriodicBoundary

SIGMA = float(jnp.pi) / 4.0
CENTER = float(jnp.pi)


def reaction_initial(x):
    r"""Gaussian bump :math:`h(x) = \exp(-(x - \pi)^2 / (2 (\pi/4)^2))`.

    h(0) = h(2 pi) = exp(-8), about 3.4e-4, so the values match at the two ends and the
    condition is periodic to that accuracy only in value: the slopes are +-1.7e-3.
    """
    return jnp.exp(-((x - CENTER) ** 2) / (2.0 * SIGMA**2))


class ReactionEquation(jinns.loss.PDENonStatio):
    r"""Reaction dynamics :math:`u_t - \rho u (1 - u) = 0`, with rho stored on the module.

    Time is not rescaled (the data samples t in [tmin, tmax]), so ``Tmax`` is not used.
    """

    rho: Float[Array, ""] = eqx.field(converter=jnp.asarray, default=5.0, kw_only=True)

    def equation(
        self,
        t_x: Float[Array, "1+dim"],
        u: jinns.nn.AbstractPINN,
        params: jinns.parameters.Params,
    ) -> Float[Array, "1"]:
        u_ = scalar_solution(u, params)
        du_vals = jax.grad(u_)(t_x)
        uu = u_(t_x)
        return du_vals[0:1] - self.rho * uu * (1.0 - uu)


def reaction_exact(t_x: jnp.ndarray, rho: float) -> jnp.ndarray:
    r"""Exact solution :math:`u = h e^{\rho t} / (h e^{\rho t} + 1 - h)`, h = h(x).

    ``t_x`` has shape ``(..., 2)`` and the result ``(..., 1)``.
    """
    t, x = t_x[..., 0:1], t_x[..., 1:2]
    growth = reaction_initial(x) * jnp.exp(rho * t)
    return growth / (growth + 1.0 - reaction_initial(x))


class Reaction1D(EvolutionProblem):
    """Reaction: u_t - rho u (1-u) = 0 on [0,T] x [0,2pi], Gaussian start, periodic in x.

    ``config.extra["rho"]`` sets rho (default 5, Krishnapriyan et al. 2021,
    arXiv:2109.01050).
    """

    name = "reaction1d"

    def build(self, config: ProblemConfig, key: jax.Array) -> ProblemBundle:
        rho = float(config.extra.get("rho", 5.0))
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

        loss = jinns.loss.LossPDENonStatio(
            u=u,
            loss_weights=loss_weights,
            dynamic_loss=ReactionEquation(rho=jnp.asarray(rho)),
            boundary_condition=PeriodicBoundary(),
            initial_condition_fun=reaction_initial,
            params=params,
        )

        def u_ref(t_x: jnp.ndarray) -> jnp.ndarray:
            return reaction_exact(t_x, rho)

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
