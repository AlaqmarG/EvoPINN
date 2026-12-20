"""1-D Allen–Cahn equation (forward PINN)."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jinns
from jaxtyping import Array, Float

from src.networks.mlp import create_pinn_mlp, scalar_solution
from src.problems._reference import allen_cahn_reference
from src.problems.base import EvolutionProblem, ProblemBundle, ProblemConfig


class AllenCahnEquation(jinns.loss.PDENonStatio):
    r"""
    Allen–Cahn dynamics (1-D):

    .. math::

        u_t - \varepsilon^2 u_{xx} + 5 u^3 - 5 u = 0

    Time is not rescaled (the data samples t in [tmin, tmax]), so ``Tmax`` is not used.
    """

    eps: Float[Array, ""] = eqx.field(converter=jnp.asarray, default=0.01, kw_only=True)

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
        eps2 = self.eps**2
        uu = u_(t_x)
        return du_vals[0:1] - eps2 * d2u_dx(t_x)[1:2] + 5.0 * uu**3 - 5.0 * uu


class AllenCahnBoundary(jinns.loss.BoundaryConditionAbstract):
    """Dirichlet BC u(t,-1)=u(t,1)=-1."""

    def equation_u(self, inputs, u, params):
        return (u(inputs[..., 0], params), u(inputs[..., 1], params))

    def equation_f(self, inputs, params, gridify: bool = False):
        ones = -jnp.ones((1,))
        return (ones, ones)


class AllenCahn1D(EvolutionProblem):
    """Allen–Cahn on [0,T] x [-1,1] with cubic nonlinearity.

    The boundary condition is u = -1 at both walls. The common benchmark (Wang et al.,
    arXiv:2308.08468) uses periodic u and u_x instead. The two solutions differ by about
    2.5e-4 in relative L2 (at most 3e-3, at the walls), so errors near 1e-4 cannot be
    compared directly with published ones.
    """

    name = "allen_cahn1d"

    def build(self, config: ProblemConfig, key: jax.Array) -> ProblemBundle:
        eps = float(config.extra.get("eps", 0.01))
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
            return x**2 * jnp.cos(jnp.pi * x)

        loss = jinns.loss.LossPDENonStatio(
            u=u,
            loss_weights=loss_weights,
            dynamic_loss=AllenCahnEquation(eps=jnp.asarray(eps)),
            boundary_condition=AllenCahnBoundary(),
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
            u_ref=allen_cahn_reference(eps, tmax),
            domain={"xmin": xmin, "xmax": xmax, "tmin": tmin, "tmax": tmax},
        )
