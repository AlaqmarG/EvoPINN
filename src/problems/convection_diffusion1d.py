"""Steady 1-D convection-diffusion boundary-value problem (Sung et al. 2023)."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jinns
from jaxtyping import Array, Float

from src.networks.mlp import create_pinn_mlp, scalar_solution
from src.problems.base import ProblemBundle, ProblemConfig, SteadyProblem


class ConvectionDiffusionEquation(jinns.loss.PDEStatio):
    r"""Steady dynamics :math:`v u_x - k u_{xx} = 0`, with v and k stored on the module."""

    v: Float[Array, ""] = eqx.field(converter=jnp.asarray, default=6.0, kw_only=True)
    k: Float[Array, ""] = eqx.field(converter=jnp.asarray, default=1.0, kw_only=True)

    def equation(
        self,
        x: Float[Array, "dim"],
        u: jinns.nn.AbstractPINN,
        params: jinns.parameters.Params,
    ) -> Float[Array, "1"]:
        u_ = scalar_solution(u, params)
        du = jax.grad(u_)
        d2u = jax.grad(lambda z: du(z)[0])
        return self.v * du(x)[0:1] - self.k * d2u(x)[0:1]


class ConvectionDiffusionBoundary(jinns.loss.BoundaryConditionAbstract):
    """Dirichlet BC u(0)=0 and u(1)=1."""

    def equation_u(self, inputs, u, params):
        return (u(inputs[..., 0], params), u(inputs[..., 1], params))

    def equation_f(self, inputs, params, gridify: bool = False):
        return (jnp.zeros((1,)), jnp.ones((1,)))


class SteadyAsSpaceTime:
    """View of a steady PINN u(x) as u(t, x), so code that scores on a (t, x) grid works.

    The network itself takes only x; t is ignored.
    """

    def __init__(self, u: jinns.nn.AbstractPINN):
        self.u = u

    def __call__(self, t_x: jnp.ndarray, params) -> jnp.ndarray:
        return self.u(t_x[..., 1:2], params)


def convection_diffusion_exact(t_x: jnp.ndarray, v: float, k: float) -> jnp.ndarray:
    r"""Exact solution :math:`u(x) = (e^{v x / k} - 1) / (e^{v / k} - 1)` on [0, 1].

    ``t_x`` has shape ``(..., 2)`` and the result ``(..., 1)``; t is ignored.
    """
    x = t_x[..., 1:2]
    return jnp.expm1(v * x / k) / jnp.expm1(v / k)


class ConvectionDiffusion1D(SteadyProblem):
    """Steady convection-diffusion: v u_x - k u_xx = 0 on x in [0,1], u(0)=0, u(1)=1.

    Table 1 and Section 4 of Sung et al. (2023, arXiv:2212.07624) give v = 6, k = 1;
    ``config.extra["v"]`` and ``config.extra["k"]`` override them. The problem has no time,
    so the PINN takes x only (jinns stationary classes). ``bundle.u`` and ``bundle.u_ref``
    accept (t, x) and ignore t, and ``domain`` carries a dummy t range [0, 1].

    The objective vector is ``(dyn_loss, boundary_loss)`` (``SteadyProblem``).
    """

    name = "convection_diffusion1d"

    def build(self, config: ProblemConfig, key: jax.Array) -> ProblemBundle:
        v = float(config.extra.get("v", 6.0))
        k = float(config.extra.get("k", 1.0))
        xmin, xmax = 0.0, 1.0
        tmin, tmax = 0.0, 1.0

        key, net_key, data_key = jax.random.split(key, 3)
        u, init_nn_params = create_pinn_mlp(
            net_key,
            eq_type="PDEStatio",
            in_size=1,
            width=config.width,
            depth=config.depth,
            out_size=1,
            weight_init=config.weight_init,
            input_box=((xmin,), (xmax,)) if config.scale_inputs else None,
        )
        # eq_params stay empty so several PDE problems can coexist in one process.
        params = jinns.parameters.Params(nn_params=init_nn_params, eq_params=None)

        n = config.n_domain
        data = jinns.data.CubicMeshPDEStatio(
            key=data_key,
            n=n,
            nb=config.n_boundary,
            omega_batch_size=config.domain_batch_size or n,
            dim=1,
            min_pts=(xmin,),
            max_pts=(xmax,),
            method="uniform",
        )

        loss_weights = jinns.loss.LossWeightsPDEStatio(
            dyn_loss=jnp.asarray(1.0),
            boundary_loss=jnp.asarray(1.0),
        )

        loss = jinns.loss.LossPDEStatio(
            u=u,
            loss_weights=loss_weights,
            dynamic_loss=ConvectionDiffusionEquation(v=jnp.asarray(v), k=jnp.asarray(k)),
            boundary_condition=ConvectionDiffusionBoundary(),
            params=params,
        )

        def u_ref(t_x: jnp.ndarray) -> jnp.ndarray:
            return convection_diffusion_exact(t_x, v, k)

        return ProblemBundle(
            name=self.name,
            u=SteadyAsSpaceTime(u),
            params=params,
            data=data,
            loss=loss,
            config=config,
            definition=self,
            eq_param_names=(),
            u_ref=u_ref,
            in_size=1,
            domain={"xmin": xmin, "xmax": xmax, "tmin": tmin, "tmax": tmax},
        )
