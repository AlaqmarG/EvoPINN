"""1-D Buckley-Leverett equation (two-phase flow with a shock and a rarefaction)."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jinns
from jaxtyping import Array, Float

from src.networks.mlp import create_pinn_mlp, scalar_solution
from src.problems.base import EvolutionProblem, ProblemBundle, ProblemConfig


def fractional_flow(s: jnp.ndarray, m: float | Array) -> jnp.ndarray:
    """Non-convex flux f(S) = S^2 / (S^2 + (1 - S)^2 / M), Coutinho et al. 2023 Eq. 26."""
    return s**2 / (s**2 + (1.0 - s) ** 2 / m)


def flux_slope(s: jnp.ndarray, m: float | Array) -> jnp.ndarray:
    """f'(S) of ``fractional_flow``."""
    return (2.0 / m) * s * (1.0 - s) / (s**2 + (1.0 - s) ** 2 / m) ** 2


def shock_state(m: float) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Saturation behind the front and its speed (Welge tangent from S = 0)."""
    s = jnp.sqrt(1.0 / (1.0 + m))
    return s, fractional_flow(s, m) / s


def buckley_leverett_exact(t_x: jnp.ndarray, m: float, n_bisect: int = 60) -> jnp.ndarray:
    """Entropy solution for S(0, x) = 0 and S(t, 0) = 1.

    Rarefaction f'(S) = x / t from S = 1 down to the front, then S = 0. ``t_x`` has shape
    ``(..., 2)`` and the result ``(..., 1)``.
    """
    t, x = t_x[..., 0:1], t_x[..., 1:2]
    s_front, speed = shock_state(m)
    ahead = x > speed * t
    ratio = jnp.where(ahead, 0.0, x / jnp.where(t > 0.0, t, 1.0))
    lo = jnp.full_like(ratio, s_front)  # f' falls from ``speed`` at s_front to 0 at S = 1
    hi = jnp.ones_like(ratio)

    def halve(_, ends):
        lo, hi = ends
        mid = 0.5 * (lo + hi)
        steeper = flux_slope(mid, m) > ratio
        return jnp.where(steeper, mid, lo), jnp.where(steeper, hi, mid)

    lo, hi = jax.lax.fori_loop(0, n_bisect, halve, (lo, hi))
    return jnp.where(ahead, 0.0, 0.5 * (lo + hi))


class BuckleyLeverettEquation(jinns.loss.PDENonStatio):
    r"""Dynamics :math:`S_t + f'(S) S_x - \nu S_{xx} = 0`."""

    nu: Float[Array, ""] = eqx.field(converter=jnp.asarray, default=0.0, kw_only=True)
    m: Float[Array, ""] = eqx.field(converter=jnp.asarray, default=2.0, kw_only=True)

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
        slope = flux_slope(u_(t_x), self.m)
        return du_vals[0:1] + slope * du_vals[1:2] - self.nu * d2u_dx(t_x)[1:2]


class InletBoundary(jinns.loss.BoundaryConditionAbstract):
    """S(t, 0) = 1. Nothing is imposed at x = 1, which the front crosses before t = 1."""

    def equation_u(self, inputs, u, params):
        return (u(inputs[..., 0], params),)

    def equation_f(self, inputs, params, gridify: bool = False):
        return (jnp.ones((1,)),)


class BuckleyLeverett1D(EvolutionProblem):
    """Buckley-Leverett: S_t + f(S)_x = nu S_xx on [0,T] x [0,1], S(0,x) = 0, S(t,0) = 1.

    ``config.extra``: ``m`` is the viscosity ratio M (default 2), ``nu`` the added
    viscosity (default 0; Coutinho et al. 2023 and Fuks and Tchelepi 2020 use 2.5e-3).
    The reference is the entropy solution for nu = 0 whatever ``nu`` is.
    """

    name = "buckley_leverett1d"

    def build(self, config: ProblemConfig, key: jax.Array) -> ProblemBundle:
        nu = float(config.extra.get("nu", 0.0))
        m = float(config.extra.get("m", 2.0))
        tmax = float(config.tmax)
        xmin, xmax, tmin = 0.0, 1.0, 0.0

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

        data = jinns.data.CubicMeshPDENonStatio(
            key=data_key,
            n=config.n_domain,
            nb=config.n_boundary,
            ni=config.n_initial,
            domain_batch_size=config.domain_batch_size or config.n_domain,
            border_batch_size=config.border_batch_size or max(config.n_boundary // 2, 1),
            initial_batch_size=config.initial_batch_size or config.n_initial,
            dim=1,
            min_pts=(xmin,),
            max_pts=(xmax,),
            tmin=tmin,
            tmax=tmax,
            method="uniform",
        )
        loss = jinns.loss.LossPDENonStatio(
            u=u,
            loss_weights=jinns.loss.LossWeightsPDENonStatio(
                dyn_loss=jnp.asarray(1.0),
                initial_condition=jnp.asarray(1.0),
                boundary_loss=jnp.asarray(1.0),
            ),
            dynamic_loss=BuckleyLeverettEquation(nu=jnp.asarray(nu), m=jnp.asarray(m)),
            boundary_condition=InletBoundary(),
            initial_condition_fun=lambda x: jnp.zeros_like(x),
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
            u_ref=lambda t_x: buckley_leverett_exact(t_x, m),
            domain={"xmin": xmin, "xmax": xmax, "tmin": tmin, "tmax": tmax},
        )
