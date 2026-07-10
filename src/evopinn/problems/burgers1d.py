"""1-D viscous Burgers equation (forward PINN)."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jinns
from jaxtyping import Array, Float

from evopinn.nn.mlp import create_pinn_mlp
from evopinn.problems.base import ProblemBundle, ProblemConfig


class BurgersEquation(jinns.loss.PDENonStatio):
    r"""Burgers dynamics with viscosity stored on the loss module."""

    nu: Float[Array, ""] = eqx.field(converter=jnp.asarray, default=0.01 / jnp.pi, kw_only=True)

    def equation(
        self,
        t_x: Float[Array, "1+dim"],
        u: eqx.Module,
        params: jinns.parameters.Params,
    ) -> Float[Array, "1"]:
        u_ = lambda z: jnp.squeeze(u(z, params)[u.slice_solution])
        du = jax.grad(u_)
        d2u_dx = jax.grad(lambda z: du(z)[1])
        du_vals = du(t_x)
        return du_vals[0:1] + self.Tmax * (
            u_(t_x) * du_vals[1:2] - self.nu * d2u_dx(t_x)[1:2]
        )


class Burgers1D:
    """Burgers: u_t + u u_x - nu u_xx = 0 on [0,T] x [-1,1]."""

    name = "burgers1d"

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
            dynamic_loss=BurgersEquation(Tmax=tmax, nu=jnp.asarray(nu)),
            boundary_condition=jinns.loss.Dirichlet(),
            initial_condition_fun=u0,
            params=params,
        )

        def u_ref(t_x: jnp.ndarray) -> jnp.ndarray:
            t = t_x[..., 0]
            x = t_x[..., 1]
            return (-jnp.sin(jnp.pi * x) * jnp.exp(-nu * (jnp.pi**2) * t))[..., None]

        return ProblemBundle(
            name=self.name,
            u=u,
            params=params,
            data=data,
            loss=loss,
            config=config,
            eq_param_names=(),
            u_ref=u_ref,
            domain={"xmin": xmin, "xmax": xmax, "tmin": tmin, "tmax": tmax},
        )
