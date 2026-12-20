"""2-D Helmholtz equation (forward PINN), the benchmark of Wang et al. (2001.04536)."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jinns
from jaxtyping import Array, Float

from src.networks.mlp import create_pinn_mlp, scalar_solution
from src.problems.base import ProblemBundle, ProblemConfig, SteadyProblem


def helmholtz_source(
    xy: jnp.ndarray, a1: float | Array, a2: float | Array, k: float | Array
) -> jnp.ndarray:
    r"""Source term ``q`` that makes ``helmholtz_exact`` the solution.

    .. math::

        q(x, y) = \left(k^2 - (a_1 \pi)^2 - (a_2 \pi)^2\right)
                  \sin(a_1 \pi x) \sin(a_2 \pi y)

    ``xy`` has shape ``(..., 2)`` and the result ``(..., 1)``.
    """
    coeff = k**2 - (a1 * jnp.pi) ** 2 - (a2 * jnp.pi) ** 2
    return coeff * helmholtz_exact(xy, a1, a2)


def helmholtz_exact(xy: jnp.ndarray, a1: float | Array, a2: float | Array) -> jnp.ndarray:
    r"""Exact solution :math:`u(x, y) = \sin(a_1 \pi x) \sin(a_2 \pi y)`.

    ``xy`` has shape ``(..., 2)`` and the result ``(..., 1)``. It is zero on the
    boundary of ``[-1, 1]^2`` for integer ``a1`` and ``a2``.
    """
    x, y = xy[..., 0:1], xy[..., 1:2]
    return jnp.sin(a1 * jnp.pi * x) * jnp.sin(a2 * jnp.pi * y)


class HelmholtzEquation(jinns.loss.PDEStatio):
    r"""Helmholtz residual :math:`u_{xx} + u_{yy} + k^2 u - q` at one point."""

    a1: Float[Array, ""] = eqx.field(converter=jnp.asarray, default=1.0, kw_only=True)
    a2: Float[Array, ""] = eqx.field(converter=jnp.asarray, default=4.0, kw_only=True)
    k: Float[Array, ""] = eqx.field(converter=jnp.asarray, default=1.0, kw_only=True)

    def equation(
        self,
        x: Float[Array, "2"],
        u: jinns.nn.AbstractPINN,
        params: jinns.parameters.Params,
    ) -> Float[Array, "1"]:
        u_ = scalar_solution(u, params)
        hess = jax.hessian(u_)(x)
        lap = hess[0, 0] + hess[1, 1]
        q = helmholtz_source(x, self.a1, self.a2, self.k)
        return (lap + self.k**2 * u_(x) - jnp.squeeze(q)).reshape(1)


class Helmholtz2D(SteadyProblem):
    r"""Helmholtz: u_xx + u_yy + k^2 u = q on [-1,1]^2, u = 0 on the boundary.

    The exact solution is ``u = sin(a1 pi x) sin(a2 pi y)`` and ``q`` follows from it.
    Extra settings (``ProblemConfig.extra``): ``a1`` (default 1), ``a2`` (4), ``k`` (1).

    The problem has no time axis, so it uses the stationary jinns classes
    (``CubicMeshPDEStatio``, ``LossPDEStatio``, ``eq_type="PDEStatio"``). The rest of
    the repo assumes a ``(t, x)`` input and the domain keys ``tmin/tmax/xmin/xmax``.
    To fit that, the first coordinate ``x`` of the square fills the ``t`` slot and the
    second coordinate ``y`` fills the ``x`` slot. So ``domain["tmin"/"tmax"]`` is the
    range of the first coordinate, ``domain["xmin"/"xmax"]`` the range of the second,
    and in ``u_ref(t_x)`` and ``predict`` the pair ``(t_x[0], t_x[1])`` is ``(x, y)``.
    ``relative_l2_error`` and the solution plot work unchanged (plot axes labelled
    ``t`` and ``x`` show the first and second coordinate).

    The objective vector is ``(dyn_loss, boundary_loss)`` (``SteadyProblem``). The
    boundary loss is the sum of the four facet mean squares, as jinns
    computes it for a 2-D square. ``ProblemConfig.tmax``, ``n_initial`` and
    ``initial_batch_size`` are not used.

    ``n_boundary`` must be a multiple of 4 (one share per side). ``border_batch_size``
    counts points per side and defaults to ``n_boundary // 4``, so the whole boundary
    is used at every step. A larger value is rejected; a smaller one is allowed.
    """

    name = "helmholtz2d"

    def build(self, config: ProblemConfig, key: jax.Array) -> ProblemBundle:
        a1 = float(config.extra.get("a1", 1.0))
        a2 = float(config.extra.get("a2", 4.0))
        k = float(config.extra.get("k", 1.0))
        lo, hi = -1.0, 1.0

        key, net_key, data_key = jax.random.split(key, 3)
        u, init_nn_params = create_pinn_mlp(
            net_key,
            eq_type="PDEStatio",
            in_size=2,
            width=config.width,
            depth=config.depth,
            out_size=1,
            weight_init=config.weight_init,
            input_box=((lo, lo), (hi, hi)) if config.scale_inputs else None,
        )
        params = jinns.parameters.Params(nn_params=init_nn_params, eq_params=None)

        n = config.n_domain
        nb = config.n_boundary
        per_side = nb // 4
        domain_batch_size = config.domain_batch_size or n
        border_batch_size = config.border_batch_size or max(per_side, 1)

        data = jinns.data.CubicMeshPDEStatio(
            key=data_key,
            n=n,
            nb=nb,
            omega_batch_size=domain_batch_size,
            omega_border_batch_size=border_batch_size,
            dim=2,
            min_pts=(lo, lo),
            max_pts=(hi, hi),
            method="uniform",
        )

        loss_weights = jinns.loss.LossWeightsPDEStatio(
            dyn_loss=jnp.asarray(1.0),
            boundary_loss=jnp.asarray(1.0),
        )

        loss = jinns.loss.LossPDEStatio(
            u=u,
            loss_weights=loss_weights,
            dynamic_loss=HelmholtzEquation(
                a1=jnp.asarray(a1), a2=jnp.asarray(a2), k=jnp.asarray(k)
            ),
            boundary_condition=jinns.loss.Dirichlet(),
            params=params,
        )

        def u_ref(t_x: jnp.ndarray) -> jnp.ndarray:
            return helmholtz_exact(t_x, a1, a2)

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
            domain={"xmin": lo, "xmax": hi, "tmin": lo, "tmax": hi},
        )
