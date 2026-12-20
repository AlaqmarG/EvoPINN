"""Hamilton-Jacobi-Bellman equation of a linear-quadratic-Gaussian control problem.

Wang et al. 2022 ("Is L2 Physics-Informed Loss Always Suitable for Training Physics-Informed
Neural Network?"), Eq. 12 with mu = T = 1 and g(x) = ln((1 + |x|^2) / 2), in n = 2 and 10
dimensions instead of their 100 and 250. Time runs backwards here, tau = T - t, so their
terminal condition becomes the initial condition. As in the paper, x has no boundary: points
are drawn from x ~ N(0, I) and tau ~ U(0, T). The objectives are the PDE and terminal condition
losses (``TerminalValueProblem``), and runs are scored with the paper's errors
(``relative_errors``).
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jinns
import numpy as np
from jaxtyping import Array, Float
from scipy.special import ndtri

from src.networks.mlp import create_pinn_mlp, scalar_solution
from src.problems.base import ProblemBundle, ProblemConfig, TerminalValueProblem
from src.sampling import Region

N_SCORE = 10_000  # scoring points, uniform in [0, 1]^n x [0, T] as in the paper
SCORE_SEED = 987_654_321


class HJBEquation(jinns.loss.PDENonStatio):
    r"""Dynamics :math:`u_\tau - \Delta u + |\nabla u|^2 = 0`."""

    def equation(
        self,
        t_x: Float[Array, "1+dim"],
        u: jinns.nn.AbstractPINN,
        params: jinns.parameters.Params,
    ) -> Float[Array, "1"]:
        u_ = scalar_solution(u, params)
        grad, hvp = jax.linearize(jax.grad(u_), t_x)
        basis = jnp.eye(t_x.shape[0], dtype=t_x.dtype)[1:]
        laplacian = jnp.trace(jax.vmap(hvp)(basis)[:, 1:])
        return (grad[0] - laplacian + jnp.sum(grad[1:] ** 2))[None]


def terminal_cost(x: jnp.ndarray) -> jnp.ndarray:
    """g(x) = ln((1 + |x|^2) / 2), shape ``(..., n) -> (..., 1)``."""
    return jnp.log(0.5 * (1.0 + jnp.sum(x**2, axis=-1, keepdims=True)))


def hjb_exact(t_x: jnp.ndarray, n_quad: int = 400) -> jnp.ndarray:
    r"""Exact solution at ``(tau, x)``, shape ``(..., 1 + n) -> (..., 1)``.

    The paper's formula is u = -ln E[2 / (1 + Z)] with Z = |x - sqrt(2 tau) y|^2, y ~ N(0, I).
    Since 1 / (1 + Z) is the integral of e^{-s (1 + Z)} over s > 0 and E[e^{-s Z}] is known,
    the n-dimensional integral becomes

    .. math::
        E[1/(1+Z)] = \int_0^\infty e^{-s} c^{-n/2} e^{-s |x|^2 / c} ds, \quad c = 1 + 4 \tau s

    computed by the trapezoidal rule after s = exp(y - exp(-y)). Needs float64.
    """
    tau, x = t_x[..., 0:1], t_x[..., 1:]
    n = x.shape[-1]
    r2 = jnp.sum(x**2, axis=-1, keepdims=True)
    y = jnp.linspace(-4.5, 5.0, n_quad)
    log_s = y - jnp.exp(-y)
    s = jnp.exp(log_s)
    c = 1.0 + 4.0 * tau * s
    log_f = -s - 0.5 * n * jnp.log(c) - s * r2 / c + log_s + jnp.log1p(jnp.exp(-y))
    log_mean = jax.scipy.special.logsumexp(log_f, axis=-1, keepdims=True) + jnp.log(y[1] - y[0])
    return -(jnp.log(2.0) + log_mean)


class AlongDiagonal:
    """View of u(tau, x) as u(tau, xi) on the line x = (xi, ..., xi), for the (t, x) plots."""

    def __init__(self, u: Callable, dim: int):
        self.u, self.dim = u, dim

    def __call__(self, t_x: jnp.ndarray, params: Any) -> jnp.ndarray:
        return self.u(to_diagonal(t_x, self.dim), params)


def to_diagonal(t_x: jnp.ndarray, dim: int) -> jnp.ndarray:
    return jnp.concatenate([t_x[..., 0:1], jnp.repeat(t_x[..., 1:2], dim, axis=-1)], axis=-1)


def sample_points(
    key: jax.Array, n_domain: int, n_initial: int, dim: int, tmax: float
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Interior points (tau, x) and initial points x, with x ~ N(0, I), tau ~ U(0, T)."""
    k_t, k_x, k_i = jax.random.split(key, 3)
    tau = jax.random.uniform(k_t, (n_domain, 1), maxval=tmax)
    x = jax.random.normal(k_x, (n_domain, dim))
    return jnp.concatenate([tau, x], axis=1), jax.random.normal(k_i, (n_initial, dim))


def gaussian_region(dim: int, tmax: float) -> Region:
    """(tau, x) with tau uniform on [0, T] and x ~ N(0, I) when the unit cube is uniform,
    as ``sample_points`` draws them."""

    def from_unit(u: np.ndarray) -> np.ndarray:
        u = np.clip(u, 1e-12, 1 - 1e-12)
        return np.concatenate([tmax * u[:, :1], ndtri(u[:, 1:])], axis=1)

    return Region(1 + dim, from_unit, time_first=True, bounded=False)


def relative_errors(u: Callable, params: Any, dim: int, tmax: float) -> dict[str, float]:
    """The paper's relative L1, L2 and W^{1,1} errors (Eqs. 98 and 99) and the largest error.

    ``u`` is the network itself, a function of (tau, x). These are the run's solution metrics
    (``HJB.solution_metrics``).
    """
    pts = jax.random.uniform(jax.random.PRNGKey(SCORE_SEED), (N_SCORE, 1 + dim))
    pts = pts.at[:, 0].multiply(tmax)

    def value_and_slope(fn):
        value, grad = jax.vmap(jax.value_and_grad(lambda z: jnp.squeeze(fn(z))))(pts)
        return value, grad[:, 1:]

    v, dv = jax.jit(lambda: value_and_slope(lambda z: u(z, params)))()
    w, dw = jax.jit(lambda: value_and_slope(hjb_exact))()
    e, de = jnp.abs(v - w), jnp.abs(dv - dw)
    return {
        "relative_l2": float(jnp.linalg.norm(e) / jnp.linalg.norm(w)),
        "relative_l1": float(e.sum() / jnp.abs(w).sum()),
        "relative_w11": float((e.sum() + de.sum()) / (jnp.abs(w).sum() + jnp.abs(dw).sum())),
        "max_abs_error": float(e.max()),
        "mean_abs_error": float(e.mean()),
    }


class HJB(TerminalValueProblem):
    """u_tau - Lap u + |grad u|^2 = 0 on [0,T] x R^n, u(0, x) = ln((1 + |x|^2) / 2)."""

    name = "hjb"
    dim = 2

    def solution_metrics(self, bundle: ProblemBundle, params: Any) -> dict[str, float]:
        """The paper's errors at uniform points of [0, 1]^n x [0, T], not on the diagonal
        the (t, x) plots show."""
        return relative_errors(bundle.u.u, params, self.dim, float(bundle.config.tmax))

    def build(self, config: ProblemConfig, key: jax.Array) -> ProblemBundle:
        dim, tmax = self.dim, float(config.tmax)
        for size in (config.domain_batch_size, config.initial_batch_size):
            if size is not None:
                raise ValueError(f"{self.name} trains on all its points: leave batch sizes out")
        if config.scale_inputs:
            raise ValueError(f"{self.name} is on the whole space: it has no box to scale inputs to")

        key, net_key, data_key = jax.random.split(key, 3)
        u, init_nn_params = create_pinn_mlp(
            net_key,
            eq_type="PDENonStatio",
            in_size=1 + dim,
            width=config.width,
            depth=config.depth,
            out_size=1,
            weight_init=config.weight_init,
        )
        params = jinns.parameters.Params(nn_params=init_nn_params, eq_params=None)

        data = jinns.data.CubicMeshPDENonStatio(
            key=data_key,
            n=config.n_domain,
            nb=None,
            ni=config.n_initial,
            domain_batch_size=config.n_domain,
            initial_batch_size=config.n_initial,
            dim=dim,
            min_pts=(0.0,) * dim,
            max_pts=(1.0,) * dim,
            tmin=0.0,
            tmax=tmax,
            method="uniform",
        )

        def sample(k: jax.Array, n_domain: int, n_initial: int):
            return sample_points(k, n_domain, n_initial, dim, tmax)

        # jinns only draws from boxes, so its points are replaced by Gaussian ones.
        points = sample(jax.random.fold_in(data_key, 1), config.n_domain, config.n_initial)
        data = eqx.tree_at(lambda d: (d.domain, d.initial), data, points)

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Missing boundary condition")
            loss = jinns.loss.LossPDENonStatio(
                u=u,
                loss_weights=jinns.loss.LossWeightsPDENonStatio(
                    dyn_loss=jnp.asarray(1.0), initial_condition=jnp.asarray(1.0)
                ),
                dynamic_loss=HJBEquation(),
                boundary_condition=None,
                initial_condition_fun=terminal_cost,
                params=params,
            )
        return ProblemBundle(
            name=self.name,
            u=AlongDiagonal(u, dim),
            params=params,
            data=data,
            loss=loss,
            config=config,
            definition=self,
            in_size=1 + dim,
            u_ref=lambda t_x: hjb_exact(to_diagonal(t_x, dim)),
            domain={"xmin": 0.0, "xmax": 1.0, "tmin": 0.0, "tmax": tmax},
            sample_points=sample,
            region=gaussian_region(dim, tmax),
        )


class HJB2D(HJB):
    name, dim = "hjb2d", 2


class HJB10D(HJB):
    name, dim = "hjb10d", 10
