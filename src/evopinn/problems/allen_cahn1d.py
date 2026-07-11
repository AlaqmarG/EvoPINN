"""1-D Allen–Cahn equation (forward PINN via PINA)."""

from __future__ import annotations

import torch
from pina import Condition
from pina.domain import CartesianDomain
from pina.equation import Equation
from pina.equation.zoo import AllenCahnEquation, FixedValue
from pina.problem import SpatialProblem, TimeDependentProblem

from evopinn.problems.base import ProblemBundle, ProblemConfig
from evopinn.problems.pina_common import ALLEN_CAHN_CONDITION_MAP, build_pina_stack


def _initial_condition(input_, output_):
    x = input_.extract("x")
    u_0 = x**2 * torch.cos(torch.pi * x)
    return output_ - u_0


class EvoAllenCahnProblem(TimeDependentProblem, SpatialProblem):
    """Allen–Cahn with Dirichlet BC u=±1 (jinns-compatible formulation)."""

    output_variables = ["u"]
    spatial_domain = CartesianDomain({"x": [-1, 1]})
    temporal_domain = CartesianDomain({"t": [0, 1]})

    domains = {
        "D": spatial_domain.update(temporal_domain),
        "t0": spatial_domain.update(CartesianDomain({"t": 0})),
        "boundary": spatial_domain.partial().update(temporal_domain),
    }

    conditions = {
        "boundary": Condition(domain="boundary", equation=FixedValue(-1.0)),
        "t0": Condition(domain="t0", equation=Equation(_initial_condition)),
    }

    def __init__(self, alpha: float = 1e-4, beta: float = 5.0):
        super().__init__()
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.conditions["D"] = Condition(
            domain="D",
            equation=AllenCahnEquation(alpha=self.alpha, beta=self.beta),
        )


class AllenCahn1D:
    """Allen–Cahn on [0,T] x [-1,1] with cubic nonlinearity."""

    name = "allen_cahn1d"

    def build(self, config: ProblemConfig, seed: int | None = None) -> ProblemBundle:
        eps = float(config.extra.get("eps", 0.01))
        tmax = float(config.tmax)
        xmin, xmax = -1.0, 1.0
        tmin = 0.0

        cfg = config
        if seed is not None:
            cfg = ProblemConfig(**{**config.__dict__, "seed": int(seed)})

        alpha = eps**2
        pina_problem = EvoAllenCahnProblem(alpha=alpha, beta=5.0)
        model, solver, batches = build_pina_stack(
            pina_problem,
            cfg,
            has_boundary=True,
            condition_map=ALLEN_CAHN_CONDITION_MAP,
        )

        return ProblemBundle(
            name=self.name,
            pina_problem=pina_problem,
            model=model,
            solver=solver,
            batches=batches,
            condition_map=ALLEN_CAHN_CONDITION_MAP,
            config=cfg,
            eq_param_names=(),
            u_ref=None,
            domain={"xmin": xmin, "xmax": xmax, "tmin": tmin, "tmax": tmax},
        )
