"""1-D viscous Burgers equation (forward PINN via PINA)."""

from __future__ import annotations

import math

import numpy as np
from pina.problem.zoo import BurgersProblem

from evopinn.problems.base import ProblemBundle, ProblemConfig
from evopinn.problems.pina_common import BURGERS_CONDITION_MAP, build_pina_stack


class Burgers1D:
    """Burgers: u_t + u u_x - nu u_xx = 0 on [0,T] x [-1,1]."""

    name = "burgers1d"

    def build(self, config: ProblemConfig, seed: int | None = None) -> ProblemBundle:
        nu = float(config.extra.get("nu", 0.01 / math.pi))
        tmax = float(config.tmax)
        xmin, xmax = -1.0, 1.0
        tmin = 0.0

        cfg = config
        if seed is not None:
            cfg = ProblemConfig(**{**config.__dict__, "seed": int(seed)})

        pina_problem = BurgersProblem(nu=nu)
        model, solver, batches = build_pina_stack(
            pina_problem,
            cfg,
            has_boundary=True,
            condition_map=BURGERS_CONDITION_MAP,
        )

        def u_ref(t_x: np.ndarray) -> np.ndarray:
            arr = np.asarray(t_x, dtype=np.float64)
            t = arr[..., 0]
            x = arr[..., 1]
            u = -np.sin(np.pi * x) * np.exp(-nu * (np.pi**2) * t)
            return np.asarray(u, dtype=float)[..., None]

        return ProblemBundle(
            name=self.name,
            pina_problem=pina_problem,
            model=model,
            solver=solver,
            batches=batches,
            condition_map=BURGERS_CONDITION_MAP,
            config=cfg,
            eq_param_names=(),
            u_ref=u_ref,
            domain={"xmin": xmin, "xmax": xmax, "tmin": tmin, "tmax": tmax},
        )
