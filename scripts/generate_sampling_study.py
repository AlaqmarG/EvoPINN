"""Configs for the sampling study: fixed against resampled collocation points.

Every problem of the ES benchmark, at 256 and 4096 interior points, trained on one fixed
set or on a new set every 1 or 10 steps, by Adam and the four strongest distribution ES.
Settings are the repository defaults (``optimizer_kwargs``) and the 50,000-step budget.
All runs of a seed start from the same points. Written to ``configs_sampling/``, which
``generate_configs.py`` does not clear.

``forgetting`` is a smaller grid with the forgetting probe (``src.metrics.forgetting``) every
500 steps: three problems at 256 points, Adam and SNES, 5 seeds, in ``configs_forgetting/``.

    python -m scripts.generate_sampling_study [sampling|forgetting]
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import yaml

from src.optimizers.defaults import optimizer_kwargs

ROOT = Path(__file__).resolve().parents[1]

PROBLEMS = {
    "burgers1d": {"nu": 0.003183098861837907},
    "allen_cahn1d": {"eps": 0.01},
    "convection1d": {"beta": 30.0},
    "reaction1d": {"rho": 5.0},
    "helmholtz2d": {"a1": 1.0, "a2": 4.0, "k": 1.0},
    "convection_diffusion1d": {"v": 6.0, "k": 1.0},
}
N_DOMAIN = (256, 4096)
SAMPLINGS = {
    "fixed": {"name": "fixed"},
    "resample1": {"name": "resample", "every": 1},
    "resample10": {"name": "resample", "every": 10},
}
METHODS = {
    "adam": "bp",
    "snes": "bp_free",
    "pgpe": "bp_free",
    "sep_cmaes": "bp_free",
    "xnes": "bp_free",
}
STEPS = 50_000
POP_SIZE = {"bp": 1, "bp_free": 128}
STUDIES = {
    "sampling": {
        "problems": PROBLEMS,
        "n_domain": N_DOMAIN,
        "methods": METHODS,
        "seeds": range(10),
    },
    "forgetting": {
        "problems": {
            k: PROBLEMS[k] for k in ("reaction1d", "burgers1d", "helmholtz2d")
        },
        "n_domain": (256,),
        "methods": {k: METHODS[k] for k in ("adam", "snes")},
        "seeds": range(5),
        "probe": {"every": 500},
    },
}


def main(study: str = "sampling") -> None:
    spec = STUDIES[study]
    out = ROOT / f"configs_{study}"
    shutil.rmtree(out, ignore_errors=True)
    n = 0
    for pname, extra in spec["problems"].items():
        for n_domain in spec["n_domain"]:
            for sname, sampling in SAMPLINGS.items():
                for opt, paradigm in spec["methods"].items():
                    for seed in spec["seeds"]:
                        rel = f"{pname}/points{n_domain}/{sname}/{opt}/{opt}_seed{seed}"
                        group = f"{study}_{pname}_points{n_domain}_{sname}_{opt}"
                        cfg = {
                            "seed": seed,
                            "mode": "soo",
                            "run_name": f"{group}_seed{seed}",
                            "group": group,
                            "output_dir": "results",
                            "problem": {
                                "name": pname,
                                "width": 20,
                                "depth": 3,
                                "n_domain": n_domain,
                                "n_boundary": 128,
                                "n_initial": 128,
                                "tmax": 1.0,
                                "extra": extra,
                                "sampling": sampling,
                            },
                            "budget": {
                                "max_steps": STEPS,
                                "population_size": POP_SIZE[paradigm],
                            },
                            "optimizer": {"name": opt, "kwargs": optimizer_kwargs(opt)},
                            "wandb": {
                                "enabled": True,
                                "group": group,
                                "name": f"{group}_seed{seed}",
                                "mode": "online",
                                "tags": [
                                    f"{study}_study",
                                    pname,
                                    f"points{n_domain}",
                                    sname,
                                    opt,
                                    paradigm,
                                ],
                            },
                            "result_subdir": f"{study}_study/{rel}",
                        }
                        if "probe" in spec:
                            cfg["probe"] = spec["probe"]
                        path = out / f"{rel}.yaml"
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_text(
                            yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8"
                        )
                        n += 1
    print(f"Created {n} configs in {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
