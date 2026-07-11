"""Generate one YAML config per experiment setting under configs/."""

from __future__ import annotations

import shutil
from pathlib import Path

import yaml

from evopinn.optimizers.defaults import optimizer_kwargs

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs"
DEFAULT_SEEDS = (0, 1, 2, 3, 4)

SOO_GD = ("adam", "sgd", "sgd_nesterov", "lbfgs")
SOO_EA = ("cmaes", "openes", "de", "ga", "ga_sbxpm", "pso")
MOO_GD = ("adam", "sgd", "sgd_nesterov", "lbfgs")
MOO_EA = ("nsga2", "nsga3", "mopso")


def main() -> None:
    if CONFIG_DIR.exists():
        shutil.rmtree(CONFIG_DIR)
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)

    seeds = list(DEFAULT_SEEDS)
    problems = {
        "burgers1d": {
            "extra": {"nu": 0.003183098861837907},
            "width": 20,
            "depth": 3,
            "n_domain": 256,
            "n_boundary": 128,
            "n_initial": 128,
        },
        "allen_cahn1d": {
            "extra": {"eps": 0.01},
            "width": 20,
            "depth": 3,
            "n_domain": 256,
            "n_boundary": 128,
            "n_initial": 128,
        },
    }

    soo_opts = {opt: {"kwargs": optimizer_kwargs(opt)} for opt in (*SOO_GD, *SOO_EA)}
    moo_ea_opts = {opt: {"kwargs": optimizer_kwargs(opt)} for opt in MOO_EA}
    moo_gd_opts = {opt: {"kwargs": optimizer_kwargs(opt)} for opt in MOO_GD}

    MAX_EVALS = 64_000
    POP_SIZE = 64
    MAX_STEPS = MAX_EVALS // POP_SIZE
    budget_soo = {
        "n_steps": MAX_EVALS,
        "max_steps": MAX_STEPS,
        "population_size": POP_SIZE,
        "max_evals": MAX_EVALS,
    }
    budget_moo = {
        "max_steps": MAX_STEPS,
        "population_size": POP_SIZE,
        "max_evals": MAX_EVALS,
    }
    smoke_budget_soo = {
        "n_steps": 15,
        "max_steps": 3,
        "population_size": 8,
        "max_evals": 24,
    }
    smoke_budget_moo = {
        "max_steps": 3,
        "population_size": 12,
        "max_evals": 36,
    }

    created: list[str] = []

    def write_cfg(rel_path: str, cfg: dict) -> None:
        path = CONFIG_DIR / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        cfg = {**cfg, "result_subdir": rel_path.replace(".yaml", "").replace("\\", "/")}
        path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        created.append(rel_path.replace("\\", "/"))

    def soo_paradigm(opt: str) -> str:
        if opt in SOO_GD:
            return "gd"
        if opt in SOO_EA:
            return "ea"
        raise KeyError(opt)

    for pname, pcfg in problems.items():
        for opt, ocfg in soo_opts.items():
            paradigm = soo_paradigm(opt)
            for seed in seeds:
                run_name = f"{pname}_{opt}_seed{seed}"
                rel_path = f"{pname}/soo/{paradigm}/{opt}/{opt}_seed{seed}.yaml"
                group = f"{pname}_{opt}"
                write_cfg(
                    rel_path,
                    {
                        "seed": seed,
                        "mode": "soo",
                        "run_name": run_name,
                        "group": group,
                        "output_dir": "results",
                        "log_dir": "logs",
                        "problem": {
                            "name": pname,
                            "width": pcfg["width"],
                            "depth": pcfg["depth"],
                            "n_domain": pcfg["n_domain"],
                            "n_boundary": pcfg["n_boundary"],
                            "n_initial": pcfg["n_initial"],
                            "tmax": 1.0,
                            "extra": pcfg["extra"],
                        },
                        "budget": budget_soo,
                        "optimizer": {"name": opt, "kwargs": ocfg["kwargs"]},
                        "wandb": {
                            "enabled": True,
                            "project": "EvoPINNacle",
                            "entity": "rasa_research",
                            "group": group,
                            "name": run_name,
                            "mode": "online",
                            "tags": [pname, opt, "soo", paradigm],
                        },
                    },
                )

        for opt, ocfg in moo_ea_opts.items():
            for seed in seeds:
                run_name = f"{pname}_{opt}_seed{seed}"
                rel_path = f"{pname}/moo/ea/{opt}/{opt}_seed{seed}.yaml"
                group = f"{pname}_{opt}"
                write_cfg(
                    rel_path,
                    {
                        "seed": seed,
                        "mode": "moo",
                        "run_name": run_name,
                        "group": group,
                        "output_dir": "results",
                        "log_dir": "logs",
                        "problem": {
                            "name": pname,
                            "width": pcfg["width"],
                            "depth": pcfg["depth"],
                            "n_domain": pcfg["n_domain"],
                            "n_boundary": pcfg["n_boundary"],
                            "n_initial": pcfg["n_initial"],
                            "tmax": 1.0,
                            "extra": pcfg["extra"],
                        },
                        "budget": budget_moo,
                        "optimizer": {"name": opt, "kwargs": ocfg["kwargs"]},
                        "wandb": {
                            "enabled": True,
                            "project": "EvoPINNacle",
                            "entity": "rasa_research",
                            "group": group,
                            "name": run_name,
                            "mode": "online",
                            "tags": [pname, opt, "moo", "ea"],
                        },
                    },
                )

        for opt, ocfg in moo_gd_opts.items():
            for seed in seeds:
                run_name = f"{pname}_{opt}_moo_seed{seed}"
                rel_path = f"{pname}/moo/gd/{opt}/{opt}_seed{seed}.yaml"
                group = f"{pname}_{opt}_moo"
                write_cfg(
                    rel_path,
                    {
                        "seed": seed,
                        "mode": "moo",
                        "run_name": run_name,
                        "group": group,
                        "output_dir": "results",
                        "log_dir": "logs",
                        "problem": {
                            "name": pname,
                            "width": pcfg["width"],
                            "depth": pcfg["depth"],
                            "n_domain": pcfg["n_domain"],
                            "n_boundary": pcfg["n_boundary"],
                            "n_initial": pcfg["n_initial"],
                            "tmax": 1.0,
                            "extra": pcfg["extra"],
                        },
                        "budget": budget_moo,
                        "optimizer": {"name": opt, "kwargs": ocfg["kwargs"]},
                        "wandb": {
                            "enabled": True,
                            "project": "EvoPINNacle",
                            "entity": "rasa_research",
                            "group": group,
                            "name": run_name,
                            "mode": "online",
                            "tags": [pname, opt, "moo", "gd"],
                        },
                    },
                )

    smoke_seed = 2
    smoke_specs = (
        ("adam", "soo", "gd", smoke_budget_soo, optimizer_kwargs("adam") | {"learning_rate": 0.01}),
        ("cmaes", "soo", "ea", smoke_budget_soo, optimizer_kwargs("cmaes")),
        ("nsga2", "moo", "ea", smoke_budget_moo, optimizer_kwargs("nsga2")),
        ("adam", "moo", "gd", smoke_budget_moo, optimizer_kwargs("adam") | {"learning_rate": 0.01}),
    )
    for opt, mode, paradigm, budget, kwargs in smoke_specs:
        run_name = f"smoke_burgers1d_{opt}_seed{smoke_seed}"
        group = f"burgers1d_{opt}"
        rel_path = f"smoke/burgers1d/{mode}/{paradigm}/{opt}/{opt}_seed{smoke_seed}.yaml"
        write_cfg(
            rel_path,
            {
                "seed": smoke_seed,
                "mode": mode,
                "run_name": run_name,
                "group": group,
                "output_dir": "results",
                "log_dir": "logs",
                "problem": {
                    "name": "burgers1d",
                    "width": 8,
                    "depth": 2,
                    "n_domain": 64,
                    "n_boundary": 32,
                    "n_initial": 32,
                    "tmax": 1.0,
                    "extra": {"nu": 0.003183098861837907},
                },
                "budget": budget,
                "optimizer": {"name": opt, "kwargs": kwargs},
                "wandb": {
                    "enabled": True,
                    "project": "EvoPINNacle",
                    "entity": "rasa_research",
                    "group": group,
                    "name": run_name,
                    "mode": "online",
                    "tags": ["smoke", "burgers1d", opt, mode, paradigm],
                },
            },
        )

    print(f"Created {len(created)} configs in {CONFIG_DIR}")
    for name in created:
        print(name)


if __name__ == "__main__":
    main()
