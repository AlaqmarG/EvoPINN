"""Generate one YAML config per experiment setting under configs/."""

from __future__ import annotations

import shutil
from pathlib import Path

import yaml

from src.optimizers.defaults import optimizer_kwargs

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs"
DEFAULT_SEEDS = (0, 1, 2)

SHARED_BP = ("adam", "sgd", "sgd_nesterov", "lbfgs")  # same loop in SOO and MOO
SOO_BP = (*SHARED_BP, "ngd", "ssbfgs")
SOO_BP_FREE = ("cmaes", "openes", "de", "ga", "ga_sbxpm", "pso")
MOO_BP = SHARED_BP  # parallel weighted-sum scalarization
MOO_BP_FREE = ("nsga2", "nsga2_sa_gm_without_x", "nsga2_sa_align", "nsga3", "mopso")


def main() -> None:
    # Clear the experiment configs, but keep the stored nadir (configs/nadir.json).
    if CONFIG_DIR.exists():
        for child in CONFIG_DIR.iterdir():
            if child.is_dir():
                shutil.rmtree(child)
            elif child.suffix == ".yaml":
                child.unlink()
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

    soo_opts = {opt: {"kwargs": optimizer_kwargs(opt)} for opt in (*SOO_BP, *SOO_BP_FREE)}
    # (optimizer, paradigm); MOO/BP names get a "_moo" suffix in run names to stay
    # distinct from the SOO/BP runs of the same optimizer.
    moo_specs = [(opt, "bp") for opt in MOO_BP] + [(opt, "bp_free") for opt in MOO_BP_FREE]

    # Same number of iterations (steps / generations) for every family; MOO runs are
    # scored on a Pareto archive of ARCHIVE_SIZE members, as many as MOO/BP networks.
    STEPS = 64_000
    BP_FREE_POP_SIZE = 128
    MOO_BP_NETWORKS = 9
    ARCHIVE_SIZE = MOO_BP_NETWORKS
    budgets = {
        ("soo", "bp"): {"max_steps": STEPS, "population_size": 1},
        ("moo", "bp"): {
            "max_steps": STEPS,
            "population_size": MOO_BP_NETWORKS,
            "archive_size": ARCHIVE_SIZE,
        },
        ("soo", "bp_free"): {"max_steps": STEPS, "population_size": BP_FREE_POP_SIZE},
        ("moo", "bp_free"): {
            "max_steps": STEPS,
            "population_size": BP_FREE_POP_SIZE,
            "archive_size": ARCHIVE_SIZE,
        },
    }
    smoke_budgets = {
        ("soo", "bp"): {"max_steps": 15, "population_size": 1},
        ("soo", "bp_free"): {"max_steps": 3, "population_size": 8},
        ("moo", "bp_free"): {"max_steps": 3, "population_size": 12, "archive_size": 9},
    }

    created: list[str] = []

    def write_cfg(rel_path: str, cfg: dict) -> None:
        path = CONFIG_DIR / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        cfg = {**cfg, "result_subdir": rel_path.replace(".yaml", "").replace("\\", "/")}
        path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        created.append(rel_path.replace("\\", "/"))

    def soo_paradigm(opt: str) -> str:
        if opt in SOO_BP:
            return "bp"
        if opt in SOO_BP_FREE:
            return "bp_free"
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
                        "budget": budgets[("soo", paradigm)],
                        "optimizer": {"name": opt, "kwargs": ocfg["kwargs"]},
                        "wandb": {
                            "enabled": True,
                            "group": group,
                            "name": run_name,
                            "mode": "online",
                            "tags": [pname, opt, "soo", paradigm, f"seed{seed}"],
                        },
                    },
                )

        for opt, par in moo_specs:
            suffix = "_moo" if par == "bp" else ""
            for seed in seeds:
                run_name = f"{pname}_{opt}{suffix}_seed{seed}"
                rel_path = f"{pname}/moo/{par}/{opt}/{opt}_seed{seed}.yaml"
                group = f"{pname}_{opt}{suffix}"
                write_cfg(
                    rel_path,
                    {
                        "seed": seed,
                        "mode": "moo",
                        "run_name": run_name,
                        "group": group,
                        "output_dir": "results",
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
                        "budget": budgets[("moo", par)],
                        "optimizer": {"name": opt, "kwargs": optimizer_kwargs(opt)},
                        "wandb": {
                            "enabled": True,
                            "group": group,
                            "name": run_name,
                            "mode": "online",
                            "tags": [pname, opt, "moo", par, f"seed{seed}"],
                        },
                    },
                )

    smoke_seed = 2
    smoke_specs = (
        ("adam", "soo", "bp", optimizer_kwargs("adam") | {"learning_rate": 0.01}),
        ("cmaes", "soo", "bp_free", optimizer_kwargs("cmaes")),
        ("nsga2", "moo", "bp_free", optimizer_kwargs("nsga2")),
    )
    for opt, mode, paradigm, kwargs in smoke_specs:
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
                "budget": smoke_budgets[(mode, paradigm)],
                "optimizer": {"name": opt, "kwargs": kwargs},
                "wandb": {
                    "enabled": True,
                    "group": group,
                    "name": run_name,
                    "mode": "online",
                    "tags": ["smoke", "burgers1d", opt, mode, paradigm, f"seed{smoke_seed}"],
                },
            },
        )

    print(f"Created {len(created)} configs in {CONFIG_DIR}")
    for name in created:
        print(name)


if __name__ == "__main__":
    main()
