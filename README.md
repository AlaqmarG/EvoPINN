# EvoPINN

Training **physics-informed neural networks (PINNs)** with JAX using optimizers:

1. **SOO** (single-objective)
   - **BP** (backprop-based): Adam, SGD, SGD+Nesterov, L-BFGS; plus NGD and ssBFGS (jinns) as SOO-only PINN baselines
   - **BP-free** (backprop-free): CMA-ES, Open-ES, DE, GA, PSO
2. **MOO** (multi-objective)
   - **BP**: the same four backprop optimizers, run as parallel weighted-sum scalarization: a population of networks, each on its own weighting of the loss terms (`mode: moo`; vectorized with `jax.vmap`)
   - **BP-free**: NSGA-II, NSGA-III, MOPSO-CD

**BP** methods update the weights with gradients obtained by backpropagation; **BP-free**
methods use loss values only.

SOO/BP and MOO/BP share one training loop. With $N$ = `budget.population_size` and
$T$ = `budget.max_steps`:

- **SOO/BP** trains one network on the unweighted sum of the loss terms for $N \cdot T$ steps
  (`budget.n_steps`).
- **MOO/BP** trains $N$ networks from the same initialization for $T$ steps, each on its own
  weighting of the loss terms. With $M$ loss terms, the first $M$ networks get the corners
  ($M$ on one term, 0 on the others); the rest get Dirichlet(1, …, 1) draws (seeded by the run
  seed). All weightings sum to $M$, so the centre weighting is $(1, …, 1)$: the SOO loss, at
  the same scale.

Both use $N \cdot T$ gradient evaluations (`budget.max_evals`) and the same update rule, so
the difference between them comes only from the population and its weightings.

PDE problems and losses are defined with [jinns](https://mia_jinns.gitlab.io/jinns/index.html). BP-free methods optimize the flattened weight vector through a black-box objective API.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .\.venv\Scripts\activate
pip install -r requirements.txt
pytest -q
```

## Configs, logs, and Weights & Biases

One YAML per experiment setting. Configs are organized as `configs/<problem>/<mode>/<paradigm>/<method>/<method>_seed<N>.yaml`
(`<mode>`: `soo` or `moo`; `<paradigm>`: `bp` or `bp_free`)
(e.g. `configs/burgers1d/soo/bp/adam/adam_seed0.yaml`). Smoke tests live under `configs/smoke/`.
Results mirror the same layout under `results/` (e.g. `results/burgers1d/soo/bp/adam/adam_seed0/`).
Each file sets:

- `seed` for reproducibility
- `run_name` (e.g. `burgers1d_adam_seed0`) for W&B and logs
- `result_subdir` — nested path under `results/`
- `group` (e.g. `burgers1d_cmaes`) — one W&B group per problem × optimizer
- `output_dir: results` (results root)

### Run one experiment

```bash
python -m scripts.run --config configs/burgers1d/soo/bp/adam/adam_seed0.yaml
python -m scripts.run --config configs/burgers1d/soo/bp_free/cmaes/cmaes_seed0.yaml --seed 0
```

- Results → `results/<problem>/<mode>/<paradigm>/<method>/<method>_seed<N>/`
  - `run.log` (text log), `metrics.json`, `config.yaml` (the config as run), `solution.png` (the trained u(t, x))
  - `pareto_history.npz`: Pareto fronts, losses $(\mathcal{L}_{pde}, \mathcal{L}_{ic}, \mathcal{L}_{bc})$
    and weights, every `front_snapshots.every_evals` evaluations (default: a tenth of the budget)
    plus the final front (one row for SOO). `front_snapshots.weights: false` keeps weights for the
    final front only. Load with `load_front_history(path)` or `load_final_front(run_dir)` from
    `src.metrics.front_history`.
  - `best_params.npy` (and `knee_params.npy` for MOO): flat weights of the selected network
- W&B → the project and entity you set (see below)

### W&B settings from the shell

There is no default project or entity: give the project (and optionally the entity; W&B
otherwise uses your account's default) with a flag or an environment variable. A run with W&B
on and no project stops at the start. A flag beats an environment variable, which beats a
`wandb:` entry in the config.

```bash
python -m scripts.run --config <file> --wandb-project MyProject --wandb-entity my-team --wandb-mode offline
WANDB_PROJECT=MyProject WANDB_ENTITY=my-team WANDB_MODE=disabled python -m scripts.run --config <file>
```

`--wandb-mode`/`WANDB_MODE`: `online`, `offline` (saved locally, upload later with `wandb sync`) or
`disabled` (no W&B at all). The same variables work with `run_batch` and the Slurm scripts.

### Run several configs locally

```bash
python -m scripts.run_batch --all-configs --wandb-mode online   # or --pattern 'burgers1d/**/*.yaml'
```

### Slurm (Digital Research Alliance of Canada clusters)

Once per cluster, on a login node: clone the repo (under `$PROJECT` or `$SCRATCH`), then build the
environment. It installs from the Alliance wheelhouse and falls back to PyPI only for packages the
wheelhouse lacks; the exact versions go to `requirements-<cluster>.lock` (commit it).

```bash
bash scripts/slurm/setup_env.sh
```

Submit configs as one job array, one config per task (smoke configs are skipped):

```bash
scripts/slurm/submit.sh def-<account>                                   # all of configs/
scripts/slurm/submit.sh def-<account> configs/burgers1d/soo -- --time=6:00:00
```

- Defaults in `scripts/slurm/run_array.sbatch`: 1 GPU, 4 CPUs, 16 GB, 3 h; override with `sbatch`
  options after `--`. At most `MAX_PARALLEL` (20) tasks run at once.
- Environment settings: `PY_MODULE` (`python/3.12`), `ENV_DIR` (`~/envs/evopinn`), `CUDA_MODULE`
  (empty; set it if the cluster's `jaxlib` needs a CUDA module), `WANDB_MODE` (`offline`).
- Each job log (`logs/slurm/`) prints `jax.devices()`, so you can confirm the GPU is used.
- W&B: set `WANDB_PROJECT`, `WANDB_ENTITY` or `WANDB_MODE` before `submit.sh`, e.g.
  `WANDB_MODE=disabled scripts/slurm/submit.sh def-<account> configs/burgers1d`.
- Compute nodes may have no internet, so W&B runs offline by default. Upload from a login node afterwards:
  `wandb sync wandb/offline-run-*`.

## Layout

| Path | Role |
|------|------|
| `src/problems/` | jinns-backed PDE definitions (Burgers, Allen–Cahn) |
| `src/networks/` | PINN MLP construction and parameter flattening |
| `src/objectives/` | `PINNObjectives`: flat weights → loss terms (vector or weighted sum) |
| `src/optimizers/bp/` | Adam, SGD, SGD+Nesterov, L-BFGS (one weighted-sum loop for SOO/BP and MOO/BP); NGD, ssBFGS (SOO only, jinns) |
| `src/optimizers/bp_free/soo/` | SOO/BP-free: CMA-ES, Open-ES, DE, GA, PSO (evosax) |
| `src/optimizers/bp_free/moo/` | MOO/BP-free: NSGA-II, NSGA-III, MOPSO-CD (pymoo) |
| `src/metrics/` | Pareto front and solution-error metrics |
| `src/train/` | Single-run driver and W&B logging |
| `src/utils/` | Run/result paths and config discovery |
| `src/utils/viz/` | Solution-field plot of the trained network (the only per-run figure) |
| `configs/` | YAML configs by problem / mode / paradigm |
| `results/` | Run artifacts mirroring the config tree |
| `logs/` | Slurm job output (`logs/slurm/`) and batch summaries (`logs/batch/`); each run's `run.log` is in its results folder |
| `reports/` | Dated reports (`YYYY-MM-DD/HH-MM-SS/report.tex`) and comparison CSVs |
| `scripts/` | Entry points: `run`, `run_batch`, `slurm/` |

## Citation / related work

- jinns: Gangloff & Jouvin, *jinns: a JAX Library for Physics-Informed Neural Networks*, arXiv:2412.14132
- NSGA-PINN multi-term training; neuroevolution PINN benchmarks (CMA-ES vs SGD)
