# EvoPINN

JAX-first framework for training **physics-informed neural networks (PINNs)** with optimizers grouped as:

1. **SOO** (single-objective)
   - **GD** — gradient-based: Adam, SGD, SGD+Nesterov, L-BFGS; plus NGD and ssBFGS (jinns) as SOO-only PINN baselines
   - **EA** — evolutionary (CMA-ES, Open-ES, DE, GA, PSO)
2. **MOO** (multi-objective)
   - **GD** — the same four gradient optimizers, run as parallel weighted-sum scalarization: a population of networks, each on its own weighting of the loss terms (`mode: moo`; vectorized with `jax.vmap`)
   - **EA** — evolutionary MOO (NSGA-II, NSGA-III, MOPSO-CD)

SOO/GD and MOO/GD share one training loop. With $N$ = `budget.population_size` and
$T$ = `budget.max_steps`:

- **SOO/GD** trains one network on the unweighted sum of the loss terms for $N \cdot T$ steps
  (`budget.n_steps`).
- **MOO/GD** trains $N$ networks from the same initialization for $T$ steps, each on its own
  weighting of the loss terms. With $M$ loss terms, the first $M$ networks get the corners
  ($M$ on one term, 0 on the others); the rest get Dirichlet(1, …, 1) draws (seeded by the run
  seed). All weightings sum to $M$, so the centre weighting is $(1, …, 1)$: the SOO loss, at
  the same scale.

Both use $N \cdot T$ gradient evaluations (`budget.max_evals`) and the same update rule, so
the difference between them comes only from the population and its weightings.

PDE problems and losses are defined with [jinns](https://mia_jinns.gitlab.io/jinns/index.html). Evolutionary / MOO trainers optimize a flattened neural-parameter vector through a black-box fitness API.

## Setup

Requires **Python ≥ 3.11**. This is research code, not an installable package:
install the dependencies and run everything from the repo root.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .\.venv\Scripts\activate
pip install -r requirements.txt
pytest -q
```

## Configs, logs, and Weights & Biases

Generate one YAML per experiment setting:

```bash
python scripts/generate_configs.py
```

Configs are organized as `configs/<problem>/<mode>/<paradigm>/<method>/<method>_seed<N>.yaml`
(e.g. `configs/burgers1d/soo/gd/adam/adam_seed0.yaml`). Smoke tests live under `configs/smoke/`.
Results mirror the same layout under `results/` (e.g. `results/burgers1d/soo/gd/adam/adam_seed0/`).
Each file sets:

- `seed` for reproducibility
- `run_name` (e.g. `burgers1d_adam_seed0`) for W&B and logs
- `result_subdir` — nested path under `results/`
- `group` (e.g. `burgers1d_cmaes`) — one W&B group per problem × optimizer
- `wandb.project: EvoPINN`, `wandb.entity: rasa_research`
- `log_dir: logs` (file logs) and `output_dir: results` (results root)

### Run one experiment

```bash
python -m scripts.run --config configs/burgers1d/soo/gd/adam/adam_seed0.yaml
python -m scripts.run --config configs/burgers1d/soo/ea/cmaes/cmaes_seed0.yaml --seed 0
```

- Logs → `logs/<problem>/<mode>/<paradigm>/<method>/<method>_seed<N>/run.log` (mirrors `results/`)
- Results → `results/<problem>/<mode>/<paradigm>/<method>/<method>_seed<N>/`
- W&B → [rasa_research/EvoPINN](https://wandb.ai/rasa_research/EvoPINN)

### Comparison suite + LaTeX report

```bash
python -m scripts.run_batch --wandb-mode online          # run configs, then write the report
python -m scripts.make_report --results-dir results --latex   # report only
```

Report: `reports/YYYY-MM-DD/HH-MM-SS/report.tex` (with comparison CSVs in the same folder).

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
- Compute nodes may have no internet, so W&B runs offline. Upload from a login node afterwards:
  `wandb sync wandb/offline-run-*`.

## Layout

| Path | Role |
|------|------|
| `src/problems/` | jinns-backed PDE definitions (Burgers, Allen–Cahn) |
| `src/networks/` | PINN MLP construction and parameter flattening |
| `src/objectives/` | `PINNObjectives`: flat weights → loss terms (vector or weighted sum) |
| `src/optimizers/gd/` | Adam, SGD, SGD+Nesterov, L-BFGS: one weighted-sum loop for SOO/GD and MOO/GD |
| `src/optimizers/soo/gd/` | SOO-only gradient baselines from jinns (NGD, ssBFGS) |
| `src/optimizers/soo/ea/` | SOO/EA trainers (CMA-ES, Open-ES, DE, GA, PSO) |
| `src/optimizers/moo/ea/` | MOO/EA trainers (NSGA-II, NSGA-III, MOPSO) |
| `src/metrics/` | Pareto front and solution-error metrics |
| `src/train/` | Single-run driver and W&B logging |
| `src/utils/` | Run/result paths and config discovery |
| `src/utils/report/` | Collect run metrics, build tables, write the LaTeX report |
| `src/utils/viz/` | Loss curves, objective-space and solution plots |
| `configs/` | YAML configs by problem / mode / paradigm |
| `results/` | Run artifacts mirroring the config tree |
| `logs/` | Per-run text logs mirroring the config tree (`…/run.log`; batch logs under `logs/batch/`) |
| `reports/` | Dated reports (`YYYY-MM-DD/HH-MM-SS/report.tex`) and comparison CSVs |
| `scripts/` | Entry points: `run`, `run_batch`, `make_report`, `generate_configs`, `plot_convergence` |

## Citation / related work

- jinns: Gangloff & Jouvin, *jinns: a JAX Library for Physics-Informed Neural Networks*, arXiv:2412.14132
- NSGA-PINN multi-term training; neuroevolution PINN benchmarks (CMA-ES vs SGD)
