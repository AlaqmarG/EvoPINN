# EvoPINN

JAX-first framework for training **physics-informed neural networks (PINNs)** with optimizers grouped as:

1. **SOO** (single-objective)
   - **GD** — gradient-based (Adam, NGD, ssBFGS)
   - **EA** — evolutionary (CMA-ES, Open-ES, DE, GA, PSO)
2. **MOO** (multi-objective)
   - **GD** — parallel weighted-sum scalarization: a population of networks, each trained with Adam, SGD, SGD+Nesterov or L-BFGS on its own weighting of the loss terms (`mode: moo`; vectorized with `jax.vmap`)
   - **EA** — evolutionary MOO (NSGA-II, NSGA-III, MOPSO-CD)

PDE problems and losses are defined with [jinns](https://mia_jinns.gitlab.io/jinns/index.html). Evolutionary / MOO trainers optimize a flattened neural-parameter vector through a black-box fitness API.

## Setup

Requires **Python ≥ 3.11**.

```bash
python -m venv .venv
# Windows
.\.venv\Scripts\activate
# Linux/macOS
# source .venv/bin/activate

pip install -e ".[dev]"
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

## Layout

| Path | Role |
|------|------|
| `src/problems/` | jinns-backed PDE definitions (Burgers, Allen–Cahn) |
| `src/networks/` | PINN MLP construction and parameter flattening |
| `src/objectives/` | `PINNObjectives`: flat weights → loss terms (vector or weighted sum) |
| `src/optimizers/soo/gd/` | SOO/GD trainers (Adam, NGD, ssBFGS) |
| `src/optimizers/soo/ea/` | SOO/EA trainers (CMA-ES, Open-ES, DE, GA, PSO) |
| `src/optimizers/moo/gd/` | MOO/GD trainers (parallel weighted-sum scalarization) |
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
