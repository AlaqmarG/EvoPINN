# EvoPINN

Framework for training **physics-informed neural networks (PINNs)** with evolutionary and gradient-based optimizers, built on [PINA](https://github.com/mathLab/PINA) (PyTorch) and JAX (evosax / pymoo).

Optimizers are organized as:

| Objective | Paradigm | Methods |
|-----------|----------|---------|
| **SOO** (single-objective) | **GD** | Adam, SGD, SGD+Nesterov, L-BFGS |
| | **EA** | CMA-ES, Open-ES, DE, GA (UC+GM), GA (SBX+PM), PSO |
| **MOO** (multi-objective) | **GD** | Adam, SGD, SGD+Nesterov, L-BFGS (parallel weighted-sum scalarization) |
| | **EA** | NSGA-II, NSGA-III |

**Problems:** 1D Burgers and Allen–Cahn (`t`, `x` inputs). Losses are evaluated through a unified black-box fitness API over flattened network parameters.

## Setup

Requires **Python ≥ 3.11**.

```bash
python -m venv .venv
# Windows
.\.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate

pip install -e ".[dev]"
```

On **WSL2 + GPU**, use `scripts/setup_wsl_gpu.sh` to create a Linux-native venv (recommended for long experiment batches).

## Configs, logs, and Weights & Biases

Generate the full config grid (seeds 0–4):

```bash
python experiments/generate_configs.py
```

Add extra seeds without regenerating everything:

```bash
python scripts/add_seeds.py --seeds 3 4
```

Configs follow:

`configs/<problem>/<mode>/<paradigm>/<method>/<method>_seed<N>.yaml`

Examples:

- `configs/burgers1d/soo/gd/adam/adam_seed0.yaml`
- `configs/allen_cahn1d/moo/ea/nsga2/nsga2_seed0.yaml`

Smoke tests live under `configs/smoke/`. Results and logs mirror the same tree under `results/` and `logs/`.

Each config sets:

- `seed` — reproducibility
- `run_name` — W&B run name (e.g. `burgers1d_adam_seed0`)
- `group` — W&B group per problem × optimizer (e.g. `burgers1d_cmaes`)
- `result_subdir` — nested path under `results/`
- `wandb.project: EvoPINNacle`, `wandb.entity: rasa_research`
- Budget: **64 000** evaluations (1000 steps × population 64 for EA/MOO)

### Run one experiment

```bash
python -m experiments.run --config configs/burgers1d/soo/gd/adam/adam_seed0.yaml
python -m experiments.run --config configs/burgers1d/moo/ea/nsga2/nsga2_seed0.yaml --wandb-mode online
```

- Logs → `logs/<problem>/…/<method>_seed<N>/run.log`
- Results → `results/<problem>/…/<method>_seed<N>/` (`metrics.json`, `pareto.png`, `solution.png`, …)
- W&B → [rasa_research/EvoPINNacle](https://wandb.ai/rasa_research/EvoPINNacle)

### Batch runs

```bash
# All non-smoke MOO configs (excludes mopso)
bash scripts/run_moo_batch.sh

# Only configs missing metrics.json
MISSING_ONLY=1 bash scripts/run_moo_batch.sh

# Re-run even when results exist
FORCE=1 bash scripts/run_moo_batch.sh

# Seeds 3 and 4 for all methods (both problems)
bash scripts/run_seed34_batch.sh
```

Verify W&B project on all YAMLs:

```bash
python scripts/audit_wandb_project.py
```

### Comparison suite + LaTeX report

```bash
python -m experiments.run_suite --wandb-mode online
python -m experiments.compare --results-dir results --latex
```

Report output: `reports/YYYY-MM-DD/HH-MM-SS/report.tex` (with comparison CSVs).

## Layout

| Path | Role |
|------|------|
| `src/evopinn/problems/` | PINA-backed PDE definitions (Burgers, Allen–Cahn) |
| `src/evopinn/fitness/` | `PINNFitness` — vector losses or weighted scalarization |
| `src/evopinn/nn/` | MLP + parameter flatten/load |
| `src/evopinn/optimizers/soo/gd/` | SOO/GD (Adam, SGD, SGD+Nesterov, L-BFGS) |
| `src/evopinn/optimizers/soo/ea/` | SOO/EA (CMA-ES, Open-ES, DE, GA, PSO) |
| `src/evopinn/optimizers/moo/gd/` | MOO/GD (parallel weighted-sum runs) |
| `src/evopinn/optimizers/moo/ea/` | MOO/EA (NSGA-II, NSGA-III) |
| `configs/` | YAML experiment configs |
| `experiments/` | CLI runners, config generation, reports |
| `scripts/` | Batch runners and WSL helpers |
| `tests/` | Pytest suite (smoke + unit tests) |

## Tests

```bash
pytest
```

Smoke tests use small budgets under `configs/smoke/` and run quickly on CPU.

## Citation / related work

- PINA: [mathLab/PINA](https://github.com/mathLab/PINA)
- NSGA-PINN multi-term training; neuroevolution PINN benchmarks (CMA-ES vs SGD)
