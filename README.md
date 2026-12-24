# EvoPINN

Training **physics-informed neural networks (PINNs)** with JAX using optimizers:

1. **SOO** (single-objective)
   - **BP** (backprop-based): Adam, SGD, SGD+Nesterov, L-BFGS; plus NGD and ssBFGS (jinns) and Adam+L-BFGS as SOO-only PINN baselines
   - **BP-free** (backprop-free): CMA-ES, xNES, Sep-CMA-ES, SNES, Open-ES, PGPE, LM-MA-ES, DE, GA, PSO; plus random search as a control
2. **MOO** (multi-objective)
   - **BP**: the same four backprop optimizers, run as parallel weighted-sum scalarization: a population of networks, each on its own weighting of the loss terms (`mode: moo`; vectorized with `jax.vmap`)
   - **BP-free**: NSGA-II, NSGA-III, MOPSO-CD; plus two NSGA-II variants with variation for
     network weights (`src/optimizers/bp_free/weight_space.py`): `nsga2_sa_gm_without_x`
     (self-adaptive Gaussian mutation of every weight, no crossover) and `nsga2_sa_align`
     (the same mutation after crossover of parents whose hidden units are aligned first)

**BP** methods update the weights with gradients obtained by backpropagation; **BP-free**
methods use loss values only.

### Budget

Every family runs the same number of iterations, $T$ = `budget.max_steps` (50,000 in the
generated configs):

| Family | Setup | Iterations |
|---|---|---|
| SOO/BP | 1 network | $T$ steps |
| MOO/BP | $N$ = 9 networks (`population_size`), one loss weighting each | $T$ steps |
| SOO/BP-free | population of 128 (`population_size`) | $T$ generations |
| MOO/BP-free | population of 128, Pareto archive of 9 (`archive_size`) | $T$ generations |

SOO/BP and MOO/BP share one training loop and the same update rule. MOO/BP trains $N$
networks from the same initialization, each on its own weighting of the loss terms. With $M$
loss terms, the first $M$ networks get the corners ($M$ on one term, 0 on the others); the
rest get Dirichlet(1, …, 1) draws (seeded by the run seed). All weightings sum to $M$, so the
centre weighting is $(1, …, 1)$: the SOO loss, at the same scale.

**Pareto archive.** MOO runs are scored on an archive of at most 9 members, as many as the
MOO/BP networks, so no method is scored on a larger set. The archive is taken from the current
population (not the best seen so far) and only for evaluation; the algorithms never see it.
It holds the population's non-dominated members; while there are more than 9, the member with
the smallest hypervolume contribution (in the nadir-normalized space of NHV, reference
$(1, 1, 1)$) is removed. For MOO/BP the archive is simply its non-dominated networks. NHV,
the other front metrics and the selected solution all come from the archive.

**Returned network.** Every SOO method returns the best network it evaluated during the run.
For the gradient methods this is the iterate with the lowest training loss, not the last one,
because a run can end on a loss spike.

The number of network evaluations (`n_evals`) and the wall time are recorded but do not stop
a run. NGD, ssBFGS and Adam+L-BFGS include their line-search trials in `n_evals`; plain L-BFGS counts
one per step. `budget.max_seconds` is an optional time limit (NGD and ssBFGS ignore it). Per-step metrics are logged every
`budget.log_every` steps (default: $T$ / 1000).

PDE problems and losses are defined with [jinns](https://mia_jinns.gitlab.io/jinns/index.html). BP-free methods optimize the flattened weight vector through a black-box objective API.

**Network.** A tanh MLP with `depth` hidden layers of `width` units and a linear output. Two
problem options change it: `weight_init: xavier` draws each weight from a normal with standard
deviation $\sqrt{2/(\text{fan-in} + \text{fan-out})}$ cut at 2 deviations and sets the biases to
0, and `scale_inputs: true` maps the problem's box to $[-1, 1]$ before the first layer. Burgers
uses the network of Raissi, Perdikaris and Karniadakis (2019): 8 hidden layers of 20 (3,021
weights), Xavier weights and scaled inputs. The other problems use 3 hidden layers of 20 (921
weights) with equinox's default initialization and unscaled inputs.

**Precision.** `problem.dtype` is `float64` (the default) or `float32`. The network, the
points and training are in that precision. The solution error is always in float64: the
network predicts in the run's precision and the reference and the error are float64, as
Raissi et al. scored their float32 network against their float64 data. Burgers runs in
float32, as they did.

**Burgers and Raissi et al.** Besides the network, points and precision, the Burgers L-BFGS
configs keep 50 past steps and allow up to 50 line-search trials (scipy's `maxcor` and `maxls`
in their code), and its budget of 50,000 iterations is their `maxiter`. What still differs:
they stop when the loss stops falling (`ftol` at machine precision, scipy's `gtol` of 1e-5)
and also cap function evaluations at 50,000, where the runs here take every step. Their
boundary time grid ends at t = 0.99, the last time of their data, and here at t = 1.

BP methods start from the network's initialization $x_0$ (by default equinox `Linear`:
$U(-1/\sqrt{\text{fan-in}}, 1/\sqrt{\text{fan-in}})$, as PyTorch's `nn.Linear`). All BP-free
methods start from one shared population, seeded by the run seed: member 0 is $x_0$ and every
weight of the other members is drawn uniformly from $[-0.1, 0.1]$ (`init_low`, `init_high`).
Population-based methods and random search use it as their first population; CMA-ES, xNES,
Sep-CMA-ES, SNES, Open-ES, PGPE and LM-MA-ES have no population and centre their search
distribution on $x_0$. The search box `xl`, `xu` (pymoo methods) is
separate and stays $[-2, 2]$.

MOPSO-CD differs from pymoo's defaults in two ways. Its velocity limit `max_velocity_rate` is
0.05 (pymoo: 0.5): steps are capped at `max_velocity_rate` × (`xu` − `xl`), and ±2 per weight
throws the particles far from any useful network. Its personal-best update is fixed: when the
new position and the personal best do not dominate each other, pymoo compares their crowding
distance over just those two points, which is always infinite for both, so the new position is
never taken; here the tie is broken at random, as in the original MOPSO-CD (Raquel & Naval,
2005). See `src/optimizers/bp_free/moo/mopso.py`.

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

### Fixed nadir for NHV

NHV is the hypervolume of the front after dividing each loss by a nadir point, with reference
point (1, ..., 1). The nadir is the worst value of each objective of the problem over 100
randomly initialized networks.
It is computed once per problem and network (width, depth, `weight_init`, `scale_inputs`) with a
fixed key and stored in
`configs/nadir.json`, so every seed and method of a problem uses the same scale. A run stops with
an error if its problem and architecture have no entry. Add missing entries with:

```bash
python -m scripts.compute_nadir            # all configs; existing entries are kept
python -m scripts.compute_nadir --force    # recompute the entries that have a config
```

### Run one experiment

```bash
python -m scripts.run --config configs/burgers1d/soo/bp/adam/adam_seed0.yaml
python -m scripts.run --config configs/burgers1d/soo/bp_free/cmaes/cmaes_seed0.yaml --seed 0
```

- Results → `results/<problem>/<mode>/<paradigm>/<method>/<method>_seed<N>/`
  - `run.log` (text log), `metrics.json`, `config.yaml` (the config as run), `solution.png` (the trained u(t, x))
  - In `metrics.json`: `relative_l2` against the reference on a 40 x 80 grid (HJB adds the
    paper's relative L1 and W1,1 errors and the largest error, all also in W&B as
    `solution/<name>`), and `test` with one loss per
    objective of the problem (`pde`, `ic`, `bc` or `tc`) and the `total` on points not used for
    training (also in W&B as `test/<name>`)
  - `pareto_history.npz`: the non-dominated members of the population, their losses
    (one per objective of the problem) and weights, every
    `front_snapshots.every_steps` steps (default: a tenth of the run) plus the end of the run
    (one row for SOO). For MOO runs `in_archive` marks the 9-member Pareto archive.
    `front_snapshots.weights: false` keeps weights for the end of the run only. Load with
    `load_front_history(path)` or `load_final_front(run_dir)` (the archive, for MOO) from
    `src.metrics.front_history`.
  - `best_params.npy` (and `knee_params.npy` for MOO): flat weights of the selected network
  - `loss_history.npz`: the loss of each objective of the problem and `total_loss`, as the
    optimizer recorded them at each step (for evolution strategies, the best member of each
    generation), saved with or without W&B
- W&B → the project and entity you set (see below). Besides the losses and front metrics,
  each logged step has `time/elapsed_s` (wall-clock seconds since training started, compile
  time included; not for NGD/ssBFGS, whose steps are reported after the solve), and the end
  of the run has `time/train_s` (training loop), `time/total_s` (whole run) and `n_evals`.
  `metrics.json` has the same times as `wall_time_s` and `run_time_s`.

Burgers errors (`relative_l2`) saved before the reference was corrected are wrong and need
recalculating. Their training losses are valid. Allen–Cahn errors exist only for `eps` = 0.01
and `tmax` = 1, the settings of its numerical reference. The first Allen–Cahn run solves for that
reference (a few seconds) and saves it in `src/problems/data/`, which git ignores.

The test points are the same for every method and seed. By default there are 4 times as many
as training points, and at least 4096 interior, 1024 boundary and 1024 initial points. An
optional `test:` section in the config sets `n_domain`, `n_boundary`, `n_initial` and `seed`.
The boundary of `convection_diffusion1d` is only x = 0 and x = 1, so its test `bc` uses the
two training points.

**Collocation points.** `problem.sampling` sets how the `n_domain` interior points, where the
PDE residual is evaluated, are drawn and whether they change during training
(`src/sampling/`). The initial and boundary points are drawn uniformly and stay fixed.

```yaml
problem:
  sampling:
    name: fixed      # fixed | resample
    points: lhs      # uniform | lhs | sobol | halton
    every: 1         # resample only: steps between new sets
    edges:           # optional: evenly spaced points on the edges, kept
      initial: 256   # on the line t = tmin
      boundary: 100  # on each end of x
```

- `points` spreads a set over the unit cube, which each problem maps to its domain (a box, or
  the Gaussian space of HJB). `lhs` is a Latin hypercube, `sobol` and `halton` are scrambled
  low-discrepancy sequences.
- `edges` puts some of the `n_domain` points on the edges of a 2-D box, evenly spaced and
  ends included, and keeps them when the rest is redrawn.
- `fixed` draws one set before training. Burgers uses the points of Raissi, Perdikaris and
  Karniadakis (2019): 10,000 from a Latin hypercube plus the 456 initial and boundary
  candidates of their data grid (256 at t = 0, 100 on each side), so `n_domain` is 10,456.
  Its initial and boundary loss has 56 initial and 44 boundary points.
- `resample` draws a new set every `every` steps. A distribution ES (CMA-ES, Sep-CMA-ES,
  xNES, SNES, Open-ES, PGPE, LM-MA-ES) scores each generation on its own points and returns
  the final mean of its search distribution; Adam and SGD (SOO only) take each step on its own
  points and return the last network. Both report losses on the starting points.
  `loss_history` holds each step's losses on its own points. The other methods (L-BFGS, NGD,
  DE, GA, PSO, the MOO methods) refuse it.
- Without `sampling`, a problem keeps the uniform points it draws itself.
- A new method subclasses `Sampling` in `src/sampling/strategies.py`. Residual-based ones (RAR,
  RAD, R3) set `adaptive = True` and get the residual of the current solution at any points.
- The test points are always uniform, 4 times as many as the training ones.

Each problem belongs to a class that sets its objectives, the loss terms it is trained and
scored on:

| Class | Objectives | Problems |
|---|---|---|
| `EvolutionProblem` | PDE, IC, BC (`dyn_loss`, `initial_condition`, `boundary_loss`) | Burgers, inviscid Burgers, Allen–Cahn, convection, reaction, Buckley–Leverett |
| `SteadyProblem` | PDE, BC (`dyn_loss`, `boundary_loss`) | Helmholtz, convection–diffusion |
| `TerminalValueProblem` | PDE, TC (`dyn_loss`, `terminal_condition`) | HJB in 2 and 10 dimensions |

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
- Environment settings: `PY_MODULE` (`python/3.13`), `ENV_DIR` (`~/envs/evopinn`), `CUDA_MODULE`
  (empty; set it if the cluster's `jaxlib` needs a CUDA module), `WANDB_MODE` (`offline`).
  `setup_env.sh` also takes `JAX_VERSION` (`0.10.2`): the newest version for which the
  wheelhouse has jax, jaxlib and the CUDA 12 plugins (`avail_wheels "jax*"` lists them).
- Each job log (`logs/slurm/`) prints `jax.devices()`, so you can confirm the GPU is used.
- W&B: set `WANDB_PROJECT`, `WANDB_ENTITY` or `WANDB_MODE` before `submit.sh`, e.g.
  `WANDB_MODE=disabled scripts/slurm/submit.sh def-<account> configs/burgers1d`.
- Compute nodes may have no internet, so W&B runs offline by default. Upload from a login node afterwards:
  `wandb sync wandb/offline-run-*`.

### Sampling study: fixed against resampled points

`scripts/generate_sampling_study.py` writes 1,800 configs to `configs_sampling/`: the six
benchmark problems at 256 and 4096 interior points, on fixed points or a new set every 1 or
10 steps, for Adam, SNES, PGPE, Sep-CMA-ES and xNES, seeds 0 to 9. Settings and budgets are
those of the benchmark's main runs (64,000 Adam steps, 8,000 ES generations). With the
argument `forgetting` it writes 90 configs with the forgetting probe to `configs_forgetting/`.

```bash
python -m scripts.generate_sampling_study
CHUNK=10 MAX_PARALLEL=40 WANDB_MODE=disabled scripts/slurm/submit.sh def-<account> configs_sampling
python -m scripts.summarize_sampling_study    # medians per setting, results/sampling_tuned/summary.csv
```

`CHUNK` runs that many configs in each array task (180 tasks here, under the 1,000-job
limit). A config with a `metrics.json` is skipped, so the same command resubmits only what
is missing.

## Layout

| Path | Role |
|------|------|
| `src/problems/` | jinns-backed PDE definitions (Burgers, Allen–Cahn, convection, reaction, Helmholtz, convection–diffusion) |
| `src/networks/` | PINN MLP construction and parameter flattening |
| `src/objectives/` | `PINNObjectives`: flat weights → loss terms (vector or weighted sum) |
| `src/optimizers/bp/` | Adam, SGD, SGD+Nesterov, L-BFGS (one weighted-sum loop for SOO/BP and MOO/BP); NGD, ssBFGS (SOO only, jinns); Adam+L-BFGS (SOO only) |
| `src/optimizers/bp_free/soo/` | SOO/BP-free: CMA-ES, xNES, Sep-CMA-ES, SNES, Open-ES, PGPE, LM-MA-ES, DE, GA, PSO (evosax); random search |
| `src/optimizers/bp_free/moo/` | MOO/BP-free: NSGA-II, NSGA-III, MOPSO-CD (pymoo) |
| `src/metrics/` | Pareto front and solution-error metrics |
| `src/train/` | Single-run driver and W&B logging |
| `src/utils/` | Run/result paths and config discovery |
| `src/utils/viz/` | Solution-field plot of the trained network (the only per-run figure) |
| `configs/` | YAML configs by problem / mode / paradigm |
| `results/` | Run artifacts mirroring the config tree |
| `logs/` | Slurm job output (`logs/slurm/`) and batch summaries (`logs/batch/`); each run's `run.log` is in its results folder |
| `reports/` | Dated reports (`YYYY-MM-DD/HH-MM-SS/report.tex`) and comparison CSVs |
| `scripts/` | Entry points: `run`, `run_batch`, `compute_nadir`, `slurm/` |

## Citation / related work

- jinns: Gangloff & Jouvin, *jinns: a JAX Library for Physics-Informed Neural Networks*, arXiv:2412.14132
- NSGA-PINN multi-term training; neuroevolution PINN benchmarks (CMA-ES vs SGD)
