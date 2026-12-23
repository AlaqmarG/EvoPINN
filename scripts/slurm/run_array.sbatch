#!/bin/bash
# CHUNK experiment configs per array task (default 1). Submit through scripts/slurm/submit.sh,
# which sets --account, --array and LIST (the file of config paths).
#SBATCH --job-name=pinn
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gpus-per-node=1
#SBATCH --output=logs/slurm/%x_%A_%a.out
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
module load StdEnv/2023 "${PY_MODULE:-python/3.13}" ${CUDA_MODULE:-}
# shellcheck disable=SC1091
source "${ENV_DIR:-$HOME/envs/evopinn}/bin/activate"

FIRST=$((SLURM_ARRAY_TASK_ID * ${CHUNK:-1} + 1))
export XLA_PYTHON_CLIENT_PREALLOCATE=false

echo "host:   $(hostname)"
python -c "import jax; print('devices:', jax.devices())"

run() {
  python -m scripts.run --config "$1" --wandb-mode "${WANDB_MODE:-offline}" < /dev/null \
    > "$2" 2>&1 || echo "failed: $1"
}

# PARALLEL configs at a time share the GPU (default 1). A config whose metrics.json exists
# is skipped, so a resubmitted array only runs the rest.
mkdir -p logs/slurm/runs
while read -r CONFIG; do
  SUB=$(sed -n 's/^result_subdir: //p' "$CONFIG")
  if [[ -n $SUB && -f results/$SUB/metrics.json ]]; then echo "done:   $CONFIG"; continue; fi
  while (($(jobs -rp | wc -l) >= ${PARALLEL:-1})); do wait -n; done
  echo "config: $CONFIG"
  run "$CONFIG" "logs/slurm/runs/$(basename "$CONFIG" .yaml)_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log" &
done < <(sed -n "${FIRST},$((FIRST + ${CHUNK:-1} - 1))p" "$LIST")
wait
