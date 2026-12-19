#!/bin/bash
# One experiment config per array task. Submit through scripts/slurm/submit.sh,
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

CONFIG=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$LIST")
export XLA_PYTHON_CLIENT_PREALLOCATE=false

echo "host:   $(hostname)"
echo "config: $CONFIG"
python -c "import jax; print('devices:', jax.devices())"

python -m scripts.run --config "$CONFIG" --wandb-mode "${WANDB_MODE:-offline}"
