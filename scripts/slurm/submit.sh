#!/bin/bash
# Submit experiment configs as one Slurm job array (one config per task).
#
#   scripts/slurm/submit.sh <account> [path ...] [-- extra sbatch options]
#
# Paths are config folders or YAML files (default: configs/); smoke configs
# are skipped. Examples:
#   scripts/slurm/submit.sh def-myprof
#   scripts/slurm/submit.sh def-myprof configs/burgers1d/soo -- --time=6:00:00
#
# Settings (environment variables): MAX_PARALLEL (default 20), CHUNK (configs per task,
# default 1), PARALLEL (configs run at once in a task, default 1), WANDB_MODE (default
# offline), WANDB_PROJECT, WANDB_ENTITY, PY_MODULE, ENV_DIR, CUDA_MODULE.
set -euo pipefail
cd "$(dirname "$0")/../.."

if [[ $# -lt 1 || $1 == -* ]]; then
  sed -n '2,13p' "$0"; exit 1
fi
ACCOUNT=$1; shift
paths=()
while [[ $# -gt 0 && $1 != -- ]]; do paths+=("$1"); shift; done
[[ ${1:-} == -- ]] && shift
[[ ${#paths[@]} -eq 0 ]] && paths=(configs)

if [[ ${WANDB_MODE:-offline} != disabled && -z ${WANDB_PROJECT:-} ]]; then
  echo "Set WANDB_PROJECT (and optionally WANDB_ENTITY), or WANDB_MODE=disabled."; exit 1
fi

mkdir -p logs/slurm/lists
LIST=logs/slurm/lists/$(date +%Y%m%d-%H%M%S)_$$.txt
find "${paths[@]}" -name '*.yaml' -not -path '*smoke*' | sort > "$LIST"
N=$(wc -l < "$LIST" | tr -d ' ')
if [[ $N -eq 0 ]]; then echo "No configs found under: ${paths[*]}"; exit 1; fi

CHUNK=${CHUNK:-1}
SCRIPT=scripts/slurm/run_array.sbatch
if [[ ${CC_CLUSTER:-} == trillium ]]; then  # memory comes with the GPU share there
  SCRIPT=$(mktemp)
  grep -v -- '--mem=' scripts/slurm/run_array.sbatch > "$SCRIPT"
fi
TASKS=$(((N + CHUNK - 1) / CHUNK))
echo "$N configs listed in $LIST: $TASKS tasks of up to $CHUNK"
sbatch --account="$ACCOUNT" --array="0-$((TASKS - 1))%${MAX_PARALLEL:-20}" \
  --export=ALL,LIST="$LIST",CHUNK="$CHUNK" "$@" "$SCRIPT"
