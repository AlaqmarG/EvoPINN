#!/usr/bin/env bash
set -euo pipefail
cd /mnt/c/Users/rasar/Desktop/Rasa/EvoPINN
mkdir -p logs/batch
mapfile -t GD < <(find configs -path '*/soo/gd/*.yaml' ! -path '*/smoke/*' -printf '%P\n' | sort)
echo "GD configs: ${#GD[@]}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export MPLBACKEND=Agg
export PYTHONPATH=src
/root/evopinn-venv311/bin/python -m experiments.run_suite \
  --configs "${GD[@]}" \
  --force \
  --wandb-mode online \
  2>&1 | tee logs/batch/batch_run_gd_force.log
