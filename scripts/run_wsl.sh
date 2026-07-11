#!/usr/bin/env bash
# Run EvoPINN experiments inside WSL2 with GPU-enabled JAX.
set -eu

ROOT="/mnt/c/Users/rasar/Desktop/Rasa/EvoPINN"
cd "$ROOT"

export MPLBACKEND=Agg
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# Prefer Python 3.11 venv on native Linux FS (stable for long PINA/PyTorch batches).
if [[ -x /root/evopinn-venv311/bin/python ]]; then
  PY="/root/evopinn-venv311/bin/python"
elif [[ -x "$ROOT/.venv-wsl/bin/python" ]]; then
  PY="$ROOT/.venv-wsl/bin/python"
else
  echo "No WSL GPU venv found. Run: wsl -d Ubuntu-24.04 -u root bash scripts/setup_wsl_gpu.sh" >&2
  exit 1
fi

"$PY" -m experiments.run_suite "$@"
