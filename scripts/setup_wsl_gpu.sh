#!/usr/bin/env bash
# One-shot WSL2 GPU setup for EvoPINN (Ubuntu 24.04).
set -eu

ROOT="/mnt/c/Users/rasar/Desktop/Rasa/EvoPINN"
VENV="/root/evopinn-venv311"

echo "=== GPU in WSL ==="
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader

echo "=== Python 3.11 venv at $VENV ==="
if ! command -v python3.11 >/dev/null 2>&1; then
  apt-get update -qq
  apt-get install -y -qq software-properties-common
  add-apt-repository -y ppa:deadsnakes/ppa
  apt-get update -qq
  apt-get install -y -qq python3.11 python3.11-venv python3.11-dev
fi

python3.11 -m venv "$VENV"
"$VENV/bin/pip" install -U pip setuptools wheel
"$VENV/bin/pip" install "jax[cuda13]==0.10.2" "scipy==1.17.1" "numpy==2.4.6"

cd "$ROOT"
"$VENV/bin/pip" install -e .

echo "=== Verify JAX GPU ==="
XLA_PYTHON_CLIENT_PREALLOCATE=false "$VENV/bin/python" /mnt/c/Users/rasar/Desktop/Rasa/EvoPINN/scripts/verify_wsl_gpu.py

echo "=== Verify jinns import ==="
XLA_PYTHON_CLIENT_PREALLOCATE=false "$VENV/bin/python" -c "import jinns; import jax; print('jinns ok', jax.devices())"

echo "=== Done. Run experiments with: wsl -d Ubuntu-24.04 bash scripts/run_wsl.sh --all-configs --missing-only ==="
