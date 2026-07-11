#!/usr/bin/env bash
# Re-run burgers1d MOO/EA configs to log to EvoPINNacle (old runs used EvoPINN).
# Skips mopso (broken algorithm).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p logs/batch

PYTHON=/root/evopinn-venv311/bin/python
export PYTHONPATH=src
LOG=logs/batch/batch_burgers_moo_ea_wandb.log

mapfile -t CFGS < <(
  "$PYTHON" - <<'PY'
from pathlib import Path
for p in sorted(Path("configs/burgers1d/moo/ea").rglob("*.yaml")):
    if "mopso" in p.parts:
        continue
    print(p.relative_to("configs").as_posix())
PY
)

echo "=== burgers1d MOO/EA W&B re-sync $(date -u +%Y-%m-%dT%H:%M:%SZ) n=${#CFGS[@]} ===" | tee "$LOG"
"$PYTHON" -m experiments.run_suite \
  --configs "${CFGS[@]}" \
  --wandb-mode online \
  --force \
  2>&1 | tee -a "$LOG"
