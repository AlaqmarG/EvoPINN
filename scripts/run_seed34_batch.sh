#!/usr/bin/env bash
# Run all non-smoke, non-mopso configs for seeds 3 and 4.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p logs/batch

PYTHON=/root/evopinn-venv311/bin/python
export PYTHONPATH=src
LOG=logs/batch/batch_run_seed34.log

mapfile -t CFGS < <(
  "$PYTHON" - <<'PY'
from pathlib import Path
for p in sorted(Path("configs").rglob("*.yaml")):
    if "smoke" in p.parts or "mopso" in p.parts:
        continue
    stem = p.stem
    if stem.endswith("_seed3") or stem.endswith("_seed4"):
        print(p.relative_to("configs").as_posix())
PY
)

echo "=== seed 3+4 batch $(date -u +%Y-%m-%dT%H:%M:%SZ) n=${#CFGS[@]} ===" | tee "$LOG"
"$PYTHON" -m experiments.run_suite \
  --configs "${CFGS[@]}" \
  --wandb-mode online \
  2>&1 | tee -a "$LOG"
