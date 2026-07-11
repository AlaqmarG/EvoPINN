#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p logs/batch

PYTHON=/root/evopinn-venv311/bin/python
export PYTHONPATH=src

mapfile -t MOO_CFGS < <(
  "$PYTHON" - <<'PY'
from pathlib import Path
for p in sorted(Path("configs").rglob("**/moo/**/*.yaml")):
    if "smoke" in p.parts or "mopso" in p.parts:
        continue
    print(p.relative_to("configs").as_posix())
PY
)

echo "Starting ${#MOO_CFGS[@]} MOO configs (force re-run=${FORCE:-0}, missing-only=${MISSING_ONLY:-0})"
ARGS=(--configs "${MOO_CFGS[@]}" --wandb-mode online)
if [[ "${FORCE:-0}" == "1" ]]; then
  ARGS+=(--force)
fi
if [[ "${MISSING_ONLY:-0}" == "1" ]]; then
  ARGS+=(--missing-only)
fi
"$PYTHON" -m experiments.run_suite "${ARGS[@]}" \
  2>&1 | tee logs/batch/batch_run_moo_force.log
