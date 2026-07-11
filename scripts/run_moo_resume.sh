#!/usr/bin/env bash
# Run each missing MOO config in its own process (survives segfaults).
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p logs/batch

PYTHON=/root/evopinn-venv311/bin/python
export PYTHONPATH=src
LOG=logs/batch/batch_run_moo_resume.log

mapfile -t MISSING < <(
  "$PYTHON" - <<'PY'
from pathlib import Path
for p in sorted(Path("configs").rglob("**/moo/**/*.yaml")):
    if "smoke" in p.parts or "mopso" in p.parts:
        continue
    run_dir = Path("results") / Path(*p.relative_to("configs").parts[:-1]) / p.stem
    if not (run_dir / "metrics.json").exists():
        print(p.relative_to("configs").as_posix())
PY
)

echo "=== MOO resume $(date -u +%Y-%m-%dT%H:%M:%SZ) missing=${#MISSING[@]} ===" | tee -a "$LOG"
failures=0
for cfg in "${MISSING[@]}"; do
  echo "" | tee -a "$LOG"
  echo "Running $cfg ..." | tee -a "$LOG"
  if "$PYTHON" -m experiments.run --config "configs/$cfg" --wandb-mode online >>"$LOG" 2>&1; then
    echo "  done: $cfg" | tee -a "$LOG"
  else
    echo "  FAILED (exit $?): $cfg" | tee -a "$LOG"
    failures=$((failures + 1))
  fi
done
echo "=== Resume finished failures=$failures ===" | tee -a "$LOG"
exit "$failures"
