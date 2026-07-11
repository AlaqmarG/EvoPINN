#!/usr/bin/env bash
# Wait for burgers MOO/EA W&B re-sync, then generate and run seeds 3+4.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

BURGERS_LOG=logs/batch/batch_burgers_moo_ea_wandb.log
echo "Waiting for burgers MOO/EA re-sync to finish..."
while pgrep -f "run_burgers_moo_ea_wandb.sh" >/dev/null 2>&1 \
   || pgrep -f "burgers1d/moo/ea/nsga" >/dev/null 2>&1; do
  sleep 30
done
echo "Burgers re-sync done (or not running)."

"$ROOT/scripts/add_seeds.py" --seeds 3 4
bash "$ROOT/scripts/run_seed34_batch.sh"
