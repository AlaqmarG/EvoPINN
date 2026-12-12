#!/bin/bash
# Build the Python environment used by every Slurm job. Run once per cluster,
# on a login node (login nodes have internet; compute nodes may not):
#
#   bash scripts/slurm/setup_env.sh
#
# Settings (environment variables):
#   PY_MODULE  Python module to load        (default: python/3.12)
#   ENV_DIR    where the virtualenv lives    (default: $HOME/envs/evopinn)
set -euo pipefail

PY_MODULE=${PY_MODULE:-python/3.12}
ENV_DIR=${ENV_DIR:-$HOME/envs/evopinn}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
LOCK="$REPO/requirements-${CC_CLUSTER:-cluster}.lock"

module load StdEnv/2023 "$PY_MODULE"
virtualenv --no-download "$ENV_DIR"
# shellcheck disable=SC1091
source "$ENV_DIR/bin/activate"
pip install --no-index --upgrade pip

# Prefer the Alliance wheelhouse (builds made for the cluster); fall back to
# PyPI only for packages the wheelhouse does not have.
while read -r line; do
  req=${line%%#*}
  req=$(echo "$req" | xargs)
  [[ -z "$req" ]] && continue
  if ! pip install --no-index "$req"; then
    echo ">> $req not in the wheelhouse, installing from PyPI"
    pip install "$req"
  fi
done < "$REPO/requirements.txt"

pip freeze > "$LOCK"
echo ">> exact versions written to $LOCK (commit it for reproducibility)"
python -c "import jax, jinns, evosax, pymoo, optax; print('jax', jax.__version__, 'jinns', jinns.__version__)"
