#!/bin/bash
# Build the Python environment used by every Slurm job. Run once per cluster,
# on a login node (login nodes have internet; compute nodes may not):
#
#   bash scripts/slurm/setup_env.sh
#
# Settings (environment variables):
#   PY_MODULE  Python module to load        (default: python/3.13)
#              (jinns 1.10.2 does not import on Python 3.12)
#   ENV_DIR    where the virtualenv lives    (default: $HOME/envs/evopinn)
#   JAX_VERSION  jax/jaxlib version with CUDA plugins in the wheelhouse (default: 0.10.2)
set -euo pipefail

PY_MODULE=${PY_MODULE:-python/3.13}
ENV_DIR=${ENV_DIR:-$HOME/envs/evopinn}
JAX_VERSION=${JAX_VERSION:-0.10.2}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
LOCK="$REPO/requirements-${CC_CLUSTER:-cluster}.lock"

module load StdEnv/2023 "$PY_MODULE"
virtualenv --no-download "$ENV_DIR"
# shellcheck disable=SC1091
source "$ENV_DIR/bin/activate"
pip install --no-index --upgrade pip

# GPU JAX: jax, jaxlib and the CUDA plugins must share one version, and the wheelhouse
# has the plugins only for some versions. The constraint keeps every later install
# (PyPI ones included, such as flax for evosax) from moving jax off that version.
PIP_CONSTRAINT=$(mktemp)
export PIP_CONSTRAINT
printf 'jax==%s\njaxlib==%s\n' "$JAX_VERSION" "$JAX_VERSION" > "$PIP_CONSTRAINT"
pip install --no-index "jax==$JAX_VERSION" "jaxlib==$JAX_VERSION" \
  "jax_cuda12_plugin==$JAX_VERSION" "jax_cuda12_pjrt==$JAX_VERSION"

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
python -c "import jax, jinns, evosax, pymoo, optax; from importlib.metadata import version; print('jax', jax.__version__, 'jinns', version('jinns'))"
