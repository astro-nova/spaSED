#!/usr/bin/env bash
# Create a conda environment with spaSED.
#
# Usage, from anywhere:
#   bash conda_install.sh [--gpu cuda12|cuda13] [--fsps] [--name NAME]
#
#   (no options)   The newest JAX, blackjax and numpy that install on this machine,
#                  on Python 3.12. This is all that fitting needs.
#   --gpu CUDA     Add the CUDA build of JAX: cuda12 or cuda13. Linux only.
#   --fsps         Also python-fsps, for stellar age ranges in component_sed, table
#                  builds and the FSPS tests. The FSPS source is cloned to $SPS_HOME
#                  (default ~/software/fsps) if it is not there.
#   --name NAME    Environment name (default spased).

set -euo pipefail

GPU=""
FSPS=0
NAME=""
while [ $# -gt 0 ]; do
    case "$1" in
        --gpu) GPU="${2:-}"; shift ;;
        --fsps) FSPS=1 ;;
        --name|-n) NAME="${2:-}"; shift ;;
        -h|--help) sed -n '2,14p' "$0"; exit 0 ;;
        *) echo "Unknown option: $1 (see --help)" >&2; exit 1 ;;
    esac
    shift
done

CODEDIR="$(cd "$(dirname "$0")" && pwd)"
export SPS_HOME="${SPS_HOME:-$HOME/software/fsps}"

PYTHON=3.12
EXTRAS=""
NAME="${NAME:-spased}"
if [ "$FSPS" = 1 ]; then
    EXTRAS="${EXTRAS:+$EXTRAS,}fsps"
fi

# ---------- checks before creating anything --------------------------
case "$GPU" in
    "" | cuda12 | cuda13) ;;
    *) echo "--gpu must be cuda12 or cuda13, got '$GPU'" >&2; exit 1 ;;
esac
if [ -n "$GPU" ] && [ "$(uname)" = "Darwin" ]; then
    echo "JAX has no CUDA build for macOS; leave out --gpu here." >&2
    exit 1
fi

# ---------- 1. FSPS source (data files for python-fsps) ---------------
if [ "$FSPS" = 1 ] && [ ! -d "$SPS_HOME" ]; then
    git clone https://github.com/cconroy20/fsps.git "$SPS_HOME"
fi

# ---------- 2. Environment and spaSED ---------------------------------
conda create -y -n "$NAME" -c conda-forge "python=$PYTHON" pip setuptools wheel
run() { conda run --no-capture-output -n "$NAME" "$@"; }

if [ -n "$EXTRAS" ]; then
    run python -m pip install -e "$CODEDIR[$EXTRAS]"
else
    run python -m pip install -e "$CODEDIR"
fi

# ---------- 3. CUDA build of the installed JAX version -----------------
if [ -n "$GPU" ]; then
    JAX_VERSION="$(run python -m pip show jax | awk '/^Version:/ {print $2}')"
    run python -m pip install "jax[$GPU]==$JAX_VERSION"
fi

echo ""
echo "Done. Activate the environment with:"
echo "  conda activate $NAME"
if [ "$FSPS" = 1 ]; then
    echo ""
    echo "Add this to your shell profile:"
    echo "  export SPS_HOME=$SPS_HOME"
fi
