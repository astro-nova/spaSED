#!/usr/bin/env bash
# Create a conda environment with spaSED.
#
# Usage, from anywhere:
#   bash conda_install.sh [--speculator] [--gpu cuda12|cuda13] [--fsps] [--name NAME]
#
#   (no options)   The newest JAX, blackjax and numpy that install on this machine,
#                  on Python 3.12. This is all that fitting needs, including with the
#                  stock speculator networks, which are read without TensorFlow.
#   --speculator   Also TensorFlow 2.13 and the speculator package, to train new
#                  networks. This is a tested set: Python 3.10, numpy 1.24.3,
#                  jax 0.4.30, blackjax 1.2.5. speculator is installed from
#                  $SPECULATOR_DIR (default ~/software/speculator).
#   --gpu CUDA     Add the CUDA build of JAX: cuda12 or cuda13 (cuda12 only with
#                  --speculator). Linux only.
#   --fsps         Also python-fsps, for stellar age ranges in component_sed, table
#                  builds and the FSPS tests. The FSPS source is cloned to $SPS_HOME
#                  (default ~/software/fsps) if it is not there.
#   --name NAME    Environment name (default spased, or spased-speculator).

set -euo pipefail

SPECULATOR=0
GPU=""
FSPS=0
NAME=""
while [ $# -gt 0 ]; do
    case "$1" in
        --speculator) SPECULATOR=1 ;;
        --gpu) GPU="${2:-}"; shift ;;
        --fsps) FSPS=1 ;;
        --name|-n) NAME="${2:-}"; shift ;;
        -h|--help) sed -n '2,19p' "$0"; exit 0 ;;
        *) echo "Unknown option: $1 (see --help)" >&2; exit 1 ;;
    esac
    shift
done

CODEDIR="$(cd "$(dirname "$0")" && pwd)"
SPECULATOR_DIR="${SPECULATOR_DIR:-$HOME/software/speculator}"
export SPS_HOME="${SPS_HOME:-$HOME/software/fsps}"

if [ "$SPECULATOR" = 1 ]; then
    PYTHON=3.10
    EXTRAS="speculator"
    NAME="${NAME:-spased-speculator}"
else
    PYTHON=3.12
    EXTRAS=""
    NAME="${NAME:-spased}"
fi
if [ "$FSPS" = 1 ]; then
    EXTRAS="${EXTRAS:+$EXTRAS,}fsps"
fi

# ---------- checks before creating anything --------------------------
case "$GPU" in
    "" | cuda12) ;;
    cuda13)
        if [ "$SPECULATOR" = 1 ]; then
            echo "jax 0.4.30 (used with --speculator) has no cuda13 build; use --gpu cuda12." >&2
            exit 1
        fi ;;
    *) echo "--gpu must be cuda12 or cuda13, got '$GPU'" >&2; exit 1 ;;
esac
if [ -n "$GPU" ] && [ "$(uname)" = "Darwin" ]; then
    echo "JAX has no CUDA build for macOS; leave out --gpu here." >&2
    exit 1
fi
if [ "$SPECULATOR" = 1 ] && [ ! -f "$SPECULATOR_DIR/setup.py" ]; then
    echo "speculator not found at $SPECULATOR_DIR. Clone it with" >&2
    echo "  git clone https://github.com/justinalsing/speculator.git $SPECULATOR_DIR" >&2
    echo "or set SPECULATOR_DIR." >&2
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

# ---------- 3. speculator ----------------------------------------------
# --no-deps: its setup.py asks for the retired "sklearn" package (the
# speculator extra installs scikit-learn and tensorflow-probability instead).
# --no-build-isolation: on arm64 its setup.py imports the TensorFlow
# installed above.
if [ "$SPECULATOR" = 1 ]; then
    run python -m pip install --no-deps --no-build-isolation -e "$SPECULATOR_DIR"
fi

# ---------- 4. CUDA build of the installed JAX version -----------------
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
