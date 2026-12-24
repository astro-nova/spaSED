#!/usr/bin/env bash
# Make a separate environment with the newest JAX, to compare with the one in use. No existing environment is changed.
#
#   bash scripts/make_new_env.sh [NAME]          (default name: spased-new; uses mamba, or conda if there is no mamba)
#
# On Linux it installs JAX's CUDA 12 build: the CUDA 13 build does not run on Pascal cards such as the GTX 1080 Ti. cuDNN is held at 9.10.2, the last
# version whose support matrix was seen to list Pascal (2026-12-24). On a Mac it installs the CPU build. spaSED is installed in place, so both
# environments run the same code. FSPS is not installed: spectral tables that already exist in $SPASED_DATA (default ~/.spased) are used as they are.
set -euo pipefail

NAME="${1:-spased-new}"
CUDNN="9.10.2.21"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

case "$NAME" in -*) sed -n '2,10p' "$0"; exit 0 ;; esac
TOOL="$(command -v mamba || command -v conda)" || { echo "Neither mamba nor conda is on the PATH." >&2; exit 1; }
if "$TOOL" run -n "$NAME" python -c "" >/dev/null 2>&1; then
    echo "The environment $NAME already exists. Give another name, or remove it first: $(basename "$TOOL") env remove -n $NAME" >&2
    exit 1
fi

echo "== creating $NAME with $(basename "$TOOL")"
"$TOOL" create -y -n "$NAME" -c conda-forge python=3.12 pip setuptools wheel
PYTHON="$("$TOOL" run -n "$NAME" python -c 'import sys; print(sys.executable)' | tail -n 1)"
[ -x "$PYTHON" ] || { echo "Cannot find the new environment's python ($PYTHON)." >&2; exit 1; }

echo "== installing spaSED and JAX with $PYTHON"
PACKAGES=(-e "$ROOT" pytest)
if [ "$(uname)" = "Linux" ]; then
    PACKAGES+=("jax[cuda12]" "nvidia-cudnn-cu12==$CUDNN")
fi
"$PYTHON" -m pip install "${PACKAGES[@]}"

echo "== checking"
if [ -n "${LD_LIBRARY_PATH:-}" ]; then
    echo "note: LD_LIBRARY_PATH is set; if JAX fails to load CUDA below, try again after: unset LD_LIBRARY_PATH"
fi
cd "$ROOT"
"$PYTHON" - "$(uname)" <<'EOF'
import sys
import jax
import jax.numpy as jnp
import numpy as np
import spased
from spased.dev import slides, lean_kernel                                   # the newest dev modules import too

print(f"python {sys.version.split()[0]}, jax {jax.__version__}, numpy {np.__version__}, devices {jax.devices()}")
if sys.argv[1] == "Linux" and jax.default_backend() != "gpu":
    sys.exit("FAILED: JAX does not see the GPU, so timings would be the CPU's.")
x = jax.random.normal(jax.random.PRNGKey(0), (64, 96, 96), jnp.float32)      # what a likelihood uses: transforms, products, table reads
y = jax.jit(lambda x: jnp.fft.irfft2(jnp.fft.rfft2(x)) @ x.swapaxes(1, 2) + jnp.take(x, jnp.arange(96)[::-1], axis=2))(x)
if not np.allclose(np.fft.irfft2(np.fft.rfft2(np.asarray(x, float))) @ np.asarray(x, float).swapaxes(1, 2) + np.asarray(x)[:, :, ::-1], y, atol=1e-2):
    sys.exit("FAILED: wrong numbers from a transform, a product or a table read.")
try:
    jax.block_until_ready(jax.lax.conv(x[:1, None], x[:1, None, :5, :5], (1, 1), "SAME"))
except Exception as err:                                                     # spaSED convolves with transforms and does not need cuDNN
    print(f"note: convolutions through cuDNN fail here ({type(err).__name__}); spaSED does not use them, some tests do")
print("OK")
EOF

cat <<EOF

Done. Compare the two versions with the same command in each environment, one after the other:

    mamba activate $NAME
    python scripts/profile_sweep.py --scenes quasar tng

Each run overwrites tests/misc/profile_sweep_gpu.png and .json, so keep the printed output.
EOF
