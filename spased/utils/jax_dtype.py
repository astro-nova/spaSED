"""Shared real-float dtype control for the JAX path.

The JAX 2D forward model, priors, emulator, and sampler all build arrays at
either float32 (GPU-fast default) or float64 (needed for NUTS to converge --
see ``docs/technical/precision.rst``). ``float_dtype()`` is the single source of
truth: it returns float64 when the user has enabled ``jax_enable_x64`` and
float32 otherwise.

``use_float_dtype`` lets a caller temporarily pin the dtype regardless of the
global config. The mass-matrix estimators use it to build the Hessian-vector
products in float32 even when sampling in float64 -- the inverse mass matrix is
only a preconditioner, so single precision is plenty and it halves peak GPU
memory (avoids OOM on large grids).
"""

import contextlib

import jax
import jax.numpy as jnp


__all__ = ["float_dtype", "use_float_dtype"]


_OVERRIDE = None


def float_dtype():
    """Real floating dtype for the JAX path.

    Returns the active override if one is set (see :func:`use_float_dtype`),
    else float64 when ``jax_enable_x64`` is on and float32 otherwise.
    """
    if _OVERRIDE is not None:
        return _OVERRIDE
    return jnp.float64 if jax.config.jax_enable_x64 else jnp.float32


@contextlib.contextmanager
def use_float_dtype(dtype):
    """Temporarily force :func:`float_dtype` to return ``dtype``.

    Nestable and exception-safe. Pass ``None`` to defer to the global config.
    """
    global _OVERRIDE
    prev = _OVERRIDE
    _OVERRIDE = dtype
    try:
        yield
    finally:
        _OVERRIDE = prev
