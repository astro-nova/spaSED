"""spased.dev.fast_emulator: the same fluxes and derivatives as the emulator's own path, for every axis type."""
import numpy as np
import pytest
import jax
import jax.numpy as jnp

from spased.dev import fast_emulator as fe
from spased.models import photometry_emulator as pe


def _term(kinds, n_j=3, n_band=4, seed=0):
    rng = np.random.default_rng(seed)
    axes, nodes, shape = [], [], []
    for k, (kind, transform) in enumerate(kinds):
        lo, hi = (0.1, 9.0) if transform != "none" else (-1.0, 2.0)
        axis = {"kind": kind, "transform": transform, "offset": 0.05, "extrapolate": kind == "linear" and k % 2 == 1}
        f = {"none": lambda v: v, "log": np.log, "logoff": lambda v: np.log(v + 0.05)}[transform]
        nodes.append(jnp.asarray(np.linspace(f(lo), f(hi), 7)))
        axes.append(axis)
        shape.append(7 + 2 * (kind == "cubic"))
    table = np.cumsum(rng.normal(0.2, 0.4, shape + [n_j, n_band]), axis=0)      # rough: every branch of the limiter
    strides = [int(np.prod(shape[k + 1:])) for k in range(len(shape))]
    dev = {"table": jnp.asarray(table.reshape((-1, n_j, n_band))), "strides": strides, "nodes": nodes,
           "scale": jnp.asarray(rng.uniform(0.5, 2.0, n_band))}
    span = [(-1.3, 2.3) if t == "none" else (0.08, 9.5) for _, t in kinds]     # past the ends: clipped or extrapolated
    x = np.stack([rng.uniform(a, b, 200) for a, b in span], axis=1)
    return dev, axes, jnp.asarray(x), jnp.asarray(rng.uniform(0, 2, (200, n_j)))


@pytest.mark.parametrize("kinds", [
    [("cubic", "log"), ("cubic", "log"), ("cubic", "none"), ("cubic", "none")],
    [("linear", "none"), ("cubic", "logoff"), ("linear", "none")],
    [("linear", "log")],
])
def test_same_value_gradient_and_forward_derivative(kinds):
    with jax.enable_x64(True) if hasattr(jax, "enable_x64") else jax.experimental.enable_x64():
        dev, axes, x, A = _term(kinds)
        r = jnp.asarray(np.random.default_rng(1).normal(size=(200, 4)))
        old, new = (lambda x, A, f=f: f(dev, axes, x, A, 1 << 24) for f in (pe._term_flux, fe.term_flux))
        np.testing.assert_allclose(new(x, A), old(x, A), rtol=1e-12)
        for a, b in zip(*(jax.grad(lambda x, A: jnp.sum(r * f(x, A)), (0, 1))(x, A) for f in (new, old))):
            np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-10)
        tangent = (jnp.ones_like(x), 0.3 * A)
        for a, b in zip(jax.jvp(new, (x, A), tangent), jax.jvp(old, (x, A), tangent)):
            np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-10)
        hess = lambda f: jax.jvp(jax.grad(lambda x: jnp.sum(r * f(x, A))), (x,), (jnp.ones_like(x),))[1]
        np.testing.assert_allclose(hess(new), hess(old), rtol=1e-7, atol=1e-8)
