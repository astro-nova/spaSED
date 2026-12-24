"""spased.dev.fast_emulator: the same fluxes and derivatives as the emulator's own path, for every axis type."""
import numpy as np
import pytest
import jax
import jax.numpy as jnp

from spased.dev import fast_emulator as fe
from spased.models import photometry_emulator as pe
from spased.models.shared_lookup import saves_reads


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


C4 = [("linear", "none"), ("cubic", "log"), ("cubic", "logoff"), ("cubic", "none")]       # the mock galaxy's kinds, in its order


@pytest.mark.parametrize("kinds, maps", [
    (C4, ""),                         # every axis shared (mock quasar)
    (C4, "cd"),                       # metallicity and tau shared (mock galaxy)
    (C4, "acd"),
    (C4, "bcd"),                      # only the linear axis shared
    (C4, "bd"),                       # a shared cubic axis behind a map must keep its place
    (C4, "abcd"),                     # five maps (TNG)
    ([("cubic", "none"), ("linear", "none"), ("cubic", "log"), ("linear", "log")], "cd"),
])
def test_shared_parameters_once_per_scene(kinds, maps, n=2000):
    """The same fluxes and derivatives whichever axes are maps."""
    with jax.enable_x64(True) if hasattr(jax, "enable_x64") else jax.experimental.enable_x64():
        dev, axes, x, _ = _term(kinds, n_j=1)
        axes = [dict(a, name="abcd"[k], component=0, n_per_pixel=1) for k, a in enumerate(axes)]
        emu = pe.PhotometryEmulator([{"axes": axes, "amp": {"kind": "param", "name": "mass", "scale": "log10", "ref": 0.0}}],
                                    list("ugri"), 1.0)
        emu._dev = [dev]
        rng = np.random.default_rng(2)
        x = np.asarray(x)[rng.integers(0, len(x), n)]
        p = {a["name"]: jnp.asarray(x[:, k] if a["name"] in maps else x[:1, k]) for k, a in enumerate(axes)}
        p["mass"] = jnp.asarray(rng.normal(size=n))
        r, tangent = jnp.asarray(rng.normal(size=(n, 4))), {k: jnp.asarray(rng.normal(size=v.shape)) for k, v in p.items()}

        def everything():
            f = lambda q: emu.photometry(q, n)
            g = jax.grad(lambda q: jnp.sum(r * f(q)))
            return f(p), g(p), jax.jvp(f, (p,), (tangent,))[1], jax.jvp(g, (p,), (tangent,))[1]

        with fe.standard():
            old = everything()
        with fe.enabled(shared=True):
            new = everything()
        pipeline = everything()
        # the pipeline's own copy: used only where a cubic axis is looked up once, or everything is shared
        cols = emu._axis_columns(axes, p, n)
        first_cubic = next((a["name"] for a in axes if a["kind"] == "cubic"), None)
        assert saves_reads(axes, cols, 4, 1 << 24) == (not maps or (first_cubic is not None and first_cubic not in maps))
        assert not maps or not saves_reads(axes, cols, 4, 100)                          # too large for one piece: the chunked path
        assert pe.PhotometryEmulator.photometry is fe._original_photometry
        for a, b, tol in [*zip(new, old, (1e-12, 1e-9, 1e-9, 1e-7)), *zip(pipeline, old, (1e-12, 1e-9, 1e-9, 1e-7))]:
            for u, v in zip(jax.tree.leaves(a), jax.tree.leaves(b)):
                np.testing.assert_allclose(u, v, rtol=tol, atol=tol * float(jnp.max(jnp.abs(v))))
