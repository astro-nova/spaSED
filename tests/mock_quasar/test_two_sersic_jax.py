"""two_sersic_jax.py against the numpy reference two_sersic.py (run on the GPU server):

    python -m pytest tests/mock_quasar/test_two_sersic_jax.py -s            # checks
    python -m pytest tests/mock_quasar/test_two_sersic_jax.py -s --run-slow # + timing

Tolerances follow JAX's float (float32 by default; float64 with jax_enable_x64).
"""

import os
import sys
import time

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import two_sersic as ts_np  # noqa: E402
import two_sersic_jax as ts_jax  # noqa: E402

F64 = jnp.zeros(()).dtype == jnp.float64
KEYS = ["x0", "y0", "flux", "r_e", "n", "q", "theta"]
# two galaxies, separate centres, as the mock (30 x 30)
A = dict(x0=14.5, y0=14.5, flux=1000.0, r_e=2.9, n=1.0, q=0.3, theta=0.4)
B = dict(x0=20.3, y0=9.2, flux=400.0, r_e=1.5, n=3.0, q=0.7, theta=-1.0)


def scene(shape, comps, origin=(0, 0), s=5):
    return sum(ts_np.render_sersic(shape, c["x0"], c["y0"], c["flux"], c["r_e"], c["n"], c["q"],
                                   c["theta"], origin=origin, oversample=s) for c in comps)


def packed(out, shared, j):
    """Physical parameter vector of image j from a fit output dict (two_sersic layout)."""
    cen = ([out["x0"][j], out["y0"][j]] if shared
           else [out["x0_1"][j], out["y0_1"][j], out["x0_2"][j], out["y0_2"][j]])
    comps = sum(([np.log10(out[f"flux_{i}"][j]), np.log10(out[f"r_e_{i}"][j]), out[f"n_{i}"][j],
                  out[f"q_{i}"][j], out[f"theta_{i}"][j]] for i in (1, 2)), [])
    return np.array(cen + comps)


def chi2_numpy(prob, p, data, w):
    """chi2 of the numpy model at physical parameters p (N, P)."""
    m = prob.model(p, False)[0]
    return (((m - data) * w) ** 2).sum(axis=(1, 2))


def test_b_n_and_derivative():
    n = np.array([0.3, 0.33, 0.36, 0.37, 0.5, 1.0, 2.0, 4.0, 6.0, 8.0])
    b = np.asarray(jax.vmap(ts_jax.b_n)(jnp.asarray(n)))
    b_ref, db_ref = ts_np._b_n(n)
    np.testing.assert_allclose(b, b_ref, rtol=1e-10 if F64 else 2e-6)
    db = np.asarray(jax.vmap(jax.grad(ts_jax.b_n))(jnp.asarray(n)))
    np.testing.assert_allclose(db, db_ref, rtol=1e-6 if F64 else 1e-3)


def test_render_matches_numpy():
    rng = np.random.default_rng(0)
    for _ in range(12):
        c = dict(x0=rng.uniform(8, 22), y0=rng.uniform(8, 22), flux=1000.0, r_e=10 ** rng.uniform(-0.5, 1),
                 n=rng.uniform(0.4, 7), q=rng.uniform(0.15, 1), theta=rng.uniform(-1.5, 1.5))
        ref = ts_np.render_sersic((30, 32), **c, origin=(-3, -2), oversample=5)
        out = ts_jax.render_sersic((30, 32), **c, origin=(-3, -2), oversample=5)
        assert np.abs(out - ref).max() <= (1e-10 if F64 else 1e-5) * np.abs(ref).max(), c


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("with_psf", [False, True])
def test_model_and_jacobian_match_numpy(shared, with_psf):
    yy, xx = np.mgrid[-5:6, -5:6]
    psf = np.exp(-(xx**2 + yy**2) / 4.0) if with_psf else None
    prob = ts_np._Problem((20, 24), shared, psf, 5)
    z = np.array([11.33, 9.61, 12.87, 10.22, 2.0, 0.1, 1.5, -0.4, 0.4, 2.5, 0.6, 1.2, -0.7, -0.8])
    if shared:
        z = z[[0, 1] + list(range(4, 14))]
    m_ref, J_ref = prob.model_z(z[None], True)
    spec = ts_jax._Spec((20, 24), shared, psf, 5, jnp.zeros(()).dtype)
    _, model_jac = ts_jax._make_model(spec)
    m, J = model_jac(jnp.asarray(z, spec.dtype))
    m, J = np.asarray(m), np.moveaxis(np.asarray(J), -1, 0)
    tol = 1e-9 if F64 else 2e-4
    assert np.abs(m - m_ref[0]).max() <= tol * np.abs(m_ref).max()
    for i in range(len(z)):
        assert np.abs(J[i] - J_ref[0, i]).max() <= tol * np.abs(J_ref[0, i]).max(), i


def test_noiseless_recovery():
    img = scene((30, 30), [A, B])
    out = ts_jax.fit_two_sersic(img, progress=False)
    assert out["success"][0]
    for k in KEYS:  # component 1 = the more compact one = B
        np.testing.assert_allclose(out[f"{k}_1"][0], B[k], rtol=1e-6 if F64 else 1e-3, atol=1e-6 if F64 else 2e-3)
        np.testing.assert_allclose(out[f"{k}_2"][0], A[k], rtol=1e-6 if F64 else 1e-3, atol=1e-6 if F64 else 2e-3)


@pytest.mark.parametrize("shared", [False, True])
def test_fits_match_numpy(shared):
    """Same optimum per image as the numpy fit: the numpy chi2 at the JAX parameters is
    within 0.05 of the numpy chi2 at the numpy parameters (Delta chi2 << 1)."""
    rng = np.random.default_rng(1)
    if shared:
        comps = [dict(A, x0=14.6, y0=14.3, r_e=4.0), dict(B, x0=14.6, y0=14.3)]
        yy, xx = np.mgrid[-5:6, -5:6]
        psf = np.exp(-(xx**2 + yy**2) / (2 * 1.2**2))
        psf /= psf.sum()
        from scipy.signal import fftconvolve
        img = fftconvolve(scene((40, 40), comps, origin=(-5, -5)), psf, mode="valid")
    else:
        comps, psf = [A, B], None
        img = scene((30, 30), comps)
    sig = 0.01 * img.max()
    ims = img + rng.normal(0, sig, (40,) + img.shape)
    mask = np.zeros(img.shape, bool)
    mask[:2] = True
    kw = dict(mask=mask, sigma=np.full(img.shape, sig), psf=psf, shared_center=shared, progress=False)
    r_np = ts_np.fit_two_sersic(ims, **kw)
    r_jx = ts_jax.fit_two_sersic(ims, batch_size=16, **kw)  # 3 chunks, last one padded
    assert all(r_jx["success"])
    prob = ts_np._Problem(img.shape, shared, psf, 5)
    w = np.where(mask, 0.0, 1.0 / sig)
    p_np = np.array([packed(r_np, shared, j) for j in range(len(ims))])
    p_jx = np.array([packed(r_jx, shared, j) for j in range(len(ims))])
    c_np, c_jx = chi2_numpy(prob, p_np, ims, w), chi2_numpy(prob, p_jx, ims, w)
    assert np.all(c_jx <= c_np + 0.05), np.max(c_jx - c_np)
    # and the same labels/parameters (well inside the scatter between images)
    for k in KEYS:
        for i in (1, 2):
            key = k if (shared and k in ("x0", "y0")) else f"{k}_{i}"
            a, b = np.array(r_np[key]), np.array(r_jx[key])
            if k == "theta":
                d = (a - b + np.pi / 2) % np.pi - np.pi / 2
            else:
                d = a - b
            assert np.abs(d).max() <= 0.05 * a.std() + 1e-6, (key, np.abs(d).max(), a.std())


@pytest.mark.slow
def test_timing():
    """Prints wall time per image of a second call (compiled functions cached by the
    first), including the reference fit and host transfers; no assertion."""
    rng = np.random.default_rng(2)
    for shape, comps, N in [((30, 30), [A, B], 4096),
                            ((60, 60), [dict(A, x0=29.5, y0=29.5, r_e=5.8), dict(B, x0=40.3, y0=20.2, r_e=3.0)], 2048)]:
        img = scene(shape, comps)
        sig = 0.01 * img.max()
        ims = img + rng.normal(0, sig, (N,) + shape)
        for bs in (256, 1024):
            ts_jax.fit_two_sersic(ims[:bs], sigma=np.full(shape, sig), batch_size=bs, progress=False)
            t = time.time()
            out = ts_jax.fit_two_sersic(ims, sigma=np.full(shape, sig), batch_size=bs, progress=False)
            dt = time.time() - t
            print(f"\n{shape} x {N}, batch {bs}: {dt:.1f} s, {dt / N * 1e3:.2f} ms/image "
                  f"(incl. reference fit), converged {sum(out['success'])}/{N}, "
                  f"iterations median {np.median(out['n_iter']):.0f} ({jnp.zeros(()).dtype})")
