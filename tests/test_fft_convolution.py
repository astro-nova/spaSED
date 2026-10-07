"""Fast-length PSF convolution: the same linear convolution as
``fftconvolve(mode="same")``, its gradient, and the batched band path."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = jax.numpy
from jax.scipy.signal import fftconvolve

from spased.models.jax_scene_model import (_fftconvolve_same, _convolve_all, _fast_len,
                                           psf_spectrum)


def test_fast_len():
    assert [_fast_len(n) for n in (1, 7, 11, 109, 128, 131)] == [1, 7, 12, 112, 128, 135]


@pytest.mark.parametrize("img_shape,psf_shape", [((69, 69), (41, 41)), ((64, 64), (15, 15)),
                                                 ((30, 41), (24, 25)), ((16, 16), (31, 31))])
def test_matches_fftconvolve(img_shape, psf_shape):
    rng = np.random.default_rng(0)
    img = jnp.asarray(rng.random(img_shape), jnp.float32)
    psf = jnp.asarray(rng.random(psf_shape), jnp.float32)
    psf = psf / psf.sum()
    ref = fftconvolve(img, psf, mode="same")
    for spec in (None, psf_spectrum(psf, img_shape)):
        out = _fftconvolve_same(img, psf, spec)
        assert out.shape == img_shape
        np.testing.assert_allclose(np.asarray(out), np.asarray(ref), rtol=0, atol=2e-5)
    # gradient (the adjoint used by every likelihood gradient)
    w = jnp.asarray(rng.random(img_shape), jnp.float32)
    g_ref = jax.grad(lambda x: jnp.sum(w * fftconvolve(x, psf, mode="same")))(img)
    g_new = jax.grad(lambda x: jnp.sum(w * _fftconvolve_same(x, psf, psf_spectrum(psf, img_shape))))(img)
    np.testing.assert_allclose(np.asarray(g_new), np.asarray(g_ref), rtol=0, atol=5e-5)


def test_convolve_all_matches_per_band():
    rng = np.random.default_rng(1)
    shape = (40, 40)
    psfs = [rng.random(s) for s in ((9, 9), (9, 9), (13, 13), (9, 9))]
    obs = [{"psf": jnp.asarray(p / p.sum(), jnp.float32)} for p in psfs]
    for i, od in enumerate(obs):
        if i != 2:                                   # one band without a precomputed spectrum
            od["psf_rfft"] = psf_spectrum(od["psf"], shape)
    imgs = [jnp.asarray(rng.random(shape), jnp.float32) for _ in obs]
    out = _convolve_all(imgs, obs)
    for o, im, od in zip(out, imgs, obs):
        np.testing.assert_allclose(np.asarray(o), np.asarray(fftconvolve(im, od["psf"], mode="same")),
                                   rtol=0, atol=2e-5)
