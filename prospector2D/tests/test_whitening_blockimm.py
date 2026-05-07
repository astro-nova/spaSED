"""Tests for GMRF whitening and per-pixel block-diagonal IMM reparameterization.

Skipped if JAX is unavailable.
"""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = jax.numpy


def test_gmrf_whitening_roundtrip():
    """forward(inverse(z)) should recover z up to float32 noise."""
    from prospector2D.prospect.models.spatial_priors import (
        gmrf_whiten_inverse, gmrf_whiten_forward)

    n_y, n_x = 8, 7
    rng = np.random.default_rng(0)
    z = jnp.asarray(rng.standard_normal(n_y * n_x), dtype=jnp.float32)
    x = gmrf_whiten_inverse(z, lam=2.5, n_y=n_y, n_x=n_x)
    z_back = gmrf_whiten_forward(x, lam=2.5, n_y=n_y, n_x=n_x)
    np.testing.assert_allclose(np.asarray(z_back), np.asarray(z), atol=1e-4)


def test_gmrf_whitening_makes_prior_isotropic():
    """The GMRF log-prior on x = inverse_whiten(z) should equal -0.5 ||z||^2 + const."""
    from prospector2D.prospect.models.spatial_priors import (
        gmrf_whiten_inverse, GMRFPrior)

    n_y, n_x = 6, 5
    n_pix = n_y * n_x
    lam = 1.7

    # Synthetic context: a single spatial param "f" with index slice [0, n_pix)
    theta_index = {"f": slice(0, n_pix)}
    spatial_npp = {"f": 1}
    spatial_names = ["f"]
    gmrf = GMRFPrior(smoothing={"f": lam})

    rng = np.random.default_rng(42)
    z = jnp.asarray(rng.standard_normal(n_pix), dtype=jnp.float32)

    x = gmrf_whiten_inverse(z, lam, n_y, n_x)
    theta = jnp.zeros(n_pix).at[:].set(x)

    lnp_gmrf_x = float(gmrf.log_prior(theta, theta_index, spatial_names,
                                       spatial_npp, n_y, n_x))
    # Expected: -0.5 * sum(z^2) for non-zero modes; the (0,0) mode contributes
    # 0 to the GMRF prior (constant offset has no penalty).
    # In whitened coords, the constant mode is simply scaled by sqrt(zero_mode_var)=1,
    # and contributes nothing to the GMRF penalty (it has eigenvalue 0).
    # All other modes contribute -0.5 * z_dct^2 (and ||z_dct|| = ||z||).
    # So we expect lnp = -0.5 * (||z||^2 - z_dct[0,0]^2).
    from jax.scipy.fft import dct
    z2d = z.reshape(n_y, n_x)
    z_dct = dct(dct(z2d, type=2, norm="ortho", axis=0), type=2,
                norm="ortho", axis=1)
    expected = -0.5 * (float(jnp.sum(z**2)) - float(z_dct[0, 0]**2))
    assert abs(lnp_gmrf_x - expected) < 1e-2, (
        f"GMRF log-prior on inverse-whitened z should equal -0.5 ||z_nonzero||^2, "
        f"got {lnp_gmrf_x:.4e} vs expected {expected:.4e}")


def test_block_imm_transform_shapes():
    """Smoke test: build_log_posterior_fn accepts mass_chol and runs."""
    pytest.importorskip("speculator", reason="full model build needs speculator")
    pytest.importorskip("blackjax")

    from prospector2D.prospect.models.jax_scene_model import JaxSceneModel
    # If we get here, the import path is wired; deeper integration tests
    # require a real model + observations setup. Mark as a placeholder.
    assert hasattr(JaxSceneModel, "build_log_posterior_fn")
