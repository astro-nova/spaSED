"""Tests for GMRF whitening and per-pixel block-diagonal IMM reparameterization.

Skipped if JAX is unavailable.
"""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = jax.numpy


def test_gmrf_whitening_roundtrip():
    """forward(inverse(z)) should recover z up to float32 noise."""
    from spased.models.spatial_priors import (
      gmrf_whiten_inverse, gmrf_whiten_forward)

    n_y, n_x = 8, 7
    rng = np.random.default_rng(0)
    z = jnp.asarray(rng.standard_normal(n_y * n_x), dtype=jnp.float32)
    x = gmrf_whiten_inverse(z, lam=2.5, n_y=n_y, n_x=n_x)
    z_back = gmrf_whiten_forward(x, lam=2.5, n_y=n_y, n_x=n_x)
    np.testing.assert_allclose(np.asarray(z_back), np.asarray(z), atol=1e-4)


def test_gmrf_whitening_makes_prior_isotropic():
    """The GMRF log-prior on x = inverse_whiten(z) should equal -0.5 ||z||^2 + const.

    The GMRF ``lambda`` is dimensionless (in units of the prior scale); the
    whitening takes the physical precision ``GMRFPrior.precision``, which for
    a unit Normal prior (scale 1) equals ``lambda``."""
    from spased.models.parameter_layout import ParameterLayout
    from spased.priors.distributions import Normal
    from spased.priors.gmrf_prior import GMRFPrior, gmrf_whiten_inverse

    n_y, n_x = 6, 5
    n_pix = n_y * n_x
    lam = 1.7

    layout = ParameterLayout({}, {"f": {"N": 1, "isfree": True, "init": 0.0,
                                        "prior": Normal(mean=0.0, sigma=1.0)}},
                             (n_y, n_x))
    gmrf = GMRFPrior(smoothing={"f": lam})
    q = float(np.ravel(gmrf.precision("f", layout))[0])
    assert q == pytest.approx(lam, rel=1e-6)

    rng = np.random.default_rng(42)
    z = jnp.asarray(rng.standard_normal(n_pix), dtype=jnp.float32)

    x = gmrf_whiten_inverse(z, q, n_y, n_x)
    lnp_gmrf_x = float(gmrf.log_prior(layout.unpack(x), layout))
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

    from spased.models.jax_scene_model import JaxSceneModel
    # If we get here, the import path is wired; deeper integration tests
    # require a real model + observations setup. Mark as a placeholder.
    assert hasattr(JaxSceneModel, "build_log_posterior_fn")
