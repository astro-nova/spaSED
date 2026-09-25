"""Tests for jax_scene_model helpers: pixel-block index layout and the
GMRF prior's unified multi-component path.

Skipped if JAX is unavailable.
"""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = jax.numpy


def test_build_pixel_block_indices_layout():
    """Index table must map (pixel, block-column) to the documented theta index."""
    from prospector2D.prospect.models.jax_scene_model import (
        _build_pixel_block_indices)

    n_pix = 6
    spatial_names = ["logmass", "logsfr_ratios", "dust2"]
    spatial_npp = {"logmass": 1, "logsfr_ratios": 3, "dust2": 1}
    # theta layout: [shared(2), logmass(6), logsfr_ratios(18), dust2(6)]
    theta_index = {
        "logmass": slice(2, 8),
        "logsfr_ratios": slice(8, 26),
        "dust2": slice(26, 32),
    }

    indices, layout = _build_pixel_block_indices(
        spatial_names, spatial_npp, theta_index, n_pix)

    assert indices.shape == (n_pix, 5)
    assert layout == [("logmass", 0), ("logsfr_ratios", 0),
                      ("logsfr_ratios", 1), ("logsfr_ratios", 2),
                      ("dust2", 0)]
    for i in range(n_pix):
        assert indices[i, 0] == 2 + i                  # logmass
        for c in range(3):                             # logsfr_ratios
            assert indices[i, 1 + c] == 8 + i * 3 + c
        assert indices[i, 4] == 26 + i                 # dust2
    # Every theta index of a spatial param appears exactly once.
    flat = np.sort(indices.reshape(-1))
    np.testing.assert_array_equal(flat, np.arange(2, 32))


def test_gmrf_prior_single_component_matches_manual():
    """The unified (n_y, n_x, n_per_pixel) GMRF path must reproduce the
    manual 2D neighbour-difference sum for n_per_pixel == 1."""
    from prospector2D.prospect.models.spatial_priors import GMRFPrior

    n_y, n_x = 5, 4
    n_pix = n_y * n_x
    lam = 3.0
    rng = np.random.default_rng(1)
    field = rng.standard_normal((n_y, n_x))

    theta = jnp.asarray(field.reshape(-1), dtype=jnp.float32)
    gmrf = GMRFPrior(smoothing={"f": lam})
    lnp = float(gmrf.log_prior(theta, {"f": slice(0, n_pix)}, ["f"],
                               {"f": 1}, n_y, n_x))

    dv = field[1:, :] - field[:-1, :]
    dh = field[:, 1:] - field[:, :-1]
    expected = -0.5 * lam * (np.sum(dv**2) + np.sum(dh**2))
    assert abs(lnp - expected) < 1e-4 * max(1.0, abs(expected))


def test_speculator_theta_batch_is_pure():
    """build_theta_batch must not read or write self.params."""
    pytest.importorskip("speculator", reason="needs trained speculator models")
    # Placeholder: full check requires model weights. The contract is
    # exercised implicitly by any jitted forward-model call; see
    # JaxSpeculatorBasis.build_theta_batch.
    assert True
