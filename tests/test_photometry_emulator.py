"""The photometry emulator's stellar basis mode with a fixed metallicity (toy scene, synthetic SSP table)."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")

# Stage-1 acceptance rule (spased/config/inference.default.yaml, emulator.validation)
MAX_P95_RELATIVE = 0.005
MAX_P95_NOISE_SCALED = 0.1


def test_basis_mode_with_fixed_metallicity(tmp_path, monkeypatch):
    """Fixed logzsol: the per-age tables are built at the fixed value (no metallicity axis) and match the exact
    model over the prior box. Until 2026-12-18 this configuration raised NotImplementedError."""
    from toy_scene import make_toy_scene
    from spased.models.photometry_emulator import (build_photometry_emulator,
                                                   validate_photometry_emulator)
    model, obs, sm = make_toy_scene(tmp_path, monkeypatch, ["logmass", "tage", "tau", "dust2"],
                                    fixed=("logzsol",))
    assert "logzsol" not in model.theta_index
    emu = build_photometry_emulator(model, obs, sm, stellar="basis", verbose=False)
    assert emu.meta["basis_mode"]
    assert all(a["name"] != "logzsol" for t in emu.terms for a in t["axes"])

    lo, hi = model.layout.bounds()
    rng = np.random.default_rng(0)
    thetas = [np.asarray(model.theta)] + [rng.uniform(lo, hi) for _ in range(2)]
    v = validate_photometry_emulator(emu, model, obs, sm, thetas=thetas, n_random=2000, verbose=False)
    ref, em = v["random"]["reference"], v["random"]["emulated"]
    sigma = v["random"]["band_noise"][None, :]
    with np.errstate(all="ignore"):
        rel = np.where(ref >= sigma, np.abs(em / ref - 1), np.nan)
        noise = np.where(ref < 10 * sigma, np.abs(em - ref) / sigma, np.nan)
    for b in range(ref.shape[1]):
        if np.isfinite(rel[:, b]).any():
            assert np.nanpercentile(rel[:, b], 95) <= MAX_P95_RELATIVE
        if np.isfinite(noise[:, b]).any():
            assert np.nanpercentile(noise[:, b], 95) <= MAX_P95_NOISE_SCALED
    for t in v["thetas"]:
        assert np.all(np.isfinite(t["max_dsigma"]))
