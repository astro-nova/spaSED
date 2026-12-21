"""The mock galaxy's description, manifest and truth maps (numpy / scipy / astropy only; runs anywhere)."""
import importlib.util
import json
import os
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("mock_galaxy_generate_mock",
                                               Path(__file__).resolve().parent / "generate_mock.py")
gm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gm)


def test_description_generated_block_is_current():
    # fails when a constant of generate_mock.py changed without `python generate_mock.py --describe`
    assert gm.description_is_current(), "description.md is stale: run `python generate_mock.py --describe`"


def test_manifest_lists_every_input_the_generator_reads():
    man = json.loads(gm.MANIFEST.read_text())
    listed = {os.path.normpath(gm.HERE / e["path"]) for e in man["files"]}
    needed = set()
    for b in gm.qm.band_list():
        needed.add(os.path.normpath(b["filter_file"]))
        if "psf_file" in b:
            needed.add(os.path.normpath(b["psf_file"]))
    assert needed <= listed, f"inputs missing from data/MANIFEST.json: {sorted(needed - listed)}"


def test_manifest_hashes_agree_with_the_mock_quasar():
    # the same files: a changed stamp or curve must change both mocks' manifests
    q = {e["path"]: e.get("sha256") for e in json.loads(gm.qm.MANIFEST.read_text())["files"]}
    for e in json.loads(gm.MANIFEST.read_text())["files"]:
        assert q[e["path"].removeprefix("../mock_quasar/")] == e.get("sha256")


def test_truth_maps():
    tm = gm.check_configuration()           # footprint, tage below the age of the universe, dust2 >= 0
    info = tm["info"]
    n = gm.GRID_N
    for k in ("logmass", "tage", "dust2"):
        assert tm[k].shape == (n, n) and np.all(np.isfinite(tm[k]))
    # the mass map is the Sersic light: brightest at the centre, total = the on-grid fraction of the mass formed
    iy, ix = np.unravel_index(np.argmax(tm["logmass"]), (n, n))
    assert abs(iy - info["yc_px"]) <= 1 and abs(ix - info["xc_px"]) <= 1
    assert np.isclose(np.log10(tm["mass"].sum()), gm.GALAXY["log_mass"] + np.log10(info["fraction_on_grid"]))
    # older centre, younger outskirts, within the configured range
    assert np.argmax(tm["tage"]) == np.argmax(tm["logmass"])
    assert gm.TAGE["outer"] < tm["tage"].min() < tm["tage"].max() < gm.TAGE["centre"] + 1e-12
    # the dust clump is the map's maximum, at its configured position
    cy, cx = info["clump_yx_px"]
    jy, jx = np.unravel_index(np.argmax(tm["dust2"]), (n, n))
    assert abs(jy - cy) <= 0.5 + 1e-9 and abs(jx - cx) <= 0.5 + 1e-9
    assert tm["dust2"].min() >= gm.DUST2["outer"]


def test_elliptical_radius_conventions():
    # PA 0: major axis along +y; a point one pixel along x lies 1 / q major-axis pixels out
    r = gm.elliptical_radius((5, 5), 2.0, 2.0, q=0.5, pa_deg=0.0)
    assert np.isclose(r[3, 2], 1.0) and np.isclose(r[2, 3], 2.0) and r[2, 2] == 0.0


def test_fit_priors_contain_the_truth_and_cover_every_free_parameter():
    _s = importlib.util.spec_from_file_location("mock_galaxy_fit_setup", gm.HERE / "fit_setup.py")
    fs = importlib.util.module_from_spec(_s)
    _s.loader.exec_module(fs)
    b = fs.prior_bounds()
    assert set(b) == set(fs.MAPS) | set(fs.SHARED_FREE) == set(fs.INIT)
    assert set(fs.CONTINUITY) == set(fs.MAPS)
    tm = gm.check_configuration()
    for k in fs.MAPS:
        assert b[k][0] < tm[k].min() and tm[k].max() < b[k][1], k
    for k in fs.SHARED_FREE:
        assert b[k][0] < gm.SHARED[k] < b[k][1], k


def test_binned_observations_match_native_render_and_sum():
    """Check all ten PSFs against the native forward operation, including cropped wings at the edges."""
    from scipy.signal import fftconvolve

    # Asymmetry exposes half-pixel shifts and axis swaps. Uniform brightness inside each model pixel.
    flux = np.arange(1., 10.).reshape(3, 3)
    fine = np.repeat(np.repeat(flux, 6, axis=0), 6, axis=1) / 36

    def blocks(image, side):
        return image.reshape(len(image) // side, side, -1, side).sum(axis=(1, 3))

    for b in gm.qm.band_list():
        scale = b["pixel_scale"] / b["psf_supersampling"]
        assert np.isclose(scale, 0.1)
        if b["survey"] == "LSST":
            psf = gm.qm.moffat_stamp(gm.qm.MOFFAT_FWHM, gm.qm.MOFFAT_BETA, scale)
        else:
            psf, _ = gm.qm.load_euclid_psf(b["psf_file"])
        b.update(psf=psf, sigma_sky=1.7, k_e_per_maggie=11.)
        out = gm.bin_band(b, 0.6)
        native = blocks(fftconvolve(fine, psf, mode="same"), round(b["pixel_scale"] / scale))
        factor = len(native) // 3
        assert out["bin_factor"] == factor
        assert out["pixel_scale"] == 0.6 and out["psf_supersampling"] == 1
        assert all(n % 2 for n in out["psf"].shape)
        assert np.all(out["psf"] >= 0) and np.isclose(out["psf"].sum(), 1.)
        actual = fftconvolve(flux, out["psf"], mode="same")
        np.testing.assert_allclose(actual, blocks(native, factor), rtol=1e-12)
        var = b["sigma_sky"] ** 2 + native / b["k_e_per_maggie"]
        np.testing.assert_allclose(out["sigma_sky"] ** 2 + actual / out["k_e_per_maggie"],
                                   blocks(var, factor), rtol=1e-12)


def test_reduced_grid_needs_aligned_binning(monkeypatch):
    import pytest
    monkeypatch.setattr(gm, "GRID_N", 3)
    monkeypatch.setattr(gm, "MODEL_SCALE", 0.6)
    with pytest.raises(ValueError, match="bin-observations"):
        gm.check_configuration()
    assert gm.check_configuration(bin_observations=True)["logmass"].shape == (3, 3)
    monkeypatch.setattr(gm, "GRID_N", 2)
    monkeypatch.setattr(gm, "MODEL_SCALE", 0.9)
    with pytest.raises(ValueError, match="integer multiple"):
        gm.check_configuration(bin_observations=True)


def test_reduced_launcher_requests_binning(monkeypatch):
    """Intercept the child process before the JAX-dependent generation step."""
    import subprocess
    import sys
    from types import SimpleNamespace
    import pytest

    monkeypatch.syspath_prepend(str(gm.HERE.parents[1] / "scripts" / "stiffness"))
    monkeypatch.syspath_prepend(str(gm.HERE))
    import reduced_mock
    import fit_setup
    bands = [dict(b, psf=np.ones((1, 1)), psf_shape={"fwhm_major": 1.}) for b in gm.qm.band_list()]
    monkeypatch.setattr(fit_setup, "load_observations", lambda: SimpleNamespace(bands=bands))
    monkeypatch.setattr(sys, "argv", ["reduced_mock.py", "--generate", "--grid-n", "3", "--pixel-scale", "0.6"])

    def inspect_command(cmd, check):
        assert check and "--bin-observations" in cmd
        assert Path(cmd[cmd.index("--outdir") + 1]) == gm.HERE / "data_reduced_n3"
        raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(reduced_mock.subprocess, "run", inspect_command)
    with pytest.raises(subprocess.CalledProcessError):
        reduced_mock.main()
