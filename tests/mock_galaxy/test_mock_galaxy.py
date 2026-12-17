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
