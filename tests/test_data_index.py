"""$SPASED_DATA index, sidecars, lookup by build parameters and automatic builds (no FSPS)."""

import json
import os

import numpy as np
import pytest

from prospect.spectral import data
from prospect.spectral.builders import fsps as bf


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("SPASED_DATA", str(tmp_path))
    return tmp_path


def _toy_ssp(build):
    rng = np.random.default_rng(0)
    wave = np.logspace(2.5, 6, 50)
    return (dict(wave=wave, logzsol=np.array([-1.0, 0.0]), logage=np.linspace(6, 10, 12),
                 lnu=rng.uniform(1, 2, (2, 12, 50)) * 1e-3,
                 mass_surviving=np.ones((2, 12)), lbol=np.ones((2, 12)),
                 log_qh=np.full((2, 12), 45.0)),
            {"schema": {"name": "fsps_ssp_grid", "version": 1}, "imf_type": 1,
             "libraries": {"isochrones": "mist", "spectra": "miles"}, "build": build})


def test_sidecar_and_index_are_written(store):
    spec = bf.spec_ssp_grid()
    arrays, meta = _toy_ssp(spec)
    path = data.table_path("fsps_ssp", "toy")
    data.save_table(path, arrays, meta)
    side = json.load(open(os.path.splitext(path)[0] + ".json"))
    assert side["meta"]["build"]["sps_kwargs"]["imf_type"] == 1
    index = json.load(open(store / "index.json"))
    entry = index["tables"]["fsps_ssp/toy"]
    assert entry["imf_type"] == 1 and entry["libraries"]["isochrones"] == "mist"
    assert [e["name"] for e in data.list_tables("fsps_ssp")] == ["toy"]


def test_find_table_by_build(store):
    spec = bf.spec_bin_basis([[0.0, 7.4772], [7.4772, 9.0]], 0.3)
    arrays, meta = _toy_ssp(spec)
    data.save_table(data.table_path("fsps_bins", "b"), arrays, meta)
    noisy = bf.spec_bin_basis([[0.0, 7.47720000001], [7.4772, 9.0]], 0.3000000001)
    assert data.find_table("fsps_bins", noisy) == data.table_path("fsps_bins", "b")
    assert data.find_table("fsps_bins", bf.spec_bin_basis([[0.0, 7.4772], [7.4772, 9.0]], 0.5)) is None
    assert data.find_table("fsps_bins", bf.spec_bin_basis([[0.0, 7.4772], [7.4772, 9.0]], 0.3,
                                                          sps_kwargs={"imf_type": 2})) is None


def test_rebuild_index_drops_missing(store):
    arrays, meta = _toy_ssp(bf.spec_ssp_grid())
    path = data.table_path("fsps_ssp", "gone")
    data.save_table(path, arrays, meta)
    os.remove(path)
    data.rebuild_index()
    assert data.list_tables() == []


def test_resolve_builds_once(store):
    spec = bf.spec_ssp_grid({"imf_type": 2})
    calls = []

    def builder():
        calls.append(1)
        arrays, meta = _toy_ssp(spec)
        path = data.table_path("fsps_ssp", "auto")
        data.save_table(path, arrays, meta)
        return path
    p1 = data.resolve("fsps_ssp", spec, builder)
    p2 = data.resolve("fsps_ssp", spec, builder)
    assert p1 == p2 and len(calls) == 1


def test_resolve_errors(store):
    spec = bf.spec_ssp_grid()

    def no_fsps():
        raise ImportError("No module named 'fsps'")
    with pytest.raises(FileNotFoundError, match="build_spased_data"):
        data.resolve("fsps_ssp", spec, no_fsps, hint="python scripts/build_spased_data.py ssp")
    with pytest.raises(FileNotFoundError):
        data.resolve("fsps_ssp", spec, no_fsps, auto_build=False)


def test_ssp_stars_finds_registered_table(store):
    from prospect.spectral.base import SpectralModel
    from prospect.spectral.ssp import SSPStars
    from prospect.spectral.sfh import DelayedTauSFH
    arrays, meta = _toy_ssp(bf.spec_ssp_grid())
    data.save_table(data.table_path("fsps_ssp", "whatever_name"), arrays, meta)
    stars = SSPStars(basis="ssp", sfh=DelayedTauSFH(), auto_build=False)
    assert stars.table_path.endswith("whatever_name.npz")
    out = SpectralModel([stars]).evaluate(dict(logmass=9.0, logzsol=-0.5, tage=3.0, tau=1.0,
                                               zred=0.1), n_pix=1)
    assert np.all(np.asarray(out.lnu) > 0)
    with pytest.raises(FileNotFoundError):
        SSPStars(basis="ssp", sfh=DelayedTauSFH(), sps_kwargs={"imf_type": 2}, auto_build=False)
