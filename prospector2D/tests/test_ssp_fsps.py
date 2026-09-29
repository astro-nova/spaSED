"""FSPS parity of the SSP tables (server only: needs python-fsps and $SPS_HOME).

Builds a small bin basis into a temporary ``$SPASED_DATA`` and compares
``sum_b m_b basis_b`` with direct FSPS ``sfh=3`` spectra (FastStepBasis
construction).  Tolerances are starting points: record the measured values.
"""

import numpy as np
import pytest

fsps = pytest.importorskip("fsps")

from prospect.spectral import data
from prospect.spectral.builders import fsps as bf

AGEBINS = np.array([[0.0, 7.4772], [7.4772, 8.5], [8.5, 9.5], [9.5, 10.0]])


@pytest.fixture(scope="module")
def basis(tmp_path_factory):
    import os
    d = tmp_path_factory.mktemp("spased")
    old = os.environ.get("SPASED_DATA")
    os.environ["SPASED_DATA"] = str(d)
    bf.build_fsps_bin_basis(AGEBINS, zred=1.0, name="parity")
    yield "parity"
    if old is None:
        del os.environ["SPASED_DATA"]
    else:
        os.environ["SPASED_DATA"] = old


def test_schema(basis):
    arrays, meta = data.load_table(data.table_path("fsps_bins", basis), schema="fsps_bin_basis")
    assert meta["imf_type"] == 1 and "isochrones" in meta["libraries"]
    assert np.all(arrays["lnu_young"][:, 1:] == 0)            # only bin 0 is younger than t_esc


def test_nodes_match_zcontinuous0():
    assert bf.check_node_equivalence() < 1e-6


@pytest.mark.parametrize("off_node", [False, True])
def test_bin_basis_reproduces_fsps(basis, off_node):
    worst = bf.verify_bin_basis(basis, n_draws=6, off_node=off_node)
    print(worst)
    assert max(worst.values()) < 1e-4


def test_ssp_stars_matches_fsps(basis):
    from prospect.spectral.base import SpectralModel
    from prospect.spectral.ssp import SSPStars
    from prospect.models.transforms import logsfr_ratios_to_masses
    sm = SpectralModel([SSPStars(basis, basis="bins")])
    r = np.array([0.4, -0.3, 0.2])
    out = sm.evaluate(dict(logmass=0.0, logzsol=-0.37, logsfr_ratios=r, zred=1.0), n_pix=1)
    m = logsfr_ratios_to_masses(logmass=0.0, logsfr_ratios=r, agebins=AGEBINS)
    sp, _ = bf.make_sps()
    sp.params["logzsol"] = -0.37
    edges = np.unique(10**AGEBINS)
    spec, _, _ = bf._csp(sp, edges, m / np.diff(edges), edges[-1])
    got = np.asarray(out.lnu)[0]
    good = spec > 1e-6 * spec.max()
    assert np.max(np.abs(got[good] - spec[good]) / spec[good]) < 1e-4


def test_binned_sfh_on_ssp_grid_vs_fsps(basis):
    """BinnedSFH on the SSP grid vs FSPS sfh=3: measures the quadrature difference."""
    from prospect.spectral.base import SpectralModel
    from prospect.spectral.ssp import SSPStars
    from prospect.spectral.sfh import BinnedSFH
    from prospect.models.transforms import logsfr_ratios_to_masses
    bf.build_fsps_ssp_grid("parity_ssp")
    sm = SpectralModel([SSPStars("parity_ssp", basis="ssp",
                                 sfh=BinnedSFH(agebins=AGEBINS, nbins=len(AGEBINS)))])
    arrays, _ = data.load_table(data.table_path("fsps_ssp", "parity_ssp"))
    z = float(arrays["logzsol"][-3])                     # a node: no Z interpolation
    r = np.array([0.4, -0.3, 0.2])
    out = sm.evaluate(dict(logmass=0.0, logzsol=z, logsfr_ratios=r, zred=1.0), n_pix=1)
    m = logsfr_ratios_to_masses(logmass=0.0, logsfr_ratios=r, agebins=AGEBINS)
    sp, _ = bf.make_sps()
    sp.params["logzsol"] = z
    edges = np.unique(10**AGEBINS)
    spec, _, _ = bf._csp(sp, edges, m / np.diff(edges), edges[-1])
    got = np.asarray(out.lnu)[0]
    good = spec > 1e-6 * spec.max()
    rel = np.abs(got[good] - spec[good]) / spec[good]
    print("BinnedSFH vs FSPS sfh=3: max", rel.max(), "median", np.median(rel))
    assert np.median(rel) < 1e-2
