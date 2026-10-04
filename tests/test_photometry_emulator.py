"""Per-run photometry emulator: accuracy, scene integration, gradients."""
import pickle

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("sedpy")
import jax.numpy as jnp

from spased.spectral import data
from spased.spectral.base import SpectralModel
from spased.spectral.ssp import SSPStars
from spased.spectral.sfh import DelayedTauSFH
from spased.spectral import DustAttenuation

WAVE = np.logspace(2.5, 6, 400)
NODES = np.array([-1.0, -0.5, 0.0])
LOGAGE = np.linspace(5.5, 10.1, 40)


@pytest.fixture
def scene(tmp_path, monkeypatch):
    """Smooth toy SSP grid, Calzetti dust, SDSS g/r/i at z = 0.3, 3x3 grid."""
    from spased.models import JaxSceneModel, PixelGrid, priors
    from spased.observation.image_observation import ImageObservation
    monkeypatch.setenv("SPASED_DATA", str(tmp_path))
    lw = np.log10(WAVE)[None, None, :]
    age = LOGAGE[None, :, None]
    lnu = ((1 + 0.2 * NODES)[:, None, None]
           * np.exp(-(lw - (3.4 + 0.12 * (age - 8.0)))**2 / 0.6)
           * 10**(-0.4 * (age - 8.0))) * 1e-3
    data.save_table(data.table_path("fsps_ssp", "smooth"),
                    dict(wave=WAVE, logzsol=NODES, logage=LOGAGE, lnu=lnu,
                         mass_surviving=np.full((3, 40), 0.8), lbol=np.ones((3, 40)),
                         log_qh=np.full((3, 40), 45.0)),
                    {"schema": {"name": "fsps_ssp_grid", "version": 1}, "imf_type": 1})
    sm = SpectralModel([SSPStars("smooth", basis="ssp", sfh=DelayedTauSFH()),
                        DustAttenuation("calzetti")])
    shared, spatial = sm.scene_configs(
        spatial=["logmass", "tage", "tau", "logzsol", "dust2"],
        free={"logmass": priors.TopHat(mini=6, maxi=12),
              "tage": priors.TopHat(mini=0.1, maxi=8.0),
              "tau": priors.TopHat(mini=0.1, maxi=10.0),
              "logzsol": priors.TopHat(mini=-1.0, maxi=0.0),
              "dust2": priors.TopHat(mini=0.0, maxi=2.0)},
        init={"logmass": np.linspace(8.5, 9.5, 9), "tage": 3.0, "tau": 1.0,
              "logzsol": -0.5, "dust2": 0.3, "zred": 0.3})
    grid = PixelGrid(3, 3, 0.1)
    psf = np.zeros((3, 3))
    psf[1, 1] = 1.0
    bands = ("sdss_g0", "sdss_r0", "sdss_i0")
    obs = [ImageObservation(np.full((3, 3), 1e-9), np.full((3, 3), 1e-10),
                            np.zeros((3, 3), bool), f, psf, 0.1, 0.1) for f in bands]
    model = JaxSceneModel(shared, spatial, grid, verbose=False)
    # data = the model's own images at SNR 50, so lnL differences are realistic
    pred, _ = model.predict(model.theta, obs, sps=sm)
    obs = [ImageObservation(np.asarray(p, dtype=float), 0.02 * np.asarray(p, dtype=float),
                            np.zeros((3, 3), bool), f, psf, 0.1, 0.1)
           for p, f in zip(pred, bands)]
    return model, obs, sm


@pytest.fixture
def emu(scene):
    from spased.models import build_photometry_emulator
    model, obs, sm = scene
    return build_photometry_emulator(model, obs, sm, n_nodes=24, verbose=False)


def test_auto_mode_uses_axes_for_few_parameters(scene, emu):
    """Delayed-tau stars depend on 4 parameters besides mass: one table with the
    SFH parameters as axes (fast), metallicity linear at the SSP nodes."""
    from spased.models import validate_photometry_emulator
    model, obs, sm = scene
    assert not emu.meta["basis_mode"]
    assert [t["name"] for t in emu.terms] == ["stars"]
    axes = {a["name"]: (a["kind"], a["transform"]) for a in emu.terms[0]["axes"]}
    assert axes == {"tage": ("cubic", "log"), "tau": ("cubic", "log"),
                    "logzsol": ("linear", "lin"), "dust2": ("cubic", "lin")}
    z_nodes = [a["nodes"] for a in emu.terms[0]["axes"] if a["name"] == "logzsol"][0]
    assert np.isin(NODES, np.round(z_nodes, 12)).all()     # stellar nodes kept
    res = validate_photometry_emulator(emu, model, obs, sm, thetas=[model.theta],
                                       n_random=4000, verbose=False)
    assert np.all(res["random"]["p99"] < 5e-3), res["random"]
    assert np.all(res["random"]["max"] < 3e-2), res["random"]
    assert abs(res["thetas"][0]["dlnL"]) < 1.0
    assert np.all(res["thetas"][0]["max_dsigma"] < 0.5)


def test_basis_mode_terms_and_accuracy(scene):
    """Stellar basis term (SFH exact: tage, tau not axes), metallicity linear
    at the SSP nodes, dust2 cubic; random-point and image accuracy."""
    from spased.models import build_photometry_emulator, validate_photometry_emulator
    model, obs, sm = scene
    emu = build_photometry_emulator(model, obs, sm, n_nodes=24, stellar="basis",
                                    verbose=False)
    assert emu.meta["basis_mode"]
    assert [t["name"] for t in emu.terms] == ["stars"]     # no young-driven emission
    axes = {a["name"]: (a["kind"], a["transform"]) for a in emu.terms[0]["axes"]}
    assert axes == {"logzsol": ("linear", "lin"), "dust2": ("cubic", "lin")}
    z_nodes = [a["nodes"] for a in emu.terms[0]["axes"] if a["name"] == "logzsol"][0]
    np.testing.assert_allclose(z_nodes, NODES)
    assert set(emu.covered) == {"logmass", "tage", "tau", "logzsol", "dust2"}
    res = validate_photometry_emulator(emu, model, obs, sm, thetas=[model.theta],
                                       n_random=4000, verbose=False)
    assert np.all(res["random"]["p99"] < 5e-3), res["random"]
    assert np.all(res["random"]["max"] < 3e-2), res["random"]
    assert abs(res["thetas"][0]["dlnL"]) < 1.0


def test_scene_images_and_gradient(scene, emu):
    model, obs, sm = scene
    full, _ = model.predict(model.theta, obs, sps=sm)
    model.emulator = emu
    approx, _ = model.predict(model.theta, obs, sps=sm)
    assert model._combined_filter_matrix.emulator is emu
    for a, b in zip(full, approx):
        np.testing.assert_allclose(np.asarray(b), np.asarray(a), rtol=1e-2)
    lp, _, unc = model.build_log_posterior_fn(obs, sm)
    u = unc(jnp.asarray(model.theta, dtype=jnp.float32))
    g = jax.grad(lp)(u)
    assert np.all(np.isfinite(np.asarray(g)))
    model.emulator = None
    model.predict(model.theta, obs, sps=sm)
    assert model._combined_filter_matrix.emulator is None


def test_pickle_and_band_check(scene, emu):
    model, obs, sm = scene
    emu2 = pickle.loads(pickle.dumps(emu))
    model.emulator = emu
    a, _ = model.predict(model.theta, obs, sps=sm)
    model.emulator = emu2
    b, _ = model.predict(model.theta, obs, sps=sm)
    for x, y in zip(a, b):
        np.testing.assert_allclose(np.asarray(y), np.asarray(x), rtol=1e-6)
    with pytest.raises(ValueError, match="bands"):
        model.predict(model.theta, obs[::-1], sps=sm)


def test_absolute_agn_is_a_separate_term(scene):
    """An absolute AGN amplitude gets its own term (exact factor), with its
    shape parameter as an axis; the sum is accurate at random points."""
    from spased.models import (JaxSceneModel, PixelGrid, priors,
                               build_photometry_emulator, validate_photometry_emulator)
    from spased.spectral.agn import AGNDisk
    _, obs, _ = scene
    sm = SpectralModel([SSPStars("smooth", basis="ssp", sfh=DelayedTauSFH()),
                        AGNDisk(normalization="absolute", template="powerlaw"),
                        DustAttenuation("calzetti")])
    shared, spatial = sm.scene_configs(
        spatial=["logmass", "tage", "tau", "logzsol", "dust2", "log_lagn_5500",
                 "agn_alpha_nu"],
        free={"logmass": priors.TopHat(mini=6, maxi=12),
              "tage": priors.TopHat(mini=0.1, maxi=8.0),
              "tau": priors.TopHat(mini=0.1, maxi=10.0),
              "logzsol": priors.TopHat(mini=-1.0, maxi=0.0),
              "dust2": priors.TopHat(mini=0.0, maxi=2.0),
              "log_lagn_5500": priors.TopHat(mini=15.0, maxi=25.0),
              "agn_alpha_nu": priors.TopHat(mini=-1.5, maxi=0.5)},
        init={"logmass": np.linspace(8.5, 9.5, 9), "tage": 3.0, "tau": 1.0,
              "logzsol": -0.5, "dust2": 0.3, "log_lagn_5500": 20.0,
              "agn_alpha_nu": -0.44, "zred": 0.3})
    model = JaxSceneModel(shared, spatial, PixelGrid(3, 3, 0.1), verbose=False)
    emu = build_photometry_emulator(model, obs, sm, n_nodes=24, verbose=False)
    terms = {t["name"]: t for t in emu.terms}
    assert set(terms) == {"stars", "log_lagn_5500"}
    assert terms["log_lagn_5500"]["amp"]["kind"] == "param"
    agn_axes = {a["name"] for a in terms["log_lagn_5500"]["axes"]}
    assert "agn_alpha_nu" in agn_axes and "tage" not in agn_axes
    res = validate_photometry_emulator(emu, model, obs, sm, n_random=4000, verbose=False)
    assert np.all(res["random"]["p99"] < 5e-3), res["random"]


def test_shared_parameters_and_conditional_terms(scene):
    """Galaxy-wide SFH and birth-cloud dust plus an AGN with broad lines whose
    width is a spectral-model shared parameter: the stellar term becomes a
    conditional table over (logzsol, dust2) recomputed at the shared values;
    images, gradients and random-point accuracy match the exact model."""
    from spased.models import (JaxSceneModel, PixelGrid, priors,
                               build_photometry_emulator, validate_photometry_emulator)
    from spased.spectral.agn import AGNDisk, AGNBroadLines
    _, obs, _ = scene
    sm = SpectralModel([SSPStars("smooth", basis="ssp", sfh=DelayedTauSFH()),
                        AGNDisk(normalization="absolute", template="powerlaw"),
                        AGNBroadLines(normalization="disk"),
                        DustAttenuation("calzetti", birth="dust1")])
    shared, spatial = sm.scene_configs(
        spatial=["logmass", "logzsol", "dust2", "log_lagn_5500"],
        free={"logmass": priors.TopHat(mini=6, maxi=12),
              "logzsol": priors.TopHat(mini=-1.0, maxi=0.0),
              "dust2": priors.TopHat(mini=0.0, maxi=2.0),
              "log_lagn_5500": priors.TopHat(mini=15.0, maxi=25.0),
              "tage": priors.TopHat(mini=0.1, maxi=8.0),
              "tau": priors.TopHat(mini=0.1, maxi=10.0),
              "dust1": priors.TopHat(mini=0.0, maxi=2.0),
              "log_lhbeta_broad_to_l5500": priors.TopHat(mini=-3.0, maxi=-1.0),
              "agn_blr_fwhm": priors.TopHat(mini=2000.0, maxi=8000.0)},
        init={"logmass": np.linspace(8.5, 9.5, 9), "logzsol": -0.5, "dust2": 0.3,
              "log_lagn_5500": 20.0, "tage": 3.0, "tau": 1.0, "dust1": 0.3,
              "log_lhbeta_broad_to_l5500": -2.0, "agn_blr_fwhm": 4000.0, "zred": 0.3})
    model = JaxSceneModel(shared, spatial, PixelGrid(3, 3, 0.1), verbose=False)
    emu = build_photometry_emulator(model, obs, sm, n_nodes=24, verbose=False)
    terms = {t["name"]: t for t in emu.terms}
    assert set(terms) == {"stars", "log_lagn_5500"}
    stars = terms["stars"]
    assert stars.get("conditional")
    assert {a["name"] for a in stars["axes"]} == {"logzsol", "dust2"}
    assert {"tage", "tau", "dust1"} <= {n for n, _, _ in stars["conditional"]["shared"]}
    assert "agn_blr_fwhm" in emu.covered
    acc = stars["accuracy"]
    assert acc["p99_ln_flux"] <= 2e-3 or acc["history"][-1][0] * 2 > 2048
    res = validate_photometry_emulator(emu, model, obs, sm, n_random=2048, verbose=False)
    assert np.all(res["random"]["p99"] < 5e-3), res["random"]
    full, _ = model.predict(model.theta, obs, sps=sm)
    model.emulator = emu
    approx, _ = model.predict(model.theta, obs, sps=sm)
    for a, b in zip(full, approx):
        np.testing.assert_allclose(np.asarray(b), np.asarray(a), rtol=1e-2)
    lp, _, unc = model.build_log_posterior_fn(obs, sm)
    u0 = unc(jnp.asarray(model.theta, dtype=jnp.float32))
    g = jax.grad(lp)(u0)
    assert np.all(np.isfinite(np.asarray(g)))
    # second derivatives through the conditional table stay finite (Hessian-
    # vector products along every shared parameter; grid points with
    # vanishing flux once made them NaN)
    hvp = jax.jit(lambda e: jax.jvp(jax.grad(lp), (u0,), (e,))[1])
    for i in model.layout.shared_indices()[0]:
        h = hvp(jnp.zeros_like(u0).at[int(i)].set(1.0))
        assert np.all(np.isfinite(np.asarray(h)))
    model.emulator = None
