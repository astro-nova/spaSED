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
    assert acc["p99_error"] <= 2e-3 or acc["history"][-1][0] * 2 > 2048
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
    # derivatives describe the function evaluated: autodiff against central
    # differences of the emulator posterior itself, and against the exact
    # model's gradient (centred posteriors keep float32 differences precise)
    lp_c, _, _ = model.build_log_posterior_fn(obs, sm, u_ref="init")
    z0 = jnp.zeros(model.ndim, dtype=jnp.float32)
    g_emu = np.asarray(jax.grad(lp_c)(z0), dtype=float)
    v = np.random.default_rng(3).normal(size=model.ndim)
    v /= np.linalg.norm(v)
    vj, hh = jnp.asarray(v, dtype=jnp.float32), 1e-2
    fd = (float(lp_c(z0 + hh * vj)) - float(lp_c(z0 - hh * vj))) / (2 * hh)
    assert abs(fd - g_emu @ v) <= 0.03 * abs(g_emu @ v) + 0.05, (fd, g_emu @ v)
    model.emulator = None
    lp_x, _, _ = model.build_log_posterior_fn(obs, sm, u_ref="init")
    g_exact = np.asarray(jax.grad(lp_x)(z0), dtype=float)
    cos = g_emu @ g_exact / (np.linalg.norm(g_emu) * np.linalg.norm(g_exact))
    assert cos > 0.99 and abs(np.linalg.norm(g_emu) / np.linalg.norm(g_exact) - 1) < 0.05
    model.emulator = None


# ---------------------------------------------------------------------------
# numerical representation: zeros, steps, non-finite predictions
# ---------------------------------------------------------------------------

def _one_axis_dev(F, scale):
    """A one-axis cubic term over nodes 0..n-1 holding fluxes ``F`` (n, n_band)."""
    from spased.models.photometry_emulator import _pad_cubic
    Y = np.arcsinh(np.asarray(F, float) / scale)[:, None, :]          # (n, 1, n_band)
    axes = [{"name": "x", "component": 0, "n_per_pixel": 1, "kind": "cubic",
             "transform": "lin", "nodes": np.arange(len(F), dtype=float)}]
    dev = {"table": jnp.asarray(_pad_cubic(Y, 0).reshape(-1, 1, Y.shape[-1]), jnp.float32),
           "strides": [1], "nodes": [jnp.arange(len(F), dtype=jnp.float32)],
           "scale": jnp.asarray(scale, jnp.float32)}
    return dev, axes


def test_interpolation_keeps_zero_and_does_not_overshoot():
    """A dark band stays exactly zero; a step to zero flux neither overshoots
    nor goes negative (unrestricted cubic interpolation in ln flux turned
    node fluxes [1, 1, 1, 0, 0] into a peak of ~150 between equal nodes)."""
    from spased.models.photometry_emulator import _gather
    F = np.zeros((6, 2))
    F[:3, 1] = 1.0                                       # band 1: 1, 1, 1, 0, 0, 0
    dev, axes = _one_axis_dev(F, np.array([1e-3, 1e-3]))
    x = jnp.linspace(0.0, 5.0, 501)[:, None]
    f = np.asarray(_gather(dev, axes, x))[:, 0, :]
    assert np.all(f[:, 0] == 0.0)
    assert np.all(f[:, 1] >= 0.0) and np.all(f[:, 1] <= 1.0 + 1e-5)
    np.testing.assert_allclose(f[np.asarray(x[:, 0]) <= 2.0, 1], 1.0, rtol=1e-5)
    assert np.all(f[np.asarray(x[:, 0]) >= 3.0, 1] == 0.0)


def test_interpolation_matches_catmull_rom_on_smooth_data():
    """Where the data are smooth and monotone the limiter is inactive: the
    interpolant equals Catmull-Rom (the previous scheme's accuracy)."""
    from spased.models.photometry_emulator import _limited_hermite
    y = np.exp(0.3 * np.arange(6.0))
    t = np.linspace(0, 1, 11)
    for i in range(1, 4):
        y0, y1, y2, y3 = y[i - 1:i + 3]
        cr = ((-t**3 + 2 * t**2 - t) * y0 + (3 * t**3 - 5 * t**2 + 2) * y1
              + (-3 * t**3 + 4 * t**2 + t) * y2 + (t**3 - t**2) * y3) / 2
        np.testing.assert_allclose(_limited_hermite(y0, y1, y2, y3, t, xp=np), cr,
                                   rtol=1e-12)


def test_validation_rejects_non_finite_predictions(scene, emu, monkeypatch):
    from spased.models import validate_photometry_emulator
    model, obs, sm = scene
    out = validate_photometry_emulator(emu, model, obs, sm, thetas=[model.theta],
                                       n_random=0, verbose=False)
    assert "random" not in out and len(out["thetas"]) == 1
    monkeypatch.setattr(emu, "photometry",
                        lambda params, n_pix, **kw: jnp.full((n_pix, 3), jnp.nan))
    with pytest.raises(FloatingPointError):
        validate_photometry_emulator(emu, model, obs, sm, n_random=64, verbose=False)
