"""Model.predict_scene / ScenePrediction: the prediction computed once at one theta (per-pixel spectra per
component, fine-grid band images, PSF-convolved observed-pixel images) and the pixel / aperture SEDs read
from it, checked against the forward model of the fit on a toy scene (FSPS-like SSP table written to a
temporary $SPASED_DATA, a real PSF and observed pixels twice the model pixels)."""

import numpy as np
import pytest

WAVE = np.logspace(2.5, 6, 400)
NODES = np.array([-1.0, -0.5, 0.0])
LOGAGE = np.linspace(5.5, 10.1, 40)
BANDS = ("sdss_g0", "sdss_r0", "sdss_i0")
# observed pixels 0.2" (3 x 3 on the 0.6" field), PSF on those pixels
PSF = np.array([[0.05, 0.1, 0.05], [0.1, 0.4, 0.1], [0.05, 0.1, 0.05]])


@pytest.fixture
def scene(tmp_path, monkeypatch):
    pytest.importorskip("sedpy")
    pytest.importorskip("photutils")
    from spased.spectral import data, DustAttenuation
    from spased.spectral.base import ModelComponents
    from spased.spectral.ssp import SSPStars
    from spased.spectral.sfh import DelayedTauSFH
    from spased import priors
    from spased.models import Model, PixelGrid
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
    sm = ModelComponents([SSPStars("smooth", basis="ssp", sfh=DelayedTauSFH()),
                          DustAttenuation("calzetti")])
    n = 6
    yy, xx = np.mgrid[:n, :n]
    shared, spatial = sm.scene_configs(
        spatial=["logmass", "dust2"],
        free={"logmass": priors.TopHat(mini=6, maxi=12), "dust2": priors.TopHat(mini=0.0, maxi=2.0)},
        init={"logmass": (9.5 - 0.1 * ((yy - 2.5)**2 + (xx - 2.5)**2)).ravel(),
              "dust2": np.linspace(0.1, 0.6, n * n), "tage": 3.0, "tau": 1.0,
              "logzsol": -0.5, "zred": 0.3})
    grid = PixelGrid(n, n, 0.1)

    def observe(images):
        return [ImageObservation(np.asarray(f, dtype=float), np.full((3, 3), 1e-11), np.zeros((3, 3), bool),
                                 b, PSF, 0.2, 0.1) for f, b in zip(images, BANDS)]

    model = Model.from_configs(shared, spatial, grid, components=sm, verbose=False)
    obs = observe([np.full((3, 3), 1e-9)] * len(BANDS))
    pred, _ = model.predict(model.theta, obs, sps=sm)
    obs = observe([1.03 * np.asarray(p) for p in pred])     # data 3% above the model
    return model, obs, sm


def _close(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-4 * np.max(np.abs(b)))


def test_prediction_matches_forward_model(scene):
    """Fine images = predict_model_grid, observed-pixel images = predict (no emulator in the toy)."""
    model, obs, sm = scene
    theta = np.asarray(model.theta)
    pred = model.predict_scene(theta, obs, sm, component_breakdown=True)
    fine, _ = model.predict_model_grid(theta, obs, sps=sm)
    coarse, _ = model.predict(theta, obs, sps=sm)
    assert pred.components and set(pred.fine_images) == {"total", *pred.components}
    for b in range(len(obs)):
        _close(pred.fine_images["total"][b], fine[b])
        _close(pred.images["total"][b], coarse[b])
        assert pred.images["total"][b].shape == (3, 3)
    total = sum(pred.fine_images[c] for c in pred.components)
    _close(pred.fine_images["total"], total)


def test_pixel_sed(scene):
    """A pixel's band fluxes are its fine-image values and the filter projection of its spectrum."""
    model, obs, sm = scene
    pred = model.predict_scene(np.asarray(model.theta), obs, sm, component_breakdown=True)
    sed = pred.pixel_sed((2, 3))
    _close(sed["phot"], pred.fine_images["total"][:, 2, 3])
    _close(sed["phot"], model._spectrum_photometry(sed["spectrum"], sed["zred"]))
    _close(sed["total"], sum(sed[c] for c in sed["components"]))
    assert sed["sed_kind"] == "model_pixel" and "phot_obs" not in sed


def _circle(x, y, r):
    from photutils.aperture import CircularAperture
    return CircularAperture((x, y), r=r)              # model-grid pixels, (x, y)


def test_aperture_sed_sums(scene):
    """An aperture covering the whole grid sums every pixel: model photometry = sum of each band's
    observed-pixel image, observed = sum of the data, intrinsic = sum of the fine images."""
    model, obs, sm = scene
    pred = model.predict_scene(np.asarray(model.theta), obs, sm)
    with pytest.warns(UserWarning, match="extends beyond"):
        ap = pred.aperture_sed(_circle(2.5, 2.5, 10.0))
    assert ap["n_pixels"] == 36 and ap["sed_kind"] == "aperture"
    np.testing.assert_allclose(ap["position"], (0.0, 0.0), atol=1e-12)
    _close(ap["phot_model"], [img.sum() for img in pred.images["total"]])
    _close(ap["phot_obs"], [np.sum(o.flux) for o in obs])
    _close(ap["phot_intrinsic"], pred.fine_images["total"].sum(axis=(1, 2)))
    _close(ap["phot_obs"], 1.03 * ap["phot_model"])
    _close(ap["phot_intrinsic"], model._spectrum_photometry(ap["spectrum"], ap["zred"]))
    np.testing.assert_allclose(ap["phot_unc"], 3 * 1e-11, rtol=1e-6)   # sqrt(9 pixels) x sigma
    _close(ap["chi"], (ap["phot_obs"] - ap["phot_model"]) / ap["phot_unc"])


def test_aperture_is_reused_and_masked(scene):
    """Different apertures from one prediction; the band aperture is the same one on the sky; a
    masked observed pixel leaves both data and model."""
    from photutils.aperture import EllipticalAperture
    model, obs, sm = scene
    pred = model.predict_scene(np.asarray(model.theta), obs, sm)
    small = pred.aperture_sed(_circle(2.0, 2.0, 1.5))
    assert 0 < small["n_pixels"] < 36
    ell = pred.aperture_sed(EllipticalAperture((2.5, 2.5), a=2.5, b=1.2, theta=0.5))
    assert 0 < ell["n_pixels"] < 36
    obs[0].mask[1, 1] = True                     # ImageObservation.mask: True = excluded
    pred = model.predict_scene(np.asarray(model.theta), obs, sm)
    ap = pred.aperture_sed(_circle(2.5, 2.5, 2.9))          # 0.29" on the 0.1" model grid
    assert ap["masked_fraction"][0] > 0 and ap["masked_fraction"][1] == 0
    # the same circle on the 0.2" band pixels: centre (1, 1), radius 1.45 px
    w = _circle(1.0, 1.0, 1.45).to_mask(method="exact").to_image((3, 3))
    w[1, 1] = 0.0
    _close(ap["phot_model"][0], np.sum(w * pred.images["total"][0]))
    _close(ap["phot_obs"][0], np.sum(w * obs[0].flux))


def test_broad_line_at_filter_edge(scene):
    """A broad line just past a filter's red edge: the band fluxes project it as the fit does
    (Gaussian width integrated against the transmission), not through its one-bin drawing in the
    spectrum, which misses the band entirely."""
    from spased.spectral.base import ModelComponents
    from spased.spectral.ssp import SSPStars
    from spased.spectral.sfh import DelayedTauSFH
    from spased.spectral.agn import AGNBroadLines
    from spased import priors
    from spased.models import Model, PixelGrid
    _, obs, _ = scene
    zred, fwhm = 0.3, 30000.0                                  # km/s: sigma ~ 4% of the wavelength
    f = obs[1]._filter                                         # sdss_r0
    red_edge = float(np.max(np.asarray(f.wavelength)[np.asarray(f.transmission) > 0]))
    sigma_frac = fwhm / 2.99792458e5 / (2 * np.sqrt(2 * np.log(2)))
    line_obs = red_edge * (1 + sigma_frac)                      # one sigma past the edge
    sm = ModelComponents([SSPStars("smooth", basis="ssp", sfh=DelayedTauSFH()),
                          AGNBroadLines(normalization="absolute", width=fwhm,
                                        lines=[("edge", line_obs / (1 + zred), 1.0)])])
    n = 6

    def predict(log_lhb):
        shared, spatial = sm.scene_configs(
            spatial=["logmass"], free={"logmass": priors.TopHat(mini=6, maxi=12)},
            init={"logmass": np.full(n * n, 9.0), "tage": 3.0, "tau": 1.0, "logzsol": -0.5,
                  "zred": zred, "log_lhbeta_broad": log_lhb})
        model = Model.from_configs(shared, spatial, PixelGrid(n, n, 0.1), components=sm,
                                   verbose=False)
        theta = np.asarray(model.theta)
        return model, theta, model.predict_scene(theta, obs, sm, component_breakdown=True)

    # the toy SSP table has an arbitrary scale: make the line's in-band wing ~ the r-band continuum
    _, _, unit = predict(0.0)
    in_band = unit.fine_images["agn_broad"][1].sum()
    assert in_band > 0                                          # the wing inside the band counts
    model, theta, pred = predict(float(np.log10(unit.fine_images["stellar"][1].sum() / in_band)))
    fine, _ = model.predict_model_grid(theta, obs, sps=sm)
    for b in range(len(obs)):
        _close(pred.fine_images["total"][b], fine[b])          # = the likelihood's photometry
    line_r = pred.fine_images["agn_broad"][1].sum()
    np.testing.assert_allclose(line_r, pred.fine_images["stellar"][1].sum(), rtol=1e-3)
    binned_r = model._spectrum_photometry(pred.spectra["agn_broad"].sum(axis=0), pred.zred)[1]
    assert binned_r < 0.1 * line_r                             # the one-bin drawing misses it


def test_breakdown_and_dustfree(scene):
    """Without the breakdown only totals are kept (and agree); the dust-free spectra equal an
    ordinary prediction with the dust optical depth set to zero."""
    model, obs, sm = scene
    theta = np.asarray(model.theta)
    full = model.predict_scene(theta, obs, sm, component_breakdown=True, include_dustfree=True)
    lean = model.predict_scene(theta, obs, sm, component_breakdown=False)
    assert lean.components == [] and set(lean.spectra) == {"total"}
    assert set(full.spectra_dustfree) == set(full.spectra)
    a, b = full.pixel_sed((2, 3)), lean.pixel_sed((2, 3))
    _close(b["total"], a["total"])
    _close(b["phot"], a["phot"])
    no_dust = theta.copy()
    no_dust[model.theta_index["dust2"]] = 0.0
    ref = model.predict_scene(no_dust, obs, sm, component_breakdown=True).pixel_sed((2, 3))
    _close(a["dustfree"]["total"], ref["total"])
    _close(a["dustfree"]["total"], sum(a["dustfree"][c] for c in full.components))
    for c in full.components:
        _close(a["dustfree"][c], ref[c])
        assert np.all(a["dustfree"][c] >= a[c] * (1 - 1e-5))
    lean_df = model.predict_scene(theta, obs, sm, component_breakdown=False, include_dustfree=True)
    _close(lean_df.pixel_sed((2, 3))["dustfree"]["total"], ref["total"])



@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("breakdown,dustfree", [(True, True), (False, False)])
def test_predict_scenes_matches_predict_scene(scene, batch_size, breakdown, dustfree):
    """The compiled, batched predictions equal predict_scene state by state (3 states: with
    batch_size 2 the last batch is padded), and leave the model's parameter state alone."""
    model, obs, sm = scene
    theta = np.asarray(model.theta)
    thetas = np.stack([theta, theta.copy(), theta.copy()])
    thetas[1, model.theta_index["dust2"]] *= 1.5
    thetas[2, model.theta_index["logmass"]] -= 0.3
    keep = theta.copy()
    preds = model.predict_scenes(thetas, obs, sm, component_breakdown=breakdown,
                                 include_dustfree=dustfree, batch_size=batch_size)
    np.testing.assert_array_equal(np.asarray(model.theta), keep)
    assert len(preds) == 3
    for t, got in zip(thetas, preds):
        ref = model.predict_scene(t, obs, sm, component_breakdown=breakdown,
                                  include_dustfree=dustfree)
        np.testing.assert_array_equal(got.theta, ref.theta)
        assert got.zred == pytest.approx(ref.zred)
        np.testing.assert_allclose(got.wavelength, ref.wavelength)
        assert got.components == ref.components and got.component_types == ref.component_types
        assert list(got.spectra) == list(ref.spectra)
        assert list(got.fine_images) == list(ref.fine_images)
        for key in ref.spectra:
            _close(got.spectra[key], ref.spectra[key])
        for key in ref.fine_images:
            _close(got.fine_images[key], ref.fine_images[key])
            for a, b in zip(got.images[key], ref.images[key]):
                _close(a, b)
        if dustfree:
            assert set(got.spectra_dustfree) == set(ref.spectra_dustfree)
            for key in ref.spectra_dustfree:
                _close(got.spectra_dustfree[key], ref.spectra_dustfree[key])
        else:
            assert got.spectra_dustfree is None
        _close(got.pixel_sed((2, 3))["phot"], ref.pixel_sed((2, 3))["phot"])

def test_summarize_seds(scene):
    """Draws give the model photometry spread; the observed phot_unc is carried unchanged; SEDs of
    different apertures are refused."""
    from spased.models import summarize_seds
    model, obs, sm = scene
    theta = np.asarray(model.theta)
    preds = []
    for shift in (0.0, 0.05, 0.1):
        th = theta.copy()
        th[model.theta_index["dust2"]] += shift
        preds.append(model.predict_scene(th, obs, sm))
    seds = [p.aperture_sed(_circle(2.0, 2.0, 2.5)) for p in preds]
    out = summarize_seds(seds, weights=[1.0, 2.0, 1.0])
    values = np.stack([s["phot_model"] for s in seds])
    np.testing.assert_array_equal(out["phot_unc"], seds[0]["phot_unc"])
    np.testing.assert_array_equal(out["phot_obs"], seds[0]["phot_obs"])
    _close(out["phot_model_p50"], values[1])                 # the heaviest draw is the median
    assert np.all(out["phot_model_p16"] <= out["phot_model_p50"])
    assert np.all(out["phot_model_p50"] <= out["phot_model_p84"])
    mean = (values[0] + 2 * values[1] + values[2]) / 4
    _close(out["phot_model_std"], np.sqrt(((values - mean) ** 2 * [[1], [2], [1]]).sum(0) / 4))
    assert np.all(out["phot_model_std"] > 0) and out["n_draws"] == 3
    assert "phot_intrinsic_p50" in out
    sigma = np.hypot(seds[0]["phot_unc"], out["phot_model_std"])
    _close(out["phot_sigma"], sigma)
    _close(out["chi"], (seds[0]["phot_obs"] - values[1]) / sigma)
    _close(out["chi_obs"], (seds[0]["phot_obs"] - values[1]) / seds[0]["phot_unc"])
    assert np.all(np.abs(out["chi"]) <= np.abs(out["chi_obs"]))
    assert "chi" not in summarize_seds([preds[0].pixel_sed((1, 1))])   # no observed photometry
    with pytest.raises(ValueError, match="phot_obs"):
        summarize_seds([seds[0], preds[1].aperture_sed(_circle(2.0, 2.0, 1.5))])


def test_plots_run(scene):
    import matplotlib
    matplotlib.use("Agg")
    from spased.plotting.sed import plot_sed, plot_sed_breakdown
    model, obs, sm = scene
    theta = np.asarray(model.theta)
    seds = []
    for shift in (0.0, 0.05):
        th = theta.copy()
        th[model.theta_index["dust2"]] += shift
        seds.append(model.predict_scene(th, obs, sm, component_breakdown=True, include_dustfree=True)
                    .aperture_sed(_circle(2.0, 2.0, 2.5)))
    import matplotlib.pyplot as plt
    from spased.plotting.reports import plot_observed_sed, plot_sed_fit
    ax, rax = plot_sed(seds[0])
    assert rax is not None
    ax, rax = plot_sed(seds[0], photometry=("obs", "intrinsic"))   # no model photometry: no residuals
    assert rax is None
    ax, rax = plot_sed(seds[0], show_residuals=False)
    assert rax is None and len(ax.figure.axes) == 2                # SED and bandpasses
    ax, rax = plot_sed(seds[0], show_bandpasses=False)
    assert rax is not None and len(ax.figure.axes) == 2            # SED and residuals
    ax, rax = plot_sed_breakdown(samples=seds, show_component_phot=True, N_samples=1)
    assert rax is not None
    ax, rax = plot_sed_breakdown(model.predict_scene(theta, obs, sm, component_breakdown=True)
                                 .pixel_sed((1, 1)),
                                 rest_frame=False, xscale="log", show_lines=True)
    assert rax is None
    with pytest.raises(ValueError, match="dust-free"):
        plot_sed(model.predict_scene(theta, obs, sm).pixel_sed((1, 1)), show_dustfree=True)
    s = seds[0]
    plot_observed_sed(s["filter_wavelength"], s["phot_obs"], s["phot_unc"], s["filters"],
                      s["filter_names"], zred=s["zred"])
    plot_sed_fit(s["filter_wavelength"], s["filters"], s["filter_names"], s["phot_obs"],
                 s["phot_unc"], spectrum_wave=s["wavelength"],
                 spectrum_q=np.stack([d["total"] for d in (seds[0], seds[0], seds[1])]),
                 phot_q=np.stack([d["phot_model"] for d in (seds[0], seds[0], seds[1])]))
    fig = plt.figure()                                 # your own axes, not sharing x
    gs = fig.add_gridspec(3, 1, height_ratios=[0.13, 0.70, 0.17], hspace=0)
    sax, ax, rax = (fig.add_subplot(gs[i]) for i in range(3))
    plot_sed_breakdown(seds[0], ax=ax, residual_ax=rax, bandpass_ax=sax)
    assert sax.get_xlim() == ax.get_xlim() == rax.get_xlim()
    ax, rax = plot_sed(seds[0], ax=plt.figure().add_subplot())   # SED panel only
    assert rax is None
    with pytest.raises(ValueError, match="pass ax"):
        plot_sed(seds[0], residual_ax=sax)
    plt.close("all")


def test_observation_set_is_prepared(scene):
    """An ObservationSet is accepted and prepared on the model's grid."""
    from spased.observation import ObservationSet
    model, obs, sm = scene
    oset = ObservationSet()
    for o in obs:
        oset.add_band(name=o.filter_name, image=np.asarray(o.flux), uncertainty=np.asarray(o.uncertainty),
                      psf=PSF, filter=o._filter,
                      pixel_scale=o.pixel_scale, psf_supersampling=1, flux_unit="maggies")
    theta = np.asarray(model.theta)
    a = model.predict_scene(theta, oset, sm).aperture_sed(_circle(2.5, 2.5, 2.9))
    b = model.predict_scene(theta, obs, sm).aperture_sed(_circle(2.5, 2.5, 2.9))
    _close(a["phot_model"], b["phot_model"])
    _close(a["phot_obs"], b["phot_obs"])


def test_observation_set_orders_bands(scene, tmp_path):
    """Bands added in any order are kept by effective wavelength: the set, its prepared observations,
    the SEDs (filters with their photometry) and an HDF5 round trip; units stay with their band."""
    h5py = pytest.importorskip("h5py")
    from spased.observation import ObservationSet
    model, obs, sm = scene
    oset = ObservationSet()
    for o in list(obs)[::-1]:                                   # i, r, g
        unit = "nanomaggies" if o.filter_name == BANDS[0] else "maggies"
        scale = 1e9 if unit == "nanomaggies" else 1.0
        oset.add_band(name=o.filter_name, image=scale * np.asarray(o.flux),
                      uncertainty=scale * np.asarray(o.uncertainty), psf=PSF, filter=o._filter,
                      pixel_scale=o.pixel_scale, psf_supersampling=1, flux_unit=unit)
    assert oset.names == list(BANDS)
    assert np.all(np.diff([b["filter"].wave_effective for b in oset.bands]) > 0)
    assert [o.filter_name for o in oset.prepare(model.pixel_grid)] == list(BANDS)
    theta = np.asarray(model.theta)
    a = model.predict_scene(theta, oset, sm).aperture_sed(_circle(2.0, 2.0, 2.5))
    b = model.predict_scene(theta, obs, sm).aperture_sed(_circle(2.0, 2.0, 2.5))
    assert a["filter_names"] == list(BANDS)
    for key in ("phot_obs", "phot_unc", "phot_model", "phot_intrinsic"):
        _close(a[key], b[key])
    with h5py.File(tmp_path / "obs.h5", "w") as f:
        oset.to_hdf5(f.create_group("obs"))
    with h5py.File(tmp_path / "obs.h5", "r") as f:
        back = ObservationSet.from_hdf5(f["obs"])
    assert back.names == list(BANDS)
    assert back.band(BANDS[0])["flux_unit"] == "nanomaggies"
    assert back.band(BANDS[1])["flux_unit"] == "maggies"
    assert back.fingerprint() == oset.fingerprint()
