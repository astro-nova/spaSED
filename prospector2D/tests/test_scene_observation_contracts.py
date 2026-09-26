"""Integration contracts for scene preparation without emulator weights."""

import numpy as np
import pytest
from scipy.integrate import quad

jax = pytest.importorskip("jax")
jnp = jax.numpy

from sedpy.observate import Filter

from prospect.models import priors
from prospect.models.jax_scene_model import (
    JaxSceneModel, _H0, _Om0, _c_km_s, _luminosity_distance_mpc,
    _project_image, jax_predict,
)
from prospect.models.pixel_grid import PixelGrid
from prospect.observation.image_observation import ImageObservation


def _filter(name, center, width=900.0):
    wave = np.linspace(center - width, center + width, 9)
    transmission = np.maximum(0.0, 1.0 - np.abs(wave - center) / width)
    return Filter(kname=name, wavelength=wave, transmission=transmission)


class _TinySPS:
    def __init__(self, wavelengths=None):
        self.wavelengths = np.asarray(
            wavelengths if wavelengths is not None
            else np.linspace(3000.0, 9000.0, 61))

    def build_theta_batch(self, params):
        return jnp.asarray(params["logmass"]).reshape(-1, 1)

    def log_spectrum_batch(self, theta_batch):
        # A non-flat known spectrum makes the band ratio redshift-sensitive.
        scaled_wave = jnp.asarray(self.wavelengths) / 5000.0
        shape = jnp.log(0.5 + scaled_wave**2)
        return jnp.broadcast_to(shape, (theta_batch.shape[0], shape.size))


def _model(shape=(1, 1), scale=0.2, free_zred=True):
    grid = PixelGrid(shape[1], shape[0], scale)
    shared = {"zred": {
        "N": 1, "init": 0.2, "isfree": free_zred,
        "prior": priors.Uniform(mini=0.0, maxi=2.0),
    }}
    spatial = {"logmass": {
        "N": 1, "init": 0.0, "isfree": True,
        "prior": priors.Normal(mean=0.0, sigma=2.0),
    }}
    return JaxSceneModel(shared, spatial, grid, verbose=False)


def _observation(shape, filt, pixel_scale=0.2, model_scale=0.2,
                 psf=None, **kwargs):
    return ImageObservation(
        flux=np.zeros(shape), uncertainty=np.ones(shape),
        mask=np.zeros(shape, dtype=bool), filter_name=filt,
        psf=np.ones((1, 1)) if psf is None else psf,
        pixel_scale=pixel_scale, model_pixel_scale=model_scale, **kwargs)


def _numpy_filter_average(rest_wave, spectrum, filt, zred):
    observed_wave = rest_wave * (1.0 + zred)
    transmission = np.interp(observed_wave, filt.wavelength,
                             filt.transmission, left=0.0, right=0.0)
    dlambda = np.empty_like(observed_wave)
    differences = np.diff(observed_wave)
    dlambda[0] = differences[0] / 2
    dlambda[-1] = differences[-1] / 2
    dlambda[1:-1] = (differences[:-1] + differences[1:]) / 2
    weights = transmission * dlambda / observed_wave
    return np.sum(spectrum * weights) / np.sum(weights)


@pytest.mark.parametrize("zred", [0.1, 0.8])
def test_free_redshift_band_ratio_and_gradient(zred):
    sps = _TinySPS()
    filters = (_filter("blue-test", 5200.0, 1200.0),
               _filter("red-test", 7200.0, 1200.0))
    observations = [_observation((1, 1), filt) for filt in filters]
    model = _model()
    theta = model.theta.copy()
    theta[model.theta_index["zred"]] = zred
    predictions, _ = model.predict(theta, observations, sps)
    actual_ratio = predictions[0][0, 0] / predictions[1][0, 0]

    spectrum = 0.5 + (sps.wavelengths / 5000.0)**2
    expected_ratio = (_numpy_filter_average(sps.wavelengths, spectrum,
                                             filters[0], zred)
                      / _numpy_filter_average(sps.wavelengths, spectrum,
                                              filters[1], zred))
    assert float(actual_ratio) == pytest.approx(expected_ratio, rel=3e-5)

    def ratio_at(z):
        varied = jnp.asarray(theta).at[model.theta_index["zred"]].set(z)
        images = jax_predict(
            varied, sps, model._obs_data_cache,
            model._shared_param_names, model._spatial_param_names,
            model.theta_index, model.config_dict,
            model.pixel_grid.n_y, model.pixel_grid.n_x,
            model._combined_filter_matrix)
        return images[0][0, 0] / images[1][0, 0]

    gradient = jax.grad(ratio_at)(jnp.asarray(zred))
    assert np.isfinite(gradient)
    assert abs(float(gradient)) > 1e-6


def test_grid_mismatch_rejected_and_rectangular_identity_recognized():
    sps = _TinySPS()
    model = _model((2, 3))
    bad = _observation((2, 3), _filter("bad-grid", 5000.0),
                       model_scale=0.21)
    with pytest.raises(ValueError, match="model_pixel_scale"):
        model.prepare_obs([bad], sps)

    good = _observation((2, 3), _filter("rectangular", 5000.0))
    model.prepare_obs([good], sps)
    prepared = model._obs_data_cache[0]
    assert prepared["rebin_wy"] is None
    assert prepared["rebin_wx"] is None
    assert prepared["block_shape"] is None


def test_explicit_centered_crop_preserves_delta_response():
    sps = _TinySPS()
    model = _model((5, 5))
    obs = _observation((3, 3), _filter("crop", 5000.0),
                       allow_partial_overlap=True)
    model.prepare_obs([obs], sps)
    image = jnp.zeros((5, 5)).at[2, 2].set(1.0)
    projected = np.asarray(_project_image(image, model._obs_data_cache[0]))
    expected = np.zeros((3, 3))
    expected[1, 1] = 1.0
    np.testing.assert_allclose(projected, expected, atol=1e-7)


def test_integer_geometry_uses_fast_block_sum():
    sps = _TinySPS()
    model = _model((4, 6), scale=0.1)
    obs = _observation((2, 3), _filter("block", 5000.0),
                       pixel_scale=0.2, model_scale=0.1)
    model.prepare_obs([obs], sps)
    prepared = model._obs_data_cache[0]
    assert prepared["block_shape"] == (2, 2, 3, 2)
    image = jnp.arange(24.0).reshape(4, 6)
    actual = np.asarray(_project_image(image, prepared))
    expected = np.asarray(image).reshape(2, 2, 3, 2).sum(axis=(1, 3))
    np.testing.assert_allclose(actual, expected, atol=2e-6)


def test_content_cache_invalidates_for_psf_filter_and_sps_mutation():
    sps = _TinySPS()
    model = _model((3, 3))
    psf = np.asarray([[0.0, 0.25, 0.0],
                      [0.25, 0.0, 0.25],
                      [0.0, 0.25, 0.0]])
    obs = _observation((3, 3), _filter("cache", 5200.0), psf=psf)
    model.prepare_obs([obs], sps)
    keys = [model._obs_cache_key]

    obs.psf[:] = np.roll(np.asarray(obs.psf), 1, axis=0)
    model.prepare_obs([obs], sps)
    keys.append(model._obs_cache_key)
    obs._filter.transmission[3] *= 0.8
    model.prepare_obs([obs], sps)
    keys.append(model._obs_cache_key)
    sps.wavelengths = np.linspace(3100.0, 8900.0, 59)
    model.prepare_obs([obs], sps)
    keys.append(model._obs_cache_key)
    assert len(set(keys)) == 4


@pytest.mark.parametrize("zred", [0.01, 0.1, 1.0, 2.0])
def test_luminosity_distance_matches_adaptive_quadrature(zred):
    integral = quad(
        lambda z: 1.0 / np.sqrt(_Om0 * (1.0 + z) ** 3 + 1.0 - _Om0),
        0.0, zred, epsabs=1e-13, epsrel=1e-13)[0]
    expected = (1.0 + zred) * (_c_km_s / _H0) * integral
    actual = float(_luminosity_distance_mpc(jnp.asarray(zred)))
    assert actual == pytest.approx(expected, rel=3e-6)


def _varied_logmass(model, seed=0):
    theta = model.theta.copy()
    n = theta[model.theta_index["logmass"]].size
    theta[model.theta_index["logmass"]] = (
        np.random.default_rng(seed).normal(0.0, 0.3, n))
    return theta


def test_pixel_sed_matches_forward_model_photometry():
    sps = _TinySPS()
    model = _model((3, 4), free_zred=False)
    theta = _varied_logmass(model)
    filters = (_filter("pix-blue", 5200.0, 1200.0),
               _filter("pix-red", 7200.0, 1200.0))
    observations = [_observation((3, 4), filt) for filt in filters]

    sed = model.pixel_sed(theta, observations, sps, (1, 2))
    grid, _ = model.predict_model_grid(theta, observations, sps)
    np.testing.assert_allclose(sed["phot"],
                               [float(g[1, 2]) for g in grid], rtol=1e-6)
    np.testing.assert_allclose(sed["wavelength"], sps.wavelengths * 1.2)
    for filt, phot in zip(filters, sed["phot"]):
        expected = _numpy_filter_average(sps.wavelengths, sed["spectrum"],
                                         filt, 0.2)
        assert phot == pytest.approx(expected, rel=1e-4)

    other = model.pixel_sed(theta, observations, sps, (0, 0))
    logmass = theta[model.theta_index["logmass"]]
    np.testing.assert_allclose(sed["spectrum"] / other["spectrum"],
                               10 ** (logmass[1 * 4 + 2] - logmass[0]),
                               rtol=1e-4)
    with pytest.raises(IndexError):
        model.pixel_sed(theta, observations, sps, (3, 0))


def test_aperture_sed_sums_psf_convolved_model_like_data():
    sps = _TinySPS()
    model = _model((9, 9), scale=0.2, free_zred=False)
    theta = _varied_logmass(model, seed=1)
    yy, xx = np.mgrid[-2:3, -2:3]
    psf = np.exp(-0.5 * (yy**2 + xx**2))
    filters = (_filter("ap-blue", 5200.0, 1200.0),
               _filter("ap-red", 7200.0, 1200.0))
    observations = [
        _observation((9, 9), filters[0], psf=psf),
        _observation((3, 3), filters[1], pixel_scale=0.6, model_scale=0.2),
    ]
    predictions, _ = model.predict(theta, observations, sps)
    for obs, pred in zip(observations, predictions):
        obs.flux = np.asarray(pred, dtype=float)
    observations[0].mask[4, 5] = False       # internal convention: False = bad

    sed = model.aperture_sed(theta, observations, sps, (4, 4), radius=0.5)

    # Noiseless data equal the PSF-convolved model over the same pixels.
    np.testing.assert_allclose(sed["phot_obs"], sed["phot_model"], rtol=1e-6)
    # The broad PSF (plus the masked pixel) loses flux relative to no PSF.
    assert sed["phot_model"][0] < 0.95 * sed["phot_intrinsic"][0]
    assert sed["masked_fraction"][0] > 0
    assert sed["masked_fraction"][1] == 0
    assert np.all(sed["phot_unc"] > 0)
    assert sed["band_spectra"].shape == (2, sps.wavelengths.size)
    for b, filt in enumerate(filters):
        # Each band's PSF-weighted spectrum projects to its model flux ...
        projected = _numpy_filter_average(sps.wavelengths,
                                          sed["band_spectra"][b], filt, 0.2)
        assert sed["phot_model"][b] == pytest.approx(projected, rel=1e-4)
        # ... and the no-PSF spectrum to the intrinsic flux.
        projected = _numpy_filter_average(sps.wavelengths,
                                          sed["spectrum_intrinsic"], filt, 0.2)
        assert sed["phot_intrinsic"][b] == pytest.approx(projected, rel=1e-4)

    with pytest.warns(UserWarning, match="beyond"):
        model.aperture_sed(theta, observations, sps, (4, 4), radius=1.0)


class _SpectrumComponents:
    """Stand-in for ProspectorAlphaComponents returning _TinySPS's spectrum."""

    def __init__(self, sps):
        self.wavelengths = np.asarray(sps.wavelengths)
        self.total = 0.5 + (self.wavelengths / 5000.0) ** 2

    def components(self, params, zred, nebular=True, age_ranges=None,
                   age_bins=True):
        half = 0.5 * self.total
        out = {"total": self.total, "agn": 0 * half, "dust_emission": half,
               "attenuated": half, "intrinsic": self.total,
               "dust_absorbed": half, "nebular": 0 * half}
        if age_bins:
            out.update(age_bins=np.array([0.25 * half, 0.75 * half]),
                       agebins=np.array([[0.0, 8.0], [8.0, 9.0]]),
                       mass=np.array([0.25, 0.75]))
        return out


def test_component_sed_aperture_matches_emulator_normalization():
    sps = _TinySPS()
    model = _model((9, 9), scale=0.2, free_zred=False)
    theta = _varied_logmass(model, seed=2)
    observations = [_observation((9, 9), _filter("comp", 6000.0, 1500.0))]
    components = _SpectrumComponents(sps)

    age_ranges = [(0.0, 1e8), (1e8, 1e9)]
    comp = model.component_sed(theta, components, (4, 4), radius=0.5,
                               sps=sps, age_ranges=age_ranges)
    aperture = model.aperture_sed(theta, observations, sps, (4, 4), 0.5)
    np.testing.assert_allclose(comp["total"], aperture["spectrum_intrinsic"],
                               rtol=1e-4)
    finite = [v for v in comp["emulator_mismatch"].values() if np.isfinite(v)]
    assert finite and max(finite) < 1e-4
    np.testing.assert_allclose(comp["age_bins"].sum(axis=0),
                               comp["attenuated"], rtol=1e-6)

    single = model.component_sed(theta, components, (4, 4),
                                 age_ranges=age_ranges)
    k = 4 * 9 + 4
    assert single["n_pixels"] == 1
    np.testing.assert_allclose(
        single["sfh_mass"],
        10 ** theta[model.theta_index["logmass"]][k] * np.array([0.25, 0.75]),
        rtol=1e-6)
    no_age = model.component_sed(theta, components, (4, 4))
    assert not {"age_bins", "agebins", "sfh_mass"} & set(no_age)
    with pytest.raises(ValueError, match="max_pixels"):
        model.component_sed(theta, components, (4, 4), radius=0.5,
                            max_pixels=2)


def _toy_spectral_model():
    from prospect.spectral import (SpectralModel, Emitter, Parameter,
                                   ChannelInfo, LN10)
    from prospect.spectral.base import Output

    class _ToyStars(Emitter):
        def __init__(self):
            super().__init__(name="stars")
            self.channels = {"stars": ChannelInfo("continuum", True)}
            self.parameters = [Parameter("logmass", None),
                               Parameter("zred", 0.0, shared=True)]

        def wavelength_grid(self):
            return np.linspace(3000.0, 9000.0, 61)

        def __call__(self, p, q, ctx, xp):
            shape = xp.log(0.5 + (xp.asarray(ctx.wave) / 5000.0) ** 2)
            ln = (p["logmass"] * LN10 - 30.0)[:, None] + shape[None, :]
            return Output(continuum={"stars": ln})

    class _ToyLine(Emitter):
        def __init__(self):
            super().__init__(name="line")
            self.channels = {"line": ChannelInfo("lines", True)}
            self.parameters = [Parameter("logmass", None)]

        def line_wavelengths(self, channel):
            return np.array([5000.0])

        def __call__(self, p, q, ctx, xp):
            return Output(lines={"line": (10 ** p["logmass"])[:, None]})

    return SpectralModel([_ToyStars(), _ToyLine()], backend="jax")


def test_component_sed_spectral_model_sums_to_aperture_sed():
    sm = _toy_spectral_model()
    model = _model((9, 9), scale=0.2, free_zred=False)
    theta = _varied_logmass(model, seed=3)
    observations = [_observation((9, 9), _filter("comp-sm", 6000.0, 1500.0))]

    comp = model.component_sed(theta, sm, (4, 4), radius=0.5,
                               observations=observations)
    aperture = model.aperture_sed(theta, observations, sm, (4, 4), 0.5)
    assert comp["components"] == ["stars", "line"]
    assert comp["component_types"] == {"stars": "_ToyStars",
                                       "line": "_ToyLine"}
    assert np.max(comp["line"]) > 0
    np.testing.assert_allclose(comp["stars"] + comp["line"], comp["total"],
                               rtol=1e-5)
    np.testing.assert_allclose(comp["total"], aperture["spectrum_intrinsic"],
                               rtol=1e-4)
    np.testing.assert_allclose(comp["phot"], aperture["phot_model"],
                               rtol=1e-4)
    np.testing.assert_allclose(
        comp["component_phot"]["stars"] + comp["component_phot"]["line"],
        comp["component_phot"]["total"], rtol=1e-4)
    assert comp["band_components"]["line"].shape == (1, comp["line"].size)

    single = model.component_sed(theta, sm, (4, 4))
    assert single["n_pixels"] == 1 and "phot" not in single
    with pytest.raises(ValueError, match="age_model"):
        model.component_sed(theta, sm, (4, 4), age_ranges=[(0.0, 1e8)])
    with pytest.raises(ValueError, match="sps="):
        model.component_sed(theta, sm, (4, 4), sps=sm)


def test_plot_components_selects_by_name_or_class():
    from prospect.plotting.sed import _component_styles

    sed = {"components": ["stars", "line", "agn_disk"],
           "component_types": {"stars": "SpeculatorContinuum",
                               "line": "NebularLines",
                               "agn_disk": "AGNDisk"}}

    def keys(components, colors=None):
        return [s[0] for s in _component_styles(sed, components, colors)]

    assert keys(None) == ["total", "stars", "line", "agn_disk"]
    assert keys(["AGNDisk", "stars"]) == ["total", "stars", "agn_disk"]
    assert keys("NebularLines") == ["total", "line"]
    assert keys([]) == ["total"]
    styles = _component_styles(sed, ["AGNDisk"], {"AGNDisk": "magenta"})
    assert styles[1][1] == "magenta" and styles[1][4] == "AGNDisk"
    with pytest.raises(ValueError, match="available"):
        keys(["DustEmission"])
    AGNDisk = type("AGNDisk", (), {})
    assert keys(AGNDisk) == ["total", "agn_disk"]
    legacy = {"attenuated": np.ones(3)}
    assert [s[0] for s in _component_styles(
        legacy, ["agn", "attenuated"], None)] == ["total", "attenuated", "agn"]
