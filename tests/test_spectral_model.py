"""Tests for the modular spectral model (spased.spectral).

None of these need trained emulators or FSPS; FSPS cross-checks live in
``test_spectral_fsps.py`` and are skipped when python-fsps is missing.
"""

import os
import pickle

import numpy as np
import pytest

from spased.spectral import (SpectralModel, Emitter, Stage, Derived, Parameter,
                             ChannelInfo, NebularLines, AGNDisk, AGNLines,
                             DustAttenuation, IGMAbsorption, SpeculatorContinuum,
                             ContinuitySFH, EmulatorInput, pixel_param, LN10,
                             continuity_ln_sfrs, zred_to_agebins, window_sfrs,
                             curve_tau, madau95_tau, LN_MAGGIES_10PC_OFFSET)
from spased.spectral.base import Output

try:
    import jax
    import jax.numpy as jnp
    HAS_JAX = True
except ImportError:
    HAS_JAX = False

needs_jax = pytest.mark.skipif(not HAS_JAX, reason="JAX not installed")
_trapz = getattr(np, "trapezoid", None) or np.trapz      # NumPy < 2 has only trapz


class PowerLawStars(Emitter):
    """Analytic stand-in for a stellar emulator (pre-attenuated continuum)."""

    channels = {"stellar": ChannelInfo("continuum", True)}

    def __init__(self):
        super().__init__(name="stellar")
        self.parameters = [Parameter("logmass", None),
                           Parameter("logzsol", 0.0),
                           Parameter("log_sfr", 0.0),
                           Parameter("zred", 0.0, shared=True)]
        self.provides = ["sfr_young", "logzsol", "mass_formed", "ln_L5500_intrinsic"]

    def wavelength_grid(self):
        return np.logspace(3.0, 5.0, 400)

    def __call__(self, p, q, ctx, xp):
        lnx = xp.log(xp.asarray(ctx.wave) / 5500.0)
        ln = (p["logmass"] * LN10 - 35.0)[:, None] + 1.5 * lnx[None, :]
        sfr = 10**p["log_sfr"]
        return Output(continuum={"stellar": ln},
                      quantities={"sfr_young": xp.stack([sfr, sfr], axis=1),
                                  "logzsol": p["logzsol"],
                                  "mass_formed": 10**p["logmass"],
                                  "ln_L5500_intrinsic": p["logmass"] * LN10 - 35.0})


def full_model(**kw):
    return SpectralModel([PowerLawStars(), NebularLines(), AGNDisk(), AGNLines(),
                          DustAttenuation("kc13")], **kw)


PARAMS = dict(logmass=np.array([9.0, 9.5, 10.0]), logzsol=-0.3, log_sfr=np.array([0.0, 0.5, -1.0]),
              gas_logz=-0.3, gas_logu=-2.5, dust2=np.array([0.0, 0.3, 1.0]),
              log_lagn_5500=np.array([6.0, 8.0, 9.0]), log_lhbeta_agn=5.0, zred=0.5)


# ----------------------------------------------------------------------------
# core mechanics
# ----------------------------------------------------------------------------

def test_pixel_param_shapes():
    spec = Parameter("x", 0.0, n=3)
    assert pixel_param({"x": 1.0}, spec, 4, np).shape == (4, 3)
    assert pixel_param({"x": np.arange(3.)}, spec, 4, np).shape == (4, 3)
    v = pixel_param({"x": np.arange(12.)}, spec, 4, np)
    assert v.shape == (4, 3) and v[1, 0] == 3
    with pytest.raises(ValueError):
        pixel_param({"x": np.arange(5.)}, spec, 4, np)
    s = Parameter("z", 0.0, shared=True)
    assert pixel_param({"z": [0.3]}, s, 4, np).shape == ()
    with pytest.raises(KeyError):
        pixel_param({}, Parameter("req", None), 4, np)


def test_resolution_and_describe():
    sm = full_model()
    src = sm._sources
    assert src[("nebular_lines", "sfr_young")] == ("component", "stellar")
    assert src[("nebular_lines", "logzsol")] == ("component", "stellar")
    text = sm.describe()
    assert "requires sfr_young <- stellar" in text
    assert "neb_young: diffuse + birth" in text
    # topological order: providers before consumers, stages last
    names = [c.name for c in sm._order]
    assert names.index("stellar") < names.index("nebular_lines") < names.index("dust")


def test_missing_quantity_raises():
    with pytest.raises(ValueError, match="requires quantity 'sfr_young'"):
        SpectralModel([AGNDisk(), NebularLines()], wave=np.logspace(3, 5, 50),
                      ties={"logzsol": "param:logzsol"})


def test_ties_param_and_callable():
    wave = np.logspace(3, 5, 50)
    sm = SpectralModel([AGNDisk(), NebularLines()], wave=wave,
                       ties={"sfr_young": "param:log_sfr_young_lin",
                             "logzsol": lambda p, xp: p["gas_logz"]})
    assert "log_sfr_young_lin" in sm.parameters
    out = sm.evaluate(dict(log_sfr_young_lin=2.0, gas_logz=0.0), n_pix=2)
    sm1 = SpectralModel([AGNDisk(), NebularLines()], wave=wave,
                        ties={"sfr_young": "param:s", "logzsol": "param:z"})
    out1 = sm1.evaluate(dict(s=1.0, z=0.0, gas_logz=0.0), n_pix=2)
    np.testing.assert_allclose(out.line_lum, 2.0 * out1.line_lum, rtol=1e-10)


def test_param_quantity_unties_sfr():
    from spased.spectral import param_quantity
    sm = SpectralModel([PowerLawStars(), NebularLines(),
                        param_quantity("sfr_young", "log_sfr_young", log=True)],
                       ties={"sfr_young": "from:log_sfr_young"})
    assert sm._sources[("nebular_lines", "sfr_young")] == ("component", "log_sfr_young")
    a = sm.evaluate(dict(logmass=9.0, log_sfr=5.0, log_sfr_young=0.0), n_pix=1).line_lum
    b = sm.evaluate(dict(logmass=9.0, log_sfr=-5.0, log_sfr_young=1.0), n_pix=1).line_lum
    np.testing.assert_allclose(b, 10 * a, rtol=1e-10)


def test_qualified_tie_only_for_one_consumer():
    sm = SpectralModel([PowerLawStars(), NebularLines()],
                       ties={"nebular_lines.logzsol": "param:logzsol_neb"})
    assert sm._sources[("nebular_lines", "logzsol")] == ("param", "logzsol_neb")


def test_param_ties_gas_logz_follows_logzsol():
    z = np.array([-1.2, -0.4, 0.1])
    tied = SpectralModel([PowerLawStars(), NebularLines()], param_ties={"gas_logz": "logzsol"})
    free = SpectralModel([PowerLawStars(), NebularLines()])
    assert "gas_logz" not in tied.parameters and "gas_logz" in tied.tied_parameters
    assert any(l.split() == ["gas_logz", "<-", "logzsol", ":", "nebular_lines"]
               for l in tied.describe().splitlines())
    p = dict(logmass=9.0, log_sfr=0.0, logzsol=z)
    np.testing.assert_allclose(tied.evaluate(p, n_pix=3).line_lum,
                               free.evaluate(dict(p, gas_logz=z), n_pix=3).line_lum, rtol=1e-12)
    # a callable tie, e.g. an offset
    off = SpectralModel([PowerLawStars(), NebularLines()],
                        param_ties={"gas_logz": lambda p, xp: p["logzsol"] - 0.3})
    np.testing.assert_allclose(off.evaluate(p, n_pix=3).line_lum,
                               free.evaluate(dict(p, gas_logz=z - 0.3), n_pix=3).line_lum,
                               rtol=1e-12)
    # a tied parameter cannot be set
    with pytest.raises(ValueError, match="tied"):
        tied.evaluate(dict(p, gas_logz=0.0), n_pix=3)
    with pytest.raises(KeyError, match="tied"):
        tied.scene_configs(init={"logmass": 9.0, "gas_logz": 0.0})
    shared, spatial = tied.scene_configs(spatial=["logmass", "logzsol"], init={"logmass": 9.0})
    assert "gas_logz" not in shared and "gas_logz" not in spatial


def test_param_ties_validation():
    comps = lambda: [PowerLawStars(), NebularLines()]
    with pytest.raises(ValueError, match="not a parameter"):
        SpectralModel(comps(), param_ties={"nope": "logzsol"})
    with pytest.raises(ValueError, match="not a parameter"):
        SpectralModel(comps(), param_ties={"gas_logz": "nope"})
    with pytest.raises(ValueError, match="cannot tie"):
        SpectralModel(comps(), param_ties={"zred": "logzsol"})     # shared <- per pixel
    with pytest.raises(ValueError, match="itself"):
        SpectralModel(comps(), param_ties={"gas_logz": "gas_logz"})


@needs_jax
def test_jax_scene_model_rejects_depends_on():
    from spased.models import JaxSceneModel, PixelGrid, priors
    shared = {"zred": {"N": 1, "isfree": True, "init": 0.1,
                       "prior": priors.TopHat(mini=0.0, maxi=1.0)},
              "gas_logz": {"N": 1, "isfree": False, "init": 0.0,
                           "depends_on": lambda logzsol=0.0, **kw: logzsol}}
    spatial = {"logzsol": {"N": 1, "isfree": False, "init": -0.5}}
    with pytest.raises(TypeError, match="param_ties"):
        JaxSceneModel(shared, spatial, PixelGrid(2, 2, 0.1), verbose=False)


def test_line_union_keeps_fsps_list_and_maps_agn_lines():
    sm_n = SpectralModel([PowerLawStars(), NebularLines()])
    sm_a = full_model()
    assert len(sm_n.line_wave) == 166
    assert len(sm_a.line_wave) == 166          # AGN lines land on existing entries
    out = sm_a.evaluate(dict(PARAMS, log_sfr=-10.0), n_pix=3)
    hb = np.argmin(np.abs(out.line_wave - 4862.76))
    np.testing.assert_allclose(out.line_lum[:, hb], 1e5, rtol=1e-6)


def test_components_add_up():
    sm = full_model()
    out = sm.evaluate(PARAMS, n_pix=3, return_channels=True)
    tot = np.exp(out.channels["stellar"]) + np.exp(out.channels["agn"])
    np.testing.assert_allclose(np.exp(out.ln_lnu), tot, rtol=1e-10)
    lines = (out.channels["neb_young"] @ sm._line_maps["neb_young"]
             + out.channels["neb_old"] @ sm._line_maps["neb_old"]
             + out.channels["agn_lines"] @ sm._line_maps["agn_lines"])
    np.testing.assert_allclose(out.line_lum, lines, rtol=1e-10)


def test_nebular_scales_with_sfr_and_dust():
    sm = full_model()
    p = dict(PARAMS, log_lhbeta_agn=-30.0, dust2=0.0)
    a = sm.evaluate(dict(p, log_sfr=0.0), n_pix=3).line_lum
    b = sm.evaluate(dict(p, log_sfr=1.0), n_pix=3).line_lum
    np.testing.assert_allclose(b, 10 * a, rtol=1e-8)
    c = sm.evaluate(dict(p, log_sfr=0.0, dust2=0.5), n_pix=3).line_lum
    assert np.all(c <= a * (1 + 1e-12)) and np.any(c < 0.9 * a)


def test_derived_component_sets_params():
    d = Derived(lambda p, q, xp: {"dust2": p["Av"] / 1.086},
                parameters=[Parameter("Av", 0.0)], outputs_params=["dust2"])
    sm = SpectralModel([d, PowerLawStars(), AGNDisk(), DustAttenuation("calzetti")])
    out = sm.evaluate(dict(logmass=9.0, Av=1.086, log_lagn_5500=8.0), n_pix=1,
                      return_channels=True)
    ref = SpectralModel([PowerLawStars(), AGNDisk(), DustAttenuation("calzetti")]).evaluate(
        dict(logmass=9.0, dust2=1.0, log_lagn_5500=8.0), n_pix=1, return_channels=True)
    np.testing.assert_allclose(out.channels["agn"], ref.channels["agn"], rtol=1e-12)


def test_config_template_and_parameter_table():
    sm = full_model()
    cfg = sm.config_template()
    assert cfg["gas_logu"]["init"][0] == -2.0 and not cfg["gas_logu"]["isfree"]
    owners = {r["name"]: r["used_by"] for r in sm.parameter_table()}
    assert "dust" in owners["dust2"]


def test_spectrum_integrates_lines():
    from spased.sources.constants import lightspeed
    sm = SpectralModel([PowerLawStars(), AGNLines()], wave=None)
    p = dict(logmass=-20.0, log_lhbeta_agn=6.0)
    w = np.linspace(4700, 5000, 30001)
    _, lnu = sm.spectrum(p, n_pix=1, wave=w, line_sigma_kms=200.0)
    nu = lightspeed / w
    lhb = _trapz(lnu[0][np.abs(w - 4862.76) < 40], -nu[np.abs(w - 4862.76) < 40])
    np.testing.assert_allclose(lhb, 1e6, rtol=2e-3)


# ----------------------------------------------------------------------------
# physics helpers
# ----------------------------------------------------------------------------

def test_continuity_sfrs_match_prospector_transforms():
    from spased.models.transforms import logsfr_ratios_to_masses
    agebins = np.array([[0, 7.4772], [7.4772, 8.0], [8.0, 9.0], [9.0, 9.5], [9.5, 10.0]])
    r = np.array([[0.3, -0.5, 1.0, 0.2], [0.0, 0.0, 0.0, 0.0]])
    lnsfr = continuity_ln_sfrs(np.array([10.0, 8.5]), r, agebins)
    dt = 10**agebins[:, 1] - 10**agebins[:, 0]
    for i, lm in enumerate([10.0, 8.5]):
        m = logsfr_ratios_to_masses(logmass=lm, logsfr_ratios=r[i], agebins=agebins)
        np.testing.assert_allclose(np.exp(lnsfr[i]), m / dt, rtol=1e-10)


def test_zred_to_agebins_matches_prospector():
    from spased.models.transforms import zred_to_agebins as zta
    base = np.array([[0, 7.4772], [7.4772, 8.0], [8, 8.5], [8.5, 9], [9, 9.5], [9.5, 9.8], [9.8, 10.1]])
    for z in (0.05, 1.0, 3.0):
        np.testing.assert_allclose(zred_to_agebins(z, 7), zta(zred=z, agebins=base), atol=2e-3)


def test_window_sfrs():
    agebins = np.array([[0.0, np.log10(5e6)], [np.log10(5e6), 8.0]])
    ln = np.log(np.array([[2.0, 1.0]]))
    s = window_sfrs(ln, agebins)
    np.testing.assert_allclose(s, [[1.5, 1.0]], rtol=1e-6)


def test_attenuation_curves_match_fake_fsps():
    from spased.sources.fake_fsps import attenuate
    w = np.logspace(3, 5, 200)
    for dt, name in [(0, "power_law"), (2, "calzetti"), (4, "kc13"), (6, "reddy")]:
        ref = -np.log(attenuate(None, w, dust_type=dt, dust_index=-0.4, dust2=0.7))
        ours = curve_tau(name, w, np.array([0.7]), np.array([-0.4]), np)[0]
        np.testing.assert_allclose(ours, ref, atol=1e-10)


def test_igm_matches_fake_fsps():
    from spased.sources.fake_fsps import add_igm
    w = np.linspace(800, 1400, 500)
    ref = add_igm(w, np.ones_like(w), zred=3.0)
    np.testing.assert_allclose(np.exp(-madau95_tau(w, 3.0)), ref, rtol=1e-8, atol=1e-60)


def test_igm_stage_targets_intrinsic_channels():
    sm = SpectralModel([PowerLawStars(), AGNDisk(), IGMAbsorption()])
    out = sm.evaluate(dict(logmass=9.0, log_lagn_5500=9.0, zred=3.0), n_pix=1,
                      return_channels=True)
    ref = sm.evaluate(dict(logmass=9.0, log_lagn_5500=9.0, zred=0.0), n_pix=1,
                      return_channels=True)
    blue = sm.wave < 1200
    assert np.all(out.channels["agn"][0, blue] < ref.channels["agn"][0, blue])
    np.testing.assert_allclose(out.channels["stellar"], ref.channels["stellar"])


def test_agn_disk_normalizations():
    from spased.sources.constants import lightspeed
    sm = SpectralModel([PowerLawStars(), AGNDisk()])
    out = sm.evaluate(dict(logmass=9.0, log_lagn_5500=10.0), n_pix=1, return_channels=True)
    i = np.argmin(np.abs(sm.wave - 5500))
    llam = np.exp(out.channels["agn"][0]) * lightspeed / sm.wave**2
    np.testing.assert_allclose(sm.wave[i] * llam[i], 1e10, rtol=0.03)
    sm2 = SpectralModel([PowerLawStars(), AGNDisk("galaxy_5500")])
    out2 = sm2.evaluate(dict(logmass=9.0, fagn_bbb=0.3), n_pix=1, return_channels=True)
    ratio = np.exp(out2.channels["agn"][0, i] - out2.channels["stellar"][0, i])
    np.testing.assert_allclose(ratio, 0.3, rtol=0.03)


def test_agn_line_modes():
    m_mass = SpectralModel([PowerLawStars(), AGNLines("mass")])
    out = m_mass.evaluate(dict(logmass=9.0, agn_elum=1e-3), n_pix=1)
    hb = np.argmin(np.abs(out.line_wave - 4862.76))
    np.testing.assert_allclose(out.line_lum[0, hb], 1e6, rtol=1e-8)
    m_disk = SpectralModel([PowerLawStars(), AGNDisk(), AGNLines("disk")])
    out = m_disk.evaluate(dict(logmass=9.0, log_lagn_5500=10.0, log_hbeta_to_l5500=-2.0), n_pix=1)
    hb = np.argmin(np.abs(out.line_wave - 4862.76))
    np.testing.assert_allclose(out.line_lum[0, hb], 1e8, rtol=1e-6)
    o3 = np.argmin(np.abs(out.line_wave - 5008.3))
    np.testing.assert_allclose(out.line_lum[0, o3] / out.line_lum[0, hb], 8.53, rtol=1e-8)


# ----------------------------------------------------------------------------
# speculator emitter (fake networks)
# ----------------------------------------------------------------------------

def _write_fake_speculator(root, seed=0):
    """Tiny random speculator pickles with the stock layout."""
    rng = np.random.default_rng(seed)
    ranges = {"100_400": (1000., 4000.), "400_1100": (4001., 11000.), "1100_30000": (11050., 3e5)}
    n_par, n_hid, n_pca = 14, 8, 5
    for sub, (lo, hi) in ranges.items():
        nw = 60
        wave = np.geomspace(lo, hi, nw)
        W = [rng.normal(0, 0.3, (n_par, n_hid)), rng.normal(0, 0.3, (n_hid, n_hid)),
             rng.normal(0, 0.3, (n_hid, n_pca))]
        b = [rng.normal(0, 0.1, n_hid), rng.normal(0, 0.1, n_hid), rng.normal(0, 0.1, n_pca)]
        al = [rng.normal(0, 1, n_hid) for _ in range(2)]
        be = [rng.uniform(0, 1, n_hid) for _ in range(2)]
        tup = (W, b, al, be, rng.normal(0, 1, n_par), rng.uniform(0.5, 2, n_par),
               rng.normal(0, 1, n_pca), rng.uniform(0.5, 2, n_pca),
               rng.normal(-5, 0.5, nw), rng.uniform(0.5, 2, nw), rng.normal(0, 0.3, (n_pca, nw)),
               n_par, nw, wave, n_pca, n_hid, 3, [n_par, n_hid, n_hid, n_pca])
        os.makedirs(os.path.join(root, sub), exist_ok=True)
        with open(os.path.join(root, sub, "model.pkl"), "wb") as f:
            pickle.dump(tup, f)


def _reference_forward(root, theta):
    outs, waves = [], []
    for sub in ("100_400", "400_1100", "1100_30000"):
        with open(os.path.join(root, sub, "model.pkl"), "rb") as f:
            (W, b, al, be, ps, pc, pcs, pcc, ls, lc, pca, *_rest) = pickle.load(f)
        wave = _rest[2]
        x = (theta - ps) / pc
        for i in range(len(W) - 1):
            z = x @ W[i] + b[i]
            x = (be[i] + (1 - be[i]) / (1 + np.exp(-al[i] * z))) * z
        x = x @ W[-1] + b[-1]
        outs.append(((x * pcc + pcs) @ pca) * lc + ls)
        waves.append(wave)
    return np.concatenate(waves), np.concatenate(outs, axis=-1)


SPEC_PARAMS = dict(logmass=np.array([9.0, 10.0]), logzsol=np.array([-0.5, 0.1]),
                   logsfr_ratios=np.array([0.1, -0.2, 0.3, 0.0, 0.0, 0.1]),
                   dust2=0.5, dust_index=-0.3, dust_ratio=0.8, fagn=1e-3,
                   agn_tau=30.0, gas_logz=-0.2, zred=0.7)


def test_speculator_emitter_forward_and_units(tmp_path):
    _write_fake_speculator(str(tmp_path))
    em = SpeculatorContinuum(str(tmp_path))
    sm = SpectralModel([em])
    out = sm.evaluate(SPEC_PARAMS, n_pix=2)
    theta = em.build_theta({k: v for k, v in _broadcast(sm, SPEC_PARAMS, 2).items()}, 2, np)
    # verified input conventions: log10 metallicities, sqrt(dust2), ln fagn
    np.testing.assert_allclose(theta[:, 0], [-0.5, 0.1])
    np.testing.assert_allclose(theta[:, 7], np.sqrt(0.5))
    np.testing.assert_allclose(theta[:, 10], np.log(1e-3))
    np.testing.assert_allclose(theta[:, 12], -0.2)
    wave, ref = _reference_forward(str(tmp_path), theta)
    np.testing.assert_allclose(sm.wave, wave)
    expect = ref - LN_MAGGIES_10PC_OFFSET + np.array([9.0, 10.0])[:, None] * LN10
    np.testing.assert_allclose(out.ln_lnu, expect, rtol=1e-6)   # weights stored as float32
    q = out.quantities
    assert q["stellar.sfr_young"].shape == (2, 2)
    np.testing.assert_allclose(q["stellar.mass_formed"], [1e9, 1e10])
    # Lnu vs Llambda outputs differ by lambda^2/c
    em_l = SpeculatorContinuum(str(tmp_path), output_units="ln_Llambda")
    o_l = SpectralModel([em_l]).evaluate(SPEC_PARAMS, n_pix=2)
    expect = np.log(sm.wave**2 / 2.998e18) + LN_MAGGIES_10PC_OFFSET
    np.testing.assert_allclose(o_l.ln_lnu - out.ln_lnu, np.tile(expect, (2, 1)),
                               rtol=1e-8, atol=1e-8)


def test_speculator_wave_range_trims(tmp_path):
    _write_fake_speculator(str(tmp_path))
    full = SpectralModel([SpeculatorContinuum(str(tmp_path))])
    cut = SpectralModel([SpeculatorContinuum(str(tmp_path), wave_range=(3000, 20000))])
    assert cut.wave.min() >= 3000 and cut.wave.max() <= 20000
    a = full.evaluate(SPEC_PARAMS, n_pix=2).ln_lnu
    b = cut.evaluate(SPEC_PARAMS, n_pix=2).ln_lnu
    np.testing.assert_allclose(b, a[:, np.isin(full.wave, cut.wave)], rtol=1e-10)


def _broadcast(sm, params, n_pix):
    return {k: pixel_param(params, spec, n_pix, np) for k, spec in sm.parameters.items()
            if pixel_param(params, spec, n_pix, np) is not None}


# ----------------------------------------------------------------------------
# JAX
# ----------------------------------------------------------------------------

@needs_jax
def test_numpy_jax_agree_and_grad_finite():
    sm = full_model()
    a = sm.evaluate(PARAMS, n_pix=3)
    b = sm.evaluate(PARAMS, n_pix=3, xp=jnp)
    np.testing.assert_allclose(np.asarray(b.ln_lnu), a.ln_lnu, atol=2e-4)
    np.testing.assert_allclose(np.asarray(b.line_lum), a.line_lum, rtol=2e-4, atol=1e-20)

    def f(x):
        p = dict(PARAMS, logmass=x[0:3], dust2=x[3:6], gas_logu=x[6], log_lagn_5500=x[7])
        o = sm.evaluate(p, n_pix=3, xp=jnp)
        return jnp.sum(jnp.log(jnp.sum(jnp.exp(o.ln_lnu), axis=1))) + jnp.sum(jnp.log(o.line_lum.sum(1)))

    x0 = jnp.array([9.0, 9.5, 10.0, 0.1, 0.3, 1.0, -2.5, 8.0])
    g = jax.jit(jax.grad(f))(x0)
    assert bool(jnp.all(jnp.isfinite(g)))
    assert float(jnp.abs(g[6])) > 0          # line luminosities depend on gas_logu


@needs_jax
def test_speculator_emitter_jax_matches_numpy_and_legacy(tmp_path):
    _write_fake_speculator(str(tmp_path))
    from spased.sources.jax_speculator_basis import JaxSpeculatorBasis
    sm = SpectralModel([SpeculatorContinuum(str(tmp_path))])
    a = sm.evaluate(SPEC_PARAMS, n_pix=2).ln_lnu
    b = np.asarray(sm.evaluate(SPEC_PARAMS, n_pix=2, xp=jnp).ln_lnu)
    np.testing.assert_allclose(b, a, atol=5e-4)
    leg = JaxSpeculatorBasis(model_dir=str(tmp_path))
    from spased.spectral import as_spectral_model
    sml = as_spectral_model(leg)
    p = dict(SPEC_PARAMS)
    p["dust1_fraction"] = p.pop("dust_ratio")
    c = np.asarray(sml.evaluate(p, n_pix=2, xp=jnp).ln_lnu)
    np.testing.assert_allclose(c, a, atol=5e-4)


# ----------------------------------------------------------------------------
# scene models
# ----------------------------------------------------------------------------

def _scene_setup(n_obs_pix=4):
    from spased.models import PixelGrid, priors
    from spased.observation.image_observation import ImageObservation
    grid = PixelGrid(3, 3, 0.1)
    psf = np.zeros((3, 3))
    psf[1, 1] = 1.0
    obs = [ImageObservation(np.zeros((3, 3)), np.ones((3, 3)), np.zeros((3, 3), bool),
                            f, psf, 0.1, 0.1) for f in ("sdss_g0", "sdss_r0", "sdss_i0")]
    shared = {"zred": {"N": 1, "isfree": False, "init": 0.3}}
    spatial = {
        "logmass": {"N": 1, "isfree": True, "init": np.linspace(8.5, 9.5, 9),
                    "prior": priors.TopHat(mini=6, maxi=12)},
        "log_sfr": {"N": 1, "isfree": True, "init": 0.0, "prior": priors.TopHat(mini=-3, maxi=3)},
        "dust2": {"N": 1, "isfree": True, "init": 0.3, "prior": priors.TopHat(mini=0, maxi=3)},
        "log_lhbeta_agn": {"N": 1, "isfree": True, "init": 6.0,
                           "prior": priors.TopHat(mini=0, maxi=10)},
    }
    return grid, obs, shared, spatial


@needs_jax
def test_scene_model_photometry_by_hand():
    from spased.models import JaxSceneModel
    from spased.sources.constants import to_cgs_at_10pc, lightspeed
    from astropy.cosmology import WMAP9
    grid, obs, shared, spatial = _scene_setup()
    sm = full_model()
    model = JaxSceneModel(shared, spatial, grid, verbose=False)
    pred, _ = model.predict_model_grid(model.theta, obs, sps=sm)
    out = sm.evaluate(model.params, n_pix=grid.n_pix)
    z = 0.3
    dfac = (WMAP9.luminosity_distance(z).value * 1e5)**2
    for o, img in zip(obs, pred):
        f = o._filter
        wo = sm.wave * (1 + z)
        fnu = np.exp(out.ln_lnu[4]) * to_cgs_at_10pc * (1 + z) / dfac
        tr = np.interp(wo, f.wavelength, f.transmission, left=0, right=0)
        cont = _trapz(fnu * lightspeed / wo**2 * tr * wo, wo) / f.ab_zero_counts
        lw = out.line_wave * (1 + z)
        lt = np.interp(lw, f.wavelength, f.transmission, left=0, right=0)
        lines = np.sum(out.line_lum[4] * to_cgs_at_10pc / dfac * lt * lw) / f.ab_zero_counts
        # float32 forward model, filter normalisation on the model grid
        np.testing.assert_allclose(float(np.asarray(img)[1, 1]), cont + lines, rtol=3e-3)
        assert lines > 0


@needs_jax
def test_jax_scene_is_differentiable_with_ties():
    from spased.models import JaxSceneModel
    grid, obs, shared, spatial = _scene_setup()
    sm = full_model(param_ties={"gas_logz": "logzsol"})
    model = JaxSceneModel(shared, spatial, grid, verbose=False)
    a, _ = model.predict(model.theta, obs, sps=sm)
    for o, x in zip(obs, a):
        o.flux = 1.1 * np.asarray(x)
        o.uncertainty = 0.05 * np.asarray(x) + 1e-15
    lnp, _, unconstrain = model.build_log_posterior_fn(obs, sm)
    u0 = unconstrain(jnp.asarray(model.theta, dtype=jnp.float32))
    g = jax.jit(jax.grad(lnp))(u0)
    assert bool(jnp.all(jnp.isfinite(g)))
    assert float(jnp.linalg.norm(g[model.theta_index["log_lhbeta_agn"]])) > 0


@needs_jax
def test_spectral_pixel_sed_matches_model_grid():
    from spased.models import JaxSceneModel
    grid, obs, shared, spatial = _scene_setup()
    sm = full_model()
    model = JaxSceneModel(shared, spatial, grid, verbose=False)
    grid_pred, _ = model.predict_model_grid(model.theta, obs, sps=sm)
    sed = model.pixel_sed(model.theta, obs, sm, (1, 1))
    ref = np.array([float(np.asarray(img)[1, 1]) for img in grid_pred])
    # lines are drawn into one grid bin in the SED; the fit uses delta functions
    np.testing.assert_allclose(sed["phot"], ref, rtol=2e-2)


# ----------------------------------------------------------------------------
# IR modules, young stars, intrinsic emulator mode, scene_configs
# ----------------------------------------------------------------------------

class WideStars(PowerLawStars):
    """Intrinsic stars on a grid covering the dust/torus templates."""
    channels = {"stellar_old": ChannelInfo("continuum", False)}

    def wavelength_grid(self):
        return np.logspace(np.log10(912.0), 8.0, 3000)

    def __call__(self, p, q, ctx, xp):
        out = super().__call__(p, q, ctx, xp)
        ln = out.continuum.pop("stellar")
        out.continuum["stellar_old"] = ln - 1.5 * xp.log(xp.asarray(ctx.wave) / 5500.0)[None, :] * 2
        return out


def _lbol(sm, lnu):
    from spased.spectral.dust_emission import _nu_weights
    return lnu @ _nu_weights(sm.wave)


def test_dust_emission_conserves_energy():
    from spased.spectral import DustEmission
    sm = SpectralModel([WideStars(), DustAttenuation("kc13"), DustEmission()])
    p = dict(logmass=9.0, dust2=np.array([0.2, 1.0, 3.0]), dust_index=-0.3,
             duste_umin=np.array([0.5, 2.0, 10.0]), duste_qpah=np.array([1.0, 3.0, 4.5]),
             duste_gamma=0.05)
    out = sm.evaluate(p, n_pix=3, return_channels=True)
    ref = SpectralModel([WideStars()]).evaluate(p, n_pix=3)
    np.testing.assert_allclose(_lbol(sm, out.lnu), _lbol(sm, ref.lnu), rtol=5e-3)
    labs = out.quantities["dust.L_absorbed"]
    dust = _lbol(sm, np.exp(out.channels["dust_emission"]))
    np.testing.assert_allclose(dust, labs, rtol=5e-3)
    assert np.all(np.exp(out.channels["dust_emission"])[:, sm.wave < 9000] < 1e-30)


def test_absorbed_luminosity_only_when_consumed():
    sm = SpectralModel([WideStars(), DustAttenuation("kc13")])
    out = sm.evaluate(dict(logmass=9.0, dust2=0.5), n_pix=1)
    assert out.quantities["dust.L_absorbed"] is None


def test_agn_torus_normalizations():
    from spased.spectral import AGNTorus, Parameter as P
    sm = SpectralModel([WideStars(), AGNTorus()])
    out = sm.evaluate(dict(logmass=9.0, log_ltorus=10.0, agn_tau=np.array([5.0, 33.0, 150.0])),
                      n_pix=3, return_channels=True)
    # ~1.5% of the template energy lies blueward of 912 AA (outside this grid)
    np.testing.assert_allclose(_lbol(sm, np.exp(out.channels["agn_torus"])), 1e10, rtol=0.03)
    with pytest.raises(ValueError, match="L_bol_star"):
        SpectralModel([WideStars(), AGNTorus("fagn")])
    smf = SpectralModel([WideStars(), AGNTorus("fagn")], ties={"L_bol_star": "param:lbol"})
    o = smf.evaluate(dict(logmass=9.0, fagn=0.5, lbol=4e9), n_pix=1, return_channels=True)
    np.testing.assert_allclose(_lbol(smf, np.exp(o.channels["agn_torus"])), 2e9, rtol=0.03)


def test_young_stars_scale_with_sfr_and_metallicity_axis():
    from spased.spectral import YoungStars
    sm = SpectralModel([PowerLawStars(), YoungStars()])
    a = sm.evaluate(dict(logmass=9.0, log_sfr=0.0, logzsol=-0.5), n_pix=1, return_channels=True)
    b = sm.evaluate(dict(logmass=9.0, log_sfr=1.0, logzsol=-0.5), n_pix=1, return_channels=True)
    np.testing.assert_allclose(np.exp(b.channels["stellar_young"]),
                               10 * np.exp(a.channels["stellar_young"]), rtol=1e-8)
    assert b.quantities["young_stars.L_bol_young"][0] > 0


def test_nebular_continuum_default_table():
    from spased.spectral import NebularContinuum
    sm = SpectralModel([PowerLawStars(), NebularContinuum()])
    out = sm.evaluate(dict(logmass=9.0, log_sfr=0.0, logzsol=-0.3), n_pix=1, return_channels=True)
    lnu = np.exp(out.channels["nebc_young"][0])
    i = np.argmin(np.abs(sm.wave - 3640))           # Balmer jump
    assert lnu[i - 3] > 1.5 * lnu[i + 3]


def test_safe_log_values():
    from spased.spectral.base import safe_log
    x = np.array([0.0, 1e-30, 1e-15, 2e-15, 1.0, 1e5])
    np.testing.assert_allclose(safe_log(x), np.log(np.maximum(x, 1e-15)), rtol=1e-12)
    np.testing.assert_allclose(safe_log(x, floor=1e-3), np.log(np.maximum(x, 1e-3)), rtol=1e-12)


@needs_jax
def test_safe_log_derivatives_are_finite():
    """First and second derivatives finite at 0, below and just above the
    floor, also when the output is masked downstream (zero cotangent: the case
    that gave 0 * inf = NaN with log(max(x, 1e-30)))."""
    from spased.spectral.base import safe_log
    f = lambda x: jnp.maximum(safe_log(x, xp=jnp), -10.0)          # masked below e^-10
    for x0 in (0.0, 1e-30, 1e-20, 1e-15, 2e-15, 1e-6, 1.0):
        x = jnp.asarray(x0, jnp.float32)
        g, h = jax.grad(f)(x), jax.grad(jax.grad(f))(x)
        assert np.isfinite(float(g)) and np.isfinite(float(h)), x0
    np.testing.assert_allclose(float(jax.grad(lambda x: safe_log(x, xp=jnp))(jnp.float32(2.0))),
                               0.5, rtol=1e-6)
    assert float(jax.grad(lambda x: safe_log(x, xp=jnp))(jnp.float32(0.0))) == 0.0


@needs_jax
def test_nebular_continuum_vanishing_sfr_has_finite_derivatives():
    """An SFH whose recent SFR underflows to zero (old, fast-declining) must not
    give NaN gradients or Hessians; above the floor nothing changes."""
    from spased.spectral import NebularContinuum
    from spased.spectral.nebular import SFR_FLOOR
    sm = SpectralModel([PowerLawStars(), NebularContinuum()])

    def channel(log_sfr):
        out = sm.evaluate(dict(logmass=jnp.array([9.0]), log_sfr=jnp.reshape(log_sfr, (1,)),
                               logzsol=-0.3), n_pix=1, xp=jnp, return_channels=True)
        return out.channels["nebc_young"][0]

    def neb(log_sfr):
        return jnp.sum(channel(log_sfr))

    for ls in (-60.0, -30.0, -12.0, 0.0):                  # 10**-60 underflows to 0
        x = jnp.asarray(ls, jnp.float32)
        assert np.isfinite(float(neb(x)))
        assert np.isfinite(float(jax.grad(neb)(x)))
        assert np.isfinite(float(jax.grad(jax.grad(neb))(x)))
    assert float(neb(jnp.float32(-60.0))) == float(neb(jnp.float32(-30.0)))   # held at the floor
    from spased.spectral.base import LN_FLOOR
    lo = float(np.log10(SFR_FLOOR))
    a = np.asarray(channel(jnp.float32(lo + 1.0)), dtype=float)
    b = np.asarray(channel(jnp.float32(lo + 2.0)), dtype=float)
    live = (a > LN_FLOOR + 1) & (b > LN_FLOOR + 1)
    assert live.any()
    np.testing.assert_allclose(b[live] - a[live], np.log(10.0), rtol=1e-3)     # ln L ~ ln SFR


def test_speculator_intrinsic_mode(tmp_path):
    _write_fake_speculator(str(tmp_path))
    em = SpeculatorContinuum(str(tmp_path), intrinsic=True)
    sm = SpectralModel([em, DustAttenuation("kc13")])
    assert "dust2" not in [p.name for p in em.parameters]
    assert set(em.channels) == {"stellar_young", "stellar_old"}
    p = dict(SPEC_PARAMS)
    theta = em.build_theta(_broadcast(sm, p, 2), 2, np)
    np.testing.assert_allclose(theta[:, 7], 0.0)                  # sqrt(dust2) pinned
    np.testing.assert_allclose(theta[:, 10], np.log(1e-5))        # torus at floor
    out = sm.evaluate(dict(p, dust2=0.0), n_pix=2, return_channels=True)
    nosplit = SpectralModel([SpeculatorContinuum(str(tmp_path), intrinsic=True,
                                                 young_split=False)])
    tot = nosplit.evaluate(p, n_pix=2).lnu
    young, old = np.exp(out.channels["stellar_young"]), np.exp(out.channels["stellar_old"])
    unclipped = old > 2e-4 * tot
    np.testing.assert_allclose((young + old)[unclipped], tot[unclipped], rtol=1e-8)
    assert "stellar.L_bol_star" in out.quantities


@needs_jax
def test_scene_configs_roundtrip():
    from spased.models import JaxSceneModel, PixelGrid, priors
    sm = full_model()
    shared, spatial = sm.scene_configs(
        spatial=["logmass", "dust2", "log_lagn_5500"],
        free={"logmass": priors.TopHat(mini=6, maxi=12), "dust2": priors.TopHat(mini=0, maxi=3),
              "gas_logu": priors.TopHat(mini=-4, maxi=-1)},
        init={"logmass": np.linspace(8, 9, 4), "zred": 0.2})
    assert "logmass" in spatial and "gas_logu" in shared and shared["gas_logu"]["isfree"]
    assert shared["zred"]["init"][0] == 0.2
    model = JaxSceneModel(shared, spatial, PixelGrid(2, 2, 0.1), verbose=False)
    # parameters are stored field-shaped, (n_y, n_x)
    np.testing.assert_allclose(np.ravel(model.params["logmass"]), np.linspace(8, 9, 4))
    with pytest.raises(ValueError, match="shared"):
        sm.scene_configs(spatial=["zred"], init={"logmass": 9.0})
    with pytest.raises(ValueError, match="required"):
        sm.scene_configs()


def test_speculator_max_resolution_is_bin_mean_of_ln(tmp_path):
    _write_fake_speculator(str(tmp_path))
    fine = SpeculatorContinuum(str(tmp_path))
    coarse = SpeculatorContinuum(str(tmp_path), max_resolution=15.0)
    sm_f, sm_c = SpectralModel([fine]), SpectralModel([coarse])
    assert len(sm_c.wave) < len(sm_f.wave)
    a = sm_f.evaluate(SPEC_PARAMS, n_pix=2).ln_lnu
    b = sm_c.evaluate(SPEC_PARAMS, n_pix=2).ln_lnu
    # bins never straddle sub-networks; rebuild the expected bin means per sub-network
    expect, waves, off = [], [], 0
    for sub in ("100_400", "400_1100", "1100_30000"):
        with open(os.path.join(str(tmp_path), sub, "model.pkl"), "rb") as f:
            w = pickle.load(f)[13]
        B = SpeculatorContinuum._bin_matrix(np.asarray(w), 15.0)
        expect.append(a[:, off:off + len(w)] @ B)
        waves.append(np.asarray(w) @ B)
        off += len(w)
    np.testing.assert_allclose(sm_c.wave, np.concatenate(waves))
    np.testing.assert_allclose(b, np.concatenate(expect, axis=1), rtol=1e-5, atol=1e-5)


def test_is_spectral_model_survives_class_reload():
    """A SpectralModel built before a module reload is an instance of the old
    class object; the scene model must still recognize it."""
    from spased.spectral.base import is_spectral_model, SpectralModel
    Reloaded = type("SpectralModel", (), {})          # stands in for the old class
    assert is_spectral_model(Reloaded())
    assert not is_spectral_model(object())
    assert issubclass(SpectralModel, object) and is_spectral_model.__doc__
