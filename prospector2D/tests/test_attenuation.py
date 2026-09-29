"""Tests for the generalised attenuation module (prospect.spectral.attenuation).

numpy-only where possible; JAX/dust_extinction-dependent tests are skipped
when those packages are missing (``pytest.importorskip``), per project
convention -- nothing here is executed locally, only on the server.
"""

import numpy as np
import pytest

from prospect.spectral import (SpectralModel, Emitter, Derived, Parameter,
                               ChannelInfo, DustAttenuation, Screen,
                               curve_tau, cf00_dust_derived, bagpipes_dust_derived,
                               LN10)
from prospect.spectral.base import Output

try:
    import jax
    import jax.numpy as jnp
    HAS_JAX = True
except ImportError:
    HAS_JAX = False

needs_jax = pytest.mark.skipif(not HAS_JAX, reason="JAX not installed")

WAVE = np.logspace(3.0, 5.0, 500)          # 1000 AA - 100 micron
WAVE_5500 = np.array([5500.0])


# ----------------------------------------------------------------------------
# a minimal intrinsic (unattenuated) emitter to drive DustAttenuation
# ----------------------------------------------------------------------------

class FakeSED(Emitter):
    """Analytic stand-in with young/old/AGN continuum + a young line channel,
    exercising every default screen bucket (birth, diffuse, agn)."""

    channels = {
        "stellar_young": ChannelInfo("continuum", False),
        "stellar_old": ChannelInfo("continuum", False),
        "agn": ChannelInfo("continuum", False),
        "neb_young": ChannelInfo("lines", False),
    }

    def __init__(self):
        super().__init__(name="fake")
        self.parameters = [Parameter("logmass", 9.0), Parameter("line_amp", 1.0)]

    def wavelength_grid(self):
        return WAVE

    def line_wavelengths(self, channel):
        return np.array([5000.0, 8000.0])

    def __call__(self, p, q, ctx, xp):
        lnx = xp.log(xp.asarray(ctx.wave) / 5500.0)
        base = (p["logmass"] * LN10 - 20.0)[:, None] + 1.5 * lnx[None, :]
        amp = p["line_amp"]
        return Output(continuum={"stellar_young": base, "stellar_old": base - 0.3,
                                 "agn": base - 0.1},
                      lines={"neb_young": xp.stack([amp, amp * 2.0], axis=1)})


def _probe(*names, name="probe"):
    """A no-op Derived that requires quantities, so DustAttenuation computes
    them (mirrors ``test_absorbed_luminosity_only_when_consumed`` in
    test_spectral_model.py: quantities are only computed when consumed)."""
    return Derived(lambda p, q, xp: {}, requires=list(names), name=name)


def full_model(**kw):
    return SpectralModel([FakeSED(), DustAttenuation("kc13")], **kw)


BASE_P = dict(logmass=9.0, line_amp=1.0, dust2=0.5, dust_index=-0.2,
             dust_ratio=1.0, dust4=0.2)


# ----------------------------------------------------------------------------
# curve normalisation at 5500 AA
# ----------------------------------------------------------------------------

def test_new_independently_renormalised_curves_exact_at_5500():
    """ccm89/f99/g03_smc/g03_lmc are explicitly divided by their own value at
    5500 AA (see their docstrings), so tau(5500)==dust2 to float64 precision."""
    tau_v = np.array([1.0, 2.5, 0.3])
    cases = [
        ("ccm89", {"R_V": np.array([3.1, 4.0, 2.5]), "bump": np.array([1.0, 0.5, 0.0])}),
        ("f99", {"R_V": np.array([2.5, 3.1, 5.0])}),
        ("g03_smc", {}),
        ("g03_lmc", {}),
    ]
    for name, shape in cases:
        tau = curve_tau(name, WAVE_5500, tau_v, None, np, shape=shape)
        np.testing.assert_allclose(tau[:, 0], tau_v, rtol=1e-8,
                                   err_msg=f"{name} not exactly normalised at 5500 AA")


def test_legacy_family_curves_approximately_normalised_at_5500():
    """calzetti/kc13/salim18/noll09 are *not* independently renormalised (see
    module docstring): salim18/noll09 are built to reduce exactly to
    kc13/calzetti at their zero-shape defaults, which is only compatible with
    inheriting FSPS's own small residual at 5500 AA (measured here at <0.2%,
    the same order for all four since salim18/noll09 share calzetti's
    Calzetti(2000) term when bump=0)."""
    tau_v = np.array([1.0, 2.0, 0.5])
    zero = np.zeros(3)
    cases = [
        ("calzetti", {}),
        ("kc13", {"index": zero}),
        ("salim18", {"index": zero, "bump": zero}),
        ("noll09", {"index": zero, "bump": zero, "lam0": np.full(3, 2175.0),
                    "fwhm": np.full(3, 350.0)}),
    ]
    for name, shape in cases:
        tau = curve_tau(name, WAVE_5500, tau_v, None, np, shape=shape)
        np.testing.assert_allclose(tau[:, 0], tau_v, rtol=3e-3,
                                   err_msg=f"{name} normalisation drifted beyond the legacy residual")


# ----------------------------------------------------------------------------
# backward compatibility
# ----------------------------------------------------------------------------

def test_legacy_curves_match_fake_fsps():
    from prospect.sources.fake_fsps import attenuate
    w = np.logspace(3, 5, 300)
    for dt, name in [(0, "power_law"), (2, "calzetti"), (4, "kc13"), (6, "reddy")]:
        ref = -np.log(attenuate(None, w, dust_type=dt, dust_index=-0.4, dust2=0.7))
        ours = curve_tau(name, w, np.array([0.7]), np.array([-0.4]), np)[0]
        np.testing.assert_allclose(ours, ref, atol=1e-10)


def test_screen_backward_compatible_construction():
    """Old positional Screen(tau, curve, index) construction still works and
    the new fields default to inert values."""
    s = Screen("dust1", "power_law", "dust1_index")
    assert s.shape == {}
    assert s.f_unobscured is None
    assert s.params == ()


def test_default_parameter_set_unchanged_for_kc13():
    da = DustAttenuation("kc13")
    names = {p.name for p in da.parameters}
    assert names == {"dust2", "dust_index", "dust1_index", "dust4", "dust4_index", "dust_ratio"}


def test_dust_attenuation_old_style_construction_unaffected():
    """L_absorbed is None unless consumed (old, still-tested behaviour); no
    new quantities/parameters leak into the default pipeline."""
    sm = full_model()
    out = sm.evaluate(BASE_P, n_pix=1)
    assert out.quantities["dust.L_absorbed"] is None
    assert out.quantities["dust.L_absorbed_birth"] is None
    assert out.quantities["dust.L_absorbed_diffuse"] is None
    assert out.quantities["dust.L_absorbed_agn"] is None
    assert np.all(np.isfinite(np.asarray(out.lnu)))
    assert np.all(np.isfinite(np.asarray(out.line_lum)))


# ----------------------------------------------------------------------------
# salim18 / noll09 reductions
# ----------------------------------------------------------------------------

def test_salim18_zero_shape_reduces_to_calzetti():
    tau_v = np.array([0.3, 1.2])
    zero = np.zeros(2)
    cal = curve_tau("calzetti", WAVE, tau_v, None, np)
    sal0 = curve_tau("salim18", WAVE, tau_v, None, np, shape={"index": zero, "bump": zero})
    np.testing.assert_allclose(sal0, cal, rtol=1e-12)


def test_salim18_matches_kc13_at_kc13s_eb_relation():
    tau_v = np.array([0.3, 1.2])
    index = np.array([-0.3, 0.1])
    eb = 0.85 - 1.9 * index
    kc = curve_tau("kc13", WAVE, tau_v, index, np)
    sal = curve_tau("salim18", WAVE, tau_v, None, np, shape={"index": index, "bump": eb})
    np.testing.assert_allclose(sal, kc, rtol=1e-10)


def test_noll09_matches_salim18_at_default_bump_shape():
    tau_v = np.array([0.6])
    index = np.array([-0.1])
    bump = np.array([0.4])
    sal = curve_tau("salim18", WAVE, tau_v, None, np, shape={"index": index, "bump": bump})
    noll = curve_tau("noll09", WAVE, tau_v, None, np,
                     shape={"index": index, "bump": bump,
                            "lam0": np.array([2175.0]), "fwhm": np.array([350.0])})
    np.testing.assert_allclose(noll, sal, rtol=1e-10)


# ----------------------------------------------------------------------------
# non-uniform screen (Lower+22) and line/continuum differential tau
# ----------------------------------------------------------------------------

def test_f_unobscured_zero_reproduces_uniform_screen():
    sm_uniform = full_model()
    sm_nonuniform = SpectralModel([FakeSED(),
        DustAttenuation("kc13", screens={"diffuse": Screen("dust2", "kc13", "dust_index",
                                                            f_unobscured="f_unc")})])
    p = dict(BASE_P, f_unc=0.0)
    a = sm_uniform.evaluate(BASE_P, n_pix=1)
    b = sm_nonuniform.evaluate(p, n_pix=1)
    np.testing.assert_allclose(np.asarray(a.lnu), np.asarray(b.lnu), rtol=1e-6)
    np.testing.assert_allclose(np.asarray(a.line_lum), np.asarray(b.line_lum), rtol=1e-6)


def test_f_unobscured_nonzero_changes_output():
    sm_nonuniform = SpectralModel([FakeSED(),
        DustAttenuation("kc13", screens={"diffuse": Screen("dust2", "kc13", "dust_index",
                                                            f_unobscured="f_unc")})])
    a = sm_nonuniform.evaluate(dict(BASE_P, f_unc=0.0), n_pix=1)
    b = sm_nonuniform.evaluate(dict(BASE_P, f_unc=0.3), n_pix=1)
    assert not np.allclose(np.asarray(a.lnu), np.asarray(b.lnu))


def test_line_tau_scale_one_is_noop():
    sm_a = full_model()
    sm_b = SpectralModel([FakeSED(), DustAttenuation("kc13", line_tau_scale=True)])
    a = sm_a.evaluate(BASE_P, n_pix=1)
    b = sm_b.evaluate(dict(BASE_P, line_tau_scale=1.0), n_pix=1)
    np.testing.assert_allclose(np.asarray(a.lnu), np.asarray(b.lnu), rtol=1e-10)
    np.testing.assert_allclose(np.asarray(a.line_lum), np.asarray(b.line_lum), rtol=1e-10)


def test_line_tau_scale_only_affects_lines():
    sm = SpectralModel([FakeSED(), DustAttenuation("kc13", line_tau_scale=True)])
    a = sm.evaluate(dict(BASE_P, line_tau_scale=1.0), n_pix=1, return_channels=True)
    b = sm.evaluate(dict(BASE_P, line_tau_scale=2.5), n_pix=1, return_channels=True)
    assert not np.allclose(np.asarray(a.channels["neb_young"]), np.asarray(b.channels["neb_young"]))
    np.testing.assert_allclose(np.asarray(a.channels["stellar_young"]),
                               np.asarray(b.channels["stellar_young"]), rtol=1e-10)
    np.testing.assert_allclose(np.asarray(a.channels["agn"]),
                               np.asarray(b.channels["agn"]), rtol=1e-10)


# ----------------------------------------------------------------------------
# split absorbed luminosity (task 3.1)
# ----------------------------------------------------------------------------

def test_split_absorbed_parts_sum_to_total_and_total_matches_old():
    p = dict(logmass=np.array([8.5, 9.5]), line_amp=np.array([1.0, 2.0]),
             dust2=np.array([0.3, 1.2]), dust_index=-0.2, dust_ratio=np.array([0.5, 1.5]),
             dust4=np.array([0.1, 0.4]))
    sm_split = SpectralModel([FakeSED(), DustAttenuation("kc13"),
                              _probe("L_absorbed", "L_absorbed_birth",
                                    "L_absorbed_diffuse", "L_absorbed_agn")])
    out = sm_split.evaluate(p, n_pix=2)
    total = np.asarray(out.quantities["dust.L_absorbed"])
    birth = np.asarray(out.quantities["dust.L_absorbed_birth"])
    diffuse = np.asarray(out.quantities["dust.L_absorbed_diffuse"])
    agn = np.asarray(out.quantities["dust.L_absorbed_agn"])
    np.testing.assert_allclose(birth + diffuse + agn, total, rtol=1e-6, atol=1e-8)

    # total unaffected by whether the split is also requested (fast vs. general path)
    sm_total_only = SpectralModel([FakeSED(), DustAttenuation("kc13"), _probe("L_absorbed")])
    out_only = sm_total_only.evaluate(p, n_pix=2)
    np.testing.assert_allclose(np.asarray(out_only.quantities["dust.L_absorbed"]), total, rtol=1e-8)


def test_split_birth_diffuse_formula_for_young_channel():
    """Exact formula check: birth = L(1-T_b), diffuse = L*T_b*(1-T_d) for a
    channel with only (diffuse, birth) screens (task 3.1's physical order)."""
    from prospect.spectral.dust_emission import _nu_weights
    p = dict(logmass=9.0, line_amp=1.0, dust2=0.6, dust_index=-0.2, dust_ratio=0.8, dust4=0.3)
    sm = SpectralModel([FakeSED(), DustAttenuation("kc13", energy_balance=["stellar_young"]),
                        _probe("L_absorbed_birth", "L_absorbed_diffuse", "L_absorbed_agn")])
    out = sm.evaluate(p, n_pix=1)
    birth = float(np.asarray(out.quantities["dust.L_absorbed_birth"])[0])
    diffuse = float(np.asarray(out.quantities["dust.L_absorbed_diffuse"])[0])
    agn = float(np.asarray(out.quantities["dust.L_absorbed_agn"])[0])
    assert agn == 0.0     # stellar_young has no agn screen, and it's excluded from other channels here

    intrinsic = SpectralModel([FakeSED()]).evaluate(p, n_pix=1, return_channels=True)
    L = np.exp(np.asarray(intrinsic.channels["stellar_young"])[0])
    tau_v_b = p["dust_ratio"] * p["dust2"]
    tau_b = curve_tau("power_law", sm.wave, np.array([tau_v_b]), np.array([-1.0]), np)[0]
    tau_d = curve_tau("kc13", sm.wave, np.array([p["dust2"]]), np.array([p["dust_index"]]), np)[0]
    Tb, Td = np.exp(-tau_b), np.exp(-tau_d)
    w = _nu_weights(sm.wave)
    birth_ref = float(np.sum(L * (1 - Tb) * w))
    diffuse_ref = float(np.sum(L * Tb * (1 - Td) * w))
    np.testing.assert_allclose(birth, birth_ref, rtol=1e-5)
    np.testing.assert_allclose(diffuse, diffuse_ref, rtol=1e-5)


def test_split_agn_bucket_isolated():
    p = dict(logmass=9.0, line_amp=1.0, dust2=0.4, dust_index=-0.1, dust_ratio=1.0, dust4=0.5)
    sm = SpectralModel([FakeSED(), DustAttenuation("kc13", energy_balance=["agn"]),
                        _probe("L_absorbed_agn", "L_absorbed_birth", "L_absorbed_diffuse")])
    out = sm.evaluate(p, n_pix=1)
    agn = float(np.asarray(out.quantities["dust.L_absorbed_agn"])[0])
    birth = float(np.asarray(out.quantities["dust.L_absorbed_birth"])[0])
    assert agn > 0.0
    assert birth == 0.0   # "agn" channel has no birth screen and is the only eb channel here


# ----------------------------------------------------------------------------
# numpy == jax, finite gradients
# ----------------------------------------------------------------------------

@needs_jax
def test_numpy_equals_jax_new_curves():
    tau_v = np.array([0.5, 1.5])
    cases = [
        ("ccm89", {"R_V": np.array([3.1, 4.0]), "bump": np.array([1.0, 0.3])}),
        ("f99", {"R_V": np.array([2.5, 5.5])}),
        ("g03_smc", {}),
        ("g03_lmc", {}),
        ("salim18", {"index": np.array([-0.3, 0.2]), "bump": np.array([0.5, 0.0])}),
        ("noll09", {"index": np.array([0.0, -0.1]), "bump": np.array([0.3, 0.1]),
                    "lam0": np.array([2175.0, 2200.0]), "fwhm": np.array([350.0, 400.0])}),
    ]
    for name, shape in cases:
        shape_np = {k: np.asarray(v) for k, v in shape.items()}
        shape_jax = {k: jnp.asarray(v) for k, v in shape.items()}
        a = curve_tau(name, WAVE, tau_v, None, np, shape=shape_np)
        b = curve_tau(name, WAVE, jnp.asarray(tau_v), None, jnp, shape=shape_jax)
        np.testing.assert_allclose(a, np.asarray(b), rtol=2e-5, atol=1e-8,
                                   err_msg=f"numpy != jax for curve {name}")


@needs_jax
def test_numpy_equals_jax_full_pipeline_new_features():
    da_kwargs = dict(curve="salim18", line_tau_scale=True,
                     screens={"diffuse": Screen("dust2", "salim18", "dust_index",
                                                shape={"bump": "dust_bump"},
                                                f_unobscured="f_unc")})
    sm_np = SpectralModel([FakeSED(), DustAttenuation(**da_kwargs)], backend="numpy")
    sm_jax = SpectralModel([FakeSED(), DustAttenuation(**da_kwargs)], backend="jax")
    p = dict(logmass=np.array([9.0, 9.4]), line_amp=np.array([1.0, 0.5]),
             dust2=np.array([0.4, 0.9]), dust_index=np.array([-0.2, 0.1]),
             dust_bump=np.array([0.3, 0.0]), dust_ratio=np.array([1.0, 0.7]),
             dust4=np.array([0.1, 0.0]), f_unc=np.array([0.1, 0.0]),
             line_tau_scale=np.array([1.3, 1.0]))
    a = sm_np.evaluate(p, n_pix=2)
    b = sm_jax.evaluate({k: jnp.asarray(v) for k, v in p.items()}, n_pix=2, xp=jnp)
    np.testing.assert_allclose(np.asarray(a.lnu), np.asarray(b.lnu), rtol=2e-5, atol=1e-8)
    np.testing.assert_allclose(np.asarray(a.line_lum), np.asarray(b.line_lum), rtol=2e-5, atol=1e-8)


@needs_jax
def test_gradients_finite_new_shape_params():
    tau_v = jnp.array([0.8])

    def loss_ccm89(theta):
        rv, bump = theta[0], theta[1]
        tau = curve_tau("ccm89", WAVE, tau_v, None, jnp,
                        shape={"R_V": rv[None], "bump": bump[None]})
        return jnp.sum(tau**2)

    g = jax.grad(loss_ccm89)(jnp.array([3.1, 1.0]))
    assert np.all(np.isfinite(np.asarray(g)))

    def loss_f99(rv):
        tau = curve_tau("f99", WAVE, tau_v, None, jnp, shape={"R_V": rv[None]})
        return jnp.sum(tau**2)

    g2 = jax.grad(loss_f99)(jnp.array(3.1))
    assert np.isfinite(float(g2))

    def loss_salim(theta):
        idx, bump = theta[0], theta[1]
        tau = curve_tau("salim18", WAVE, tau_v, None, jnp,
                        shape={"index": idx[None], "bump": bump[None]})
        return jnp.sum(tau**2)

    g3 = jax.grad(loss_salim)(jnp.array([0.1, 0.3]))
    assert np.all(np.isfinite(np.asarray(g3)))

    def loss_noll(theta):
        idx, bump, lam0, fwhm = theta
        tau = curve_tau("noll09", WAVE, tau_v, None, jnp,
                        shape={"index": idx[None], "bump": bump[None],
                               "lam0": lam0[None], "fwhm": fwhm[None]})
        return jnp.sum(tau**2)

    g4 = jax.grad(loss_noll)(jnp.array([0.1, 0.2, 2180.0, 360.0]))
    assert np.all(np.isfinite(np.asarray(g4)))


@needs_jax
def test_gradients_finite_f_unobscured_and_line_tau_scale():
    sm = SpectralModel([FakeSED(),
        DustAttenuation("kc13", line_tau_scale=True,
                        screens={"diffuse": Screen("dust2", "kc13", "dust_index",
                                                   f_unobscured="f_unc")})], backend="jax")

    def loss(theta):
        logmass, dust2, f_unc, lts = theta
        p = dict(logmass=logmass[None], line_amp=jnp.array([1.0]), dust2=dust2[None],
                 dust_index=jnp.array([-0.2]), dust_ratio=jnp.array([1.0]),
                 dust4=jnp.array([0.1]), f_unc=f_unc[None], line_tau_scale=lts[None])
        out = sm.evaluate(p, n_pix=1, xp=jnp)
        return jnp.sum(out.lnu**2) + jnp.sum(out.line_lum**2)

    g = jax.grad(loss)(jnp.array([9.0, 0.5, 0.1, 1.2]))
    assert np.all(np.isfinite(np.asarray(g)))


# ----------------------------------------------------------------------------
# dust_extinction cross-checks (ccm89, f99, g03_smc, g03_lmc)
# ----------------------------------------------------------------------------
#
# Tolerance rationale: our curves are independently renormalised (divided by
# their own value at 5500 AA, see the docstrings) so tau(5500)==dust2 exactly;
# dust_extinction's raw A(lambda)/A(V) formulae are *not* re-pinned to exactly
# 1 at 5500 AA (their pivot/anchor points are close to, but not exactly, the V
# band), which alone can cost up to ~0.5% of overall scale. The F99/G03 optical
# branch is also a from-scratch natural-cubic-spline port (matched against the
# published anchor points and the FM90 formulae, not against dust_extinction's
# spline code) rather than scipy's CubicSpline, so small (sub-percent to
# low-percent) differences near the UV/optical join are expected. rtol=0.05 +
# atol=0.02 comfortably covers this while still catching a wrong formula
# (which mismatches by order-unity or has the wrong shape).

def test_ccm89_matches_dust_extinction():
    pytest.importorskip("dust_extinction")
    import astropy.units as u
    from dust_extinction.parameter_averages import CCM89
    wave = np.logspace(3.1, 4.3, 60)
    x = (1e4 / wave) / u.micron
    for Rv in (2.5, 3.1, 4.5):
        ref = np.asarray(CCM89(Rv=Rv)(x))
        tau = curve_tau("ccm89", wave, np.array([1.0]), None, np,
                        shape={"R_V": np.array([Rv]), "bump": np.array([1.0])})[0]
        np.testing.assert_allclose(tau, ref, rtol=0.05, atol=0.02)


def test_f99_matches_dust_extinction():
    pytest.importorskip("dust_extinction")
    import astropy.units as u
    from dust_extinction.parameter_averages import F99
    wave = np.logspace(3.1, 4.3, 60)
    x = (1e4 / wave) / u.micron
    for Rv in (2.5, 3.1, 5.0):
        ref = np.asarray(F99(Rv=Rv)(x))
        tau = curve_tau("f99", wave, np.array([1.0]), None, np, shape={"R_V": np.array([Rv])})[0]
        np.testing.assert_allclose(tau, ref, rtol=0.05, atol=0.02)


def test_g03_matches_dust_extinction():
    pytest.importorskip("dust_extinction")
    import astropy.units as u
    from dust_extinction.averages import G03_SMCBar, G03_LMCAvg
    wave = np.logspace(3.1, 4.3, 60)
    x = (1e4 / wave) / u.micron
    for name, cls in [("g03_smc", G03_SMCBar), ("g03_lmc", G03_LMCAvg)]:
        ref = np.asarray(cls()(x))
        tau = curve_tau(name, wave, np.array([1.0]), None, np)[0]
        np.testing.assert_allclose(tau, ref, rtol=0.05, atol=0.02)


# ----------------------------------------------------------------------------
# derived parameterisations (task 5)
# ----------------------------------------------------------------------------

def test_cf00_dust_derived_matches_explicit_dust2_dust1():
    tau_total, mu = 1.2, 0.4
    d = cf00_dust_derived()
    sm_cf = SpectralModel([FakeSED(), d, DustAttenuation("kc13", birth="dust1")])
    sm_direct = SpectralModel([FakeSED(), DustAttenuation("kc13", birth="dust1")])
    p_cf = dict(logmass=9.0, line_amp=1.0, tau_V_total=tau_total, mu=mu, dust_index=-0.2, dust4=0.0)
    p_direct = dict(logmass=9.0, line_amp=1.0, dust2=mu * tau_total, dust1=(1 - mu) * tau_total,
                    dust_index=-0.2, dust4=0.0)
    a = sm_cf.evaluate(p_cf, n_pix=1)
    b = sm_direct.evaluate(p_direct, n_pix=1)
    np.testing.assert_allclose(np.asarray(a.lnu), np.asarray(b.lnu), rtol=1e-8)


def test_cf00_dust_derived_av_input():
    av_total, mu = 3.0, 0.5
    d = cf00_dust_derived(input="av")
    sm_cf = SpectralModel([FakeSED(), d, DustAttenuation("kc13", birth="dust1")])
    sm_direct = SpectralModel([FakeSED(), DustAttenuation("kc13", birth="dust1")])
    tau_total = av_total / 1.0857
    p_cf = dict(logmass=9.0, line_amp=1.0, tau_V_total=av_total, mu=mu, dust_index=-0.2, dust4=0.0)
    p_direct = dict(logmass=9.0, line_amp=1.0, dust2=mu * tau_total, dust1=(1 - mu) * tau_total,
                    dust_index=-0.2, dust4=0.0)
    a = sm_cf.evaluate(p_cf, n_pix=1)
    b = sm_direct.evaluate(p_direct, n_pix=1)
    np.testing.assert_allclose(np.asarray(a.lnu), np.asarray(b.lnu), rtol=1e-8)


def test_bagpipes_dust_derived_calzetti_matches_explicit():
    d = bagpipes_dust_derived(type="Calzetti")
    sm_bp = SpectralModel([FakeSED(), d, DustAttenuation(curve="calzetti")])
    sm_direct = SpectralModel([FakeSED(), DustAttenuation(curve="calzetti")])
    Av, eta = 2.0, 1.5
    p_bp = dict(logmass=9.0, line_amp=1.0, Av=Av, eta=eta, dust4=0.0)
    p_direct = dict(logmass=9.0, line_amp=1.0, dust2=Av / 1.0857, dust_ratio=eta, dust4=0.0)
    a = sm_bp.evaluate(p_bp, n_pix=1)
    b = sm_direct.evaluate(p_direct, n_pix=1)
    np.testing.assert_allclose(np.asarray(a.lnu), np.asarray(b.lnu), rtol=1e-8)


def test_bagpipes_dust_derived_salim_wires_index_and_bump():
    d = bagpipes_dust_derived(type="Salim")
    sm_bp = SpectralModel([FakeSED(), d, DustAttenuation(curve="salim18")])
    sm_direct = SpectralModel([FakeSED(), DustAttenuation(curve="salim18")])
    Av, eta, delta, B = 1.4, 0.9, -0.2, 0.6
    p_bp = dict(logmass=9.0, line_amp=1.0, Av=Av, eta=eta, delta=delta, B=B, dust4=0.0)
    p_direct = dict(logmass=9.0, line_amp=1.0, dust2=Av / 1.0857, dust_ratio=eta,
                    dust_index=delta, dust_bump=B, dust4=0.0)
    a = sm_bp.evaluate(p_bp, n_pix=1)
    b = sm_direct.evaluate(p_direct, n_pix=1)
    np.testing.assert_allclose(np.asarray(a.lnu), np.asarray(b.lnu), rtol=1e-8)


def test_bagpipes_eta_exact_with_matching_birth_curve():
    """The documented recipe for exact eta-parity: birth screen uses the same
    curve as diffuse (here plain calzetti, no index)."""
    d = bagpipes_dust_derived(type="Calzetti")
    sm = SpectralModel([FakeSED(), d,
        DustAttenuation(curve="calzetti", birth="ratio",
                        screens={"birth": Screen(lambda p, xp: p["dust_ratio"] * p["dust2"],
                                                 "calzetti")})])
    p = dict(logmass=9.0, line_amp=1.0, Av=1.8, eta=2.2, dust4=0.0)
    out = sm.evaluate(p, n_pix=1, return_channels=True)

    tau_v_young = 2.2 * (1.8 / 1.0857) + (1.8 / 1.0857)     # birth (extra) + diffuse, additive in tau
    ref_tau = curve_tau("calzetti", sm.wave, np.array([tau_v_young]), None, np)[0]
    intrinsic = SpectralModel([FakeSED()]).evaluate(p, n_pix=1, return_channels=True)
    expect_young = np.exp(np.asarray(intrinsic.channels["stellar_young"])[0]) * np.exp(-ref_tau)
    got_young = np.exp(np.asarray(out.channels["stellar_young"])[0])
    np.testing.assert_allclose(got_young, expect_young, rtol=1e-6)


# ----------------------------------------------------------------------------
# multi-parameter Screen wiring (task 1)
# ----------------------------------------------------------------------------

def test_screen_shape_accepts_constant_and_matches_param_auto_wiring():
    sm_const = SpectralModel([FakeSED(),
        DustAttenuation(curve="ccm89",
                        screens={"diffuse": Screen("dust2", "ccm89", None,
                                                   shape={"R_V": 3.1, "bump": 1.0})})])
    sm_param = SpectralModel([FakeSED(), DustAttenuation(curve="ccm89")])
    p_const = dict(logmass=9.0, line_amp=1.0, dust2=0.6, dust_ratio=1.0, dust4=0.0)
    p_param = dict(p_const, dust_R_V=3.1, dust_bump=1.0)
    a = sm_const.evaluate(p_const, n_pix=1)
    b = sm_param.evaluate(p_param, n_pix=1)
    np.testing.assert_allclose(np.asarray(a.lnu), np.asarray(b.lnu), rtol=1e-10)


def test_curve_shape_defaults_registered_with_sensible_values():
    da = DustAttenuation(curve="f99")
    defaults = {p.name: p.default for p in da.parameters}
    assert defaults["dust_R_V"] == 3.1
    da2 = DustAttenuation(curve="ccm89")
    defaults2 = {p.name: p.default for p in da2.parameters}
    assert defaults2["dust_R_V"] == 3.1
    assert defaults2["dust_bump"] == 1.0
