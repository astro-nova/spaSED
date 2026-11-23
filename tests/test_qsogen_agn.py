"""QSOGenAGN against unmodified QSOGen (V1) and under JAX (V2).

Design and gates: todo/qsogen_integration.md. Needs a QSOGen checkout (numpy, scipy,
astropy for its ``qsosed.py``)::

    QSOGEN_DIR=/path/to/qsogen python -m pytest tests/test_qsogen_agn.py

The table is built from the checkout into a temporary directory, so the tests do not
need the shipped ``agn_qsogen_t21.npz``.

Tolerances (user, 2026-11-18): same-grid parity in float64 to rounding error, here
``RTOL64`` = 1e3 float64 epsilons of the peak (equivalent operation orders, e.g.
exp/log against powers, over O(1e2-1e3) operations); JAX at float32 to the documented
~1e-5 relative floor of the float32 forward model (CLAUDE.md, Precision). The resolution
check on the chosen SPS grid (band integrals against a converged fine grid) is a
server cell, not a unit test.
"""

import copy
import importlib.util
import os

import numpy as np
import pytest

QSOGEN_DIR = os.environ.get("QSOGEN_DIR")
pytestmark = pytest.mark.skipif(not QSOGEN_DIR or not os.path.isdir(QSOGEN_DIR),
                                reason="set QSOGEN_DIR to a QSOGen checkout")

from spased.spectral import ModelComponents, DustAttenuation, Screen  # noqa: E402
from spased.spectral import agn as agn_module  # noqa: E402
from spased.spectral.agn import QSOGenAGN, qsogen_table  # noqa: E402
from spased.sources.constants import lightspeed  # noqa: E402

RTOL64 = 1e3 * np.finfo(np.float64).eps
RTOL32 = 1e-5
LN10 = np.log(10.0)

QSOGEN_GRID = np.logspace(2.95, 4.48, num=20001, endpoint=True)     # QSOGen's default
COARSE_GRID = np.logspace(np.log10(900.0), np.log10(31000.0), 701)
_rng = np.random.default_rng(20261118)
IRREGULAR_GRID = np.unique(np.concatenate([_rng.uniform(900.0, 31000.0, 3000),
                                           [5500.0, 6000.0, 7000.0, 1350.0]]))
GRIDS = {"qsogen": QSOGEN_GRID, "coarse": COARSE_GRID, "irregular": IRREGULAR_GRID}

# spaSED parameter <- QSOGen keyword
PARAM_MAP = {"plslp1": "agn_alpha_nu_blue", "plslp2": "agn_alpha_nu_red", "tbb": "agn_tbb",
             "bbnorm": "agn_bbnorm", "scal_halpha": "agn_scal_halpha",
             "scal_lya": "agn_scal_lya", "scal_nlr": "agn_scal_nlr"}


@pytest.fixture(scope="module")
def table(tmp_path_factory):
    from spased.spectral.builders.agn import build_qsogen_table
    return build_qsogen_table(QSOGEN_DIR, out=str(tmp_path_factory.mktemp("qsogen") / "t21.npz"))


@pytest.fixture(autouse=True)
def _default_table(table, monkeypatch):
    # the temple21_qso curve and QSOGenAGN() read the default table
    monkeypatch.setattr(agn_module, "DEFAULT_QSOGEN_TABLE", table)


@pytest.fixture(scope="module")
def upstream(table):
    """``run(wave, z, ebv, **kw)`` -> unmodified ``Quasar_sed`` with the table's
    parameters (no config.py import), without host and IGM."""
    spec = importlib.util.spec_from_file_location("_qsosed_reference",
                                                  os.path.join(QSOGEN_DIR, "qsosed.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    arrays, meta = qsogen_table(table)
    params = dict(meta["params"])
    params.update(
        emline_template=np.vstack([arrays[k] for k in ("wave", "median", "continuum", "peaky",
                                                       "windy", "narrow")]),
        reddening_curve=np.vstack([arrays["ext_wave"], arrays["ext_e"]]),
        galaxy_template=None, zlum_lumval=np.vstack([arrays["zlum"], arrays["lumval"]]),
        emline_type=None, M_i=None, bcnorm=False, lyForest=False, gflag=False)

    def run(wave, z=2.0, ebv=0.0, **kw):
        return mod.Quasar_sed(z=z, LogL3000=None, wavlen=np.asarray(wave, dtype=float),
                              ebv=ebv, params=params, **kw)
    return run


def _ours(wave, params, extra=(), **opts):
    comp = QSOGenAGN(**opts)
    sm = ModelComponents([comp, *extra], wave=wave)
    return sm.evaluate(params, n_pix=1, xp=np).lnu[0], comp, sm


def _our_params(kw, log_l=10.0):
    p = {"log_lagn_5500": log_l}
    for k, v in kw.items():
        if k in PARAM_MAP:
            p[PARAM_MAP[k]] = v
    if "scal_emline" in kw:
        p["agn_line_scale"] = abs(kw["scal_emline"])
    return p


def _compare_same_grid(upstream, wave, kw, z=2.0, zred_param=False):
    """Our spectrum and upstream's, both as F_nu normalised by the pre-line
    continuum at the grid point nearest 5500 AA, on the template support."""
    mode = "intensity" if kw.get("scal_emline", -1.0) >= 0 else "ew"
    up_full = upstream(wave, z=z, **kw)
    up_cont = upstream(wave, z=z, **{**kw, "scal_emline": 0.0})
    w = np.asarray(wave, dtype=float)
    up_full_nu, up_cont_nu = up_full.flux * w**2, up_cont.flux * w**2
    opts = {"line_scaling": mode}
    if "emline_type" in kw:
        opts["emline_type"] = kw["emline_type"]
    elif "M_i" in kw:
        opts["M_i"] = kw["M_i"]
    params = _our_params(kw)
    if zred_param:
        params["zred"] = z
    ours, comp, _ = _ours(w, params, **opts)
    ours_cont, _, _ = _ours(w, {**params, "agn_line_scale": 0.0}, **opts)
    ref = int(np.argmin(np.abs(w - 5500.0)))
    lo, hi = comp.valid_wave
    inside = (w >= lo) & (w <= hi)
    a = ours[inside] / ours_cont[ref]
    b = up_full_nu[inside] / up_cont_nu[ref]
    return np.max(np.abs(a - b)) / np.max(np.abs(b)), ours, inside, up_full


# ---------------------------------------------------------------------------
# V1: parity with unmodified QSOGen
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("grid", list(GRIDS))
@pytest.mark.parametrize("scal_emline", [-0.9936, 0.9936])
@pytest.mark.parametrize("t", [-2.5, -2.0, -1.0, -0.3, 0.0, 0.5, 1.0, 3.0, 4.0])
def test_line_types(upstream, grid, scal_emline, t):
    dev, *_ = _compare_same_grid(upstream, GRIDS[grid],
                                 {"emline_type": t, "scal_emline": scal_emline})
    assert dev < RTOL64


VARIANTS = [
    {"scal_nlr": 0.0}, {"scal_nlr": 3.0},
    {"scal_halpha": 2.5}, {"scal_lya": 0.4}, {"scal_halpha": 0.3, "scal_lya": 2.0},
    {"bbnorm": 0.0}, {"bbnorm": 10.0}, {"bbnorm": -1.0},
    {"plslp1": -0.6, "plslp2": 0.9}, {"tbb": 900.0}, {"tbb": 1800.0},
    {"scal_emline_abs": 2.0}, {"scal_emline_abs": 6.0},       # strong lines: clipping active
]


@pytest.mark.parametrize("grid", list(GRIDS))
@pytest.mark.parametrize("mode", ["ew", "intensity"])
@pytest.mark.parametrize("t", [-2.0, 0.0, 3.0])
@pytest.mark.parametrize("variant", range(len(VARIANTS)))
def test_parameter_variants(upstream, grid, mode, t, variant):
    kw = dict(VARIANTS[variant])
    s = kw.pop("scal_emline_abs", 0.9936)
    kw["scal_emline"] = -s if mode == "ew" else s
    kw["emline_type"] = t
    dev, *_ = _compare_same_grid(upstream, GRIDS[grid], kw)
    assert dev < RTOL64


@pytest.mark.parametrize("z", [0.0, 0.1, 0.23, 0.7, 1.0, 2.2, 3.15, 4.5, 6.0])
def test_line_type_selector(upstream, z):
    """M_i(z) table with endpoint clamping; QSOGen sets emline_type itself."""
    up = upstream(COARSE_GRID, z=z)
    comp = QSOGenAGN()
    assert abs(comp.line_type(z) - up.emline_type) <= RTOL64 * max(1.0, abs(up.emline_type))
    dev, *_ = _compare_same_grid(upstream, COARSE_GRID, {"scal_emline": -0.9936}, z=z,
                                 zred_param=True)
    assert dev < RTOL64


@pytest.mark.parametrize("m_i", [-24.0, -27.0, -29.0])
def test_custom_m_i(upstream, m_i):
    """A custom M_i overrides the table and fixes t whatever the redshift."""
    t_up = [upstream(COARSE_GRID, z=z, M_i=m_i).emline_type for z in (0.5, 2.0, 4.0)]
    comp = QSOGenAGN(M_i=m_i)
    assert "zred" not in [s.name for s in comp.parameters]
    for t in t_up:
        assert abs(comp.line_type() - t) <= RTOL64 * max(1.0, abs(t))
    dev, *_ = _compare_same_grid(upstream, COARSE_GRID, {"M_i": m_i, "scal_emline": -0.9936})
    assert dev < RTOL64


def test_amplitude_and_host_independence():
    """Linear in 10**log_lagn_5500 (the emulator's amplitude); t does not depend on it."""
    p = {"log_lagn_5500": 9.0, "zred": 2.0}
    a, _, _ = _ours(COARSE_GRID, p)
    b, _, _ = _ours(COARSE_GRID, {**p, "log_lagn_5500": 10.5})
    np.testing.assert_allclose(b, a * 10**1.5, rtol=RTOL64, atol=0)


def test_support_and_normalisation():
    """Zero outside 979.3-30000 AA (D3); lambda L_lambda(5500) of the pre-line continuum."""
    wave = np.unique(np.concatenate([np.logspace(2.0, 5.0, 4000), [5500.0]]))
    log_l = 10.3
    for opts in ({}, {"lines": False}, {"hot_dust": False}):
        # line scale 0: the pre-line continuum (parameters a component lacks are ignored)
        lnu, comp, _ = _ours(wave, {"log_lagn_5500": log_l, "zred": 1.0, "agn_line_scale": 0.0},
                             **opts)
        lo, hi = comp.valid_wave
        assert np.all(lnu[(wave < lo) | (wave > hi)] == 0.0)
        assert np.all(lnu[(wave >= lo) & (wave <= hi)] > 0.0)
        i = int(np.flatnonzero(wave == 5500.0)[0])
        np.testing.assert_allclose(lnu[i] * lightspeed / 5500.0, 10**log_l, rtol=RTOL64)


def _upstream_power_law(w, plslp1, plslp2, plstep, plbrk1, plbrk3, wavnrm=5500.0):
    """QSOGen's set_continuum, transcribed (F_nu, 1 at wavnrm)."""
    sl1, sl2 = -plslp1, -plslp2
    const2 = 1.0 / wavnrm**sl2
    const1 = const2 * plbrk1**sl2 / plbrk1**sl1
    sl3 = sl1 - plstep
    const3 = const1 * plbrk3**sl1 / plbrk3**sl3
    return np.where(w < plbrk3, const3 * w**sl3,
                    np.where(w < plbrk1, const1 * w**sl1, const2 * w**sl2))


@pytest.mark.parametrize("slopes", [(-0.349, 0.593), (-0.6, 0.9), (1.0, 1.0), (-1.0, 0.0)])
def test_lbol_disk_analytic(table, slopes):
    """agn_lbol_disk = int L_nu,PL dnu over the support (quad reference), on any grid."""
    from scipy.integrate import quad
    arrays, meta = qsogen_table(table)
    par = meta["params"]
    log_l = 10.0
    for wave in (COARSE_GRID, IRREGULAR_GRID):
        comp = QSOGenAGN(lines=False, hot_dust=False)
        sm = ModelComponents([comp], wave=wave)
        comp.consumed = {"agn_lbol_disk"}
        out = sm.evaluate({"log_lagn_5500": log_l, "agn_alpha_nu_blue": slopes[0],
                           "agn_alpha_nu_red": slopes[1]}, n_pix=1, xp=np)
        got = float(np.ravel(out.quantities["qsogen.agn_lbol_disk"])[0])
        P = lambda w: _upstream_power_law(w, slopes[0], slopes[1], par["plstep"],
                                          par["plbrk1"], par["plbrk3"])
        lo, hi = comp.valid_wave
        edges = sorted({lo, hi, *(b for b in (par["plbrk3"], par["plbrk1"]) if lo < b < hi)})
        ref = sum(quad(lambda w: P(w) * lightspeed / w**2, a, b, epsabs=0, epsrel=1e-13)[0]
                  for a, b in zip(edges[:-1], edges[1:]))
        amp = 10**log_l * 5500.0 / lightspeed / float(P(np.array(5500.0)))
        np.testing.assert_allclose(got, amp * ref, rtol=1e-11)


def test_reddening_matches_redden_spectrum(upstream):
    """Screen('dust4', 'temple21_qso') with dust4 = 0.4 ln10 3.1 E(B-V) == redden_spectrum."""
    ebv = 0.2
    wave = COARSE_GRID
    up0, up1 = upstream(wave, emline_type=0.5), upstream(wave, emline_type=0.5, ebv=ebv)
    dust = DustAttenuation("calzetti", screens={"agn": Screen("dust4", "temple21_qso")})
    p = {"log_lagn_5500": 10.0, "dust2": 0.0}
    a, comp, _ = _ours(wave, {**p, "dust4": 0.0}, extra=[dust], emline_type=0.5)
    b, _, _ = _ours(wave, {**p, "dust4": 0.4 * LN10 * 3.1 * ebv},
                    extra=[DustAttenuation("calzetti",
                                           screens={"agn": Screen("dust4", "temple21_qso")})],
                    emline_type=0.5)
    lo, hi = comp.valid_wave
    inside = (wave >= lo) & (wave <= hi) & (up0.flux > 0)
    np.testing.assert_allclose(b[inside] / a[inside], up1.flux[inside] / up0.flux[inside],
                               rtol=RTOL64, atol=0)


@pytest.mark.parametrize("mode", ["ew", "intensity"])
@pytest.mark.parametrize("cut", [(1300.0, 5000.0), (6500.0, 9000.0), (900.0, 6100.0)])
def test_trimmed_grid_keeps_full_grid_anchors(mode, cut):
    """A restricted copy (as ModelComponents.restrict_wave makes) agrees on common points,
    also when the range excludes the window edges or the 5500 AA anchor."""
    wave = COARSE_GRID
    p = {"log_lagn_5500": 10.0, "zred": 2.0, "agn_scal_halpha": 2.0, "agn_scal_lya": 0.5}
    full, comp, _ = _ours(wave, p, line_scaling=mode)
    keep = (wave >= cut[0]) & (wave <= cut[1])
    nc = copy.copy(comp)
    nc._consts = {}
    sub = ModelComponents([nc], wave=wave[keep]).evaluate(p, n_pix=1, xp=np).lnu[0]
    np.testing.assert_allclose(sub, full[keep], rtol=RTOL64, atol=0)


def test_setup_does_the_wavelength_work(monkeypatch):
    """No wavelength search or interpolation per evaluation (fixed M_i)."""
    p = {"log_lagn_5500": 10.0}
    for mode in ("ew", "intensity"):
        comp = QSOGenAGN(M_i=-26.0, line_scaling=mode)
        sm = ModelComponents([comp], wave=COARSE_GRID)

        def fail(*a, **k):
            raise AssertionError("wavelength interpolation/search at evaluation")
        with monkeypatch.context() as m:
            m.setattr(np, "interp", fail)
            m.setattr(np, "searchsorted", fail)
            sm.evaluate(p, n_pix=1, xp=np)


def test_refuses_duplicates():
    from spased.spectral import AGNDisk, AGNLines, AGNBalmerContinuum
    with pytest.raises(ValueError, match="duplicates"):    # own channel: past the channel check
        ModelComponents([QSOGenAGN(), AGNDisk(channel="agn_disk")], wave=COARSE_GRID)
    with pytest.raises(ValueError, match="duplicates"):
        ModelComponents([QSOGenAGN(), AGNBalmerContinuum()], wave=COARSE_GRID)
    with pytest.raises(ValueError, match="narrow_lines=False"):
        ModelComponents([QSOGenAGN(), AGNLines(normalization="disk")], wave=COARSE_GRID)
    ModelComponents([QSOGenAGN(narrow_lines=False), AGNLines(normalization="disk")],
                    wave=COARSE_GRID)
    ModelComponents([QSOGenAGN(lines=False), AGNBalmerContinuum()], wave=COARSE_GRID)


def test_support_warning():
    """Model._check_wave_support: one record per affected band, response fraction."""
    from types import SimpleNamespace
    from spased.models.jax_scene_model import Model
    sm = ModelComponents([QSOGenAGN(M_i=-26.0)], wave=COARSE_GRID)
    w = np.linspace(3000.0, 5000.0, 201)
    band = lambda name, t: SimpleNamespace(filter_name=name,
                                           _filter=SimpleNamespace(wavelength=w, transmission=t))
    obs = [band("inside", np.where(w > 4000.0, 1.0, 0.0)),        # rest 1143-1429 AA at z 2.5
           band("edge", np.where(w < 3500.0, 1.0, 0.0))]          # rest 857-1000 AA
    with pytest.warns(UserWarning, match="band 'edge'"):
        rec = Model._check_wave_support(None, sm, obs, 2.5, False)
    assert [r["band"] for r in rec] == ["edge"]
    assert 0.0 < rec[0]["response_outside"] < 1.0
    rec_low = Model._check_wave_support(None, sm, obs, 1.0, False)   # rest 1500-2500 AA
    assert rec_low == []


# ---------------------------------------------------------------------------
# V2: JAX at float32
# ---------------------------------------------------------------------------

def _jax_case(mode, **opts):
    import jax
    import jax.numpy as jnp
    comp = QSOGenAGN(line_scaling=mode, **opts)
    sm = ModelComponents([comp], wave=COARSE_GRID)
    names = [s.name for s in comp.parameters]

    def lnu(vals):
        p = {k: v for k, v in zip(names, vals)}
        return sm.evaluate(p, n_pix=2, xp=jnp).lnu
    return sm, names, jax.jit(lnu)


@pytest.mark.parametrize("mode", ["ew", "intensity"])
@pytest.mark.parametrize("case", [
    {"M_i": -27.0},                                            # t = 0, the mixture's knot
    {"zred": 2.0},                                             # selector from zred
    {"M_i": -29.0, "agn_line_scale": 6.0, "agn_bbnorm": 0.0},  # clipping active, bbnorm at 0
    {"M_i": -20.0, "agn_scal_nlr": 0.0, "agn_tbb": 900.0},
])
def test_jax_matches_numpy_and_gradients_finite(mode, case):
    import jax
    import jax.numpy as jnp
    case = dict(case)
    opts = {"M_i": case.pop("M_i")} if "M_i" in case else {}
    sm, names, f = _jax_case(mode, **opts)
    defaults = {s.name: s.default for s in sm.components[0].parameters}
    vals = []
    for n in names:
        v = case.get(n, 10.0 if n == "log_lagn_5500" else defaults[n])
        shared = next(s for s in sm.components[0].parameters if s.name == n).shared
        vals.append(jnp.asarray(v, dtype=jnp.float32) if shared else
                    jnp.asarray([v, v + (0.3 if n == "log_lagn_5500" else 0.0)], dtype=jnp.float32))
    got = np.asarray(f(vals), dtype=float)
    ref = sm.evaluate({n: np.asarray(v, dtype=float) for n, v in zip(names, vals)},
                      n_pix=2, xp=np).lnu
    assert np.max(np.abs(got - ref)) / np.max(np.abs(ref)) < RTOL32

    weights = jnp.asarray(np.random.default_rng(1).uniform(0, 1, COARSE_GRID.size),
                          dtype=jnp.float32)
    peak = float(np.max(ref))

    def loss(vals):
        return jnp.sum(f(vals) / peak * weights)
    grads = jax.grad(loss)(vals)
    for n, g in zip(names, grads):
        assert np.all(np.isfinite(np.asarray(g))), n


# ---------------------------------------------------------------------------
# AGNScatteredLight (Stepney et al. 2024): F = F_int e^-tau + f F_int, per pixel
# ---------------------------------------------------------------------------

def _qso_dust():
    return DustAttenuation("calzetti", screens={"agn": Screen("dust4", "temple21_qso")})


def test_scattered_light_known_answer():
    """Total = the attenuated QSOGen SED + agn_f_scat x the intrinsic one, pixel by pixel;
    the scattered channel sees no dust and does not change L_absorbed."""
    from spased.spectral import AGNScatteredLight, Derived
    wave = COARSE_GRID
    f = np.array([0.0, 4.5e-4, 0.1])
    p = {"log_lagn_5500": np.array([10.0, 11.0, 9.5]), "dust2": 0.3, "dust4": 2.0}
    labs = Derived(lambda p, q, xp: {"labs": q["L_absorbed"]}, requires=["L_absorbed"],
                   outputs_quantities=["labs"], name="labs")
    run = lambda comps, params: ModelComponents(comps, wave=wave).evaluate(params, n_pix=3,
                                                                          xp=np)
    direct = run([QSOGenAGN(M_i=-26.0), _qso_dust(), labs], p)
    intrinsic = run([QSOGenAGN(M_i=-26.0)], p).lnu
    out = run([QSOGenAGN(M_i=-26.0), AGNScatteredLight(fraction="linear"), _qso_dust(), labs],
              {**p, "agn_f_scat": f})
    np.testing.assert_allclose(out.lnu, direct.lnu + f[:, None] * intrinsic,
                               rtol=RTOL64, atol=0)
    np.testing.assert_array_equal(out.lnu[0], direct.lnu[0])     # f = 0: no change
    np.testing.assert_allclose(out.quantities["labs.labs"], direct.quantities["labs.labs"],
                               rtol=RTOL64, atol=0)


def test_scattered_light_log_fraction():
    """fraction="log" (the default): log_agn_f_scat = log10 agn_f_scat gives the same
    spectrum."""
    from spased.spectral import AGNScatteredLight
    f = np.array([4.5e-4, 0.1])
    p = {"log_lagn_5500": np.array([10.0, 11.0]), "dust2": 0.3, "dust4": 2.0}
    run = lambda frac, extra: ModelComponents(
        [QSOGenAGN(M_i=-26.0), AGNScatteredLight(**frac), _qso_dust()],
        wave=COARSE_GRID).evaluate({**p, **extra}, n_pix=2, xp=np).lnu
    assert AGNScatteredLight().parameters[0].name == "log_agn_f_scat"
    np.testing.assert_allclose(run({}, {"log_agn_f_scat": np.log10(f)}),
                               run({"fraction": "linear"}, {"agn_f_scat": f}),
                               rtol=1e-12, atol=0)


def test_scattered_light_refusals():
    from spased.spectral import AGNScatteredLight, AGNLines
    with pytest.raises(ValueError, match="before every other stage"):
        ModelComponents([QSOGenAGN(), _qso_dust(), AGNScatteredLight()], wave=COARSE_GRID)
    with pytest.raises(ValueError, match="not produced"):
        ModelComponents([QSOGenAGN(channel="qso"), AGNScatteredLight()], wave=COARSE_GRID)
    with pytest.raises(NotImplementedError, match="line channel"):
        ModelComponents([QSOGenAGN(narrow_lines=False), AGNLines(normalization="disk"),
                         AGNScatteredLight(source_channels=("agn", "agn_lines"))],
                        wave=COARSE_GRID)
