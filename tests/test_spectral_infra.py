"""Tests for spaSED Phase-0 infrastructure: parameter renaming, finite line
widths in the filter projection, and the ``spectral/data.py`` table registry.

Numpy-only where possible; the filter-projection (Gauss-Hermite) tests need
JAX and are skipped if it isn't installed.
"""

import os
import json

import numpy as np
import pytest

from spased.spectral import SpectralModel, NebularLines, AGNDisk, AGNLines
from spased.spectral.base import Emitter, Parameter, ChannelInfo, Output

try:
    import jax
    import jax.numpy as jnp
    HAS_JAX = True
except ImportError:
    HAS_JAX = False

needs_jax = pytest.mark.skipif(not HAS_JAX, reason="JAX not installed")


def _wave():
    return np.logspace(3.0, 5.0, 50)


class OneLine(Emitter):
    """Minimal single-line emitter for line-union / width tests."""

    def __init__(self, name, channel, width=None, wave=5000.0, amp_name="amp"):
        super().__init__(name=name)
        self._channel = channel
        self._wave = float(wave)
        self.channels = {channel: ChannelInfo("lines", False, width=width)}
        self.parameters = [Parameter(amp_name, 0.0)]
        self._amp_name = amp_name

    def line_wavelengths(self, channel):
        return np.array([self._wave])

    def __call__(self, p, q, ctx, xp):
        return Output(lines={self._channel: p[self._amp_name][:, None]})


# ----------------------------------------------------------------------------
# 0.1 per-instance parameter renaming
# ----------------------------------------------------------------------------

def test_rename_params_independent_instances():
    """Two AGNLines with a renamed parameter respond independently.

    Reproduces the bug the renaming mechanism fixes: two instances of the
    same class both reading ``log_lhbeta_agn`` used to be silently tied.
    """
    narrow = AGNLines(normalization="absolute", name="agn_lines_narrow",
                      channel="agn_lines_narrow")
    broad = AGNLines(normalization="absolute", name="agn_lines_broad",
                     channel="agn_lines_broad")
    broad.rename_params({"log_lhbeta_agn": "log_lhbeta_broad_agn"})

    sm = SpectralModel([narrow, broad], wave=_wave())
    assert "log_lhbeta_agn" in sm.parameters
    assert "log_lhbeta_broad_agn" in sm.parameters
    assert sm._param_owners["log_lhbeta_agn"] == ["agn_lines_narrow"]
    assert sm._param_owners["log_lhbeta_broad_agn"] == ["agn_lines_broad"]

    # describe() and scene_configs() see only the external name
    text = sm.describe()
    assert "log_lhbeta_broad_agn" in text
    assert "agn_lines_broad" in text
    shared, spatial = sm.scene_configs(free={})
    assert "log_lhbeta_broad_agn" in shared
    assert "log_lhbeta_agn" in shared

    out1 = sm.evaluate(dict(log_lhbeta_agn=5.0, log_lhbeta_broad_agn=3.0), n_pix=1)
    out2 = sm.evaluate(dict(log_lhbeta_agn=5.0, log_lhbeta_broad_agn=6.0), n_pix=1)
    delta = np.asarray(out2.line_lum - out1.line_lum)[0]
    order = np.argsort(broad._wave)
    expected = (10**6.0 - 10**3.0) * np.asarray(broad._ratio)[order]
    np.testing.assert_allclose(delta, expected, rtol=1e-6)

    # narrow's own contribution is unaffected by the broad parameter
    out3 = sm.evaluate(dict(log_lhbeta_agn=5.0, log_lhbeta_broad_agn=3.0), n_pix=1)
    np.testing.assert_allclose(np.asarray(out3.line_lum), np.asarray(out1.line_lum))


def test_rename_params_unknown_raises():
    comp = AGNLines(normalization="absolute")
    with pytest.raises(ValueError, match="unknown parameter"):
        comp.rename_params({"not_a_parameter": "whatever"})


def test_rename_params_onto_shared_name_reties():
    """Renaming two components onto the same new name re-ties them (allowed)."""
    a = AGNLines(normalization="absolute", name="a", channel="a_lines")
    b = AGNLines(normalization="absolute", name="b", channel="b_lines")
    a.rename_params({"log_lhbeta_agn": "log_lhbeta_shared"})
    b.rename_params({"log_lhbeta_agn": "log_lhbeta_shared"})
    sm = SpectralModel([a, b], wave=_wave())
    assert "log_lhbeta_shared" in sm.parameters
    assert "log_lhbeta_agn" not in sm.parameters
    assert sorted(sm._param_owners["log_lhbeta_shared"]) == ["a", "b"]

    out = sm.evaluate(dict(log_lhbeta_shared=4.0), n_pix=1)
    order_a = np.argsort(a._wave)
    order_b = np.argsort(b._wave)
    expected = 10**4.0 * (np.asarray(a._ratio)[order_a] + np.asarray(b._ratio)[order_b])
    np.testing.assert_allclose(np.asarray(out.line_lum)[0], expected, rtol=1e-6)


def test_rename_params_conflicting_retie_raises():
    """Renaming onto a name with an incompatible declaration raises, like
    any other same-name parameter conflict."""
    class TwoComp(Emitter):
        def __init__(self, name, pname, n):
            super().__init__(name=name)
            self.channels = {}
            self.parameters = [Parameter(pname, 0.0, n=n)]

        def __call__(self, p, q, ctx, xp):
            return Output()

    a = TwoComp("a", "x", n=2)
    b = AGNLines(normalization="absolute", name="b", channel="b_lines")
    b.rename_params({"log_lhbeta_agn": "x"})   # n=1, conflicts with a's n=2
    with pytest.raises(ValueError, match="declared inconsistently"):
        SpectralModel([a, b], wave=_wave())


def test_rename_params_chained():
    """A second rename_params call on an already-renamed parameter still
    resolves back to the original, hardcoded name for __call__."""
    comp = AGNLines(normalization="absolute", name="agn", channel="agn_lines")
    comp.rename_params({"log_lhbeta_agn": "step1"})
    comp.rename_params({"step1": "step2"})
    assert comp._param_rename == {"log_lhbeta_agn": "step2"}
    sm = SpectralModel([comp], wave=_wave())
    assert "step2" in sm.parameters
    out = sm.evaluate(dict(step2=2.0), n_pix=1)
    assert np.all(np.asarray(out.line_lum) > 0)


def test_existing_per_class_rename_kwarg_still_works():
    """NebularLines(gas_logz=...) predates the generic mechanism and must
    keep working unchanged."""
    nl = NebularLines(gas_logz="gas_logz_lines")
    assert nl.gas_logz_name == "gas_logz_lines"
    assert any(p.name == "gas_logz_lines" for p in nl.parameters)
    assert not any(p.name == "gas_logz" for p in nl.parameters)


# ----------------------------------------------------------------------------
# 0.3 finite line widths: line union
# ----------------------------------------------------------------------------

def test_line_union_different_widths_not_merged():
    narrow = OneLine("narrow", "narrow_line", width=None, amp_name="amp_n")
    broad = OneLine("broad", "broad_line", width=3000.0, amp_name="amp_b")
    sm = SpectralModel([narrow, broad], wave=_wave())
    assert len(sm.line_wave) == 2
    assert list(sm.line_width) == [None, 3000.0]


def test_line_union_same_width_merges():
    a = OneLine("a", "a_line", width=None, amp_name="amp_a")
    b = OneLine("b", "b_line", width=None, amp_name="amp_b")
    sm = SpectralModel([a, b], wave=_wave())
    assert len(sm.line_wave) == 1
    assert sm.line_width == [None]


def test_line_width_parameter_must_be_shared():
    comp = OneLine("comp", "ln", width="fwhm_kms")
    comp.parameters.append(Parameter("fwhm_kms", 100.0, shared=False))
    with pytest.raises(ValueError, match="must be shared"):
        SpectralModel([comp], wave=_wave())


def test_line_width_parameter_unknown_raises():
    comp = OneLine("comp", "ln", width="not_a_param")
    with pytest.raises(ValueError, match="not a parameter"):
        SpectralModel([comp], wave=_wave())


def test_line_width_shared_parameter_ok():
    comp = OneLine("comp", "ln", width="fwhm_kms")
    comp.parameters.append(Parameter("fwhm_kms", 100.0, shared=True))
    sm = SpectralModel([comp], wave=_wave())
    assert sm.line_width == ["fwhm_kms"]


# ----------------------------------------------------------------------------
# 0.3 finite line widths: filter projection (needs JAX)
# ----------------------------------------------------------------------------

@needs_jax
def test_line_filter_matrix_zero_width_matches_delta():
    from spased.models.jax_scene_model import _line_filter_matrix
    wave = jnp.linspace(4000.0, 6000.0, 2000)
    trans = jnp.where((wave > 4800) & (wave < 5200), 1.0, 0.0)
    filters = ((wave, trans),)
    abc = (3631.0,)
    line_wave_obs = jnp.array([5000.0, 4900.0, 5199.0])

    delta = _line_filter_matrix(line_wave_obs, filters, abc)
    zero_sigma = _line_filter_matrix(line_wave_obs, filters, abc, jnp.zeros(3))
    np.testing.assert_allclose(np.asarray(zero_sigma), np.asarray(delta),
                               rtol=1e-5, atol=1e-10)


@needs_jax
def test_line_filter_matrix_gauss_hermite_vs_bruteforce():
    """Gauss-Hermite quadrature vs a fine-grid brute-force Gaussian integral,
    for a line straddling a steep (but continuous) filter edge."""
    from spased.models.jax_scene_model import _line_filter_matrix

    edge, edge_width, sigma_wave = 5000.0, 50.0, 40.0

    def filter_shape(w):
        # steep rise at `edge`, steep fall further out -- a plausible stand-in
        # for a real (piecewise-linear) bandpass edge, with the transition
        # width comparable to the line's sigma (as for a broad AGN line
        # straddling a real filter cutoff -- both are set by physical scales
        # of tens of Angstrom, not a mathematical step function).
        rise = 1.0 / (1.0 + np.exp(-(w - edge) / edge_width))
        fall = 1.0 / (1.0 + np.exp(-(w - (edge + 800.0)) / edge_width))
        return rise - fall

    wave_np = np.linspace(4000.0, 6000.0, 8000)
    trans_np = filter_shape(wave_np)
    filters = ((jnp.asarray(wave_np), jnp.asarray(trans_np)),)
    abc = (3631.0,)

    line_center = edge + 10.0   # right at the edge
    line_wave_obs = jnp.array([line_center])
    sigma = jnp.array([sigma_wave])
    gh = float(np.asarray(_line_filter_matrix(line_wave_obs, filters, abc, sigma))[0, 0])

    fine = np.linspace(4000.0, 6000.0, 400001)
    T = filter_shape(fine)
    G = (np.exp(-0.5 * ((fine - line_center) / sigma_wave) ** 2)
        / (np.sqrt(2 * np.pi) * sigma_wave))
    brute = (getattr(np, "trapezoid", None) or np.trapz)(T * fine / 3631.0 * G, fine)

    assert abs(gh - brute) / abs(brute) < 1e-4


@needs_jax
def test_line_sigma_wave_obs_none_when_no_widths():
    from spased.models.jax_scene_model import _line_sigma_wave_obs

    class FakeSM:
        line_width = [None, None]

    sigma = _line_sigma_wave_obs(FakeSM(), {}, jnp.array([5000.0, 6000.0]))
    assert sigma is None


@needs_jax
def test_line_sigma_wave_obs_mixed_fixed_and_shared():
    from spased.models.jax_scene_model import _line_sigma_wave_obs, ckms, _FWHM_TO_SIGMA

    from spased.spectral.base import Parameter

    class FakeSM:
        line_width = [None, 3000.0, "agn_blr_fwhm"]
        # the width parameter's spec (shared -> one value for all pixels)
        parameters = {"agn_blr_fwhm": Parameter("agn_blr_fwhm", 4000.0, "km/s",
                                                "broad-line FWHM", shared=True)}

    params = {"agn_blr_fwhm": jnp.array([5000.0])}
    line_wave_obs = jnp.array([5000.0, 6000.0, 7000.0])
    sigma = _line_sigma_wave_obs(FakeSM(), params, line_wave_obs)
    expected = np.array([
        0.0,
        6000.0 * 3000.0 * _FWHM_TO_SIGMA / ckms,
        7000.0 * 5000.0 * _FWHM_TO_SIGMA / ckms,
    ])
    np.testing.assert_allclose(np.asarray(sigma), expected, rtol=1e-6)


# ----------------------------------------------------------------------------
# 0.3 finite line widths: SpectralModel.spectrum() display
# ----------------------------------------------------------------------------

def test_spectrum_uses_channel_width_when_given():
    w = np.linspace(4000.0, 6000.0, 4000)

    fixed = OneLine("fixed", "ln_fixed", width=3000.0, amp_name="amp", wave=5000.0)
    sm_fixed = SpectralModel([fixed], wave=_wave())
    _, lnu_fixed = sm_fixed.spectrum(dict(amp=1e5), n_pix=1, wave=w, line_sigma_kms=100.0)

    delta = OneLine("delta", "ln_delta", width=None, amp_name="amp", wave=5000.0)
    sm_delta = SpectralModel([delta], wave=_wave())
    _, lnu_delta = sm_delta.spectrum(dict(amp=1e5), n_pix=1, wave=w, line_sigma_kms=100.0)

    # a declared FWHM overrides the flat line_sigma_kms display width
    assert not np.allclose(lnu_fixed, lnu_delta)

    # a shared-parameter width, read from params, matches the equivalent
    # fixed-float width numerically
    shared = OneLine("shared", "ln_shared", width="fwhm_kms", amp_name="amp", wave=5000.0)
    shared.parameters.append(Parameter("fwhm_kms", 3000.0, shared=True))
    sm_shared = SpectralModel([shared], wave=_wave())
    _, lnu_shared = sm_shared.spectrum(dict(amp=1e5, fwhm_kms=3000.0), n_pix=1,
                                       wave=w, line_sigma_kms=100.0)
    np.testing.assert_allclose(lnu_shared, lnu_fixed, rtol=1e-8)


# ----------------------------------------------------------------------------
# 0.5 data registry
# ----------------------------------------------------------------------------

def test_data_dir_default_and_env(monkeypatch, tmp_path):
    from spased.spectral.data import data_dir
    monkeypatch.delenv("SPASED_DATA", raising=False)
    assert data_dir() == os.path.join(os.path.expanduser("~"), ".spased")
    monkeypatch.setenv("SPASED_DATA", str(tmp_path))
    assert data_dir() == str(tmp_path)


def test_table_path(monkeypatch, tmp_path):
    from spased.spectral.data import table_path
    monkeypatch.setenv("SPASED_DATA", str(tmp_path))
    assert table_path("fsps_ssp", "demo") == os.path.join(str(tmp_path), "fsps_ssp", "demo.npz")
    assert table_path("fsps_ssp", "demo.npz") == os.path.join(str(tmp_path), "fsps_ssp", "demo.npz")


def test_save_load_table_roundtrip(monkeypatch, tmp_path):
    from spased.spectral.data import table_path, save_table, load_table
    monkeypatch.setenv("SPASED_DATA", str(tmp_path))
    arrays = dict(wave=np.linspace(1000.0, 2000.0, 5),
                 values=np.arange(15.0).reshape(3, 5))
    meta = dict(schema={"name": "test_table", "version": 1},
               source={"code": "test_spectral_infra", "version": "0"},
               libraries={"fsps": "3.2"})
    path = table_path("misc", "demo")
    h = save_table(path, arrays, meta)
    assert os.path.exists(path)

    loaded_arrays, loaded_meta = load_table(path)
    assert set(loaded_arrays) == set(arrays)
    np.testing.assert_allclose(loaded_arrays["wave"], arrays["wave"])
    np.testing.assert_allclose(loaded_arrays["values"], arrays["values"])
    assert loaded_meta["content_hash"] == h
    assert loaded_meta["schema"] == {"name": "test_table", "version": 1}
    assert loaded_meta["libraries"]["fsps"] == "3.2"


def test_load_table_missing_file_raises(tmp_path):
    from spased.spectral.data import load_table
    with pytest.raises(FileNotFoundError):
        load_table(str(tmp_path / "does_not_exist.npz"))


def test_load_table_expect_mismatch_raises(tmp_path):
    from spased.spectral.data import save_table, load_table, MetaMismatchError
    path = str(tmp_path / "t.npz")
    save_table(path, dict(x=np.arange(3.0)), dict(libraries={"fsps": "3.2"}))

    with pytest.raises(MetaMismatchError):
        load_table(path, expect={"libraries": {"fsps": "3.3"}})
    with pytest.raises(MetaMismatchError):
        load_table(path, expect={"libraries": {"imf_type": 1}})

    arrays, meta = load_table(path, expect={"libraries": {"fsps": "3.2"}})
    assert meta["libraries"]["fsps"] == "3.2"


def _ssp_grid_arrays():
    return dict(
        wave=np.linspace(3000.0, 9000.0, 10),
        logzsol=np.array([-1.0, 0.0]),
        logage=np.array([6.0, 7.0, 8.0]),
        lnu=np.zeros((2, 3, 10)),
        mass_surviving=np.zeros((2, 3)),
        lbol=np.zeros((2, 3)),
        log_qh=np.zeros((2, 3)),
    )


def test_schema_validation_catches_wrong_shapes():
    from spased.spectral.data import validate, SchemaError
    arrays = _ssp_grid_arrays()
    assert validate("fsps_ssp_grid", arrays)

    bad = dict(arrays, lnu=np.zeros((2, 3, 11)))   # n_wave mismatch
    with pytest.raises(SchemaError):
        validate("fsps_ssp_grid", bad)

    missing = dict(arrays)
    del missing["lbol"]
    with pytest.raises(SchemaError):
        validate("fsps_ssp_grid", missing)

    wrong_rank = dict(arrays, mass_surviving=np.zeros((2, 3, 1)))
    with pytest.raises(SchemaError):
        validate("fsps_ssp_grid", wrong_rank)


def test_schema_validation_bin_basis_literal_and_scalar_axes():
    from spased.spectral.data import validate, SchemaError
    arrays = dict(
        wave=np.linspace(3000.0, 9000.0, 8),
        logzsol=np.array([-1.0, 0.0]),
        agebins=np.array([[6.0, 7.0], [7.0, 8.0], [8.0, 9.0]]),
        zred=np.array(0.1),
        t_esc_yr=np.array(1e7),
        lnu_young=np.zeros((2, 3, 8)),
        lnu_old=np.zeros((2, 3, 8)),
        mass_surviving=np.zeros((2, 3)),
        lbol=np.zeros((2, 3)),
    )
    assert validate("fsps_bin_basis", arrays)
    bad = dict(arrays, agebins=np.zeros((3, 3)))   # literal axis (2) violated
    with pytest.raises(SchemaError):
        validate("fsps_bin_basis", bad)


def test_schema_nd_template_and_line_list():
    from spased.spectral.data import validate, SchemaError
    arrays = dict(axis_names=np.array(["umin", "qpah"]),
                 umin=np.array([0.1, 1.0, 25.0]),
                 qpah=np.array([0.5, 4.0]),
                 wave=np.linspace(1.0, 1000.0, 20),
                 values=np.zeros((3, 2, 20)))
    assert validate("nd_template", arrays)
    bad = dict(arrays, values=np.zeros((3, 2, 19)))
    with pytest.raises(SchemaError):
        validate("nd_template", bad)

    lines = dict(names=np.array(["Ha", "Hb"]), wave=np.array([6563.0, 4861.0]),
                ratio=np.array([2.86, 1.0]))
    assert validate("line_list", lines)
    bad_lines = dict(lines, ratio=np.array([2.86]))
    with pytest.raises(SchemaError):
        validate("line_list", bad_lines)


def test_unknown_schema_raises():
    from spased.spectral.data import validate, SchemaError
    with pytest.raises(SchemaError):
        validate("not_a_schema", {})
