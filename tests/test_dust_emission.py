"""Analytic and N-D template dust emission (no external data needed)."""

import numpy as np
import pytest

from spased.spectral import data
from spased.spectral.base import SpectralModel, param_quantity
from spased.spectral.dust_emission import (ln_planck_nu, ModifiedBlackbody, Casey12,
                                           TwoComponentDust, NDTemplateDust, _nu_weights)

WAVE = np.logspace(3, 7.5, 3000)      # 0.1 um - 3 cm
W_NU = _nu_weights(WAVE)


def _model(*comps):
    stubs = [param_quantity("L_absorbed", "labs"),
             param_quantity("L_absorbed_birth", "labs_bc"),
             param_quantity("L_absorbed_diffuse", "labs_ism")]
    return SpectralModel(stubs + list(comps), wave=WAVE)


def _integral(out):
    return np.asarray(out.lnu) @ W_NU


def test_planck_extremes_finite():
    T = np.array([10.0, 3000.0])
    ln = ln_planck_nu(np.array([1e3, 1e8]), T, np)
    assert np.all(np.isfinite(ln))
    # Rayleigh-Jeans: ln B_nu = ln(2 nu^2 k T / c^2) - x/2 + O(x^2), x = h nu / k T;
    # at 10-20 cm and 100 K, x/2 ~ 4-7e-4, so include it
    lam = np.array([1e9, 2e9])
    x = 1.438777e8 / (lam * 100.0)
    rj = ln_planck_nu(lam, np.array([100.0]), np)[0] + 2 * np.log(lam / 1e4) + x / 2
    assert abs(rj[1] - rj[0]) < 1e-5


@pytest.mark.parametrize("comp", [ModifiedBlackbody(), ModifiedBlackbody(lambda0=200.0),
                                  Casey12(), Casey12(lambda0=None)])
def test_energy_conservation(comp):
    sm = _model(comp)
    out = sm.evaluate(dict(labs=np.array([1e10, 3e9])), n_pix=2)
    np.testing.assert_allclose(_integral(out), [1e10, 3e9], rtol=1e-6)


def test_two_component_energy_and_split():
    sm = _model(TwoComponentDust())
    out = sm.evaluate(dict(labs=0.0, labs_bc=2e9, labs_ism=5e9), n_pix=1)
    np.testing.assert_allclose(_integral(out), [7e9], rtol=1e-6)
    cold = sm.evaluate(dict(labs=0.0, labs_bc=0.0, labs_ism=5e9, ism_xi_cold=1.0), n_pix=1)
    peak = WAVE[np.argmax(np.asarray(cold.lnu)[0] * 3e18 / WAVE)]   # nu L_nu peak
    assert 80e4 < peak < 250e4          # ~ 20 K dust peaks near 100-200 um in nu L_nu


def test_casey_smooth_and_positive():
    sm = _model(Casey12())
    lnu = np.asarray(sm.evaluate(dict(labs=1e10), n_pix=1).lnu)[0]
    ir = WAVE > 2e4
    assert np.all(lnu[ir] > 0)
    d2 = np.diff(np.log(lnu[ir]), 2)
    assert np.max(np.abs(d2)) < 0.05


def test_renamed_mbbs_are_independent():
    warm = ModifiedBlackbody(channel="warm", name="warm").rename_params(
        {"dust_temp": "t_warm", "dust_beta": "b_warm"})
    cold = ModifiedBlackbody(channel="cold", name="cold")
    sm = _model(warm, cold)
    assert {"t_warm", "dust_temp"} <= set(sm.parameters)
    out = sm.evaluate(dict(labs=1e10, t_warm=50.0, dust_temp=20.0), n_pix=1,
                      return_channels=True)
    w, c = (np.exp(np.asarray(out.channels[k])[0]) for k in ("warm", "cold"))
    assert WAVE[np.argmax(w)] < WAVE[np.argmax(c)]
    np.testing.assert_allclose(_integral(out), [2e10], rtol=1e-6)


def test_nd_template_nodes_clamp_and_mix(tmp_path, monkeypatch):
    monkeypatch.setenv("SPASED_DATA", str(tmp_path))
    tw = np.logspace(4, 7, 400)
    a, b = np.array([1.0, 2.0, 4.0]), np.array([0.0, 1.0])
    vals = np.empty((3, 2, 2, len(tw)))
    for i, ai in enumerate(a):
        for j, bj in enumerate(b):
            for k in range(2):
                vals[i, j, k] = np.exp(-((np.log(tw) - 12 - 0.3 * ai - 0.2 * bj - k)**2))
    data.save_table(data.table_path("dust_emission", "toy"),
                    dict(axis_names=np.array(["a", "b", "comp"]), a=a, b=b,
                         comp=np.array([0.0, 1.0]), wave=tw, values=vals),
                    {"schema": {"name": "nd_template", "version": 1}})
    comp = NDTemplateDust("toy", mix_axis="comp", self_absorption=False)
    sm = _model(comp)
    at_node = sm.evaluate(dict(labs=1.0, duste_a=2.0, duste_b=1.0, duste_gamma=0.0), n_pix=1)
    ref = np.interp(WAVE, tw, vals[1, 1, 0], left=0, right=0)
    ref = ref / (ref @ W_NU)
    np.testing.assert_allclose(np.asarray(at_node.lnu)[0], ref, rtol=1e-5, atol=1e-12)
    clamped = sm.evaluate(dict(labs=1.0, duste_a=9.0, duste_b=1.0, duste_gamma=0.0), n_pix=1)
    edge = sm.evaluate(dict(labs=1.0, duste_a=4.0, duste_b=1.0, duste_gamma=0.0), n_pix=1)
    np.testing.assert_allclose(np.asarray(clamped.lnu), np.asarray(edge.lnu))
    mixed = sm.evaluate(dict(labs=1.0, duste_a=2.0, duste_b=1.0, duste_gamma=0.4), n_pix=1)
    np.testing.assert_allclose(_integral(mixed), [1.0], rtol=1e-6)


def test_numpy_jax_and_gradients():
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    sm = _model(Casey12(), TwoComponentDust())
    p = dict(labs=1e10, labs_bc=2e9, labs_ism=5e9, dust_temp=35.0, alpha_mir=2.0,
             bc_temp_warm=45.0, ism_temp_cold=20.0)
    a = np.asarray(sm.evaluate(p, n_pix=1).lnu)
    b = np.asarray(sm.evaluate({k: jnp.asarray(v) for k, v in p.items()}, n_pix=1, xp=jnp).lnu)
    np.testing.assert_allclose(a, b, rtol=2e-4, atol=1e-6 * a.max())

    def f(x):
        q = dict(p, dust_temp=x[0], alpha_mir=x[1], bc_temp_warm=x[2], ism_temp_cold=x[3])
        return jnp.sum(jnp.log(sm.evaluate(q, n_pix=1, xp=jnp).lnu[0, 2000:] + 1e-30))
    g = jax.grad(f)(jnp.array([35.0, 2.0, 45.0, 20.0]))
    assert np.all(np.isfinite(np.asarray(g)))
