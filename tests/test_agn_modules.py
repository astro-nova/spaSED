"""AGN broad lines, pseudo-continuum, disk variants and table tori (no external data)."""

import numpy as np
import pytest

from prospect.spectral import data
from prospect.spectral.base import SpectralModel
from prospect.spectral.agn import (AGNDisk, AGNLines, AGNTorus, AGNBroadLines, bl_nl_param,
                                   AGNBalmerContinuum, AGNFeII, AGNTorusTable,
                                   VANDENBERK01_BROAD_LINES)
from prospect.spectral.attenuation import DustAttenuation
from prospect.spectral.dust_emission import _nu_weights
from prospect.spectral.builders.agn import build_feii_template

WAVE = np.logspace(2.8, 6.5, 4000)
W_NU = _nu_weights(WAVE)


def _lines(out, sm, name):
    return np.asarray(out.channels[name])[0]


def test_broad_line_ratios_and_normalisation():
    sm = SpectralModel([AGNDisk(), AGNBroadLines()], wave=WAVE)
    out = sm.evaluate(dict(log_lagn_5500=10.0, log_lhbeta_broad_to_l5500=-2.0), n_pix=1,
                      return_channels=True)
    L = _lines(out, sm, "agn_broad")
    ratios = np.array([r for _, _, r in VANDENBERK01_BROAD_LINES])
    np.testing.assert_allclose(L, 1e8 * ratios, rtol=1e-6)


def test_broad_and_narrow_are_independent():
    sm = SpectralModel([AGNDisk(), AGNLines(normalization="disk"), AGNBroadLines()], wave=WAVE)
    hb = [i for i, w in enumerate(sm.line_wave) if abs(w - 4862.7) < 1.0]
    assert len(hb) == 2                           # broad and narrow H-beta stay separate
    base = dict(log_lagn_5500=10.0, log_lhbeta_broad_to_l5500=-2.0)
    a = sm.evaluate(dict(base, log_hbeta_to_l5500=-3.0), n_pix=1, return_channels=True)
    b = sm.evaluate(dict(base, log_hbeta_to_l5500=-2.5), n_pix=1, return_channels=True)
    np.testing.assert_allclose(_lines(a, sm, "agn_broad"), _lines(b, sm, "agn_broad"))
    assert not np.allclose(_lines(a, sm, "agn_lines"), _lines(b, sm, "agn_lines"))


def test_bl_nl_param():
    sm = SpectralModel([bl_nl_param(), AGNDisk(), AGNLines(normalization="disk"),
                        AGNBroadLines()], wave=WAVE)
    assert "log_lhbeta_broad_to_l5500" not in sm.parameters
    out = sm.evaluate(dict(log_lagn_5500=10.0, log_hbeta_to_l5500=-3.0, log_bl_nl=1.5),
                      n_pix=1, return_channels=True)
    broad_hb = _lines(out, sm, "agn_broad")[12]
    narrow_hb = _lines(out, sm, "agn_lines")[8]
    np.testing.assert_allclose(broad_hb / narrow_hb, 10**1.5, rtol=1e-6)


def test_nuclear_obscuration_hits_disk_broad_and_balmer_only():
    sm = SpectralModel([AGNDisk(), AGNLines(normalization="disk"), AGNBroadLines(),
                        AGNBalmerContinuum(), DustAttenuation("kc13")], wave=WAVE)
    p = dict(log_lagn_5500=10.0, log_hbeta_to_l5500=-3.0, log_lhbeta_broad_to_l5500=-2.0)
    clear = sm.evaluate(dict(p, dust4=0.0), n_pix=1, return_channels=True)
    hidden = sm.evaluate(dict(p, dust4=20.0), n_pix=1, return_channels=True)
    opt = (WAVE > 3000) & (WAVE < 7000)
    for ch in ("agn", "agn_balmer"):
        a = np.exp(np.asarray(hidden.channels[ch])[0][opt])
        c = np.exp(np.asarray(clear.channels[ch])[0][opt])
        assert np.all(a <= 1e-6 * c.max())
    assert np.all(_lines(hidden, sm, "agn_broad")[10:] < 1e-6 * _lines(clear, sm, "agn_broad")[10:])
    np.testing.assert_allclose(_lines(hidden, sm, "agn_lines"), _lines(clear, sm, "agn_lines"))


def test_balmer_continuum_edge():
    sm = SpectralModel([AGNDisk(), AGNBalmerContinuum()], wave=WAVE)
    out = sm.evaluate(dict(log_lagn_5500=10.0, log_balmer_to_l5500=np.log10(0.3)), n_pix=1,
                      return_channels=True)
    bc = np.exp(np.asarray(out.channels["agn_balmer"])[0])
    assert np.all(bc[WAVE > 3646.0] < 1e-20)
    disk5500 = np.exp(np.interp(5500.0, WAVE, np.asarray(out.channels["agn"])[0]))
    edge = bc[WAVE <= 3646.0][-1]
    np.testing.assert_allclose(edge / disk5500, 0.3, rtol=2e-2)


def test_broken_powerlaw_continuous():
    sm = SpectralModel([AGNDisk(template="broken_powerlaw")], wave=WAVE)
    out = sm.evaluate(dict(log_lagn_5500=10.0, agn_alpha_lam_blue=-2.0,
                           agn_alpha_lam_red=0.5), n_pix=1)
    ln = np.log(np.asarray(out.lnu)[0])
    lw = np.log(WAVE)
    blue, red = WAVE < 4000, WAVE > 7000
    np.testing.assert_allclose(np.polyfit(lw[blue], ln[blue], 1)[0], 0.0, atol=1e-6)   # -2 + 2
    np.testing.assert_allclose(np.polyfit(lw[red], ln[red], 1)[0], 2.5, atol=1e-6)
    assert np.max(np.abs(np.diff(ln))) < 0.05


def _toy_torus(tmp_path, monkeypatch):
    monkeypatch.setenv("SPASED_DATA", str(tmp_path))
    tw = np.logspace(3.5, 7, 300)
    tau, inc = np.array([3.0, 7.0, 11.0]), np.array([0.0, 45.0, 90.0])
    vals = np.array([[np.exp(-(np.log(tw / (2e5 * (1 + t / 10))))**2 / (1 + i / 90)) + 1e-12
                      for i in inc] for t in tau])
    data.save_table(data.table_path("agn", "toy_torus"),
                    dict(axis_names=np.array(["tau97", "incl"]), tau97=tau, incl=inc,
                         wave=tw, values=vals), {"schema": {"name": "nd_template", "version": 1}})


def test_torus_disk_normalisation(tmp_path, monkeypatch):
    _toy_torus(tmp_path, monkeypatch)
    sm = SpectralModel([AGNDisk(), AGNTorusTable("toy_torus", normalization="disk")], wave=WAVE)
    out = sm.evaluate(dict(log_lagn_5500=10.0, agn_cf=0.4, agn_tau97=5.0, agn_incl=30.0),
                      n_pix=1, return_channels=True)
    disk = np.exp(np.asarray(out.channels["agn"])[0]) @ W_NU
    torus = np.exp(np.asarray(out.channels["agn_torus"])[0]) @ W_NU
    np.testing.assert_allclose(torus, 0.4 * disk, rtol=1e-5)
    sm2 = SpectralModel([AGNDisk(), AGNTorus("disk")], wave=WAVE)
    out2 = sm2.evaluate(dict(log_lagn_5500=10.0, agn_cf=0.4), n_pix=1, return_channels=True)
    torus2 = np.exp(np.asarray(out2.channels["agn_torus"])[0]) @ W_NU
    np.testing.assert_allclose(torus2, 0.4 * disk, rtol=3e-2)     # Nenkova table not renormalised


def test_feii_template_and_width(tmp_path, monkeypatch):
    monkeypatch.setenv("SPASED_DATA", str(tmp_path))
    w = np.linspace(4000, 5600, 3000)
    f = 1 + 0.5 * np.sin(w / 7.0)**20
    path = tmp_path / "fe.txt"
    np.savetxt(path, np.c_[w, f])
    build_feii_template(str(path), "fe_toy", fwhm_nodes=(1000, 4000, 8000))
    sm = SpectralModel([AGNDisk(), AGNFeII("fe_toy")], wave=WAVE)
    out = sm.evaluate(dict(log_lagn_5500=10.0, log_lfeii_to_l5500=-1.0, agn_blr_fwhm=3000.0),
                      n_pix=1, return_channels=True)
    fe = np.exp(np.asarray(out.channels["agn_feii"])[0]) @ W_NU
    np.testing.assert_allclose(fe, 1e9, rtol=1e-4)
    jax = pytest.importorskip("jax")
    jnp = jax.numpy

    def peak(fw):
        o = sm.evaluate(dict(log_lagn_5500=10.0, log_lfeii_to_l5500=-1.0, agn_blr_fwhm=fw),
                        n_pix=1, xp=jnp, return_channels=True)
        return jnp.max(o.channels["agn_feii"])
    g = jax.grad(peak)(jnp.asarray(3000.0))
    assert np.isfinite(float(g)) and float(g) < 0            # broader -> lower peak
