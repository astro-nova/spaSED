"""Cross-checks of prospect.spectral against python-fsps.

Skipped unless python-fsps (and $SPS_HOME) are available.  The emulator
convention test also needs ``SPECULATOR_MODEL_DIR`` pointing at the stock
``trained_models/prospector_alpha`` directory of the speculator repository.
"""

import os

import numpy as np
import pytest

fsps = pytest.importorskip("fsps")
if os.getenv("SPS_HOME") is None:
    pytest.skip("SPS_HOME not set", allow_module_level=True)

from prospect.sources import FastStepBasis
from prospect.models.transforms import logsfr_ratios_to_masses, zred_to_agebins
from prospect.models.templates import TemplateLibrary, adjust_continuity_agebins
from prospect.spectral import (SpectralModel, NebularLines, ContinuitySFH,
                               DustAttenuation, SpeculatorContinuum)
from prospect.spectral.base import Emitter, ChannelInfo, Output


class _Grid(Emitter):
    channels = {"none": ChannelInfo("continuum", True)}

    def wavelength_grid(self):
        return np.logspace(3, 5.5, 500)

    def __call__(self, p, q, ctx, xp):
        return Output(continuum={"none": xp.full((ctx.n_pix, len(ctx.wave)), -80.0)})


@pytest.fixture(scope="module")
def sps():
    return FastStepBasis(zcontinuous=1)


AGEBINS = np.array([[0, 7.4772], [7.4772, 8.0], [8.0, 9.0], [9.0, 10.0]])
LINES = ["Ba-alpha 6563", "Ba-beta 4861", "[O III] 5007", "[N II] 6584",
         "[O II] 3726", "[S II] 6716"]


@pytest.mark.parametrize("lz,gz,gu,d2,dr", [(0.0, 0.0, -2.0, 0.0, 0.0),
                                            (-1.3, -0.8, -3.2, 0.0, 0.0),
                                            (-0.5, -0.5, -2.0, 0.6, 1.0)])
def test_nebular_lines_match_fsps(sps, lz, gz, gu, d2, dr):
    sm = SpectralModel([_Grid(), ContinuitySFH(nbins=4, agebins=AGEBINS), NebularLines(),
                        DustAttenuation("kc13")], ties={"logzsol": "param:logzsol"})
    lsr = np.array([0.0, 0.3, -0.2])
    mass = logsfr_ratios_to_masses(logmass=0.0, logsfr_ratios=lsr, agebins=AGEBINS)
    sps.get_galaxy_spectrum(agebins=AGEBINS, mass=mass, logzsol=lz, dust2=d2, dust_index=0.0,
                            dust1=dr * d2, dust_type=4, imf_type=1, add_neb_emission=True,
                            nebemlineinspec=False, gas_logz=gz, gas_logu=gu,
                            add_dust_emission=False, zred=0.0)
    ew, el = sps.get_galaxy_elines()
    out = sm.evaluate(dict(logmass=0.0, logsfr_ratios=lsr, zred=0.0, logzsol=lz,
                           gas_logz=gz, gas_logu=gu, dust2=d2, dust_index=0.0,
                           dust_ratio=dr), n_pix=1)
    names = sm._by_name["nebular_lines"].line_names
    wl = sm._by_name["nebular_lines"]._line_wave
    for n in LINES:
        lam = wl[names.index(n)]
        ours = out.line_lum[0][np.argmin(np.abs(out.line_wave - lam))]
        ref = el[np.argmin(np.abs(ew - lam))]
        assert abs(ours / ref - 1) < 0.03, (n, ours / ref)


@pytest.mark.skipif(os.getenv("SPECULATOR_MODEL_DIR") is None,
                    reason="SPECULATOR_MODEL_DIR not set")
def test_stock_emulator_conventions(sps):
    """Output = ln L_nu + ln(to_cgs/3631Jy); logzsol and gas_logz in log10."""
    em = SpeculatorContinuum(os.environ["SPECULATOR_MODEL_DIR"])
    sm = SpectralModel([em])
    p = TemplateLibrary["continuity_sfh"]
    p = adjust_continuity_agebins(p, tuniv=13.7, nbins=7)
    for lz, gz in [(-0.5, -0.5), (-1.0, -1.5)]:
        zred, lsr = 0.5, np.array([0.3, -0.2, 0.1, 0, 0, 0])
        ab = zred_to_agebins(zred=zred, agebins=p["agebins"]["init"])
        mass = logsfr_ratios_to_masses(logmass=0.0, logsfr_ratios=lsr, agebins=ab)
        w, lnu, _ = sps.get_galaxy_spectrum(
            agebins=ab, mass=mass, logzsol=lz, dust2=0.5, dust_index=-0.3, dust1=0.5,
            dust_type=4, imf_type=1, add_neb_emission=True, nebemlineinspec=False,
            gas_logz=gz, gas_logu=-2.0, add_dust_emission=True, fagn=1e-5, agn_tau=20.0,
            add_agn_dust=True, add_igm_absorption=False, zred=0.0)
        out = sm.evaluate(dict(logmass=0.0, logzsol=lz, logsfr_ratios=lsr, dust2=0.5,
                               dust_index=-0.3, dust_ratio=1.0, fagn=1e-5, agn_tau=20.0,
                               gas_logz=gz, zred=zred), n_pix=1)
        sel = (sm.wave > 1300) & (sm.wave < 5e4)
        d = out.ln_lnu[0][sel] - np.interp(sm.wave[sel], w, np.log(lnu))
        assert abs(d.mean()) < 0.15 and d.std() < 0.15, (d.mean(), d.std())
