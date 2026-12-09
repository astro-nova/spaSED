# === Notebook setup for the six-stage pipeline (agent, 2026-10-22; not run) ===
# The user's setup (notebook_setup_cell.py) rewritten for the reworked framework. Same scene, priors and widths;
# the observations are now an ObservationSet `obs` (stage 1 input: native bands, masks by reason, thumbnails/PSF
# plots), and `obs_list = obs.prepare(grid)` gives the model-grid ImageObservations the older cells use.
#   AGN: the bands come from the pickled model-grid observations (agn_native_obs.pkl); their PSFs are already on the
#        model scale, so they are re-entered with psf_supersampling = pixel_scale / model_pixel_scale (the resampling
#        in prepare() is then an identity) and the uncertainty before the error floor (the floor is applied once).
#        The grid's pixel scale is checked against the pickled observations' model scale.
#   TNG: the bands are built from the data file as before (counts with an AB zeropoint -> maggies once).
# Renames: SpectralModel -> ModelComponents, GMRFPrior(smoothing=lambda) -> ContinuityPrior(pixel_sigma=physical
# widths, sigma = s / sqrt(lambda), values from notebook_setup_cell.py), RadialAGNPrior -> RadialDecayPrior.
# Uses the notebook's TAG. Stage 1: prepare_model(obs, model=model, workdir=..., emulator=EMULATOR_PATH) (P3 cell).
# AGN_MODEL (agent, 2026-11-18; the notebook's variable, default 'modular'): 'qsogen' replaces AGNDisk + the modular
# AGN lines by QSOGenAGN with QSOGen's quasar curve on the AGN screen (todo/qsogen_integration.md; D1/D4 open, QSOGen
# shape parameters fixed at T21). Its emulator path is emu_agn_qsogen.pkl: build it with
# prepare_model(..., emulator='build') and validate it (V3) before fitting.

# Import scipy's compiled modules before JAX (otherwise the kernel dies in this environment)
import scipy.optimize, scipy.sparse.csgraph, scipy.cluster.vq, scipy.special
import pickle
import numpy as np
import pandas as pd
from sedpy.observate import Filter

from spased import priors
from spased.models import Model, PixelGrid
from spased.observation import ObservationSet
from spased.priors import ContinuityPrior, RadialDecayPrior
from spased.spectral import (ModelComponents, SSPStars, DelayedTauSFH, NebularLines, NebularContinuum,
                             DustAttenuation, Screen, AGNDisk, AGNLines, AGNBroadLines, AGNFeII,
                             AGNBalmerContinuum, QSOGenAGN, IGMAbsorption)
from spased.utils.cosmology import age_of_universe_yr

AGN_MODEL = globals().get("AGN_MODEL", "modular")


def Tophat(lo, hi):
    return priors.TopHat(mini=lo, maxi=hi)


def observation_set_from_image_observations(image_obs):
    """An ObservationSet holding the bands of already prepared model-grid ImageObservations
    (fluxes in maggies, the uncertainty before the floor, True = excluded masks, model-scale PSFs)."""
    out = ObservationSet()
    for o in image_obs:
        out.add_band(name=o._filter.name, image=o.flux,
                     uncertainty=o.input_uncertainty(), mask=o.mask, psf=o.psf, filter=o._filter,
                     pixel_scale=o.pixel_scale, psf_supersampling=o.pixel_scale / o.model_pixel_scale,
                     flux_unit="maggies", error_floor=o.error_floor,
                     spatial_offset=getattr(o, "spatial_offset", (0.0, 0.0)),
                     allow_partial_overlap=getattr(o, "allow_partial_overlap", False))
    return out


if TAG == 'agn':

    # Workaround for numpy version mismatch between envs...
    import sys
    sys.modules['numpy._core'] = np.core
    sys.modules['numpy._core.multiarray'] = np.core.multiarray

    obj = 800993163492677125
    filts = [f'DECAM_{f}' for f in 'griz'] + ['EUCLID_VIS', 'EUCLID_H', 'EUCLID_J', 'EUCLID_Y']
    with open(f'../data/manda-agn/obj{obj}/prepared.pkl', 'rb') as f:
        dset = pickle.load(f)

    # Model grid: the finest band's pixel scale and size (a list for argmin: a generator always gives 0)
    finest_grid = int(np.argmin([dset[f]['pxscale'] for f in filts]))
    pxscale = dset[filts[finest_grid]]['pxscale']
    ny, nx = dset[filts[finest_grid]]['sci'].shape
    grid = PixelGrid(n_x=int(nx), n_y=int(nx), pixel_scale=pxscale)   # square, as in the earlier runs

    with open("agn_native_obs.pkl", "rb") as f:
        native_obs = pickle.load(f)
    scales = {float(o.model_pixel_scale) for o in native_obs}
    if len(scales) != 1 or not np.isclose(scales.pop(), grid.pixel_scale, rtol=1e-10):
        raise ValueError(f"agn_native_obs.pkl was prepared for model scale(s) "
                         f"{sorted(float(o.model_pixel_scale) for o in native_obs)}, the grid has "
                         f"{grid.pixel_scale}")
    obs = observation_set_from_image_observations(native_obs)

    if AGN_MODEL == 'modular':
        agn_components = [
            DustAttenuation('salim18', birth='dust1',
                            screens={"agn": Screen("dust4", "g03_smc")}),   # SMC curve for the AGN screen
            AGNDisk(normalization="absolute"),
            AGNLines(normalization="disk"),
            AGNBroadLines(normalization="disk"),
            AGNFeII("feii_uv_vw01"),
            AGNBalmerContinuum()]
    elif AGN_MODEL == 'qsogen':
        agn_components = [
            DustAttenuation('salim18', birth='dust1',
                            screens={"agn": Screen("dust4", "temple21_qso")}),   # QSOGen's quasar curve
            QSOGenAGN()]          # line type from QSOGen's M_i(z) table at zred
    else:
        raise ValueError(f"AGN_MODEL must be 'modular' or 'qsogen', got {AGN_MODEL!r}")
    sm = ModelComponents(
        [SSPStars(basis="ssp", sfh=DelayedTauSFH(), max_resolution=250),
         NebularLines(),
         NebularContinuum(),
         *agn_components,
         IGMAbsorption()],
        param_ties={"gas_logz": "logzsol"},
    )

    # Parameters
    agn_xc_init, agn_yc_init = dset['phot']['xc'], dset['phot']['yc']
    print(agn_xc_init, agn_yc_init)
    tuniv = age_of_universe_yr(dset['meta']['z']) / 1e9
    params = {
        # Redshift
        "zred": {"spatial": False, "free": False, "init": dset['meta']['z']},
        # Stellar population
        "logmass": {"spatial": True, "free": True, "init": 6, "prior": Tophat(4, 12)},
        "logzsol": {"spatial": True, "free": True, "init": -0.5, "prior": Tophat(-1.98, 0.19)},

        # Star formation history
        "tage": {"spatial": False, "free": True, "init": 0.5 * tuniv, "prior": Tophat(0.05, tuniv)},
        "tau": {"spatial": False, "free": True, "init": 1, "prior": Tophat(0.1, 10)},

        # Dust attenuation
        "dust2": {"spatial": True, "free": True, "init": 0.3, "prior": Tophat(0, 8)},
        "dust_index": {"spatial": False, "free": True, "init": -0.3, "prior": Tophat(-2, 0.4)},
        "dust_bump": {"spatial": False, "free": True, "init": 1, "prior": Tophat(0, 4)},
        # Birth cloud dust
        "dust1": {"spatial": False, "free": True, "init": 0.3, "prior": Tophat(0, 8)},
        "dust1_index": {"spatial": False, "free": False, "init": -1},
        # AGN dust
        "dust4": {"spatial": False, "free": True, "init": 0.5, "prior": Tophat(0, 8)},

        # AGN disk (QSOGen: the pre-line continuum, same meaning)
        "log_lagn_5500": {"spatial": True, "free": True, "init": 7.5, "prior": Tophat(2, 14)},

        # Gas / nebular emission
        "gas_logu": {"spatial": False, "free": False, "init": -2},
        # IGM absorption
        "igm_factor": {"spatial": False, "free": False, "init": 1},
    }
    if AGN_MODEL == 'modular':
        params.update({
            # AGN narrow lines
            "log_hbeta_to_l5500": {"spatial": False, "free": True, "init": -2.5, "prior": Tophat(-4, 1)},
            # AGN broad lines
            "log_lhbeta_broad_to_l5500": {"spatial": False, "free": True, "init": 0, "prior": Tophat(-4, 1)},
            "agn_blr_fwhm": {"spatial": False, "free": True, "init": 4000, "prior": Tophat(1000, 10_000)},
            # AGN balmer continuum
            "log_balmer_to_l5500": {"spatial": False, "free": True, "init": -0.5, "prior": Tophat(-3, 0.5)},
            # AGN iron lines
            "log_lfeii_to_l5500": {"spatial": False, "free": True, "init": -1.3, "prior": Tophat(-4.0, 0.0)},
        })

    # Former lambda_from_pixel_sigma(0.1) = lambda 100, as physical neighbour widths
    pixel_sigma = {
        'logmass': 0.2731,     # dex
        'dust2': 0.2731,       # optical depth
        'logzsol': 0.0741,     # dex
    }
    radial_prior = RadialDecayPrior(r_scale=15.0, param_names=['log_lagn_5500'],
                                    center=(agn_yc_init, agn_xc_init),
                                    off_values={"log_lagn_5500": 2.1})
    spatial_priors = [ContinuityPrior(pixel_sigma=pixel_sigma), radial_prior]
    EMULATOR_PATH = "emu_agn.pkl" if AGN_MODEL == 'modular' else "emu_agn_qsogen.pkl"

elif TAG == 'tng':

    # Model pixel grid
    pxscale = 0.04998241614119807
    nx = 69
    grid = PixelGrid(n_x=int(nx), n_y=int(nx), pixel_scale=pxscale)  # 0.05"/pix

    filts = ['castor_uv', 'castor_u', 'castor_g', 'roman_f087', 'roman_f106',
             'roman_f129', 'roman_f158', 'roman_f184', 'roman_f213', 'roman_f146']

    with open('../data/tng/45_6_obs_lowres.pkl', 'rb') as f:
        dset = pickle.load(f)

    obs = ObservationSet()
    for filt in filts:
        if 'castor' in filt:
            curvename = f'CASTOR_CASTOR0.{filt.split("_")[1]}'
        else:
            curvename = f'Roman_WFI.{filt.split("_")[1].upper()}'
        filter_df = pd.read_csv(f'../data/filters/{curvename}.dat', sep=r'\s+', names=['wave', 'flux'])
        obs.add_band(name=filt,
                     image=dset[filt]['sci'],
                     uncertainty=dset[filt]['unc'],
                     mask=dset[filt]['mask'],                 # True = excluded
                     psf=dset[filt]['psf'],
                     filter=Filter(filt, data=filter_df.values.T),
                     pixel_scale=dset[filt]['pxscale'],
                     flux_unit="counts",                      # with the AB zeropoint (same factor for counts/s)
                     zeropoint=dset[filt]['zp'],
                     error_floor=0.1)

    sm = ModelComponents(
        [SSPStars(basis="ssp", sfh=DelayedTauSFH(), max_resolution=250),
         DustAttenuation(curve="calzetti"),   # dust1 stays fixed at 0
         ]
    )
    zred = 0.5
    tuniv = age_of_universe_yr(zred) / 1e9          # 5.19 Gyr
    params = {
        "zred": {"init": zred, "free": False},
        "dust_ratio": {"init": 0, "free": False},
        "dust2": {"init": 0.1, "free": True, "spatial": True, "prior": Tophat(0, 4)},
        "tage": {"init": 0.5 * tuniv, "free": True, "spatial": True, "prior": Tophat(0.1, tuniv)},
        "tau": {"init": 1.0, "free": True, "spatial": True, "prior": Tophat(0.1, 10)},
        "logzsol": {"init": -0.3, "free": True, "spatial": True, "prior": Tophat(-1.98, 0.19)},
        "logmass": {"init": 5, "free": True, "spatial": True, "prior": Tophat(4, 11)}
    }

    # Former lambda 30 (logmass, logzsol, dust2) and lambda_from_pixel_sigma(0.25, prior) (tage, tau)
    pixel_sigma = {"logmass": 0.4363,   # dex
                   "logzsol": 0.1352,   # dex
                   "dust2": 0.2493,     # optical depth
                   "tage": 0.25,        # Gyr
                   "tau": 0.25}         # Gyr
    spatial_priors = [ContinuityPrior(pixel_sigma=pixel_sigma)]
    EMULATOR_PATH = "emu.pkl"

obs_list = obs.prepare(grid)            # model-grid observations (the older cells use these)
import os
emulator = None
if os.path.exists(EMULATOR_PATH):
    with open(EMULATOR_PATH, "rb") as f:
        emulator = pickle.load(f)
else:
    print(f"no {EMULATOR_PATH} yet: the model has no emulator (prepare_model(..., emulator='build') makes one)")
model = Model(sm, params, grid, spatial_priors=spatial_priors, emulator=emulator)
print(obs)
