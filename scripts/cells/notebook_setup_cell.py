# === Notebook setup (reference; user's cell, recorded 2026-10-15; does not change) ===
# The scene setup every cell in this directory assumes: TAG, obs_list, sm, params, spatial_priors, grid, model (with its
# emulator). The imports (numpy as np, pickle, pandas as pd, sedpy's Filter, spased's PixelGrid / ModelComponents /
# components / priors / Model, age_of_universe_yr) come from the notebook's import cell, which is not recorded here.
# Rework (agent, 2026-10-21): renamed classes (Model, ModelComponents, ContinuityPrior, RadialDecayPrior); the
# continuity widths are physical (pixel_sigma). The former dimensionless lambda converts as sigma = s / sqrt(lambda),
# s = (Phi(1) - 1/2) (maxi - mini) = 0.3413447 (maxi - mini) for a TopHat prior (the old code's half-width of the central
# 68.27%). Computed exactly below: the first version rounded to 4 digits (0.2731, 0.0741, ...), which changed the prior
# by up to ~0.1 nat between states (SYNC0 [POST], 2026-10-22: residuals explained with R^2 = 0.9998 by the roughness
# terms; implied old widths 0.273076 / 0.074072):
#   AGN: lambda 100 -> logmass TopHat(4, 12): 0.2730758 dex; dust2 TopHat(0, 8): 0.2730758;
#        logzsol TopHat(-1.98, 0.19): 0.0740718 dex.
#   TNG: lambda 30 -> logmass TopHat(4, 11): 0.4362452 dex; logzsol: 0.1352360 dex; dust2 TopHat(0, 4): 0.2492830;
#        tage, tau: lambda_from_pixel_sigma(0.25, prior) = 0.25 Gyr each (exact).
# Pickled results and pipeline states that hold the old prior classes must be regenerated.
# Note (agent, 2026-10-15): `np.argmin(dset[f]['pxscale'] for f in filts)` passes a generator, which numpy wraps as a
# 0-d object array, so it always returns 0 (the first filter). Harmless here: the scene validates
# obs.model_pixel_scale == grid.pixel_scale and raises otherwise, and the AGN fit runs (model grid 64 x 0.1" = 6.4";
# DECam overlaps it partially, 26 x 0.2637" = 6.86"). For a new fit, write np.argmin([dset[f]['pxscale'] for f in filts]).
# Environment (user, 2026-10-15): import scipy's compiled modules BEFORE jax / spased in the notebook's import cell
# (e.g. `import scipy.optimize, scipy.sparse.csgraph, scipy.cluster.vq, scipy.special`). Importing them after JAX killed
# the kernel (MS2; very likely also the deeptime 0.4.5 crash): a native-library (OpenMP/BLAS) load-order conflict.
# AGN model switch (agent, 2026-11-18; todo/qsogen_integration.md): 'modular' = the set-up above (AGNDisk + modular
# lines, emu_agn.pkl), 'qsogen' = QSOGenAGN (QSOGen continuum + hot dust + line templates) with QSOGen's quasar curve on
# the AGN screen (the parity configuration; D4 open). The qsogen branch needs its own emulator (emu_agn_qsogen.pkl,
# built and validated first, V3); without it the full spectral model is used. QSOGen's shape parameters stay at their
# T21 values (fixed; D1 open: add them to params to free them).
TAG = 'agn'
AGN_MODEL = 'modular'

if TAG == 'agn':

    # Workaround for numpy version mismatch between envs...
    import sys
    sys.modules['numpy._core'] = np.core
    sys.modules['numpy._core.multiarray'] = np.core.multiarray

    obj = 800993163492677125
    filts = [f'DECAM_{f}' for f in 'griz'] + ['EUCLID_VIS', 'EUCLID_H', 'EUCLID_J', 'EUCLID_Y']
    with open(f'../data/manda-agn/obj{obj}/prepared.pkl', 'rb') as f:
        dset = pickle.load(f)

    # Get the smallest pixelscale
    finest_grid = np.argmin(dset[f]['pxscale'] for f in filts)
    pxscale = dset[filts[finest_grid]]['pxscale']
    ny, nx = dset[filts[finest_grid]]['sci'].shape

    # Create an observation grid
    grid = PixelGrid(n_x=int(nx), n_y=int(nx), pixel_scale=pxscale)

    obs_list = []
    with open("agn_native_obs.pkl", "rb") as f:
        obs_list = pickle.load(f)
    [obs.rectify() for obs in obs_list]

    if AGN_MODEL == 'modular':
        sm = ModelComponents(
            [
                SSPStars(basis="ssp", sfh=DelayedTauSFH(), max_resolution=250),
                NebularLines(),
                NebularContinuum(),
                DustAttenuation('salim18', birth='dust1',
                                screens={"agn": Screen("dust4", "g03_smc")}),   # SMC curve for the AGN screen
                AGNDisk(normalization="absolute"),
                AGNLines(normalization="disk"),
                AGNBroadLines(normalization="disk"),
                AGNFeII("feii_uv_vw01"),
                AGNBalmerContinuum(),
                IGMAbsorption()
            ],
            param_ties={"gas_logz": "logzsol"},
        )
    elif AGN_MODEL == 'qsogen':
        from spased.spectral import QSOGenAGN
        sm = ModelComponents(
            [
                SSPStars(basis="ssp", sfh=DelayedTauSFH(), max_resolution=250),
                NebularLines(),
                NebularContinuum(),
                DustAttenuation('salim18', birth='dust1',
                                screens={"agn": Screen("dust4", "temple21_qso")}),   # QSOGen's quasar curve
                QSOGenAGN(),          # line type from QSOGen's M_i(z) table at zred
                IGMAbsorption()
            ],
            param_ties={"gas_logz": "logzsol"},
        )
    else:
        raise ValueError(f"AGN_MODEL must be 'modular' or 'qsogen', got {AGN_MODEL!r}")

    # 2. Configure parameters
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

    _w = lambda lo, hi, lam: (0.8413447460685429 - 0.5) * (hi - lo) / lam ** 0.5   # Phi(1) - 1/2; exact old widths
    pixel_sigma = {
        'logmass': _w(4, 12, 100),          # dex (0.2730758)
        'dust2': _w(0, 8, 100),             # optical depth (0.2730758)
        'logzsol': _w(-1.98, 0.19, 100),    # dex (0.0740718)
    }

    radial_prior = RadialDecayPrior(r_scale=15.0, param_names=['log_lagn_5500'],
                                    center=(agn_yc_init, agn_xc_init),
                                    off_values={"log_lagn_5500": 2.1})
    spatial_priors = [ContinuityPrior(pixel_sigma=pixel_sigma), radial_prior]
    if AGN_MODEL == 'modular':
        emulator = pickle.load(open("emu_agn.pkl", "rb"))
    else:
        import os
        emulator = pickle.load(open("emu_agn_qsogen.pkl", "rb")) if os.path.exists("emu_agn_qsogen.pkl") else None
        if emulator is None:
            print("AGN_MODEL = 'qsogen': no emu_agn_qsogen.pkl yet; the full spectral model is used")

elif TAG == 'tng':

    # 1. Define model pixel grid
    nx_arcsec = 2
    pxscale = 0.04998241614119807  # 0.0493871957926174 #0.04998241614119807
    nx = 69  # 67 #69
    grid = PixelGrid(n_x=int(nx), n_y=int(nx), pixel_scale=pxscale)  # 0.05"/pix

    filts = ['castor_uv', 'castor_u', 'castor_g', 'roman_f087', 'roman_f106',
             'roman_f129', 'roman_f158', 'roman_f184', 'roman_f213', 'roman_f146']

    with open(f'../data/tng/45_6_obs_lowres.pkl', 'rb') as f:
        dset = pickle.load(f)

    obs_list = []
    for filt in filts:

        if 'castor' in filt:
            curvename = f'CASTOR_CASTOR0.{filt.split("_")[1]}'
        else:
            curvename = f'Roman_WFI.{filt.split("_")[1].upper()}'
        filter_df = pd.read_csv(f'../data/filters/{curvename}.dat', sep=r'\s+', names=['wave', 'flux'])
        filter_name = Filter(filt, data=filter_df.values.T)

        obs = ImageObservation(
            flux=dset[filt]['sci'],
            uncertainty=dset[filt]['unc'],
            mask=dset[filt]['mask'],
            filter_name=filter_name,
            psf=dset[filt]['psf'],
            pixel_scale=dset[filt]['pxscale'],
            model_pixel_scale=pxscale,
            zeropoint=dset[filt]['zp'],
            error_floor=0.1
        )
        obs_list.append(obs)
    [obs.rectify() for obs in obs_list]

    sm = ModelComponents(
        [SSPStars(basis="ssp", sfh=DelayedTauSFH(), max_resolution=250),
         DustAttenuation(curve="calzetti"),   # dust1 stays fixed at 0
         ]
    )
    zred = 0.5
    tuniv = age_of_universe_yr(zred) / 1e9          # 5.19 Gyr
    logmass_map = np.ones((nx, nx))
    params = {

        "zred": {"init": zred, "free": False},
        "dust_ratio": {"init": 0, "free": False},
        "dust2": {"init": 0.1, "free": True, "spatial": True, "prior": Tophat(0, 4)},
        "tage": {"init": 0.5 * tuniv, "free": True, "spatial": True, "prior": Tophat(0.1, tuniv)},
        "tau": {"init": 1.0, "free": True, "spatial": True, "prior": Tophat(0.1, 10)},
        "logzsol": {"init": -0.3, "free": True, "spatial": True, "prior": Tophat(-1.98, 0.19)},
        "logmass": {"init": 5, "free": True, "spatial": True, "prior": Tophat(4, 11)}
    }

    _w = lambda lo, hi, lam: (0.8413447460685429 - 0.5) * (hi - lo) / lam ** 0.5   # Phi(1) - 1/2; exact old widths
    pixel_sigma = {"logmass": _w(4, 11, 30),          # dex (0.4362452)
                   "logzsol": _w(-1.98, 0.19, 30),    # dex (0.1352360)
                   "dust2": _w(0, 4, 30),             # optical depth (0.2492830)
                   "tage": 0.25,                      # Gyr
                   "tau": 0.25}                       # Gyr
    spatial_priors = [ContinuityPrior(pixel_sigma=pixel_sigma)]
    emulator = pickle.load(open("emu.pkl", "rb"))

model = Model(sm, params, grid, spatial_priors=spatial_priors, emulator=emulator)
