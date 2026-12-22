"""The fit set-up of the mock galaxy benchmark (todo/12_17_plan.md: arms A, B and C fit the same model).

Science choices (user, 2026-12-17): the prior ranges and error floor of the mock quasar's example fit
(nbs/09 Pipeline example), with `tage` and `dust2` as maps; continuity widths 0.2731 dex for logmass (the mock
quasar's example) and 0.3 for tage (Gyr) and dust2. They were chosen without looking at the truth maps' neighbour
differences. Initial values do not matter for the fit (the pipeline's initialisation replaces them).
"""
import importlib.util
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("mock_galaxy_generate_mock", HERE / "generate_mock.py")
gm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gm)

ERROR_FLOOR = 0.02
# (lo, hi); None = the age of the universe at the mock's redshift
PRIORS = {
    "logmass": (4.0, 12.0),
    "tage": (0.05, None),
    "dust2": (0.0, 8.0),
    "tau": (0.1, 10.0),
    "logzsol": (-1.98, 0.19),
}
MAPS = ("logmass", "tage", "dust2")
SHARED_FREE = ("tau", "logzsol")
CONTINUITY = {"logmass": 1.0, "tage": 1.0, "dust2": 0.5}
# another prior for the dust map, by name: (class name, its parameters, continuity width). The half-Student t (user,
# 2026-12-22): centred on and cut at 0, long tails; scale 0.3 the user's, df 2 as Prospector-alpha's Student t
DUST_PRIORS = {"half-t": ("ClippedStudentT", dict(mean=0.0, scale=0.3, df=2.0, mini=0.0, maxi=8.0), 0.2)}
INIT = {"logmass": 6.0, "tage": 0.5, "dust2": 0.3, "tau": 1.0, "logzsol": -0.5}   # fractions / values; see below


def prior_bounds():
    """``{name: (lo, hi)}`` with the age of the universe filled in (WMAP9, numpy / astropy only)."""
    t_univ = gm._age_of_universe_gyr(gm.ZRED)
    return {k: (lo, t_univ if hi is None else hi) for k, (lo, hi) in PRIORS.items()}


def build_fit_model(grid_n=None, pixel_scale=None):
    """The fit's scene model: the truth's components, maps logmass / tage / dust2 and shared tau / logzsol free, the
    continuity priors above. ``tage`` starts at INIT['tage'] x the age of the universe. ``grid_n`` / ``pixel_scale``
    (default: the mock's GRID_N x MODEL_SCALE grid) give a coarser grid over the same footprint, e.g. the reduced
    mock of todo/stiffness_remedy_design.md § 5.2 (scripts/stiffness/reduced_mock.py)."""
    from spased import priors
    from spased.models import Model, PixelGrid
    from spased.priors import ContinuityPrior
    from spased.spectral import (ModelComponents, SSPStars, DelayedTauSFH, NebularLines, NebularContinuum,
                                 DustAttenuation, IGMAbsorption)
    b = prior_bounds()
    T = lambda name: priors.TopHat(mini=b[name][0], maxi=b[name][1])
    components = ModelComponents(
        [SSPStars(basis="ssp", sfh=DelayedTauSFH()),
         NebularLines(exclude=list(gm.NEBULAR_EXCLUDE) or None), NebularContinuum(),
         DustAttenuation("calzetti", birth="ratio"),
         IGMAbsorption()],
        param_ties={"gas_logz": "logzsol"})
    init = dict(INIT, tage=INIT["tage"] * b["tage"][1])
    params = {
        "shared": {
            "zred": {"init": gm.ZRED},
            "tau": {"free": True, "init": init["tau"], "prior": T("tau")},
            "logzsol": {"free": True, "init": init["logzsol"], "prior": T("logzsol")},
            "dust_ratio": {"init": gm.SHARED["dust_ratio"]},
            "gas_logu": {"init": gm.GAS_LOGU},
            "igm_factor": {"init": 1.0},
        },
        "spatial": {k: {"free": True, "init": init[k], "prior": T(k)} for k in MAPS},
    }
    n = gm.GRID_N if grid_n is None else int(grid_n)
    grid = PixelGrid(n_x=n, n_y=n, pixel_scale=gm.MODEL_SCALE if pixel_scale is None else float(pixel_scale))
    return Model(components, params, grid, spatial_priors=[ContinuityPrior(pixel_sigma=dict(CONTINUITY))])


def load_observations(**kwargs):
    """The mock's observations with the fit's error floor."""
    return gm.load_observations(error_floor=ERROR_FLOOR, **kwargs)
