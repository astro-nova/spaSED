"""Named model configurations ("use it like Prospector").

A preset returns ``(ModelComponents, shared_config, spatial_config)``, ready
for ``Model.from_configs(shared, spatial, grid, components=sm)``.  Only what is listed in each
preset is supported; anything else raises.
"""

from .base import ModelComponents
from .attenuation import DustAttenuation
from .dust_emission import DustEmission
from .agn import AGNTorus
from .nebular import NebularLines, NebularContinuum
from . import data

__all__ = ["PROSPECTOR_ALPHA_EXPECT", "prospector_alpha"]

#: Meta fields the FSPS tables must have for the Prospector-alpha preset.
PROSPECTOR_ALPHA_EXPECT = {"imf_type": 1}

_DEFAULT_SPATIAL = ("logmass", "logzsol", "logsfr_ratios", "dust2", "dust_ratio")


def _nebular_paths(nebular, sps_kwargs, auto_build):
    if nebular == "shipped":
        return {"lines": None, "cont": None}
    if nebular == "auto":
        from .builders.fsps import resolve_nebular
        return resolve_nebular(sps_kwargs, auto_build)
    return {"lines": data.table_path("nebular", f"{nebular}_lines"),
            "cont": data.table_path("nebular", f"{nebular}_cont")}


def _default_free():
    from .. import priors
    T = lambda lo, hi: priors.TopHat(mini=lo, maxi=hi)
    return {"logmass": T(6.0, 12.0),
            "logzsol": T(-1.98, 0.19),
            "logsfr_ratios": T(-5.0, 5.0),
            "dust2": T(0.0, 4.0),
            "dust_index": T(-1.0, 0.4),
            "dust_ratio": priors.ClippedNormal(mean=1.0, sigma=0.3, mini=0.0, maxi=2.0)}


def prospector_alpha(zred, backend="fsps_bins", table=None, nebular="auto",
                     speculator_dir=None, max_resolution=500, agn=True,
                     spatial=_DEFAULT_SPATIAL, free=None, init=None, expect=None,
                     sps_kwargs=None, auto_build=True):
    """Prospector-alpha (Leja et al. 2019) physics on the spaSED forward model.

    7-bin continuity SFH on ``zred_to_agebins`` bins (bounded
    ``logsfr_ratios``), Chabrier IMF, KC13 dust with a birth-cloud screen
    (``dust_ratio``), DL07 dust emission, FSPS nebular emission with
    ``gas_logz`` tied to ``logzsol``, and optionally the Nenkova torus
    (``AGNTorus("fagn")``).

    Parameters
    ----------
    zred : float
        Scene redshift (fixed; the bins depend on it).
    backend : {"fsps_bins", "speculator"}
        ``fsps_bins``: :class:`~spased.spectral.ssp.SSPStars` on the FSPS
        bin basis for ``zred`` (built by
        ``builders.fsps.build_all_prospector_alpha``) + FSPS nebular lines and
        continuum.  ``speculator``: the stock networks in intrinsic mode
        (they include the nebular continuum) + FSPS nebular lines.
    table : str, optional
        Bin-basis name; default: the basis for Prospector-alpha bins at ``zred``
        found in ``$SPASED_DATA/index.json`` (built on a miss if ``auto_build``).
    nebular : str
        ``"auto"``: the FSPS nebular tables for this IMF from the index (built on
        a miss); ``"shipped"``: the tables shipped with the package; any other
        string: the stem of tables in ``$SPASED_DATA/nebular``
        (``<stem>_lines``, ``<stem>_cont``).
    sps_kwargs : dict, optional
        FSPS parameters of the tables (default Chabrier, ``imf_type=1``).
    auto_build : bool
        Build missing tables (needs python-fsps and ``$SPS_HOME``).
    speculator_dir : str
        Required for ``backend="speculator"``.
    max_resolution : float or None
        Spectral binning of the stellar model (photometry only).
    spatial, free, init
        Passed to :meth:`ModelComponents.scene_configs`; ``free`` defaults to
        the Prospector-alpha priors of the fitted parameters (bounded).
    expect : dict, optional
        Required table meta; default :data:`PROSPECTOR_ALPHA_EXPECT`.
    """
    neb_paths = _nebular_paths(nebular, sps_kwargs, auto_build)
    if backend == "fsps_bins":
        from .ssp import SSPStars
        stars = SSPStars(table, basis="bins", zred=zred, sps_kwargs=sps_kwargs,
                         auto_build=auto_build, max_resolution=max_resolution,
                         expect=PROSPECTOR_ALPHA_EXPECT if expect is None else expect)
        neb = [NebularLines(table=neb_paths["lines"]),
               NebularContinuum(table=neb_paths["cont"])]
    elif backend == "speculator":
        from .speculator import SpeculatorContinuum
        if speculator_dir is None:
            raise ValueError("backend='speculator' needs speculator_dir")
        stars = SpeculatorContinuum(speculator_dir, intrinsic=True,
                                    max_resolution=max_resolution)
        neb = [NebularLines(table=neb_paths["lines"])]
    else:
        raise ValueError("backend must be 'fsps_bins' or 'speculator'")

    comps = [stars] + neb + [DustAttenuation("kc13"), DustEmission()]
    if agn:
        comps.append(AGNTorus("fagn"))
    sm = ModelComponents(comps, param_ties={"gas_logz": "logzsol"})
    init = dict(init or {})
    init.setdefault("zred", zred)
    shared, spatial_cfg = sm.scene_configs(
        spatial=[s for s in spatial if s in sm.parameters],
        free=_default_free() if free is None else free, init=init)
    return sm, shared, spatial_cfg
