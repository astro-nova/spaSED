"""FSPS tables for :class:`~spased.spectral.ssp.SSPStars` (needs python-fsps).

Three products, all written under ``$SPASED_DATA``:

``fsps_ssp/<name>.npz`` (schema ``fsps_ssp_grid``)
    Every FSPS SSP (``tage=0``) at every metallicity node: stellar only (no
    nebular emission, dust or dust emission), L_nu per Msun formed.

``fsps_bins/<name>.npz`` (schema ``fsps_bin_basis``)
    For fixed ``agebins``: the FSPS ``sfh=3`` spectrum of unit mass formed in
    each bin, tabulated exactly like Prospector's ``FastStepBasis`` (same
    epsilon edges, same ``tage``), split at ``t_esc`` into the part formed
    more recently than ``t_esc`` (young) and the rest (old).  FSPS's CSP
    integration is linear in the SFR table, so for any bin masses ``m_b``
    ``sum_b m_b (young_b + old_b)`` is the FSPS spectrum of that SFH.

``nebular/<name>_lines.npz``, ``nebular/<name>_cont.npz``
    FSPS's own Cloudy grids (Byler+17) weighted by the ionising photon rate
    of the same FSPS SSPs, per unit SFR in the canonical young windows, via
    :func:`spased.spectral.build_tables.build_nebular_table` (the format
    :class:`~spased.spectral.nebular.NebularLines` reads).

Metallicity nodes are FSPS's own ``zlegend``; each is evaluated with
``zcontinuous=1`` and ``logzsol`` set to the node, as ``FastStepBasis`` does
(:func:`check_node_equivalence` compares with ``zcontinuous=0``).  FSPS
interpolates linearly in flux between nodes in log Z (``ztinterp.f90``), so
the node tables plus that rule reproduce any ``logzsol``.

Meta keys (identical across the tables, so presets can pin them with
``load_table(..., expect=...)``): ``schema``, ``source``, ``libraries``
(``fsps``, ``isochrones``, ``spectra``, ``dust``), ``imf_type``,
``fsps_params`` (every parameter passed to ``StellarPopulation``), ``zsol``.
"""

import os
import json
import time

import numpy as np

try:
    from numpy import trapezoid
except ImportError:
    from numpy import trapz as trapezoid

from .. import data
from ..sfh import zred_to_agebins
from ..build_tables import build_nebular_table, _LSUN_FSPS, _HPLANCK_FSPS

__all__ = ["PROSPECTOR_ALPHA_FSPS", "fsps_kwargs", "make_sps", "node_logzsol",
           "spec_ssp_grid", "spec_bin_basis", "spec_nebular",
           "resolve_ssp_grid", "resolve_bin_basis", "resolve_nebular",
           "build_fsps_ssp_grid", "build_fsps_bin_basis",
           "build_prospector_alpha_basis", "build_fsps_nebular_tables",
           "build_all_prospector_alpha", "verify_bin_basis",
           "check_node_equivalence", "tabular_sfh"]

#: FSPS settings of Prospector-alpha (and the stock speculator networks):
#: Chabrier IMF, everything else FSPS defaults (MIST + the compiled spectra).
PROSPECTOR_ALPHA_FSPS = {"imf_type": 1}

# stellar-only overrides applied to every table
_STELLAR_ONLY = {"add_neb_emission": False, "add_dust_emission": False,
                 "dust1": 0.0, "dust2": 0.0, "fagn": 0.0,
                 "add_igm_absorption": False}

# FSPS solar metallicity per isochrone set (sps_vars.f90), if python-fsps
# does not expose it
_ZSOL = {"mist": 0.0142, "parsec": 0.01524, "padova": 0.019,
         "basti": 0.020, "geneva": 0.020, "bpass": 0.020}


def fsps_kwargs(sps_kwargs=None):
    """The full ``StellarPopulation`` kwargs a table is built with (no FSPS import)."""
    kw = dict(PROSPECTOR_ALPHA_FSPS)
    kw.update(sps_kwargs or {})
    kw.update(_STELLAR_ONLY)
    return kw


def make_sps(sps_kwargs=None):
    """A stellar-only ``fsps.StellarPopulation`` and the kwargs it was made with."""
    import fsps
    kw = fsps_kwargs(sps_kwargs)
    return fsps.StellarPopulation(zcontinuous=1, sfh=0, **kw), kw


# ---------------------------------------------------------------------------
# build specifications (what identifies a table in $SPASED_DATA/index.json)
# ---------------------------------------------------------------------------

def spec_ssp_grid(sps_kwargs=None):
    return {"builder": "build_fsps_ssp_grid", "sps_kwargs": fsps_kwargs(sps_kwargs)}


def spec_bin_basis(agebins, zred, t_esc_yr=1e7, sps_kwargs=None):
    return {"builder": "build_fsps_bin_basis", "sps_kwargs": fsps_kwargs(sps_kwargs),
            "agebins": np.round(np.asarray(agebins, dtype=float), 6).tolist(),
            "zred": round(float(zred), 6), "t_esc_yr": float(t_esc_yr)}


def spec_nebular(part, sps_kwargs=None):
    return {"builder": "build_fsps_nebular_tables", "part": part,
            "imf_type": int(fsps_kwargs(sps_kwargs).get("imf_type", 1))}


def _auto_name(prefix, spec):
    return f"{prefix}_{data.build_hash(spec)}"


_HINT = "python scripts/build_spased_data.py {}  (needs python-fsps and $SPS_HOME)"


def resolve_ssp_grid(sps_kwargs=None, auto_build=True):
    """Path of the SSP grid built with ``sps_kwargs``; built and registered if missing."""
    spec = spec_ssp_grid(sps_kwargs)
    return data.resolve("fsps_ssp", spec, lambda: build_fsps_ssp_grid(sps_kwargs=sps_kwargs),
                        auto_build, _HINT.format("ssp"))


def resolve_bin_basis(agebins, zred, t_esc_yr=1e7, sps_kwargs=None, auto_build=True):
    """Path of the bin basis for these bins/redshift; built and registered if missing."""
    spec = spec_bin_basis(agebins, zred, t_esc_yr, sps_kwargs)
    return data.resolve("fsps_bins", spec,
                        lambda: build_fsps_bin_basis(agebins, zred, t_esc_yr,
                                                     sps_kwargs=sps_kwargs),
                        auto_build, _HINT.format(f"bins --zred {zred}"))


def resolve_nebular(sps_kwargs=None, auto_build=True):
    """``{"lines": path, "cont": path}`` of the FSPS nebular tables for this IMF."""
    out = {}
    for part in ("lines", "cont"):
        path = data.find_table("nebular", spec_nebular(part, sps_kwargs))
        if path is None:
            if not auto_build:
                raise FileNotFoundError(f"no FSPS nebular '{part}' table; build it with: "
                                        + _HINT.format("nebular"))
            try:
                paths = build_fsps_nebular_tables(sps_kwargs=sps_kwargs, overwrite=True)
            except ImportError as err:
                raise FileNotFoundError("no FSPS nebular tables and automatic build failed "
                                        f"({err}); " + _HINT.format("nebular")) from err
            return paths
        out[part] = path
    return out


def _libraries(sp):
    import fsps
    libs = [l.decode() if isinstance(l, bytes) else str(l) for l in sp.libraries]
    out = {"fsps": str(getattr(fsps, "__version__", "?"))}
    out.update(zip(("isochrones", "spectra", "dust"), libs))
    return out


def _zsol(sp):
    z = getattr(sp, "solar_metallicity", None)
    if z:
        return float(z)
    iso = _libraries(sp).get("isochrones", "").lower()
    for key, val in _ZSOL.items():
        if key in iso:
            return val
    raise ValueError(f"unknown solar metallicity for isochrones {iso!r}")


def node_logzsol(sp):
    """log10(Z/Zsun) of FSPS's metallicity nodes (``zlegend``)."""
    return np.log10(np.asarray(sp.zlegend, dtype=float) / _zsol(sp))


def _jsonable(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    return v


def _meta(sp, kw, schema, builder, **extra):
    meta = {"schema": {"name": schema, "version": 1},
            "source": {"code": f"spased.spectral.builders.fsps.{builder}"},
            "libraries": _libraries(sp),
            "imf_type": int(kw.get("imf_type", 2)),
            "fsps_params": {k: _jsonable(v) for k, v in sorted(kw.items())},
            "zsol": _zsol(sp)}
    meta.update({k: _jsonable(v) for k, v in extra.items()})
    return meta


def _q_ionizing(wave, lnu):
    """H-ionising photon rate [photons/s] of L_nu [Lsun/Hz] spectra, as FSPS computes it."""
    sel = wave <= 912.0
    return (trapezoid(lnu[..., sel] / wave[sel], wave[sel], axis=-1)
            * _LSUN_FSPS / _HPLANCK_FSPS)


def _check_new(path, overwrite):
    if os.path.exists(path) and not overwrite:
        raise FileExistsError(f"{path} exists but is not a registered table for this build "
                              "(an interrupted or concurrent build?); delete it or pass "
                              "overwrite=True")


# ---------------------------------------------------------------------------
# SSP grid
# ---------------------------------------------------------------------------

def build_fsps_ssp_grid(name=None, sps_kwargs=None, overwrite=False, verbose=True):
    """All FSPS SSPs at every metallicity node -> ``fsps_ssp/<name>.npz``.

    Runtime: one ``get_spectrum(tage=0)`` per node (seconds to a minute each,
    longer for C3K; the first also runs FSPS's setup).  ``verbose`` prints
    one line per node.  Size:
    ~n_Z x n_age x n_wave x 8 B, e.g. 12 x 107 x 5994 -> ~60 MB compressed less.
    """
    build = spec_ssp_grid(sps_kwargs)
    path = data.table_path("fsps_ssp", name or _auto_name("fsps_ssp", build))
    _check_new(path, overwrite)
    sp, kw = make_sps(sps_kwargs)
    logz = node_logzsol(sp)
    if verbose:
        print(f"building {path}: {len(logz)} metallicity nodes, libraries "
              f"{_libraries(sp)}", flush=True)
    lnu, mass, lbol = [], [], []
    t0 = time.time()
    for k, z in enumerate(logz):
        sp.params["logzsol"] = float(z)
        wave, spec = sp.get_spectrum(tage=0, peraa=False)
        if verbose:
            print(f"  node {k + 1}/{len(logz)}  logzsol={z:+.2f}  "
                  f"{time.time() - t0:.0f} s", flush=True)
        spec = np.atleast_2d(spec)
        m = np.atleast_1d(np.asarray(sp.stellar_mass, dtype=float))
        lb = np.atleast_1d(np.asarray(sp.log_lbol, dtype=float))
        if len(m) != len(spec) or len(lb) != len(spec):
            raise RuntimeError("python-fsps did not return per-SSP stellar_mass/log_lbol "
                               "for tage=0; check the python-fsps version")
        lnu.append(spec)
        mass.append(m)
        lbol.append(10**lb)
    wave = np.asarray(wave, dtype=float)
    lnu = np.array(lnu)
    arrays = dict(wave=wave, logzsol=logz, logage=np.asarray(sp.ssp_ages, dtype=float),
                  lnu=lnu, mass_surviving=np.array(mass), lbol=np.array(lbol),
                  log_qh=np.log10(_q_ionizing(wave, lnu) + 1e-300))
    data.save_table(path, arrays, _meta(sp, kw, "fsps_ssp_grid", "build_fsps_ssp_grid",
                                        build=build,
                                        log_qh="integral of L_nu/(h nu) blueward of 912 AA"))
    return path


# ---------------------------------------------------------------------------
# bin basis
# ---------------------------------------------------------------------------

def tabular_sfh(edges_yr, sfr, maxage_yr, epsilon=1e-4):
    """FSPS ``sfh=3`` table for a piecewise-constant SFH, as ``FastStepBasis``.

    Parameters
    ----------
    edges_yr : (n_seg + 1,) increasing lookback-time edges [yr]
    sfr : (n_seg,) SFR in each segment [Msun/yr]
    maxage_yr : lookback time of the start of the SFH (the FSPS ``tage``)

    Returns
    -------
    time_gyr, sfr_table, tage_gyr : arrays for ``set_tabular_sfh`` and ``tage``
    """
    e = np.asarray(edges_yr, dtype=float)
    t = np.sort(np.concatenate([e * (1 - epsilon), e * (1 + epsilon)]))[1:-1]
    s = np.repeat(np.asarray(sfr, dtype=float), 2)
    return ((maxage_yr - t) / 1e9)[::-1], s[::-1], maxage_yr / 1e9


def _segment_edges(agebins, t_esc_yr):
    """Lookback edges [yr] of all bins plus ``t_esc`` (Prospector's 10**0 = 1 yr kept)."""
    edges = np.unique(10**np.asarray(agebins, dtype=float))
    if edges[0] < t_esc_yr < edges[-1] and not np.any(np.isclose(edges, t_esc_yr)):
        edges = np.sort(np.append(edges, t_esc_yr))
    return edges


def _csp(sp, edges, sfr_seg, maxage):
    """FSPS sfh=3 spectrum [Lsun/Hz], surviving mass and L_bol [Lsun] of a segment SFR."""
    if not np.any(sfr_seg > 0):
        return None
    time, sfr, tage = tabular_sfh(edges, sfr_seg, maxage)
    sp.params["sfh"] = 3
    sp.set_tabular_sfh(time, sfr)
    _, spec = sp.get_spectrum(tage=tage, peraa=False)
    return (np.asarray(spec, dtype=float), float(sp.stellar_mass),
            float(10**sp.log_lbol))


def build_fsps_bin_basis(agebins, zred, t_esc_yr=1e7, name=None, sps_kwargs=None,
                         overwrite=False):
    """Per-bin FSPS basis split at ``t_esc_yr`` -> ``fsps_bins/<name>.npz``.

    Parameters
    ----------
    agebins : (n_bins, 2) log10(yr) lookback edges, youngest first
        (Prospector convention: a 0 edge means 1 yr, as ``10**0``).
    zred : float
        Recorded in the table; ``SSPStars(basis="bins")`` requires the scene's
        ``zred`` to match (the bins usually come from ``zred_to_agebins``).
    t_esc_yr : float
        Birth-cloud escape time (FSPS ``dust_tesc`` = 10**7 yr by default).

    Runtime: n_Z x n_bins x 2 FSPS CSP evaluations (a few minutes).
    """
    agebins = np.asarray(agebins, dtype=float)
    build = spec_bin_basis(agebins, zred, t_esc_yr, sps_kwargs)
    name = name or _auto_name(f"bins{len(agebins)}_z{zred:.4f}", build)
    path = data.table_path("fsps_bins", name)
    _check_new(path, overwrite)
    sp, kw = make_sps(sps_kwargs)
    logz = node_logzsol(sp)
    edges = _segment_edges(agebins, t_esc_yr)
    mids = 0.5 * (edges[:-1] + edges[1:])
    maxage = 10**agebins.max()
    nz, nb = len(logz), len(agebins)
    young = old = None
    mass = np.zeros((nz, nb))
    lbol = np.zeros((nz, nb))
    for iz, z in enumerate(logz):
        sp.params["logzsol"] = float(z)
        for b, (a0, a1) in enumerate(agebins):
            lo, hi = 10**a0, 10**a1
            in_bin = (mids > lo) & (mids < hi)
            sfr_bin = 1.0 / (hi - lo)                       # 1 Msun formed in the bin
            for part, sel in (("young", in_bin & (mids < t_esc_yr)),
                              ("old", in_bin & (mids > t_esc_yr))):
                res = _csp(sp, edges, np.where(sel, sfr_bin, 0.0), maxage)
                if res is None:
                    continue
                spec, m, lb = res
                if young is None:
                    young = np.zeros((nz, nb, len(spec)))
                    old = np.zeros((nz, nb, len(spec)))
                (young if part == "young" else old)[iz, b] = spec
                mass[iz, b] += m
                lbol[iz, b] += lb
    wave = np.asarray(sp.wavelengths, dtype=float)
    arrays = dict(wave=wave, logzsol=logz, agebins=agebins, zred=np.float64(zred),
                  t_esc_yr=np.float64(t_esc_yr), lnu_young=young, lnu_old=old,
                  mass_surviving=mass, lbol=lbol)
    data.save_table(path, arrays, _meta(sp, kw, "fsps_bin_basis", "build_fsps_bin_basis",
                                        build=build, zred=zred, t_esc_yr=t_esc_yr,
                                        agebins=agebins, epsilon=1e-4))
    return path


def build_prospector_alpha_basis(zred, nbins=7, t_esc_yr=1e7, name=None,
                                 sps_kwargs=None, overwrite=False):
    """Bin basis on the Prospector-alpha bins for redshift ``zred`` (``zred_to_agebins``)."""
    agebins = np.asarray(zred_to_agebins(zred, nbins))
    name = name or f"prospector_alpha_z{zred:.4f}"
    return build_fsps_bin_basis(agebins, zred, t_esc_yr=t_esc_yr, name=name,
                                sps_kwargs=sps_kwargs, overwrite=overwrite)


# ---------------------------------------------------------------------------
# nebular tables
# ---------------------------------------------------------------------------

def build_fsps_nebular_tables(name=None, sps_kwargs=None, sps_home=None,
                              continuum=True, overwrite=False):
    """FSPS nebular line (and continuum) tables -> ``nebular/<name>_lines|_cont.npz``.

    Uses FSPS's Cloudy grid for the isochrone set of this FSPS build and the
    ionising photon rates of the same SSPs (same IMF).  Pass the paths to
    ``NebularLines(table=...)`` / ``NebularContinuum(table=...)``.
    Runtime: minutes; the raw continuum table is ~10 MB.
    """
    sp, kw = make_sps(sps_kwargs)
    iso = _libraries(sp).get("isochrones", "mist").lower()
    iso = next((k for k in _ZSOL if k in iso), iso)
    paths = {}
    for kind, cont in (("lines", False), ("cont", True)):
        if kind == "cont" and not continuum:
            continue
        spec = spec_nebular(kind, sps_kwargs)
        path = data.table_path("nebular", f"{name}_{kind}" if name
                               else _auto_name(f"fsps_{kind}", spec))
        _check_new(path, overwrite)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tab = build_nebular_table(path, sps_home=sps_home, isochrone=iso, continuum=cont,
                                  imf_type=int(kw.get("imf_type", 1)))
        meta = json.loads(str(tab["meta"]))
        meta.update(build=spec, imf_type=int(kw.get("imf_type", 1)),
                    libraries=_libraries(sp))
        data.register(path, meta)
        paths[kind] = path
    return paths


def build_all_prospector_alpha(zred, nbins=7, name=None, sps_kwargs=None,
                               overwrite=False):
    """SSP grid, Prospector-alpha bin basis at ``zred`` and nebular tables.

    Returns
    -------
    dict with the paths of ``ssp``, ``bins``, ``nebular_lines``, ``nebular_cont``
    """
    out = {"ssp": build_fsps_ssp_grid(name, sps_kwargs, overwrite=overwrite),
           "bins": build_prospector_alpha_basis(zred, nbins, sps_kwargs=sps_kwargs,
                                                overwrite=overwrite)}
    neb = build_fsps_nebular_tables(name, sps_kwargs, overwrite=overwrite)
    out.update(nebular_lines=neb["lines"], nebular_cont=neb.get("cont"))
    return out


# ---------------------------------------------------------------------------
# server diagnostics
# ---------------------------------------------------------------------------

def _interp_nodes(logz_nodes, logzsol):
    """FSPS ``ztinterp``: index clamped, weight *not* clamped (extrapolates)."""
    i = int(np.clip(np.searchsorted(logz_nodes, logzsol, side="right") - 1,
                    0, len(logz_nodes) - 2))
    dz = (logzsol - logz_nodes[i]) / (logz_nodes[i + 1] - logz_nodes[i])
    return i, dz


def verify_bin_basis(name, n_draws=20, seed=0, sps_kwargs=None, off_node=True):
    """Compare the bin basis with direct FSPS ``sfh=3`` spectra of random SFHs.

    Draws continuity SFHs (``logsfr_ratios`` ~ U(-1, 1)) and ``logzsol``
    (at a node, or between nodes if ``off_node``), builds the SFH exactly like
    ``FastStepBasis`` and compares with the basis sum.  Returns max relative
    differences in the UV (<0.4 um), optical (0.4-1 um), NIR (1-5 um) and MIR
    (>5 um), over pixels where the flux is > 1e-6 of its maximum.
    """
    arrays, meta = data.load_table(data.table_path("fsps_bins", name), schema="fsps_bin_basis")
    sp, _ = make_sps(sps_kwargs)
    agebins = arrays["agebins"]
    nodes = arrays["logzsol"]
    wave = arrays["wave"]
    basis = arrays["lnu_young"] + arrays["lnu_old"]
    edges = np.unique(10**agebins)
    dt = np.diff(edges)
    rng = np.random.default_rng(seed)
    regions = {"uv": wave < 4000, "opt": (wave >= 4000) & (wave < 1e4),
               "nir": (wave >= 1e4) & (wave < 5e4), "mir": wave >= 5e4}
    worst = {k: 0.0 for k in regions}
    for _ in range(n_draws):
        r = rng.uniform(-1, 1, len(agebins) - 1)
        c = np.concatenate([[0.0], np.cumsum(r)])
        m = 10**(-c) * dt
        m /= m.sum()
        iz = rng.integers(0, len(nodes) - 1)
        z = nodes[iz] + (rng.uniform(0.1, 0.9) * (nodes[iz + 1] - nodes[iz]) if off_node else 0.0)
        i, dz = _interp_nodes(nodes, z)
        model = ((1 - dz) * np.tensordot(m, basis[i], axes=1)
                 + dz * np.tensordot(m, basis[i + 1], axes=1))
        sp.params["logzsol"] = float(z)
        spec, _, _ = _csp(sp, edges, m / dt, edges[-1])
        good = spec > 1e-6 * spec.max()
        rel = np.abs(model - spec) / np.where(good, spec, 1.0)
        for k, sel in regions.items():
            s = sel & good
            if s.any():
                worst[k] = max(worst[k], float(rel[s].max()))
    return worst


def check_node_equivalence(sps_kwargs=None, tage=1.0):
    """Max relative difference between ``zcontinuous=1`` at a node and ``zcontinuous=0``."""
    import fsps
    sp1, kw = make_sps(sps_kwargs)
    sp0 = fsps.StellarPopulation(zcontinuous=0, sfh=0, **kw)
    worst = 0.0
    for k, z in enumerate(node_logzsol(sp1)):
        sp1.params["logzsol"] = float(z)
        sp0.params["zmet"] = k + 1
        _, a = sp1.get_spectrum(tage=tage, peraa=False)
        _, b = sp0.get_spectrum(tage=tage, peraa=False)
        good = b > 1e-6 * b.max()
        worst = max(worst, float(np.max(np.abs(a[good] - b[good]) / b[good])))
    return worst
