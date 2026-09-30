"""Build nebular emission tables from FSPS (Cloudy grids of Byler et al. 2017).

The runtime components (:mod:`spased.spectral.nebular`) only need the
resulting ``.npz``; this module needs ``$SPS_HOME`` and python-fsps.

What is tabulated
-----------------
For each young-age window ``w`` (default [0,10) and [10,20) Myr), stellar
metallicity ``Z*``, gas metallicity ``Zg`` and ionisation parameter ``U``::

    Lambda_w,i = int_w Q(t; Z*) * l_i(Zg, t, U) dt      [Lsun per (Msun/yr)]

``Q(t; Z*)`` is the H-ionising photon rate of an FSPS SSP of age ``t``
(photons/s per Msun formed) and ``l_i`` is the Cloudy line luminosity per
ionising photon (Lsun s), log-interpolated in log(age) and clamped exactly as
``add_nebular.f90`` does.  For a constant SFR ``psi`` over the window the line
luminosity is ``psi * Lambda``, which is what FSPS would give for SSPs inside
the window (up to its discrete age weights).  The same is done for the nebular
continuum (Lsun/Hz per Msun/yr) when ``continuum=True``.

Other SED libraries (Bagpipes' Cloudy grids, custom photoionisation models)
can produce the same file format; see ``NebularTable`` for the keys.
"""

import os
import json

import numpy as np

try:
    # NumPy 2.0+
    from numpy import trapezoid
except ImportError:
    # NumPy < 2.0
    from numpy import trapz as trapezoid

__all__ = ["read_cloudy_grid", "ssp_ionizing_rates", "build_nebular_table"]

# FSPS' own constants (sps_vars.f90), so Q is computed exactly as FSPS does
_LSUN_FSPS = 3.839e33
_HPLANCK_FSPS = 6.6261e-27


def read_cloudy_grid(path):
    """Read an FSPS ``ZAU_*.lines`` / ``.cont`` file.

    Returns
    -------
    wave : (n_feat,)  line wavelengths or continuum wavelength grid [AA]
    logz, age_yr, logu : grid axes
    values : (n_logz, n_age, n_logu, n_feat)  Lsun/Q (lines) or Lsun/Hz/Q (cont)
    """
    with open(path) as f:
        f.readline()
        wave = np.array(f.readline().split(), dtype=float)
        rest = f.read().split("\n")
    rest = [r for r in rest if r.strip()]
    pars = np.array([r.split() for r in rest[0::2]], dtype=float)
    vals = np.array([r.split() for r in rest[1::2]], dtype=float)
    logz, age, logu = (np.unique(pars[:, i]) for i in range(3))
    shape = (len(logz), len(age), len(logu))
    # FSPS reads logZ outermost, then age, then logU
    expect = np.array(np.meshgrid(logz, age, logu, indexing="ij")).reshape(3, -1).T
    if not np.allclose(pars, expect):
        raise ValueError(f"{path}: unexpected grid ordering")
    return wave, logz, age, logu, vals.reshape(shape + (len(wave),))


def _cloudy_axes(path):
    """Grid axes (logz, age_yr, logu) of a ``ZAU_*`` file, without reading the values."""
    with open(path) as f:
        rows = [r for r in f.read().split("\n")[2:] if r.strip()]
    pars = np.array([r.split() for r in rows[0::2]], dtype=float)
    return tuple(np.unique(pars[:, i]) for i in range(3))


def _check_cloudy_axes(lines_path, cont_path):
    """The line and continuum grids must share axes.

    FSPS reads both files but keeps only the axes of the ``.lines`` file.
    Before FSPS commit fc7db5a (2026-07-20) the MIST/Padova/PARSEC ``.lines``
    files carried wrong logZ and age grid points (the values were right; the
    ``.cont`` axes were always right), so tables built from them are mislabelled.
    """
    lax, cax = _cloudy_axes(lines_path), _cloudy_axes(cont_path)
    bad = [name for name, a, b in zip(("gas logZ", "age", "logU"), lax, cax)
           if a.shape != b.shape or not np.allclose(a, b)]
    if bad:
        detail = "; ".join(f"{n}: lines {np.round(a, 3).tolist()} vs cont {np.round(b, 3).tolist()}"
                           for n, a, b in zip(("gas logZ", "age", "logU"), lax, cax)
                           if n in bad)
        raise ValueError(
            f"{os.path.basename(lines_path)} and {os.path.basename(cont_path)} disagree on the "
            f"grid axes ({detail}). This is the mislabelled .lines grid of FSPS before commit "
            "fc7db5a (2026-07-20): update $SPS_HOME/nebular/*.lines from the current FSPS "
            "repository (FSPS's own nebular emission uses these axes too).")


def ssp_ionizing_rates(logzsol_grid, imf_type=1, **sp_kwargs):
    """H-ionising photon rate of FSPS SSPs (photons/s per Msun formed).

    Returns
    -------
    ssp_logage : (n_age,) log10(yr)
    q : (n_logzsol, n_age)
    info : dict with library metadata
    """
    import fsps
    sp = fsps.StellarPopulation(zcontinuous=1, sfh=0, imf_type=imf_type,
                                add_neb_emission=False, add_dust_emission=False,
                                **sp_kwargs)
    qs = []
    for z in logzsol_grid:
        sp.params["logzsol"] = float(z)
        wave, spec = sp.get_spectrum(peraa=False)       # (n_age, n_wave) Lsun/Hz
        sel = wave <= 912.0
        # Q = (Lsun/h) int L_nu dnu/nu = (Lsun/h) int L_nu dlambda/lambda
        integ = trapezoid(spec[:, sel] / wave[sel], wave[sel], axis=1)
        qs.append(integ * _LSUN_FSPS / _HPLANCK_FSPS)
    info = {"libraries": [l.decode() if isinstance(l, bytes) else str(l)
                          for l in sp.libraries],
            "imf_type": imf_type, "fsps_version": getattr(fsps, "__version__", "?")}
    return np.asarray(sp.ssp_ages, dtype=float), np.array(qs), info


def _time_grid(windows, t_min=1e3, n=6000):
    edges = np.unique(np.ravel(windows))
    t = np.logspace(np.log10(t_min), np.log10(edges.max()), n)
    return np.unique(np.concatenate([[0.0], t, edges]))


def _trapz_weights(t, lo, hi):
    """Trapezoid weights so that sum(w * f(t)) = int_lo^hi f dt (lo, hi on the grid)."""
    w = np.zeros_like(t)
    inside = np.where((t >= lo) & (t <= hi))[0]
    dt = np.diff(t[inside])
    w[inside[:-1]] += dt / 2
    w[inside[1:]] += dt / 2
    return w


def _age_integrals(windows, ssp_logage, q, neb_age_yr, logl):
    """Lambda[w, z*, zg, u, feat] for log10 line/cont values ``logl``.

    logl : (n_zg, n_age_neb, n_u, n_feat) log10 per-photon luminosities
    """
    t = _time_grid(windows)
    logt = np.log10(np.clip(t, 10**ssp_logage[0], None))
    # Q(t): log-linear in log(age), clamped to the first SSP age below 1e5 yr
    logq = np.array([np.interp(logt, ssp_logage, np.log10(qz + 1e-300)) for qz in q])
    qt = 10**logq                                                   # (n_z*, n_t)
    # l(t): FSPS locate + clamped linear interpolation in log(age) of log(l)
    la = np.log10(neb_age_yr)
    lt = np.log10(np.clip(t, 1.0, None))
    a1 = np.clip(np.searchsorted(la, lt, side="right") - 1, 0, len(la) - 2)
    da = np.clip((lt - la[a1]) / (la[a1 + 1] - la[a1]), 0.0, 1.0)
    W = np.stack([_trapz_weights(t, lo, hi) for lo, hi in windows])  # (n_w, n_t)
    n_zg, _, n_u, n_f = logl.shape
    out = np.zeros((len(windows), q.shape[0], n_zg, n_u, n_f))
    wq = W[:, None, :] * qt[None, :, :]                              # (n_w, n_z*, n_t)
    for g in range(n_zg):
        # (n_t, n_u, n_f) per-photon luminosity along the time grid
        e = 10**((1 - da)[:, None, None] * logl[g, a1] + da[:, None, None] * logl[g, a1 + 1])
        out[:, :, g] = np.einsum("wzt,tuf->wzuf", wq, e)
    return out


def build_nebular_table(out_path, sps_home=None, isochrone="mist",
                        logzsol_grid=None, windows_yr=((0.0, 1e7), (1e7, 2e7)),
                        continuum=False, imf_type=1):
    """Build a nebular table ``.npz`` for :class:`spased.spectral.NebularLines`.

    Parameters
    ----------
    out_path : str
    sps_home : str, optional   default ``$SPS_HOME``
    isochrone : str            suffix of the Cloudy grid files (``mist`` for MIST)
    logzsol_grid : array       stellar metallicities for Q(t, Z*)
    windows_yr : ((t0, t1), ...) young-age windows (must match ``sfr_young``)
    continuum : bool           also tabulate the nebular continuum (~10 MB)
    """
    sps_home = sps_home or os.environ["SPS_HOME"]
    if logzsol_grid is None:
        logzsol_grid = np.round(np.arange(-2.0, 0.51, 0.25), 3)
    windows = np.asarray(windows_yr, dtype=float)

    lines_path = os.path.join(sps_home, "nebular", f"ZAU_ND_{isochrone}.lines")
    cont_path = os.path.join(sps_home, "nebular", f"ZAU_ND_{isochrone}.cont")
    _check_cloudy_axes(lines_path, cont_path)
    lw, lz, lage, lu, lvals = read_cloudy_grid(lines_path)
    names = _line_names(sps_home, lw)
    ssp_logage, q, info = ssp_ionizing_rates(logzsol_grid, imf_type=imf_type)

    logl = np.log10(lvals + 1e-95).transpose(0, 1, 2, 3)            # (zg, age, u, line)
    lam = _age_integrals(windows, ssp_logage, q, lage, logl)
    tab = dict(line_wave=lw, line_names=np.array(names),
               logzsol=np.asarray(logzsol_grid, dtype=float), gas_logz=lz,
               gas_logu=lu, windows_yr=windows,
               ln_line=np.log(lam + 1e-60).astype(np.float32),
               ssp_logage=ssp_logage, q_ssp=q)
    if continuum:
        cw, _, cage, _, cvals = read_cloudy_grid(cont_path)
        cl =_age_integrals(windows, ssp_logage, q, cage, np.log10(cvals + 1e-95))
        tab.update(cont_wave=cw, ln_cont=np.log(cl + 1e-60).astype(np.float32))
    meta = dict(info, isochrone=isochrone, source="FSPS Cloudy grids (Byler+17)",
                units_line="Lsun per (Msun/yr)", units_cont="Lsun/Hz per (Msun/yr)",
                q_units="photons/s per Msun formed")
    tab["meta"] = np.array(json.dumps(meta))
    np.savez_compressed(out_path, **tab)
    return tab


def _line_names(sps_home, line_wave):
    path = os.path.join(sps_home, "data", "emlines_info.dat")
    info = np.genfromtxt(path, dtype=[("wave", "f8"), ("name", "U40")], delimiter=",")
    if len(info) != len(line_wave) or not np.allclose(info["wave"], line_wave, atol=0.5):
        raise ValueError("emlines_info.dat does not match the Cloudy line list")
    return [str(n) for n in info["name"]]


# ---------------------------------------------------------------------------
# Young stars, dust emission, AGN torus, compressed nebular continuum
# ---------------------------------------------------------------------------

def build_young_star_table(out_path, logzsol_grid=None, window_yr=(0.0, 1e7),
                           imf_type=1, n_sub=40):
    """Stellar L_nu of the young (< 10 Myr) population per unit SFR.

    ``Y(lambda; Z*) = int_window L_ssp(lambda, t; Z*) dt``  [Lsun/Hz per Msun/yr],
    no nebular emission and no dust.  SSP spectra are interpolated linearly in
    log(age) between FSPS ages (as FSPS weights tabular SFHs), and ages below
    the first SSP age use the first SSP.  Used to split an emulated *total*
    stellar spectrum into young and old parts (for birth-cloud dust), or as a
    stand-alone emitter next to an emulator trained on the old population.
    """
    import fsps
    if logzsol_grid is None:
        logzsol_grid = np.round(np.arange(-2.0, 0.51, 0.25), 3)
    sp = fsps.StellarPopulation(zcontinuous=1, sfh=0, imf_type=imf_type,
                                add_neb_emission=False, add_dust_emission=False)
    t0, t1 = window_yr
    tabs = []
    for z in logzsol_grid:
        sp.params["logzsol"] = float(z)
        wave, spec = sp.get_spectrum(peraa=False)            # (n_age, n_wave)
        la = np.asarray(sp.ssp_ages, dtype=float)
        # fine time grid, linear-in-L interpolation in log(age)
        lt = np.linspace(la[0], np.log10(t1), int((np.log10(t1) - la[0]) / 0.05) * n_sub + 1)
        t = 10**lt
        idx = np.clip(np.searchsorted(la, lt, side="right") - 1, 0, len(la) - 2)
        x = np.clip((lt - la[idx]) / (la[idx + 1] - la[idx]), 0.0, 1.0)
        L = (1 - x)[:, None] * spec[idx] + x[:, None] * spec[idx + 1]
        sel = (t >= max(t0, t[0])) & (t <= t1)
        integ = trapezoid(L[sel], t[sel], axis=0)
        if t0 < t[0]:                                         # [t0, first SSP age]
            integ = integ + spec[0] * (t[0] - t0)
        tabs.append(integ)
    tab = dict(wave=np.asarray(wave, dtype=float), logzsol=np.asarray(logzsol_grid, float),
               window_yr=np.asarray(window_yr, float),
               ln_lnu=np.log(np.array(tabs) + 1e-70).astype(np.float32),
               meta=np.array(json.dumps({"units": "Lsun/Hz per (Msun/yr)",
                                         "libraries": [l.decode() if isinstance(l, bytes) else str(l)
                                                       for l in sp.libraries],
                                         "imf_type": imf_type})))
    np.savez_compressed(out_path, **tab)
    return tab


def build_dust_emission_table(out_path, sps_home=None, model="DL07"):
    """Draine & Li (2007) dust emission templates as used by FSPS.

    Stores ``S[qpah, umin, k, lambda]`` (k=0: delta function at Umin,
    k=1: power law Umin..1e6), in the file units (Jy cm^2 sr^-1 H^-1).
    """
    sps_home = sps_home or os.environ["SPS_HOME"]
    qpah = np.array([0.47, 1.12, 1.77, 2.50, 3.19, 3.90, 4.58])
    umin = np.array([0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 0.8, 1.0, 1.2, 1.5, 2.0,
                     2.5, 3.0, 4.0, 5.0, 7.0, 8.0, 12.0, 15.0, 20.0, 25.0])
    S = []
    for k in range(len(qpah)):
        d = np.loadtxt(os.path.join(sps_home, "dust", "dustem", f"{model}_MW3.1_{k}0.dat"),
                       skiprows=2)
        wave = d[:, 0] * 1e4
        S.append(d[:, 1:].T.reshape(len(umin), 2, -1))
    np.savez_compressed(out_path, wave=wave, qpah=qpah, umin=umin,
                        S=np.array(S, dtype=np.float32),
                        meta=np.array(json.dumps({"model": model,
                                                  "units": "Jy cm2 sr-1 H-1 (L_nu per H)"})))


def build_torus_table(out_path, sps_home=None):
    """Nenkova et al. (2008) clumpy torus templates as used by FSPS (int f_nu dnu = 1)."""
    sps_home = sps_home or os.environ["SPS_HOME"]
    path = os.path.join(sps_home, "dust", "Nenkova08_y010_torusg_n10_q2.0.dat")
    d = np.loadtxt(path, skiprows=4)
    tau = np.loadtxt(path, skiprows=3, max_rows=1)
    np.savez_compressed(out_path, wave=d[:, 0], tau=tau, fnu=d[:, 1:].T.astype(np.float64))


def compress_nebular_continuum(in_path, out_path, n_components=16,
                               wave_range=(900.0, 1e6)):
    """SVD-compress the ``ln_cont`` table of a nebular table built with ``continuum=True``.

    Only ``wave_range`` (AA) is kept (the full Cloudy grid runs from X-rays to
    radio, where the floored values ruin a low-rank fit).  Writes
    ``cont_wave, cont_mean (n_w, n_lam), cont_basis (n_w, K, n_lam),
    cont_coeff (n_w, nZ*, nZg, nU, K)`` plus the axes.  Returns the max |d ln L|.
    """
    d = dict(np.load(in_path))
    keep = (d["cont_wave"] >= wave_range[0]) & (d["cont_wave"] <= wave_range[1])
    d["cont_wave"] = d["cont_wave"][keep]
    ln = d["ln_cont"][..., keep].astype(np.float64)
    nw = ln.shape[0]
    means, bases, coeffs, err = [], [], [], 0.0
    for w in range(nw):
        rows = np.maximum(ln[w].reshape(-1, ln.shape[-1]), -80.0)
        mean = rows.mean(axis=0)
        u, s, vt = np.linalg.svd(rows - mean, full_matrices=False)
        c = u[:, :n_components] * s[:n_components]
        err = max(err, float(np.abs(c @ vt[:n_components] + mean - rows).max()))
        means.append(mean)
        bases.append(vt[:n_components])
        coeffs.append(c.reshape(ln.shape[1:-1] + (n_components,)))
    out = {k: d[k] for k in ("logzsol", "gas_logz", "gas_logu", "windows_yr", "meta")}
    out.update(cont_wave=d["cont_wave"], cont_mean=np.array(means, np.float32),
               cont_basis=np.array(bases, np.float32), cont_coeff=np.array(coeffs, np.float32))
    np.savez_compressed(out_path, **out)
    return err
