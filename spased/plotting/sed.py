#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""SED figures: one style for every SED plot in spased.

Every SED figure is drawn by one renderer from the same content, whatever it
came from (a :class:`~spased.models.ScenePrediction` SED, posterior draws of
one, pipeline summaries or observed photometry alone):

* **bandpasses** on top: each filter's throughput (peak 1) filled in its band
  colour and labelled with the band name;
* **the SED**: flux density [µJy, log] against wavelength [µm], rest frame
  by default. The total spectrum is black; each emitting component
  (``SSPStars``, ``NebularLines``, ``QSOGenAGN``, ...) is a thin line in a
  ``gist_earth_r`` colour ranked by its median flux in the plotted range
  (darkest = brightest). With posterior draws every curve carries its 16–84%
  band, shaded in its colour; spectra without dust attenuation are dashed. A
  key of coloured names sits to the right of the axes;
* **photometry** in the band colours: observed (filled dots, 1σ error bars),
  model comparable with the data (open squares; PSF-matched for an aperture
  SED) and intrinsic model (open diamonds, no PSF: the filter projection of
  the drawn spectrum), with a key in the top left corner. With draws, the
  16–84% range of the model photometry is a bar without caps;
* **residuals** ``(observed - model) / σ_obs`` of the model photometry, with
  the ±1σ and ±3σ ranges shaded; with draws, the model's 16–84% range in the
  same units as a bar.

Panels appear only with their content: no residuals without both observed
and model photometry, no strip without filters. The flux limits come from
the attenuated total spectrum in the plotted range (``ymin`` / ``ymax``
replace either); curves and photometry left outside them are listed in a
printed note. SED dictionaries hold
wavelengths in Å and fluxes in maggies; the conversion to µm and µJy happens
here.

Entry points: :func:`plot_sed` and :func:`plot_sed_breakdown` for scene SEDs
(:meth:`~spased.models.ScenePrediction.pixel_sed`,
:meth:`~spased.models.ScenePrediction.aperture_sed`), :func:`plot_observed_sed`
(photometry only; used by ``ObservationSet.plot_sed``) and
:func:`plot_sed_fit` (spectrum and photometry summaries given as arrays; the
pipeline reports).
"""

from dataclasses import dataclass, field

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from ..utils.stats import weighted_quantile, normalize_weights

__all__ = ["MAGGIE_TO_UJY", "plot_sed", "plot_sed_breakdown", "plot_observed_sed",
           "plot_sed_fit", "convolve_spec", "to_nufnu"]

MAGGIE_TO_UJY = 3631e6           # 1 maggie = 3631 Jy
_AA_TO_UM = 1e-4

# Layout of the reference figure, 7 x 4.5 in: bandpass strip 13%, SED 70%,
# residuals 17% of the height; axes span the full width (labels and the key
# lie outside them).
_WIDTH = 7.0
_STRIP_H = 0.13 * 4.5
_MAIN_H = 0.70 * 4.5
_RESID_H = 0.17 * 4.5
_KEY_X = 1.01                    # key column, axes fraction
_KEY_STEP = 1.36                 # key line spacing in font sizes (0.06 of the SED axes)
_LABEL_X = -0.075                # y-label position, axes fraction
_YMIN_FRACTION = 0.01            # ymin: 1% of the attenuated total's 10th percentile
_YMIN_PERCENTILE = 10            # (user, 2026-12-09)

# photometry kind -> marker, marker area [pt^2], filled, key label; drawn in this order
_PHOT_STYLE = {"obs": (".", 60, True, "Observed"),
               "model": ("s", 50, False, "Model"),
               "intrinsic": ("D", 50, False, "Model [intrinsic]")}
_PHOT_KINDS = tuple(_PHOT_STYLE)
_DUSTFREE_DASHES = (3, 6)


def convolve_spec(wave, flux, R, minw=1e3, maxw=5e4,
                  nufnu=False, microns=False, fftsmooth=True):
    """Convolve a spectrum for display purposes

    Parameters
    ----------
    wave : ndarray opf shape (nwave,)
        observed frame wavelength,

    flux : iterable or ndarray of shape (nspec, nwave)
        A list or array of spectra

    R : float
        Resolution in units of lambda/sigma(lambda)
    """
    from sedpy.smoothing import smoothspec
    dlnlam = 1.0 / R / 2
    owave = np.exp(np.arange(np.log(minw), np.log(maxw), dlnlam))
    fout = [smoothspec(wave, f, resolution=R, outwave=owave, smoothtype="R", fftsmooth=fftsmooth)
            for f in np.atleast_2d(flux)]
    fout = np.squeeze(np.array(fout))
    if nufnu:
        return to_nufnu(owave, fout, microns)
    else:
        return owave / 10**(4 * microns), fout


def to_nufnu(ang, maggies, microns=True):
    """Convert from maggies (f_nu) and angstroms to nu*f_nu (cgs) and
    optionally microns
    """
    if microns:
        w = ang / 1e4
    else:
        w = ang
    return w, maggies * 3631e-23 * 3e18 / ang


# Vacuum rest wavelengths in Angstroms: SDSS line table for UV/optical
# (https://classic.sdss.org/dr6/algorithms/linestable.php) and
# https://arxiv.org/abs/1004.5321 for IR fine-structure lines.
_DIAGNOSTIC_LINES = (
    ("Lyα", 1215.67), ("C IV", 1549.48), ("He II", 1640.4),
    ("C III]", 1908.734), ("[O II]", 3727.09),
    ("Hβ", 4862.69), ("[O III]", 4960.30), ("[O III]", 5008.24),
    ("[O I]", 6302.046), ("Hα", 6564.61), ("[N II]", 6585.3),
    ("[S II]", 6718.3), ("[S II]", 6732.7),
    ("Paβ", 12821.6), ("Brγ", 21661.2),
    ("[Ne II]", 128100.), ("[Ne V]", 143200.),
    ("[Ne III]", 155600.), ("[Ne V]", 243200.),
    ("[O IV]", 258900.),
)


# ---------------------------------------------------------------------------
# Figure content, independent of its source. Fluxes in µJy, wavelengths in µm
# in the displayed frame; ``summary`` = (center, low, high), low/high None
# without draws.
# ---------------------------------------------------------------------------

@dataclass
class _Curve:
    label: str
    center: np.ndarray
    low: np.ndarray = None
    high: np.ndarray = None
    dustfree: np.ndarray = None
    color: object = None             # None: assigned by brightness rank
    phot: tuple = None               # component photometry summary


@dataclass
class _View:
    frame: str                       # "Rest" or "Observed"
    z_frame: float                   # wavelengths are divided by 1 + z_frame
    zred: float = None               # the source's redshift (line markers)
    wave: np.ndarray = None
    total: _Curve = None
    components: list = field(default_factory=list)
    draws: list = field(default_factory=list)      # displayed draw spectra of the total
    fwave: np.ndarray = None         # photometry wavelengths
    obs: tuple = None                # (flux, sigma)
    phot: dict = field(default_factory=dict)       # "model"/"intrinsic" -> summary
    filters: list = field(default_factory=list)
    names: list = field(default_factory=list)      # one per filter
    title: str = None


# ---------------------------------------------------------------------------
# The renderer
# ---------------------------------------------------------------------------

def _band_colors(n):
    """RGBA colour of band ``i`` of ``n``: ``jet((i + 2) / (n + 2))``. Bands come
    in wavelength order (as an ``ObservationSet`` keeps them), so the colours
    run blue to red. Bright colours (RGBA sum above 3.7: the yellows and light
    greens) are darkened by 0.1 in each of R, G, B."""
    cmap = matplotlib.colormaps["jet"]
    colors = np.array([cmap((i + 2) / (n + 2)) for i in range(n)]).reshape(n, 4)
    bright = colors.sum(axis=1) > 3.7
    colors[bright, :3] -= 0.1
    return np.clip(colors, 0.0, None)


def _sed_figure(residuals, bandpasses):
    """Figure with the bandpass strip (optional) above the SED axes above the
    residual panel (optional), sharing x, without gaps. Returns ``fig, ax,
    residual_ax, strip`` (None for the panels left out)."""
    rows = (["strip"] if bandpasses else []) + ["main"] + (["resid"] if residuals else [])
    size = {"strip": _STRIP_H, "main": _MAIN_H, "resid": _RESID_H}
    height = sum(size[r] for r in rows)
    fig = plt.figure(figsize=(_WIDTH, height))
    y, rect = height, {}
    for r in rows:
        y -= size[r]
        rect[r] = [0, y / height, 1, size[r] / height]
    ax = fig.add_axes(rect["main"])
    strip = fig.add_axes(rect["strip"], sharex=ax) if bandpasses else None
    resid = fig.add_axes(rect["resid"], sharex=ax) if residuals else None
    return fig, ax, resid, strip


def _filter_span(filters, wave_scale=_AA_TO_UM):
    """Shortest and longest wavelength where any filter transmits."""
    lo, hi = np.inf, -np.inf
    for f in filters:
        w = np.asarray(f.wavelength, dtype=float)[np.asarray(f.transmission, dtype=float) > 0]
        if w.size:
            lo, hi = min(lo, w.min() * wave_scale), max(hi, w.max() * wave_scale)
    return lo, hi


def _positive(*arrays):
    vals = [np.ravel(np.asarray(a, dtype=float)) for a in arrays if a is not None]
    v = np.concatenate(vals) if vals else np.array([])
    return v[np.isfinite(v) & (v > 0)]


def _xlim(view, wave_range, log):
    """``wave_range``, else the filters' span widened by 3% of it at each end
    (in log wavelength on a log axis), else the spectrum's range."""
    if wave_range is not None:
        return tuple(float(v) for v in wave_range)
    lo, hi = _filter_span(view.filters, _AA_TO_UM / (1 + view.z_frame))
    if not (np.isfinite(lo) and np.isfinite(hi) and hi > lo > 0):
        w = _positive(view.wave if view.wave is not None else view.fwave)
        if not w.size:
            return None
        lo, hi = w.min(), w.max()
        return (lo, hi) if hi > lo else (0.9 * lo, 1.1 * hi)
    if log:
        d = np.log(hi / lo)
        return lo * np.exp(-0.03 * d), hi * np.exp(0.03 * d)
    d = hi - lo
    return lo - 0.03 * d, hi + 0.03 * d


def _ylim(view, inside, dustfree):
    """Flux limits from the attenuated total spectrum in range, minimum ``lo``
    and peak ``hi`` (positive values): the bottom at 1% of its 10th
    percentile (robust to a few near-zero values); the top
    at ``top dy^0.09`` as in the reference figure, ``dy = hi / lo`` and
    ``top`` the peak of the drawn totals (the dust-free one too when shown).
    None (autoscale) without a spectrum."""
    if view.total is None or inside is None:
        return None
    total = _positive(view.total.center[inside])
    if not total.size:
        return None
    lo, hi = total.min(), total.max()
    bottom = _YMIN_FRACTION * np.percentile(total, _YMIN_PERCENTILE)
    dy = hi / lo
    top = hi
    if dustfree and view.total.dustfree is not None:
        top = max(top, _positive(view.total.dustfree[inside]).max(initial=hi))
    return bottom, top * dy ** 0.09


def _report_hidden(view, inside, kinds, ylim):
    """Print the curves and photometric points that lie wholly outside the flux
    limits ``ylim``."""
    lo, hi = ylim
    notes = []
    if inside is not None and np.any(inside):
        curves = ([view.total] if view.total is not None else []) + view.components
        hidden = [c.label for c in curves
                  if not np.any((c.center[inside] >= lo) & (c.center[inside] <= hi))]
        if hidden:
            notes.append(f"spectra too faint for the flux range: {', '.join(hidden)}")
    if view.fwave is not None and view.fwave.size:
        n = view.fwave.size
        names = view.names if len(view.names) == n else [f"band {i}" for i in range(n)]
        values = [view.obs[0]] if "obs" in kinds else []
        values += [view.phot[k][0] for k in ("model", "intrinsic") if k in kinds]
        out = [names[i] for i in range(n)
               if values and all(np.isfinite(v[i]) and not lo <= v[i] <= hi for v in values)]
        if out:
            notes.append(f"photometry outside the flux range: {', '.join(out)}")
    if notes:
        print(f"Not on the plot ({lo:.3g}-{hi:.3g} µJy): " + "; ".join(notes)
              + ". Pass ymin / ymax to show them.")


def _draw_indices(samples, n_samples, seed=None, weights=None):
    """Subset of draws to display (chosen with probability proportional to
    their weights); percentiles always use every draw with its weight."""
    n = len(samples)
    if n_samples is None:
        return np.arange(n)
    if (isinstance(n_samples, bool) or
            not isinstance(n_samples, (int, np.integer)) or n_samples < 0):
        raise ValueError("N_samples must be a non-negative integer or None")
    k = min(int(n_samples), n)
    if k == 0:
        return np.array([], dtype=int)
    p = None if weights is None else normalize_weights(weights, n)
    if p is not None:
        k = min(k, int(np.count_nonzero(p)))
    return np.sort(np.random.default_rng(seed).choice(n, k, replace=False, p=p))


def _component_colors(components, sel):
    """Fill in the colours not set explicitly: ``gist_earth_r((rank + 1) / (n +
    2))``, rank by median flux in the plotted range (as in the reference
    figure). Returns the components from the brightest down (the key order)."""
    med = [float(np.nanmedian(c.center[sel])) if np.any(sel) and np.any(np.isfinite(c.center[sel]))
           else -np.inf for c in components]
    order = np.argsort(med, kind="stable")
    cmap = matplotlib.colormaps["gist_earth_r"]
    n = len(components)
    for rank, i in enumerate(order):
        if components[i].color is None:
            components[i].color = cmap((rank + 1) / (n + 2))
    return [components[i] for i in order[::-1]]


def _draw_curve(ax, wave, curve, sel, lw, band_alpha, dustfree, zorder):
    if curve.low is not None:
        ax.fill_between(wave[sel], curve.low[sel], curve.high[sel], color=curve.color,
                        alpha=band_alpha, lw=0, zorder=zorder)
    ax.plot(wave[sel], curve.center[sel], lw=lw, color=curve.color, zorder=zorder)
    if dustfree and curve.dustfree is not None:
        ax.plot(wave[sel], curve.dustfree[sel], lw=0.5, color=curve.color,
                dashes=_DUSTFREE_DASHES, zorder=zorder)


def _errorbar(ax, x, y, yerr, color, marker, area, filled, capsize, zorder):
    ax.errorbar(x, y, yerr=yerr, marker=marker, ms=np.sqrt(area), mec=color,
                mfc=color if filled else "none", ecolor=color, ls="none",
                capsize=capsize, elinewidth=1, zorder=zorder)


def _interval(c, lo, hi, i):
    if lo is None:
        return None
    return [[max(c[i] - lo[i], 0.0)], [max(hi[i] - c[i], 0.0)]]


def _draw_photometry(ax, view, colors, kinds):
    for kind in _PHOT_KINDS:
        if kind not in kinds:
            continue
        marker, area, filled, _ = _PHOT_STYLE[kind]
        if kind == "obs":
            flux, sigma = view.obs
            for i in np.flatnonzero(np.isfinite(flux) & np.isfinite(sigma) & (sigma > 0)):
                _errorbar(ax, view.fwave[i], flux[i], sigma[i], colors[i], marker, area,
                          filled, 3, 5)
        else:
            c, lo, hi = view.phot[kind]
            for i in np.flatnonzero(np.isfinite(c)):
                _errorbar(ax, view.fwave[i], c[i], _interval(c, lo, hi, i), colors[i],
                          marker, area, filled, 0, 4)


def _draw_component_phot(ax, view):
    for curve in view.components:
        if curve.phot is None:
            continue
        c, lo, hi = curve.phot
        for i in np.flatnonzero(np.isfinite(c)):
            _errorbar(ax, view.fwave[i], c[i], _interval(c, lo, hi, i), curve.color,
                      "o", 12, True, 0, 4)


def _chi(view):
    """``(observed - model) / sigma`` of the model photometry's center and, with
    draws, of its 16/84 percentiles; None without both."""
    if view.obs is None or "model" not in view.phot:
        return None
    flux, sigma = view.obs
    c, lo, hi = view.phot["model"]
    unit = np.where(np.isfinite(sigma) & (sigma > 0), sigma, np.nan)
    chi = (flux - c) / unit
    if not np.any(np.isfinite(chi)):
        return None
    if lo is None:
        return chi, None, None
    return chi, (flux - hi) / unit, (flux - lo) / unit


def _draw_residuals(rax, view, chi, colors):
    chi, chi_lo, chi_hi = chi
    rax.axhspan(-3, 3, alpha=0.5, color="#f0f0f0", lw=0)
    rax.axhspan(-1, 1, alpha=0.5, color="#e0e0e0", lw=0)
    rax.axhline(0, lw=0.5, color="#aaa")
    for i in np.flatnonzero(np.isfinite(chi)):
        if chi_lo is not None and np.isfinite(chi_lo[i]) and np.isfinite(chi_hi[i]):
            rax.errorbar(view.fwave[i], chi[i], yerr=_interval(chi, chi_lo, chi_hi, i),
                         fmt="none", ecolor=colors[i], elinewidth=1, capsize=0, zorder=2)
        rax.scatter(view.fwave[i], chi[i], s=60, marker=".", color=colors[i], zorder=3)
    reach = np.abs(np.concatenate([a for a in (chi, chi_lo, chi_hi) if a is not None]))
    reach = reach[np.isfinite(reach)]
    lim = 1.3 * reach.max() if reach.size and reach.max() > 0 else 1.0
    rax.set_ylim(-lim, lim)
    rax.set_ylabel(r"Residual [$\sigma$]")
    rax.spines["top"].set_linewidth(0.5)


def _draw_strip(sax, view):
    """Each filter's throughput scaled to a peak of 1, filled, in its band
    colour, with the band name at the middle of its half-maximum range."""
    colors = _band_colors(len(view.filters))
    scale = _AA_TO_UM / (1 + view.z_frame)
    for f, name, color in zip(view.filters, view.names, colors):
        w = np.asarray(f.wavelength, dtype=float) * scale
        t = np.asarray(f.transmission, dtype=float)
        ok = np.isfinite(w) & np.isfinite(t)
        if not np.any(ok) or t[ok].max() <= 0:
            continue
        w, t = w[ok], t[ok] / t[ok].max()
        sax.fill_between(w, t, alpha=0.1, color=color, lw=0)
        sax.plot(w, t, lw=0.5, color=color)
        half = w[t >= 0.5]
        sax.text(0.5 * (half.min() + half.max()), 0.5, name, color=color, rotation=90,
                 ha="left", va="center", size=6, clip_on=True)
    sax.set_ylim(0, 1.01)
    sax.axis("off")


def _draw_lines(ax, view, xlim):
    """Diagnostic emission lines of the source within ``xlim``."""
    if view.zred is None or not np.isfinite(view.zred):
        return
    shift = (1 + view.zred) / (1 + view.z_frame) * _AA_TO_UM
    visible = [(name, rest * shift) for name, rest in _DIAGNOSTIC_LINES
               if xlim[0] <= rest * shift <= xlim[1]]
    for i, (name, w) in enumerate(visible):
        ax.axvline(w, color="0.45", alpha=0.3, lw=0.6, zorder=0)
        ax.text(w, 0.98 - 0.09 * (i % 3), name, rotation=90, fontsize=6, color="0.4",
                va="top", ha="right", transform=ax.get_xaxis_transform(), clip_on=True)


def _draw_key(ax, entries):
    """Key to the right of the axes, from the top: ``("text", label, color)``
    (a coloured name) or ``("line", label, line kwargs)``; None leaves a
    gap."""
    from matplotlib.lines import Line2D
    from matplotlib.transforms import offset_copy
    step = _KEY_STEP * matplotlib.rcParams["font.size"]
    y = 0.5 * step
    for entry in entries:
        if entry is None:
            y += 0.6 * step
            continue
        kind, label, style = entry
        tr = offset_copy(ax.transAxes, fig=ax.figure, y=-y, units="points")
        x_text = _KEY_X
        if kind == "text":
            ax.text(_KEY_X, 1, label, color=style, transform=tr, ha="left", va="center",
                    clip_on=False)
        else:
            art = Line2D([_KEY_X, _KEY_X + 0.03], [1, 1], **style)
            art.set_transform(tr)
            art.set_clip_on(False)
            ax.add_artist(art)
            x_text = _KEY_X + 0.04
            ax.text(x_text, 1, label, color="k", transform=tr, ha="left", va="center",
                    clip_on=False)
        y += step


def _draw_phot_key(ax, kinds):
    """The photometry kinds drawn, in one row in the top left corner: black
    markers (filled for the observed points) and their names."""
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker=m, ms=np.sqrt(area), ls="none", mec="k",
                      mfc="k" if filled else "none", label=label)
               for kind, (m, area, filled, label) in _PHOT_STYLE.items() if kind in kinds]
    if handles:
        ax.add_artist(ax.legend(handles=handles, loc="upper left", ncol=len(handles),
                                frameon=False, handletextpad=0.1, columnspacing=1.2,
                                borderaxespad=0.6))


def _key_entries(view, dustfree):
    entries = []
    if view.total is not None:
        entries.append(("text", view.total.label, "k"))
        entries += [("text", c.label, c.color) for c in view.components]
    style = []
    if dustfree:
        style += [("line", "Dusty", dict(color="k", lw=0.5)),
                  ("line", "Dust-free", dict(color="k", lw=0.5, dashes=_DUSTFREE_DASHES))]
    if view.draws:
        style.append(("line", "Draws", dict(color="0.5", lw=0.5)))
    if entries and style:
        entries.append(None)
    return entries + style


def _render(view, *, ax=None, residual_ax=None, bandpass_ax=None, show_bandpasses=True,
            photometry=None, show_dustfree=None, show_component_phot=False, wave_range=None,
            xscale="linear", ymin=None, ymax=None, show_lines=False, show_legend=True,
            show_residuals=True):
    """Draw ``view`` in the common style; returns ``fig, ax, residual_ax,
    bandpass_ax`` (None for panels not drawn)."""
    if xscale not in ("linear", "log"):
        raise ValueError("xscale must be 'linear' or 'log'")
    available = ({"obs"} if view.obs is not None else set()) | set(view.phot)
    if photometry is None:
        kinds = available
    else:
        kinds = {photometry} if isinstance(photometry, str) else set(photometry)
        unknown = kinds - set(_PHOT_KINDS)
        if unknown:
            raise ValueError(f"unknown photometry {sorted(unknown)}; choose from {_PHOT_KINDS}")
        missing = kinds - available
        if missing:
            raise ValueError(f"this SED has no {sorted(missing)} photometry "
                             f"(available: {sorted(available)})")
    has_dustfree = view.total is not None and view.total.dustfree is not None
    if show_dustfree and not has_dustfree:
        raise ValueError("no dust-free spectra: predict with include_dustfree=True")
    dustfree = has_dustfree if show_dustfree is None else bool(show_dustfree)
    chi = _chi(view) if show_residuals and {"obs", "model"} <= kinds else None
    strip_wanted = show_bandpasses and bool(view.filters)

    created = ax is None
    if created and (residual_ax is not None or bandpass_ax is not None):
        raise ValueError("pass ax (the SED axes) with residual_ax / bandpass_ax")
    if created:
        fig, ax, residual_ax, bandpass_ax = _sed_figure(chi is not None, strip_wanted)
    else:
        fig = ax.figure
        for extra, wanted in ((residual_ax, chi is not None), (bandpass_ax, strip_wanted)):
            if extra is not None and not wanted:
                extra.set_visible(False)
        residual_ax = residual_ax if chi is not None else None
        bandpass_ax = bandpass_ax if strip_wanted else None
    panels = [a for a in (ax, residual_ax, bandpass_ax) if a is not None]
    for a in panels:          # your own panels need not share x with ax
        a.set_xscale(xscale)
    xlim = _xlim(view, wave_range, xscale == "log")

    sel = inside = None
    if view.wave is not None:
        inside = np.ones(view.wave.shape, bool) if xlim is None else (
            (view.wave >= xlim[0]) & (view.wave <= xlim[1]))
        # one more sample each side, so the curves reach the axes' edges
        sel = np.convolve(inside, np.ones(3), mode="same") > 0
        view.total.color = "k" if view.total.color is None else view.total.color
        view.components = _component_colors(view.components, inside)
        if view.draws:
            from matplotlib.collections import LineCollection
            ax.add_collection(LineCollection(
                [np.column_stack((view.wave[sel], d[sel])) for d in view.draws],
                colors=["0.5"], linewidths=0.5,
                alpha=float(np.clip(3 / len(view.draws), 0.08, 0.35)), zorder=1))
        _draw_curve(ax, view.wave, view.total, sel, 1.0, 0.2, dustfree, 2)
        for curve in view.components[::-1]:          # faintest first
            _draw_curve(ax, view.wave, curve, sel, 0.5, 0.2, dustfree, 2)

    colors = _band_colors(view.fwave.size) if view.fwave is not None else []
    _draw_photometry(ax, view, colors, kinds)
    if show_component_phot:
        _draw_component_phot(ax, view)
    if residual_ax is not None:
        _draw_residuals(residual_ax, view, chi, colors)
    if bandpass_ax is not None:
        _draw_strip(bandpass_ax, view)

    ax.set_yscale("log")
    if xlim is not None:
        for a in panels:
            a.set_xlim(*xlim)
    limits = _ylim(view, inside, dustfree) or (None, None)
    bottom, top = (limits[0] if ymin is None else ymin), (limits[1] if ymax is None else ymax)
    if bottom is not None or top is not None:
        ax.set_ylim(bottom=bottom, top=top)
    _report_hidden(view, inside, kinds, ax.get_ylim())
    if show_lines and xlim is not None:
        _draw_lines(ax, view, xlim)
    if show_legend:
        _draw_key(ax, _key_entries(view, dustfree))
        _draw_phot_key(ax, kinds)
    _finish_axes(fig, ax, residual_ax, bandpass_ax, view, xscale, created)
    return fig, ax, residual_ax, bandpass_ax


def _plain_log_ticks(axis):
    """Plain numbers (0.3, 1, 2) on a log wavelength axis, minor ticks
    labelled when the axis spans few decades."""
    from matplotlib.ticker import LogFormatter

    class _Plain(LogFormatter):
        def _num_to_string(self, x, vmin, vmax):
            return f"{x:g}"

    axis.set_major_formatter(_Plain(labelOnlyBase=False))
    axis.set_minor_formatter(_Plain(labelOnlyBase=False, minor_thresholds=(2, 0.5)))


def _finish_axes(fig, ax, rax, sax, view, xscale, created):
    bottom = rax if rax is not None else ax
    if rax is not None:
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(which="both", bottom=False, labelbottom=False)
    if xscale == "log":
        _plain_log_ticks(bottom.xaxis)
    ax.set_ylabel(r"Flux [$\mu$Jy]")
    bottom.set_xlabel(rf"{view.frame}-frame wavelength [$\mu$m]")
    if created:
        for a in (ax, rax):
            if a is not None:
                a.yaxis.set_label_coords(_LABEL_X, 0.5)
    if view.title:
        (sax if sax is not None else ax).set_title(view.title, fontsize=10)


# ---------------------------------------------------------------------------
# Scene SEDs (ScenePrediction.pixel_sed / aperture_sed and draws of them)
# ---------------------------------------------------------------------------

def _filter_objects(base, filters):
    if filters is None:
        filters = base.get("filters", base.get("filter_names", []))
    if isinstance(filters, dict):
        filters = list(filters.values())
    if isinstance(filters, str):
        filters = [filters]
    filters = list(filters) if filters is not None else []
    if filters and isinstance(filters[0], str):
        from sedpy.observate import load_filters
        filters = load_filters(filters)
    return [f for f in filters if getattr(f, "wave_effective", None) is not None]


def _band_names(filters, names):
    names = list(names) if names is not None else []
    if len(names) != len(filters):
        names = [getattr(f, "name", f"band {i}") for i, f in enumerate(filters)]
    return [str(n).replace("_", " ") for n in names]


def _summary(center_sed, samples, best_fit, weights, get):
    """``(center, low, high)`` of ``get(sed)``: the SED's own value without
    draws; with draws the weighted 16/84 percentiles and the median (or
    ``best_fit``) as center. None if any SED lacks the quantity."""
    if not samples:
        v = get(center_sed)
        return None if v is None else (v, None, None)
    values = [get(s) for s in samples]
    if any(v is None for v in values):
        return None
    low, median, high = weighted_quantile(np.stack(values), [0.16, 0.5, 0.84], weights, axis=0)
    if best_fit is not None:
        median = get(best_fit)
        if median is None:
            return None
    return median, low, high


def _spectrum_getter(key, wave_aa, dustfree=False):
    """µJy spectrum ``key`` of an SED (its dust-free version) on ``wave_aa``."""
    def get(s):
        src = s.get("dustfree", {}) if dustfree else s
        if key not in src:
            return None
        v = np.asarray(src[key], dtype=float) * MAGGIE_TO_UJY
        w = np.asarray(s["wavelength"], dtype=float)
        if w.shape == wave_aa.shape and np.array_equal(w, wave_aa):
            return v
        return np.interp(wave_aa, w, v, left=np.nan, right=np.nan)
    return get


def _phot_getter(kind):
    """µJy model photometry: ``"model"`` (``phot_model``, comparable with the
    data; a bare dict's ``phot``) or ``"intrinsic"`` (``phot_intrinsic``)."""
    def get(s):
        if kind == "model":
            v = s.get("phot_model")
            if v is None and "phot_intrinsic" not in s:
                v = s.get("phot")
        else:
            v = s.get("phot_intrinsic")
        return None if v is None else np.asarray(v, dtype=float) * MAGGIE_TO_UJY
    return get


def _component_phot_getter(key):
    def get(s):
        v = (s.get("component_phot") or {}).get(key)
        return None if v is None else np.asarray(v, dtype=float) * MAGGIE_TO_UJY
    return get


def _per_component(values, what, names, chosen, matches):
    """``{name: value}`` from a dict keyed like ``components`` (names or
    classes), or from a sequence with one value per plotted component (in the
    order of ``components``) or per component of the SED (in model order)."""
    if values is None:
        return {}
    if isinstance(values, dict):
        return {n: v for n in chosen for sel, v in values.items() if matches(sel, n)}
    if isinstance(values, str):
        raise TypeError(f"{what} must be a dict or a sequence, not a string")
    values = list(values)
    if len(values) == len(chosen):
        return dict(zip(chosen, values))
    if len(values) == len(names):
        return dict(zip(names, values))
    raise ValueError(f"{len(values)} {what} for {len(chosen)} plotted components "
                     f"({len(names)} in the SED: {names})")


def _select_components(sed, components, component_labels, component_colors):
    """``[(key, label, color)]`` of the components to draw (color None: by
    brightness). ``components`` selects by name or emitter class (a name or
    the class itself), in its order; None: all, in model order."""
    types = dict(sed.get("component_types", {}))
    names = list(sed.get("components", []))
    counts = {}
    for name in names:
        counts[types.get(name, name)] = counts.get(types.get(name, name), 0) + 1

    def matches(selector, key):
        if isinstance(selector, type):
            selector = selector.__name__
        return selector == key or selector == types.get(key)

    chosen = names
    if components is not None:
        selectors = [components] if isinstance(components, (str, type)) else list(components)
        missing = [s for s in selectors if not any(matches(s, n) for n in names)]
        if missing:
            available = [f"{n} ({types[n]})" if n in types else n for n in names]
            raise ValueError(f"components {missing} are not in this SED; available: {available}")
        chosen = list(dict.fromkeys(n for s in selectors for n in names if matches(s, n)))
    labels = _per_component(component_labels, "component_labels", names, chosen, matches)
    colors = _per_component(component_colors, "component_colors", names, chosen, matches)
    out = []
    for name in chosen:
        cls = types.get(name, name)
        default = cls if counts[cls] == 1 else f"{cls} ({name})"
        out.append((name, labels.get(name, default), colors.get(name)))
    return out


def _scene_view(sed, samples, best_fit, weights, *, components, component_labels,
                component_colors, show_component_phot, rest_frame, zred, filters,
                N_samples, seed):
    """The figure content of a scene SED (or of draws of it)."""
    if isinstance(sed, (list, tuple)):
        if samples is not None:
            raise ValueError("pass the draws either as sed or as samples")
        sed, samples = None, sed
    samples = list(samples) if samples is not None else []
    if sed is None and best_fit is None and not samples:
        raise ValueError("provide sed, samples, or best_fit")
    if weights is not None and len(np.asarray(weights)) != len(samples):
        raise ValueError(f"{len(np.asarray(weights))} weights for {len(samples)} draws")
    w = normalize_weights(weights, len(samples)) if samples else None
    base = sed if sed is not None else best_fit if best_fit is not None else samples[0]
    center = best_fit if best_fit is not None else samples[0] if samples else base
    meta = {**center, **base}
    seds = [center, *samples]

    z_src = zred if zred is not None else meta.get("zred")
    if rest_frame:
        if z_src is None:
            raise ValueError("a rest-frame plot needs a redshift: pass zred, or rest_frame=False")
        if zred is None and len({float(s["zred"]) for s in seds if "zred" in s}) > 1:
            raise ValueError("the draws have different redshifts: pass zred (the frame to "
                             "show) or rest_frame=False")
    z_frame = float(z_src) if rest_frame else 0.0
    view = _View(frame="Rest" if rest_frame else "Observed", z_frame=z_frame,
                 zred=None if z_src is None else float(z_src))

    if "wavelength" in center:
        wave_aa = np.asarray(center["wavelength"], dtype=float)
        view.wave = wave_aa * _AA_TO_UM / (1 + z_frame)
        chosen = _select_components(meta, components, component_labels, component_colors)
        centre_name = (" (best fit)" if best_fit is not None else
                       " (median)" if samples else "")
        total = ("Total" if chosen else "Model") + centre_name
        for key, name, color in [("total", total, "k"), *chosen]:
            get = _spectrum_getter(key, wave_aa)
            s = _summary(center, samples, best_fit, w, get)
            if s is None:
                if key == "total":
                    raise ValueError("the SED has no total spectrum")
                continue
            df = _summary(center, samples, best_fit, w, _spectrum_getter(key, wave_aa, True))
            curve = _Curve(name, *s, dustfree=None if df is None else df[0], color=color)
            if key == "total":
                view.total = curve
                continue
            if show_component_phot:
                curve.phot = _summary(center, samples, best_fit, w, _component_phot_getter(key))
            view.components.append(curve)
        get_total = _spectrum_getter("total", wave_aa)
        view.draws = [get_total(samples[i]) for i in _draw_indices(samples, N_samples, seed, w)]

    fwave = meta.get("filter_wavelength")
    if fwave is not None and len(fwave):
        view.fwave = np.asarray(fwave, dtype=float) * _AA_TO_UM / (1 + z_frame)
        for kind in ("model", "intrinsic"):
            s = _summary(center, samples, best_fit, w, _phot_getter(kind))
            if s is not None:
                view.phot[kind] = s
        if "phot_obs" in meta and "phot_unc" in meta:
            view.obs = (np.asarray(meta["phot_obs"], dtype=float) * MAGGIE_TO_UJY,
                        np.asarray(meta["phot_unc"], dtype=float) * MAGGIE_TO_UJY)
    view.filters = _filter_objects(meta, filters)
    view.names = _band_names(view.filters, None if filters is not None
                             else meta.get("filter_names"))
    return view


def plot_sed_breakdown(sed=None, ax=None, residual_ax=None, wave_range=None, *,
                       components=None, component_labels=None, component_colors=None,
                       samples=None, weights=None, best_fit=None, N_samples=0, seed=None,
                       photometry=None, show_component_phot=False, rest_frame=True, zred=None,
                       filters=None, show_bandpasses=True, bandpass_ax=None, show_dustfree=None,
                       xscale="linear", ymin=None, ymax=None, show_lines=False,
                       show_legend=True, show_residuals=True):
    """Plot a pixel or aperture SED split into its emitting components.

    The style is described in the module docstring. The components are the
    spectral model's emitters (``SSPStars``, ``NebularLines``,
    ``QSOGenAGN``, ``DustEmission``, ...), each after all stages (dust
    attenuation, IGM); they sum to the total. Spectra are the physical pixel
    or aperture sums (no PSF). With draws, every curve is the pointwise
    median (or ``best_fit``) with its 16–84% band; a pointwise median is not
    the spectrum of one parameter vector, and it need not integrate to the
    median photometry.

    Parameters
    ----------
    sed : dict or list of dict, optional
        :meth:`~spased.models.ScenePrediction.pixel_sed` or
        :meth:`~spased.models.ScenePrediction.aperture_sed` output (with
        samples it gives the observations and labels, not the center). A list
        is taken as ``samples``.
    ax, residual_ax : matplotlib Axes, optional
        Your own axes for the SED and the residuals (e.g. one panel of a
        larger figure); with ``bandpass_ax``, the strip. Panels without axes
        are left out (pass only ``ax`` for the SED alone); x scale and limits
        are set on every axes given, so they need not share x. None (default):
        a new figure with every panel the SED has.
    wave_range : pair of float, optional
        Wavelength limits in µm, in the plotted frame. Default: where the
        filters transmit, widened by 3% of that span at each end.
    components : str, type or sequence of them, optional
        Components to draw besides the total: component names
        (``"agn_disk"``, ``"stellar"``) or emitter classes, by name
        (``"AGNDisk"``, ``"SSPStars"``) or as the class itself (every emitter
        of that class). None: all; ``[]``: none (as :func:`plot_sed`).
    component_labels, component_colors : dict or sequence, optional
        Key labels and colours replacing the defaults (class names; colours
        ranked by brightness): a dict keyed like ``components`` (only those
        listed change), or a sequence with one entry per plotted component
        (in the order of ``components``) or per component of the SED (in
        model order, ``sed["components"]``).
    samples : sequence of dict, optional
        The SED at posterior draws: medians and 16–84% bands of every curve
        and of the model photometry.
    weights : array, optional
        Posterior weight of each draw (None: equal).
    best_fit : dict, optional
        SED drawn as the center instead of the median.
    N_samples : int or None
        Number of randomly chosen draws of the total to draw as thin lines
        (None: all). The percentiles always use every draw.
    seed : int, optional
        Seed for choosing those draws.
    photometry : str or sequence of str, optional
        Photometry to show among ``"obs"`` (observed), ``"model"``
        (``phot_model``: PSF-matched, comparable with the data) and
        ``"intrinsic"`` (``phot_intrinsic``: no PSF). None: all the SED has.
        Residuals need ``"obs"`` and ``"model"``.
    show_component_phot : bool
        Also mark each component's model photometry (small dots in its
        colour).
    rest_frame : bool
        Rest-frame wavelengths (default; at the SED's ``zred``, or ``zred``).
        Fluxes are the observed ones either way.
    zred : float, optional
        Redshift of the rest frame and of the line markers; default the
        SED's.
    filters : sequence of sedpy filters or names, optional
        Bandpasses for the strip; default the SED's.
    show_bandpasses : bool
        Draw the bandpass strip (in ``bandpass_ax`` when ``ax`` is given).
    bandpass_ax : matplotlib Axes, optional
        Existing axes for the bandpasses, with ``ax``.
    show_dustfree : bool or None
        Draw each curve without dust attenuation, dashed (from
        ``predict_scene(..., include_dustfree=True)``; the center only).
        None: when the SED has them.
    xscale : {"linear", "log"}
        Wavelength axis scale.
    ymin, ymax : float, optional
        Flux limits [µJy], replacing the default ones: the bottom at 1% of
        the attenuated total's 10th percentile in range, the top at the peak (of the
        dust-free total when shown) times ``dy^0.09``, ``dy`` the attenuated
        total's max / min. Curves and photometry left outside are listed in
        a printed note.
    show_lines : bool
        Mark diagnostic emission lines.
    show_legend : bool
        Draw the legends: the curve labels to the right of the axes and the
        photometry labels in the top left corner. False: neither.
    show_residuals : bool
        Draw the residual panel when the SED has observed and model
        photometry (default). False: the SED and bandpasses only.

    Returns
    -------
    ax, residual_ax : matplotlib Axes
        ``residual_ax`` is None without residuals; the figure is
        ``ax.figure``.
    """
    view = _scene_view(sed, samples, best_fit, weights, components=components,
                       component_labels=component_labels, component_colors=component_colors,
                       show_component_phot=show_component_phot, rest_frame=rest_frame,
                       zred=zred, filters=filters, N_samples=N_samples, seed=seed)
    _, ax, residual_ax, _ = _render(
        view, ax=ax, residual_ax=residual_ax, bandpass_ax=bandpass_ax,
        show_bandpasses=show_bandpasses, photometry=photometry, show_dustfree=show_dustfree,
        show_component_phot=show_component_phot, wave_range=wave_range, xscale=xscale,
        ymin=ymin, ymax=ymax, show_lines=show_lines, show_legend=show_legend,
        show_residuals=show_residuals)
    return ax, residual_ax


def plot_sed(sed=None, samples=None, ax=None, residual_ax=None, wave_range=None, *,
             weights=None, best_fit=None, N_samples=0, seed=None, photometry=None,
             rest_frame=True, zred=None, filters=None, show_bandpasses=True, bandpass_ax=None,
             show_dustfree=None, xscale="linear", ymin=None, ymax=None, show_lines=False,
             show_legend=True, show_residuals=True):
    """Plot a pixel or aperture SED: the total spectrum (with its 16–84% band
    when ``samples`` are given), the photometry and the residuals, in the
    style of the module docstring. :func:`plot_sed_breakdown` with no
    components; the parameters are the same.

    Returns
    -------
    ax, residual_ax : matplotlib Axes
        ``residual_ax`` is None without residuals.
    """
    return plot_sed_breakdown(
        sed, ax=ax, residual_ax=residual_ax, wave_range=wave_range,
        components=[], samples=samples,
        weights=weights, best_fit=best_fit, N_samples=N_samples, seed=seed,
        photometry=photometry, rest_frame=rest_frame, zred=zred, filters=filters,
        show_bandpasses=show_bandpasses, bandpass_ax=bandpass_ax, show_dustfree=show_dustfree,
        xscale=xscale, ymin=ymin, ymax=ymax, show_lines=show_lines, show_legend=show_legend,
        show_residuals=show_residuals)


# ---------------------------------------------------------------------------
# Array inputs: observed photometry and the pipeline's summaries
# ---------------------------------------------------------------------------

def _array_view(wave_aa, filters, names, zred, title):
    z = 0.0 if zred is None else float(zred)
    filters = list(filters)
    return _View(frame="Observed" if zred is None else "Rest", z_frame=z, zred=zred,
                 fwave=np.asarray(wave_aa, dtype=float) * _AA_TO_UM / (1 + z),
                 filters=filters, names=_band_names(filters, names), title=title)


def plot_observed_sed(wave_aa, flux, sigma, filters, names, zred=None, title=None,
                      xscale="linear", ymin=None, ymax=None, show_legend=True,
                      show_bandpasses=True):
    """Observed photometry (maggies; µJy on the plot, 1σ error bars) at the
    bands' effective wavelengths ``wave_aa`` [Å], with the bandpasses on top;
    observed frame, or rest frame at ``zred``. No model. Returns the figure."""
    view = _array_view(wave_aa, filters, names, zred, title)
    view.obs = (np.asarray(flux, dtype=float) * MAGGIE_TO_UJY,
                np.asarray(sigma, dtype=float) * MAGGIE_TO_UJY)
    return _render(view, xscale=xscale, ymin=ymin, ymax=ymax, show_legend=show_legend,
                   show_bandpasses=show_bandpasses)[0]


def plot_sed_fit(wave_aa, filters, names, obs_flux, obs_sigma, spectrum_wave=None,
                 spectrum_q=None, phot_q=None, title=None, center_label="posterior median",
                 zred=None, xscale="linear", ymin=None, ymax=None, show_legend=True,
                 show_residuals=True, show_bandpasses=True):
    """An SED fit from summaries: observed photometry, the model spectrum
    (``spectrum_q``: 16/50/84 rows, or one row for a point model, maggies on
    ``spectrum_wave`` [Å]), the model photometry (``phot_q`` likewise; open
    squares) and the residuals of its median (or point) values. Observed
    frame, or rest frame at ``zred``. A pointwise median spectrum is not the
    spectrum of one parameter vector; model photometry comes from each draw,
    not from the median spectrum. Returns the figure."""
    view = _array_view(wave_aa, filters, names, zred, title)
    view.obs = (np.asarray(obs_flux, dtype=float) * MAGGIE_TO_UJY,
                np.asarray(obs_sigma, dtype=float) * MAGGIE_TO_UJY)
    if spectrum_q is not None:
        sq = np.atleast_2d(np.asarray(spectrum_q, dtype=float)) * MAGGIE_TO_UJY
        view.wave = np.asarray(spectrum_wave, dtype=float) * _AA_TO_UM / (1 + view.z_frame)
        q = (sq[1], sq[0], sq[2]) if len(sq) == 3 else (sq[0], None, None)
        view.total = _Curve(center_label[:1].upper() + center_label[1:], *q)
    if phot_q is not None:
        pq = np.atleast_2d(np.asarray(phot_q, dtype=float)) * MAGGIE_TO_UJY
        view.phot["model"] = (pq[1], pq[0], pq[2]) if len(pq) == 3 else (pq[0], None, None)
    return _render(view, xscale=xscale, ymin=ymin, ymax=ymax, show_legend=show_legend,
                   show_residuals=show_residuals, show_bandpasses=show_bandpasses)[0]
