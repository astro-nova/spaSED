#!/usr/bin/env python
# -*- coding: utf-8 -*-

import warnings

import numpy as np

from sedpy.smoothing import smoothspec

from ..utils.stats import weighted_quantile, normalize_weights
from .reports import (MAGGIE_TO_UJY, _band_colors, _bandpass_strip, _filter_span,
                      _finish_sed_axes, _plot_observed_points, _sed_figure)

# SED dictionaries hold wavelengths in AA and fluxes in maggies; the figures
# show µm and µJy. The conversion happens where values are read from them.
_AA_TO_UM = 1e-4

__all__ = ["convolve_spec", "to_nufnu", "plot_sed", "plot_sed_breakdown"]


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


def _spectrum_values(sed, key):
    """Pixel or aperture spectrum ``key`` (no PSF) in µJy."""
    return np.asarray(sed[key], dtype=float) * MAGGIE_TO_UJY


def _source_wave(sed, field=None):
    """Wavelengths [µm] of the SED's spectra."""
    return np.asarray(sed["wavelength"], dtype=float) * _AA_TO_UM


def _on_wave(sed, field, wave):
    source_wave = _source_wave(sed, field)
    values = _spectrum_values(sed, field)
    if source_wave.shape == wave.shape and np.array_equal(source_wave, wave):
        return values
    rows = values.reshape(-1, values.shape[-1])
    interpolated = np.stack([
        np.interp(wave, source_wave, row, left=np.nan, right=np.nan)
        for row in rows])
    return interpolated.reshape(values.shape[:-1] + wave.shape)


def _quantiles(values, weights=None):
    """Weighted 16/50/84 percentiles over draws (the shared implementation,
    :func:`spased.utils.stats.weighted_quantile`)."""
    return weighted_quantile(np.stack(values), [0.16, 0.5, 0.84], weights, axis=0)


def _spectrum_summary(model, samples, best_fit, key, wave, weights=None):
    """Center spectrum (best fit or median) and its 16/84 band on ``wave``."""
    if not samples:
        return _on_wave(model, key, wave), None, None
    low, median, high = _quantiles([_on_wave(s, key, wave)
                                    for s in samples], weights)
    center = (_on_wave(best_fit, key, wave) if best_fit is not None
              else median)
    return center, low, high


def _phot_summary(model, samples, best_fit, get, weights=None):
    """Center photometry and its 16/84 interval; ``get`` extracts one draw's."""
    if not samples:
        return get(model), None, None
    values = [get(s) for s in samples]
    if any(v is None for v in values):
        return None, None, None
    low, median, high = _quantiles(values, weights)
    center = get(best_fit) if best_fit is not None else median
    return center, low, high


def _resolve_apply_psf(model, base, apply_psf, psf_uncorrected):
    """Photometry mode: PSF-matched (comparable with data) or intrinsic.

    The displayed spectra are always the single intrinsic model spectrum;
    this only selects which model photometry is drawn and used for residuals.
    """
    if psf_uncorrected:
        if apply_psf is True:
            raise ValueError("apply_psf=True conflicts with psf_uncorrected=True")
        return False
    if apply_psf is not None:
        return bool(apply_psf)
    for sed in (model, base):
        if "apply_psf" in sed:
            return bool(sed["apply_psf"])
    return "phot_model" in model


def _model_phot(sed, apply_psf):
    """Model photometry [µJy], PSF-matched or intrinsic."""
    return _phot_values(sed, apply_psf) * MAGGIE_TO_UJY


def _phot_values(sed, apply_psf):
    if apply_psf:
        if "phot_model" in sed:
            return np.asarray(sed["phot_model"], dtype=float)
        if "phot" in sed and sed.get("apply_psf") is not False:
            return np.asarray(sed["phot"], dtype=float)
        raise ValueError("apply_psf=True requires PSF-matched photometry")
    if "phot_intrinsic" in sed:
        return np.asarray(sed["phot_intrinsic"], dtype=float)
    if sed.get("apply_psf") is True:
        raise ValueError("apply_psf=False requires phot_intrinsic")
    return np.asarray(sed["phot"], dtype=float)


def _component_phot(sed, key, apply_psf):
    if apply_psf:
        mapping = sed.get("component_phot", {}) or {}
    else:
        mapping = sed.get("component_phot_intrinsic")
        if mapping is None and sed.get("apply_psf") is not True:
            mapping = sed.get("component_phot", {})
        mapping = mapping or {}
    if key in mapping:
        return np.asarray(mapping[key], dtype=float) * MAGGIE_TO_UJY
    if key == "total" and ("phot" in sed or "phot_intrinsic" in sed):
        return _model_phot(sed, apply_psf)
    return None


def _draw_curves(ax, samples, indices, key, color, label=None):
    """Add the displayed draw spectra as one artist for responsive plotting."""
    if not len(indices):
        return
    from matplotlib.collections import LineCollection
    segments = [np.column_stack((_source_wave(samples[i], key),
                                 _spectrum_values(samples[i], key)))
                for i in indices]
    ax.add_collection(LineCollection(
        segments, colors=[color], linewidths=0.5,
        alpha=float(np.clip(3 / len(indices), 0.08, 0.35)), label=label))


def _phot_interval(ax, wave, point, low, high, color, label, marker="s"):
    """Mark posterior endpoints independently of the best-fit point."""
    wave, point, low, high = (np.asarray(v, dtype=float) for v in
                              (wave, point, low, high))
    valid = np.isfinite(wave) & np.isfinite(low) & np.isfinite(high)
    cap = wave[valid] * 0.012
    ax.vlines(wave[valid], low[valid], high[valid], color=color, lw=1)
    ax.hlines(low[valid], wave[valid] - cap, wave[valid] + cap,
              color=color, lw=1)
    ax.hlines(high[valid], wave[valid] - cap, wave[valid] + cap,
              color=color, lw=1)
    ax.plot(wave, point, marker=marker, ls="none", mfc="none",
            mec=color, ms=7, label=label)


def _plot_model_phot(ax, fwave, point, low, high, color, label, marker):
    if low is not None:
        _phot_interval(ax, fwave, point, low, high, color, label, marker)
    else:
        ax.plot(fwave, point, marker=marker, ls="none", mfc="none",
                mec=color, ms=7, label=label)


def _plot_band_phot(ax, fwave, point, low, high, colors, label):
    """Model photometry as open boxes, each in its bandpass color."""
    for i, color in enumerate(colors):
        band = slice(i, i + 1)
        _plot_model_phot(ax, fwave[band], point[band],
                         None if low is None else low[band],
                         None if high is None else high[band],
                         color, None, "s")
    ax.plot([], [], marker="s", ls="none", mfc="none", mec="0.3", ms=7,
            label=label)


def _observed(sed, fwave):
    """Observed photometry and uncertainty [µJy] and the usable bands."""
    observed = np.asarray(sed["phot_obs"], dtype=float) * MAGGIE_TO_UJY
    uncertainty = np.asarray(sed["phot_unc"], dtype=float) * MAGGIE_TO_UJY
    good = (np.isfinite(fwave) & np.isfinite(observed) &
            np.isfinite(uncertainty) & (uncertainty > 0))
    return observed, uncertainty, good


def _plot_observed(ax, fwave, observed, uncertainty, good, colors, names):
    """Observed photometry as in :func:`spased.plotting.reports.plot_observed_sed`."""
    good = np.flatnonzero(good)
    _plot_observed_points(ax, fwave[good], observed[good], uncertainty[good],
                          [names[i] for i in good], [colors[i] for i in good])
    ax.plot([], [], "o", color="0.3", label="observed photometry")


def _band_names(sed, n):
    names = list(sed.get("filter_names", []))
    return names if len(names) == n else [f"band {i}" for i in range(n)]


def _plot_residuals(residual_ax, fwave, observed, uncertainty, good, phot,
                    colors, phot_low=None, phot_high=None):
    """Chi of the center model photometry; with the model's 16/84 range,
    each point carries that range in chi units as an error bar in its band
    color (observed noise excluded: it is the chi unit)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        chi = (observed - phot) / uncertainty
        if phot_low is not None and phot_high is not None:
            chi_low = (observed - np.asarray(phot_high, dtype=float)) / uncertainty
            chi_high = (observed - np.asarray(phot_low, dtype=float)) / uncertainty
        else:
            chi_low = chi_high = None
    good = np.flatnonzero(good)
    if chi_low is not None:
        for i in good:
            if np.isfinite(chi_low[i]) and np.isfinite(chi_high[i]):
                residual_ax.errorbar(
                    fwave[i], chi[i],
                    yerr=[[max(chi[i] - chi_low[i], 0.0)],
                          [max(chi_high[i] - chi[i], 0.0)]],
                    fmt="none", ecolor=colors[i], elinewidth=1, capsize=3,
                    zorder=2)
    for i in good:
        residual_ax.plot(fwave[i], chi[i], "o", color=colors[i], zorder=3)
    residual_ax.axhline(0, color="k", lw=0.5, ls="--")
    residual_ax.set_ylabel(r"$\chi$")
    reach = [np.abs(chi[good])]
    if chi_low is not None:
        reach += [np.abs(chi_low[good]), np.abs(chi_high[good])]
    reach = np.concatenate(reach)
    reach = reach[np.isfinite(reach)]
    lim = max(3.0, 1.2 * float(reach.max())) if reach.size else 3.0
    residual_ax.set_ylim(-lim, lim)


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
    return filters


def _plot_bandpasses(ax, base, filters, upside_down=False):
    """Filter curves in the bandpass strip ``ax``, in the band colours."""
    filters = [f for f in _filter_objects(base, filters)
               if getattr(f, "wave_effective", None) is not None]
    _bandpass_strip(ax, filters, _band_colors([f.wave_effective for f in filters]),
                    _AA_TO_UM, upside_down=upside_down)


def _plot_lines(ax, zred, xlim):
    """Diagnostic emission lines at redshift ``zred`` within ``xlim`` [µm]."""
    if zred is None or not np.isfinite(zred):
        return
    observed = [(name, rest * (1 + zred) * _AA_TO_UM) for name, rest in _DIAGNOSTIC_LINES]
    visible = [(name, w) for name, w in observed if xlim[0] <= w <= xlim[1]]
    for i, (name, observed) in enumerate(visible):
        ax.axvline(observed, color="0.45", alpha=0.3, lw=0.6, zorder=0)
        ax.text(observed, 0.98 - 0.09 * (i % 3), name, rotation=90,
                fontsize=6, color="0.4", va="top", ha="right",
                transform=ax.get_xaxis_transform(), clip_on=True)


def _title(base):
    if base.get("aperture_label"):
        return base["aperture_label"]
    if base.get("pixel") is not None:
        return f"pixel {tuple(base['pixel'])}"
    return None


def _wave_range(base, filters, wave, wave_range):
    """``wave_range`` [µm], or by default the range where the filters transmit,
    10% wider at each end (the whole spectrum without filters)."""
    if wave_range is not None:
        return tuple(float(v) for v in wave_range)
    lo, hi = _filter_span(_filter_objects(base, filters), _AA_TO_UM)
    if np.isfinite(lo) and np.isfinite(hi) and hi > lo > 0:
        return 0.9 * lo, 1.1 * hi
    wave = np.asarray(wave, dtype=float)
    wave = wave[np.isfinite(wave) & (wave > 0)]
    return float(wave.min()), float(wave.max())


def _set_ylim(ax, wave, spectrum, xlim, dynamic_range, points=()):
    """Log flux limits from the center spectrum and photometry.

    The floor is the spectrum's peak over ``dynamic_range``, lowered if
    needed to keep photometry visible.
    """
    def positive(values):
        arr = np.asarray(values, dtype=float).ravel()
        return arr[np.isfinite(arr) & (arr > 0)]

    in_range = (wave >= xlim[0]) & (wave <= xlim[1])
    spec = positive(np.asarray(spectrum, dtype=float)[..., in_range])
    phot = [positive(p) for p in points if p is not None]
    phot = np.concatenate(phot) if phot else np.array([])
    if not spec.size and not phot.size:
        return
    spec_peak = spec.max() if spec.size else phot.max()
    ymax = 3 * max(spec_peak, phot.max() if phot.size else 0.0)
    ymin = spec_peak / dynamic_range
    if phot.size:
        ymin = min(ymin, 0.5 * phot.min())
    ax.set_ylim(ymin, ymax)


def _warn_inconsistent():
    warnings.warn(
        "Observed photometry and the intrinsic, PSF-uncorrected model "
        "photometry use different spatial responses; comparison is "
        "inconsistent.", UserWarning, stacklevel=3)


def plot_sed(sed=None, samples=None, ax=None, residual_ax=None,
             wave_range=None, label=None, *, weights=None, best_fit=None,
             N_samples=None, seed=None, psf_uncorrected=False, apply_psf=None,
             filters=None, show_filters=True, bandpass_position="top", bandpass_ax=None,
             zred=None, show_lines=True, dynamic_range=1e3):
    """Plot a pixel or aperture SED with model and observed photometry.

    The figure follows :func:`spased.plotting.reports.plot_observed_sed`:
    observed-frame wavelength in µm, flux density in µJy, one colour per band
    (bandpass, observed point and model box), band names, and the bandpasses
    in a strip (by default above the SED, hanging from the top); the
    wavelength axis is logarithmic. The observed photometry is the SED's own
    (an aperture SED has it, a pixel SED does not); the residual panel is
    drawn only when it is there.

    The model is drawn as a single spectrum over the full wavelength range:
    the best fit, or the pointwise posterior median, with a shaded 16–84%
    band and ``N_samples`` randomly chosen draws. This is always the
    physical pixel or aperture sum (no PSF), with no wavelength-dependent
    correction to force it through photometry.
    The aperture is assumed to contain the PSF spread; ``apply_psf`` selects
    only the photometry and residuals. Filter integration of a best-fit
    spectrum gives its intrinsic model photometry. A pointwise posterior
    median need not integrate to the median photometry, because medians do
    not commute with integration.

    Parameters
    ----------
    sed : dict, optional
        Scene SED (:meth:`~spased.models.ScenePrediction.pixel_sed` or
        :meth:`~spased.models.ScenePrediction.aperture_sed`), or a
        dictionary supplying observations and display metadata. With samples,
        this does not imply a best fit.
    samples : sequence of dict, optional
        SEDs evaluated at posterior draws. All draws determine the 16/50/84
        percentiles of the spectrum and photometry, with ``weights``.
    weights : array, optional
        Posterior weight of each draw (unequal after combining regions);
        None: equal weights. Percentiles are weighted and displayed draws
        are chosen in proportion to their weights.
    ax, residual_ax : matplotlib Axes, optional
        Existing axes. All needed are created when ``ax`` is None; the
        residual panel is drawn only with observed photometry.
    wave_range : pair of float, optional
        Observed-frame wavelength limits in µm. Default: where the filters
        transmit, 10% wider at each end.
    label : str, optional
        Plot title, defaulting to the pixel and aperture radius.
    best_fit : dict, optional
        SED to draw as the center instead of the sample median.
    N_samples : int or None
        Number of randomly chosen draw spectra to display; None displays all
        and 0 none. The percentiles always use all samples.
    seed : int, optional
        Seed for choosing the displayed draws.
    apply_psf : bool or None
        Draw PSF-matched (True) or intrinsic (False) model photometry.
        The spectrum always retains its physical aperture sum.
        None follows the SED's ``apply_psf`` entry, else uses
        ``phot_model`` when present. Intrinsic photometry compared with
        observed aperture data triggers a warning.
    psf_uncorrected : bool
        Legacy alias for ``apply_psf=False``.
    filters : sequence of sedpy filters or names, optional
        Throughput curves; defaults to ``filters`` or ``filter_names`` in sed.
    show_filters : bool
        Draw the filter curves in a strip (when ``ax`` is given: in
        ``bandpass_ax``, if given).
    bandpass_position : {"top", "bottom"}
        The strip above the SED (upside down) or below everything.
    bandpass_ax : matplotlib Axes, optional
        Existing axes for the filter curves, used with ``ax``.
    zred : float, optional
        Redshift for emission-line markers; defaults to sed's ``zred``.
    show_lines : bool
        Whether to mark diagnostic emission lines.
    dynamic_range : float
        Lower flux limit is the spectrum peak divided by this value (lowered
        further if needed to show all photometry).

    Returns
    -------
    ax, residual_ax : matplotlib Axes
        ``residual_ax`` is None when observed photometry is unavailable.
    """
    samples = list(samples) if samples is not None else []
    if sed is None and best_fit is None and not samples:
        raise ValueError("provide sed, samples, or best_fit")
    base = sed if sed is not None else best_fit if best_fit is not None else samples[0]
    model = best_fit if best_fit is not None else samples[0] if samples else base
    display_base = {**model, **base}
    wave = _source_wave(model, "spectrum")
    fwave = np.asarray(display_base.get("filter_wavelength", []), dtype=float) * _AA_TO_UM
    xlim = _wave_range(display_base, filters, wave, wave_range)
    apply_psf = _resolve_apply_psf(model, base, apply_psf, psf_uncorrected)
    has_obs = ("phot_obs" in display_base and "phot_unc" in display_base and
               fwave.size > 0)
    if has_obs and not apply_psf:
        _warn_inconsistent()
    if ax is None:
        _, ax, panels, bandpass_ax = _sed_figure(int(has_obs), bandpasses=show_filters,
                                                 bandpass_position=bandpass_position)
        residual_ax = panels[0] if has_obs else None
    panels = [residual_ax] if has_obs and residual_ax is not None else []
    ax.set_xscale("log")

    center_name = "best fit" if best_fit is not None else (
        "posterior median" if samples else "model")
    kind = (" (aperture sum)" if display_base.get("sed_kind") == "aperture"
            else "")
    if weights is not None and len(np.asarray(weights)) != len(samples):
        raise ValueError(f"{len(np.asarray(weights))} weights for {len(samples)} draws")
    _draw_curves(ax, samples, _draw_indices(samples, N_samples, seed, weights),
                 "spectrum", "0.5", "posterior draws")
    spectrum, spec_low, spec_high = _spectrum_summary(
        model, samples, best_fit, "spectrum", wave, weights)
    if spec_low is not None:
        ax.fill_between(wave, spec_low, spec_high, color="k", alpha=0.25,
                        lw=0, label="16–84%")
    ax.plot(wave, spectrum, color="k", lw=1.0,
            label=f"{center_name} spectrum{kind}")

    limits = []
    phot = None
    band_colors = _band_colors(fwave)
    if fwave.size:
        phot, phot_low, phot_high = _phot_summary(
            model, samples, best_fit, lambda s: _model_phot(s, apply_psf), weights)
        _plot_band_phot(ax, fwave, phot, phot_low, phot_high, band_colors,
                        f"{center_name} photometry"
                        + (" (PSF-matched)" if apply_psf else ""))
        limits += [phot, phot_low, phot_high]
    if has_obs:
        observed, uncertainty, good = _observed(display_base, fwave)
        _plot_observed(ax, fwave, observed, uncertainty, good, band_colors,
                       _band_names(display_base, fwave.size))
        limits += [observed[good], (observed + uncertainty)[good]]
        if residual_ax is not None:
            _plot_residuals(residual_ax, fwave, observed, uncertainty, good,
                            phot, band_colors, phot_low, phot_high)
    elif residual_ax is not None:
        residual_ax.set_visible(False)

    ax.set_yscale("log")
    ax.set_xlim(*xlim)
    _set_ylim(ax, wave, spectrum, xlim, dynamic_range, limits)
    if show_filters and bandpass_ax is not None:
        _plot_bandpasses(bandpass_ax, display_base, filters,
                         upside_down=bandpass_position == "top")
    if show_lines:
        _plot_lines(ax, display_base.get("zred") if zred is None else zred, xlim)
    _finish_sed_axes(ax, panels, bandpass_ax if show_filters else None,
                     bandpass_position=bandpass_position)
    title = _title(display_base) if label is None else label
    if title is not None:
        ax.set_title(title)
    ax.legend(fontsize=8)
    return ax, residual_ax if has_obs else None


# ModelComponents emitter class -> color, linestyle, linewidth
_EMITTER_STYLES = {
    "SSPStars": ("C1", "-", 1.0),
    "SpeculatorContinuum": ("C1", "-", 1.0),
    "YoungStars": ("C0", "-", 0.8),
    "NebularContinuum": ("C4", "--", 0.8),
    "NebularLines": ("C4", "-", 0.6),
    "AGNDisk": ("C2", "-", 1.0),
    "QSOGenAGN": ("C2", "-", 1.0),
    "AGNLines": ("C2", ":", 0.8),
    "AGNTorus": ("darkgreen", "--", 1.0),
    "DustEmission": ("darkred", "--", 1.2),
}
_FALLBACK_COLORS = ("C3", "C5", "C6", "C8", "C9", "C7", "C0")
_TOTAL_STYLE = ("total", "k", "-", 1.2, "total")


def _component_styles(sed, components, component_colors):
    """``(key, color, ls, lw, label)`` of the total and each component to draw.

    The SED lists its emitting components in ``components``. ``components``
    selects by name or emitter class, given as a name or the class itself;
    None selects every component.
    """
    types = dict(sed.get("component_types", {}))
    names = list(sed.get("components", []))
    counts = {}
    for name in names:
        cls = types.get(name, name)
        counts[cls] = counts.get(cls, 0) + 1
    fallback = iter(_FALLBACK_COLORS * max(len(names), 1))
    styled, styles = set(), []
    for name in names:
        cls = types.get(name, name)
        if cls in _EMITTER_STYLES and cls not in styled:
            color, ls, lw = _EMITTER_STYLES[cls]
        else:
            color, ls, lw = next(fallback), "-", 1.0
        styled.add(cls)
        label = cls if counts[cls] == 1 else f"{cls} ({name})"
        styles.append((name, color, ls, lw, label))

    def matches(selector, key):
        if isinstance(selector, type):
            selector = selector.__name__
        return selector == key or selector == types.get(key)

    if components is not None:
        selectors = ([components] if isinstance(components, (str, type))
                     else list(components))
        missing = [sel for sel in selectors
                   if not any(matches(sel, style[0]) for style in styles)]
        if missing:
            available = [f"{key} ({types[key]})" if key in types else key
                         for key, *_ in styles]
            raise ValueError(f"components {missing} are not in this SED; "
                             f"available: {available}")
        styles = [style for style in styles
                  if any(matches(sel, style[0]) for sel in selectors)]
    if component_colors:
        styles = [
            (key, next((c for sel, c in component_colors.items()
                        if matches(sel, key)), color), ls, lw, label)
            for key, color, ls, lw, label in styles]
    return [_TOTAL_STYLE, *styles]


def plot_sed_breakdown(sed=None, ax=None, residual_ax=None,
                       wave_range=None, dynamic_range=1e4,
                       label=None, *, components=None,
                       component_colors=None, samples=None, weights=None,
                       best_fit=None, N_samples=None, seed=None,
                       psf_uncorrected=False, apply_psf=None,
                       show_component_phot=False, filters=None,
                       show_filters=True, bandpass_position="top", bandpass_ax=None,
                       zred=None, show_lines=True, show_dustfree=None):
    """Plot a pixel or aperture SED split into its emitting components.

    The layout and units follow :func:`plot_sed` (µm, µJy, band colours and
    names, the bandpass strip; residuals only with observed photometry).

    The components are the spectral model's emitters (``SSPStars``,
    ``NebularLines``, ``QSOGenAGN``, ``DustEmission``, ...), each after all
    stages (dust attenuation, IGM); they sum to the total. Every curve is a
    single spectrum: the best fit or the pointwise posterior median, with its
    16–84% band in the component's colour; ``N_samples`` randomly chosen
    draws of the total are also shown. Spectra are the physical pixel or
    aperture sums (no PSF); ``apply_psf`` selects only the photometry.
    Observed photometry, model photometry of the total and the residual
    panel follow :func:`plot_sed`.

    Parameters
    ----------
    sed : dict or list of dict, optional
        :meth:`~spased.models.ScenePrediction.pixel_sed` or
        :meth:`~spased.models.ScenePrediction.aperture_sed` output; with
        samples it is not treated as a best fit. A list is taken as
        ``samples``.
    ax, residual_ax : matplotlib Axes, optional
        Existing axes; all needed are created when ``ax`` is None.
        ``residual_ax`` shows chi residuals of the total photometry when
        observed photometry is present (with samples, each with the model's
        16-84% range in chi units as an error bar in its band colour).
    wave_range : pair of float, optional
        Observed-frame wavelength limits in µm. Default: where the filters
        transmit, 10% wider at each end.
    dynamic_range : float
        Lower flux limit is the total spectrum peak divided by this value.
    label : str, optional
        Plot title; defaults to pixel and aperture radius.
    components : str, type or sequence of them, optional
        Components to draw besides the total: component names
        (``"agn_disk"``, ``"stellar"``) or emitter classes, by name
        (``"AGNDisk"``, ``"SSPStars"``) or as the class itself. A class
        selects every emitter of that class. None (default) draws all; an
        empty list draws none.
    component_colors : dict, optional
        Colours overriding the defaults, keyed like ``components``.
    samples : sequence of dict, optional
        SEDs at posterior draws, used for the 16/50/84 percentiles of every
        component and of the photometry.
    weights : array, optional
        Posterior weight of each draw (None: equal weights).
    best_fit : dict, optional
        Explicit center instead of the posterior median.
    N_samples : int or None
        Number of randomly chosen draws of the total to display; None
        displays all. Percentiles always use all samples.
    seed : int, optional
        Seed for choosing the displayed draws.
    apply_psf : bool or None
        Draw PSF-matched (True) or intrinsic (False) model photometry.
        None follows the SED's ``apply_psf`` entry.
    psf_uncorrected : bool
        Legacy alias for ``apply_psf=False``.
    show_component_phot : bool
        Also mark the model photometry of each component.
    filters : sequence of sedpy filters or names, optional
        Throughput curves; defaults to the SED's filters.
    show_filters : bool
        Draw the filter curves in a strip (when ``ax`` is given: in
        ``bandpass_ax``, if given).
    bandpass_position : {"top", "bottom"}
        The strip above the SED (upside down) or below everything.
    bandpass_ax : matplotlib Axes, optional
        Existing axes for the filter curves, used with ``ax``.
    zred : float, optional
        Redshift for emission-line markers; defaults to the SED's zred.
    show_lines : bool
        Whether to mark diagnostic emission lines.
    show_dustfree : bool or None
        Draw each component's spectrum without dust attenuation as a dashed
        line in its colour (from ``predict_scene(..., include_dustfree=True)``;
        the center only, no band). None: when the SED has them.

    Returns
    -------
    ax, residual_ax : matplotlib Axes
        ``residual_ax`` is None without observed photometry.
    """
    if isinstance(sed, (list, tuple)):
        if samples is not None:
            raise ValueError("pass the draws either as sed or as samples")
        sed, samples = None, sed
    samples = list(samples) if samples is not None else []
    if sed is None and best_fit is None and not samples:
        raise ValueError("provide sed, samples, or best_fit")
    if weights is not None and len(np.asarray(weights)) != len(samples):
        raise ValueError(f"{len(np.asarray(weights))} weights for {len(samples)} draws")
    base = sed if sed is not None else best_fit if best_fit is not None else samples[0]
    model = best_fit if best_fit is not None else samples[0] if samples else base
    display_base = {**model, **base}
    wave = _source_wave(model)
    fwave = np.asarray(display_base.get("filter_wavelength", []), dtype=float) * _AA_TO_UM
    wave_range = _wave_range(display_base, filters, wave, wave_range)
    apply_psf = _resolve_apply_psf(model, base, apply_psf, psf_uncorrected)
    has_obs = ("phot_obs" in display_base and "phot_unc" in display_base and
               fwave.size > 0)
    if has_obs and not apply_psf:
        _warn_inconsistent()
    if ax is None:
        # wider and taller than the observed SED: many curves and a long legend
        _, ax, panels, bandpass_ax = _sed_figure(int(has_obs), bandpasses=show_filters,
                                                 width=9.0, main_height=3.6,
                                                 bandpass_position=bandpass_position)
        residual_ax = panels[0] if has_obs else None
    panels = [residual_ax] if has_obs and residual_ax is not None else []
    ax.set_xscale("log")

    center_name = "best fit" if best_fit is not None else (
        "posterior median" if samples else "model")
    seds = [model, *samples]
    _draw_curves(ax, samples, _draw_indices(samples, N_samples, seed, weights),
                 "total", "0.5", "posterior draws (total)")
    limits = []
    total = None
    drew_dustfree = False
    for key, color, ls, lw, name in _component_styles(
            display_base, components, component_colors):
        if not all(key in s for s in seds):
            continue
        center, low, high = _spectrum_summary(model, samples, best_fit, key, wave,
                                              weights)
        if low is not None:
            ax.fill_between(wave, low, high, color=color, lw=0,
                            alpha=0.25 if key == "total" else 0.15)
        total_label = (f"{center_name} total"
                       + (" (aperture sum)"
                          if display_base.get("sed_kind") == "aperture" else ""))
        ax.plot(wave, center, color=color, ls=ls, lw=lw,
                label=total_label if key == "total" else name)
        dustfree = [s.get("dustfree", {}) for s in seds]
        draw_df = (all(key in d for d in dustfree) if show_dustfree is None
                   else bool(show_dustfree))
        if draw_df and key != "total" or (draw_df and not display_base.get("components")):
            if not all(key in d for d in dustfree):
                raise ValueError(f"no dust-free spectrum of {key!r}: predict with "
                                 "include_dustfree=True")
            df_center, _, _ = _spectrum_summary(
                {"wavelength": model["wavelength"], key: dustfree[0][key]},
                [{"wavelength": s["wavelength"], key: d[key]} for s, d in zip(samples, dustfree[1:])],
                None if best_fit is None else {"wavelength": model["wavelength"],
                                               key: dustfree[0][key]},
                key, wave, weights)
            ax.plot(wave, df_center, color=color, ls="--", lw=0.8, alpha=0.8)
            drew_dustfree = True
        if key == "total":
            total = center
        elif show_component_phot and fwave.size:
            point, low, high = _phot_summary(
                model, samples, best_fit,
                lambda s, key=key: _component_phot(s, key, apply_psf), weights)
            if point is not None:
                _plot_model_phot(ax, fwave, point, low, high, color,
                                 f"{name} photometry", ".")

    if drew_dustfree:
        ax.plot([], [], color="0.3", ls="--", lw=0.8, label="without dust attenuation")
    phot = phot_low = phot_high = None
    band_colors = _band_colors(fwave)
    if fwave.size:
        phot, phot_low, phot_high = _phot_summary(
            model, samples, best_fit,
            lambda s: _component_phot(s, "total", apply_psf), weights)
        if phot is not None:
            _plot_band_phot(ax, fwave, phot, phot_low, phot_high,
                            band_colors, f"{center_name} photometry"
                            + (" (PSF-matched)" if apply_psf else ""))
            limits += [phot, phot_low, phot_high]
    if has_obs:
        observed, uncertainty, good = _observed(display_base, fwave)
        _plot_observed(ax, fwave, observed, uncertainty, good, band_colors,
                       _band_names(display_base, fwave.size))
        limits += [observed[good], (observed + uncertainty)[good]]
        if residual_ax is not None and phot is not None:
            _plot_residuals(residual_ax, fwave, observed, uncertainty, good,
                            phot, band_colors, phot_low, phot_high)
    elif residual_ax is not None:
        residual_ax.set_visible(False)

    ax.set_yscale("log")
    ax.set_xlim(*wave_range)
    if total is not None:
        _set_ylim(ax, wave, total, wave_range, dynamic_range, limits)
    if show_filters and bandpass_ax is not None:
        _plot_bandpasses(bandpass_ax, display_base, filters,
                         upside_down=bandpass_position == "top")
    if show_lines:
        _plot_lines(ax, display_base.get("zred") if zred is None else zred,
                    wave_range)
    _finish_sed_axes(ax, panels, bandpass_ax if show_filters else None,
                     bandpass_position=bandpass_position)
    title = _title(display_base) if label is None else label
    if title is not None:
        ax.set_title(title)
    ax.legend(fontsize=7, ncol=2, loc="lower right", framealpha=0.8)
    return ax, residual_ax if has_obs else None
