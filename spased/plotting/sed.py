#!/usr/bin/env python
# -*- coding: utf-8 -*-

import warnings

import numpy as np

from sedpy.smoothing import smoothspec

from ..utils.stats import weighted_quantile, normalize_weights

__all__ = ["convolve_spec", "to_nufnu", "plot_scene_sed",
           "plot_scene_components"]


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


def _intrinsic(sed, field):
    if field == "spectrum":
        field = "spectrum_intrinsic" if "spectrum_intrinsic" in sed else "spectrum"
    elif field == "phot":
        field = "phot_intrinsic" if "phot_intrinsic" in sed else "phot"
    return np.asarray(sed[field], dtype=float)


def _has_spectrum(sed, key):
    return (key in sed or (key == "spectrum" and "spectrum_intrinsic" in sed))


def _spectrum_values(sed, key):
    """Physical pixel or aperture spectrum, without fitted PSF corrections."""
    return _intrinsic(sed, key)


def _source_wave(sed, field):
    """Wavelengths of ``field``; FSPS age bins may have their own grid."""
    if field == "age_bins" and "age_wavelength" in sed:
        return np.asarray(sed["age_wavelength"], dtype=float)
    return np.asarray(sed["wavelength"], dtype=float)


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
        return np.asarray(mapping[key], dtype=float)
    if key == "total" and ("phot" in sed or "phot_intrinsic" in sed):
        return _model_phot(sed, apply_psf)
    return None


def _draw_curves(ax, samples, indices, key, color, label=None):
    """Add the displayed draw spectra as one artist for responsive plotting."""
    if not len(indices):
        return
    from matplotlib.collections import LineCollection
    segments = [np.column_stack((np.asarray(samples[i]["wavelength"], dtype=float),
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


def _band_colors(wave_effective):
    """Bandpass colors from ``Spectral``, blue to red by effective wavelength.

    Colors follow the wavelength rank, so bands keep distinct colors however
    they are spaced, and the curves and photometry of a band always match.
    """
    import matplotlib.pyplot as plt

    wave_effective = np.asarray(wave_effective, dtype=float)
    rank = np.empty(wave_effective.size)
    rank[np.argsort(wave_effective, kind="stable")] = np.arange(
        wave_effective.size)
    cmap = plt.get_cmap("Spectral_r")
    return [cmap(r / max(wave_effective.size - 1, 1)) for r in rank]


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
    observed = np.asarray(sed["phot_obs"], dtype=float)
    uncertainty = np.asarray(sed["phot_unc"], dtype=float)
    good = (np.isfinite(fwave) & np.isfinite(observed) &
            np.isfinite(uncertainty) & (uncertainty > 0))
    return observed, uncertainty, good


def _plot_observed(ax, fwave, observed, uncertainty, good, colors):
    """Observed photometry as filled points, each in its bandpass color."""
    for i in np.flatnonzero(good):
        ax.errorbar(fwave[i], observed[i], yerr=uncertainty[i], fmt="o",
                    color=colors[i], mec="k", mew=0.5, ms=6, zorder=4)
    ax.plot([], [], "o", color="0.3", mec="k", mew=0.5, ms=6,
            label="observed photometry")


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
    residual_ax.scatter(fwave[good], chi[good], c=[colors[i] for i in good],
                        edgecolors="k", linewidths=0.5, zorder=3)
    residual_ax.axhline(0, color="k", lw=0.5, ls="--")
    residual_ax.set_ylabel(r"$\chi$")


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


def _project_phot(sed, key, filters):
    """Filter projection of a spectrum (observed-frame f_nu in maggies)."""
    from sedpy.observate import getSED
    from ..sources.constants import lightspeed, jansky_cgs

    wave = np.asarray(sed["wavelength"], dtype=float)
    flambda = (_spectrum_values(sed, key) * lightspeed / wave**2
               * (3631.0 * jansky_cgs))
    return np.atleast_1d(np.squeeze(np.asarray(
        getSED(wave, flambda, filters, linear_flux=True))))


def _plot_bandpasses(ax, base, filters, height):
    """Filter curves along the bottom of ``ax``, peak-normalized to ``height``.

    The y coordinate is a fraction of the axes height, so the curves keep
    their size and position whatever the flux scale.
    """
    curves = []
    for filt in _filter_objects(base, filters):
        wave = np.asarray(getattr(filt, "wavelength", []), dtype=float)
        trans = np.asarray(getattr(filt, "transmission", []), dtype=float)
        valid = (np.isfinite(wave) & np.isfinite(trans)
                 if wave.size and wave.shape == trans.shape else None)
        effective = getattr(filt, "wave_effective", None)
        if effective is None:
            effective = np.median(wave[valid]) if valid is not None else np.nan
        curves.append((float(effective), wave, trans, valid))
    colors = _band_colors([curve[0] for curve in curves])
    transform = ax.get_xaxis_transform()
    for (_, wave, trans, valid), color in zip(curves, colors):
        if valid is None or not np.any(valid) or np.max(trans[valid]) <= 0:
            continue
        wave, trans = wave[valid], trans[valid]
        y = 0.01 + height * trans / np.max(trans)
        ax.plot(wave, y, color=color, lw=1.0, alpha=0.7,
                transform=transform, zorder=0)
        ax.fill_between(wave, 0.01, y, color=color, alpha=0.1, lw=0,
                        transform=transform, zorder=0)


def _plot_lines(ax, zred, xlim):
    if zred is None or not np.isfinite(zred):
        return
    visible = [(name, rest * (1 + zred)) for name, rest in _DIAGNOSTIC_LINES
               if xlim[0] <= rest * (1 + zred) <= xlim[1]]
    for i, (name, observed) in enumerate(visible):
        ax.axvline(observed, color="0.45", alpha=0.3, lw=0.6, zorder=0)
        ax.text(observed, 0.98 - 0.09 * (i % 3), name, rotation=90,
                fontsize=6, color="0.4", va="top", ha="right",
                transform=ax.get_xaxis_transform(), clip_on=True)


def _title(base):
    if "pixel" not in base:
        return None
    title = f"pixel {tuple(base['pixel'])}"
    if base.get("radius") is not None:
        title += f', r = {base["radius"]:g}"'
    return title


def _xlim(wave, fwave, pad):
    valid = np.asarray(fwave, dtype=float)
    valid = valid[np.isfinite(valid) & (valid > 0)]
    if valid.size:
        return valid.min() / pad, valid.max() * pad
    valid = np.asarray(wave, dtype=float)
    valid = valid[np.isfinite(valid) & (valid > 0)]
    return valid.min(), valid.max()


def _set_ylim(ax, wave, spectrum, xlim, dynamic_range, points=(),
              reserve=0.0):
    """Log flux limits from the center spectrum and photometry.

    The floor is the spectrum's peak over ``dynamic_range``, lowered if
    needed to keep photometry visible. The bottom ``reserve`` fraction of the
    axes is then kept free of anything above that floor, for the filter
    curves.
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
    if reserve > 0:
        lo, hi = np.log10(ymin), np.log10(ymax)
        ymin = 10 ** ((lo - reserve * hi) / (1 - reserve))
    ax.set_ylim(ymin, ymax)


def _warn_inconsistent():
    warnings.warn(
        "Observed photometry and the intrinsic, PSF-uncorrected model "
        "photometry use different spatial responses; comparison is "
        "inconsistent.", UserWarning, stacklevel=3)


def plot_scene_sed(sed=None, samples=None, ax=None, residual_ax=None,
                   pad=2.0, label=None, *, weights=None, best_fit=None, N_samples=None,
                   seed=None, psf_uncorrected=False, apply_psf=None,
                   filters=None, show_filters=True, filter_height=0.15,
                   zred=None, show_lines=True, dynamic_range=1e3):
    """Plot a pixel or aperture SED with observed and model photometry.

    The model is drawn as a single spectrum over the full wavelength range:
    the best fit, or the pointwise posterior median, with a shaded 16–84%
    band and ``N_samples`` randomly chosen draws. This is always the
    physical pixel or aperture sum (``spectrum_intrinsic`` for apertures),
    with no wavelength-dependent correction to force it through photometry.
    The aperture is assumed to contain the PSF spread; ``apply_psf`` selects
    only the photometry and residuals. Filter integration of a best-fit
    spectrum gives its intrinsic model photometry. A pointwise posterior
    median need not integrate to the median photometry, because medians do
    not commute with integration.

    Parameters
    ----------
    sed : dict, optional
        Scene SED (``Model.pixel_sed`` or ``aperture_sed``), or a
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
        Existing axes. Both are created when ``ax`` is None; the residual
        panel is drawn only when observed photometry is available.
    pad : float
        Wavelength-axis padding around the filter effective wavelengths.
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
        Draw filter curves along the bottom of the SED axes.
    filter_height : float
        Height of the filter curves as a fraction of the axes height.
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
    import matplotlib.pyplot as plt

    samples = list(samples) if samples is not None else []
    if sed is None and best_fit is None and not samples:
        raise ValueError("provide sed, samples, or best_fit")
    base = sed if sed is not None else best_fit if best_fit is not None else samples[0]
    model = best_fit if best_fit is not None else samples[0] if samples else base
    display_base = {**model, **base}
    wave = np.asarray(model["wavelength"], dtype=float)
    fwave = np.asarray(display_base.get("filter_wavelength", []), dtype=float)
    xlim = _xlim(wave, fwave, pad)
    apply_psf = _resolve_apply_psf(model, base, apply_psf, psf_uncorrected)
    has_obs = ("phot_obs" in display_base and "phot_unc" in display_base and
               fwave.size > 0)
    if has_obs and not apply_psf:
        _warn_inconsistent()
    if ax is None:
        if has_obs:
            _, (ax, residual_ax) = plt.subplots(
                2, 1, sharex=True, figsize=(8, 6),
                gridspec_kw={"height_ratios": [3, 1], "hspace": 0.05})
        else:
            _, ax = plt.subplots(figsize=(8, 4.5))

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
        _plot_observed(ax, fwave, observed, uncertainty, good, band_colors)
        limits += [observed[good], (observed + uncertainty)[good]]
        if residual_ax is not None:
            _plot_residuals(residual_ax, fwave, observed, uncertainty, good,
                            phot, band_colors, phot_low, phot_high)
    elif residual_ax is not None:
        residual_ax.set_visible(False)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*xlim)
    _set_ylim(ax, wave, spectrum, xlim, dynamic_range, limits,
              reserve=filter_height + 0.03 if show_filters else 0.0)
    if show_filters:
        _plot_bandpasses(ax, display_base, filters, filter_height)
    if show_lines:
        _plot_lines(ax, display_base.get("zred") if zred is None else zred, xlim)
    ax.set_ylabel(r"$f_\nu$ [maggies]")
    bottom = residual_ax if has_obs and residual_ax is not None else ax
    bottom.set_xlabel(r"observed wavelength [$\AA$]")
    title = _title(display_base) if label is None else label
    if title is not None:
        ax.set_title(title)
    ax.legend(fontsize=8)
    return ax, residual_ax if has_obs else None


def _age_label(lo, hi):
    """Readable lookback-time range for log10(yr) bin edges."""
    def fmt(logt):
        t = 10**logt
        if logt <= 0:
            return "0"
        return f"{t / 1e9:.3g} Gyr" if t >= 1e9 else f"{t / 1e6:.3g} Myr"
    return f"{fmt(lo)}–{fmt(hi)}"


# key, color, linestyle, linewidth, legend label
_COMPONENT_STYLES = (
    ("total", "k", "-", 1.2, "total"),
    ("attenuated", "C1", "-", 1.0, "stars + nebular, attenuated"),
    ("intrinsic", "C1", ":", 1.0, "stars + nebular, dust-free"),
    ("dust_emission", "darkred", "--", 1.2, "dust emission"),
    ("agn", "darkgreen", "-", 1.0, "AGN torus"),
    ("nebular", "C4", "-", 0.6, "nebular"),
)

# ModelComponents emitter class -> color, linestyle, linewidth
_EMITTER_STYLES = {
    "SpeculatorContinuum": ("C1", "-", 1.0),
    "YoungStars": ("C0", "-", 0.8),
    "NebularContinuum": ("C4", "--", 0.8),
    "NebularLines": ("C4", "-", 0.6),
    "AGNDisk": ("C2", "-", 1.0),
    "AGNLines": ("C2", ":", 0.8),
    "AGNTorus": ("darkgreen", "--", 1.0),
    "DustEmission": ("darkred", "--", 1.2),
}
_FALLBACK_COLORS = ("C3", "C5", "C6", "C8", "C9", "C7", "C0")


def _component_styles(sed, components, component_colors):
    """``(key, color, ls, lw, label)`` of each component to draw.

    SEDs from a ModelComponents list their emitters in ``components``; the
    FSPS decomposition has the fixed keys of ``_COMPONENT_STYLES``.
    ``components`` selects by key (component name) or emitter class, given
    as a name or the class itself; None selects every component.
    """
    types = dict(sed.get("component_types", {}))
    if "components" in sed:
        names = list(sed["components"])
        counts = {}
        for name in names:
            cls = types.get(name, name)
            counts[cls] = counts.get(cls, 0) + 1
        fallback = iter(_FALLBACK_COLORS * len(names))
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
    else:
        styles = [style for style in _COMPONENT_STYLES
                  if style[0] != "total"]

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
    return [_COMPONENT_STYLES[0], *styles]


def plot_scene_components(sed=None, ax=None, ratio_ax=None, show_age_bins=True,
                          wave_range=(1e3, 3e5), dynamic_range=1e4,
                          label=None, *, components=None,
                          component_colors=None, samples=None, best_fit=None,
                          N_samples=None, seed=None, residual_ax=None,
                          psf_uncorrected=False, apply_psf=None,
                          show_component_phot=False, filters=None,
                          show_filters=True, filter_height=0.15, zred=None,
                          show_lines=True):
    """Plot the physical decomposition of a pixel or aperture SED.

    For ``component_sed`` of a ModelComponents, the components are its
    emitters (``SpeculatorContinuum``, ``NebularLines``, ``AGNDisk``,
    ``DustEmission``, ...), each after dust attenuation; ``components``
    chooses which are drawn. For the FSPS decomposition they are the
    attenuated and dust-free stellar + nebular light, dust emission, AGN
    torus and nebular emission. The total, and each stellar age range when
    ``component_sed`` was given ``age_ranges``, are drawn as well.
    Every curve is a single spectrum over the full wavelength range: the best
    fit or the pointwise posterior median, with its 16–84% band in the
    component's color. ``N_samples`` randomly chosen draws of the total are
    also shown. Spectra always retain their physical pixel or aperture
    sums, without wavelength-dependent corrections. Apertures are assumed
    to contain the PSF spread; ``apply_psf`` selects only the photometry.
    Observed photometry, model photometry of the total and a residual panel
    follow :func:`plot_scene_sed`, including the filter curves; each band's
    curve, observed point and model box share one color. The age ranges are
    those chosen with ``component_sed(..., age_ranges=...)`` (plus
    ``age_model=`` for a ModelComponents); without them the SED carries no
    age breakdown and none is drawn.

    Parameters
    ----------
    sed : dict or list of dict, optional
        ``Model.component_sed`` output, or a dictionary supplying
        observations and display metadata; it is not treated as a best fit
        when samples are provided. A list (``component_sed`` of a stack of
        draws) is taken as ``samples``: the curves and model photometry are
        then posterior medians with 16-84% ranges.
    ax, ratio_ax, residual_ax : matplotlib Axes, optional
        Existing axes; all needed are created when ``ax`` is None.
        ``residual_ax`` shows chi residuals of the total photometry when
        observed photometry is present (with samples, each with the model's
        16-84% range in chi units as an error bar in its band color), and is
        also available as ``ax.scene_residual_ax``. ``ratio_ax`` shows
        ln(FSPS / emulator)
        when the center SED carries that comparison.
    show_age_bins : bool
        Show each stellar age-range spectrum, when the SED has them.
    wave_range : pair of float
        Observed-frame wavelength limits in Angstroms.
    dynamic_range : float
        Lower flux limit is the total spectrum peak divided by this value.
    label : str, optional
        Plot title; defaults to pixel and aperture radius.
    components : str, type or sequence of them, optional
        Components to draw besides the total and age ranges: component
        names (``"agn_disk"``, ``"stellar"``) or emitter classes, by name
        (``"AGNDisk"``, ``"SpeculatorContinuum"``) or as the class itself.
        A class selects every emitter of that class. For the FSPS
        decomposition use its keys (``"attenuated"``, ``"agn"``, ...). None
        (default) draws all; an empty list draws none.
    component_colors : dict, optional
        Colors overriding the defaults, keyed like ``components``.
    samples : sequence of dict, optional
        ``component_sed`` outputs at posterior draws, used for the 16/50/84
        percentiles of every component and of the photometry.
    best_fit : dict, optional
        Explicit center instead of the posterior median.
    N_samples : int or None
        Number of randomly chosen draws of the total to display; None
        displays all. Percentiles always use all samples.
    seed : int, optional
        Seed for choosing the displayed draws.
    apply_psf : bool or None
        Draw PSF-matched (True) or intrinsic (False) model photometry.
        Spectra always retain their physical aperture sums.
        None follows the SED's ``apply_psf`` entry.
    psf_uncorrected : bool
        Legacy alias for ``apply_psf=False``.
    show_component_phot : bool
        Also mark the synthetic photometry of each component.
    filters : sequence of sedpy filters or names, optional
        Throughput curves; defaults to the SED's filters. For an intrinsic
        SED from ``component_sed`` without ``observations``, the total
        spectrum is also projected through them for the model photometry.
    show_filters : bool
        Draw filter curves along the bottom of the SED axes.
    filter_height : float
        Height of the filter curves as a fraction of the axes height.
    zred : float, optional
        Redshift for emission-line markers; defaults to the SED's zred.
    show_lines : bool
        Whether to mark diagnostic emission lines.

    Returns
    -------
    ax, ratio_ax : matplotlib Axes
        ``ratio_ax`` is None when the emulator comparison is unavailable.
    """
    import matplotlib.pyplot as plt

    if isinstance(sed, (list, tuple)):
        # component_sed of a stack of draws: one SED per draw.
        if samples is not None:
            raise ValueError("pass the draws either as sed or as samples")
        sed, samples = None, sed
    samples = list(samples) if samples is not None else []
    if sed is None and best_fit is None and not samples:
        raise ValueError("provide sed, samples, or best_fit")
    base = sed if sed is not None else best_fit if best_fit is not None else samples[0]
    model = best_fit if best_fit is not None else samples[0] if samples else base
    display_base = {**model, **base}
    wave = np.asarray(model["wavelength"], dtype=float)
    fwave = np.asarray(display_base.get("filter_wavelength", []), dtype=float)
    apply_psf = _resolve_apply_psf(model, base, apply_psf, psf_uncorrected)
    # Without observations in the SED, filters= still gives bandpasses and
    # intrinsic model photometry projected from the total spectrum.
    projection_filters = None
    if not fwave.size and not apply_psf:
        projection_filters = _filter_objects(display_base, filters)
        fwave = np.array([f.wave_effective for f in projection_filters],
                         dtype=float)
    has_obs = ("phot_obs" in display_base and "phot_unc" in display_base and
               fwave.size > 0)
    if has_obs and not apply_psf:
        _warn_inconsistent()
    has_emu = ("emulator_spectrum" in model and
               (not samples or best_fit is not None))
    if ax is None:
        ratios = [3] + [1] * (int(has_obs) + int(has_emu))
        _, axes = plt.subplots(
            len(ratios), 1, sharex=True, squeeze=False,
            figsize=(9, 5 + 1.5 * (len(ratios) - 1)),
            gridspec_kw={"height_ratios": ratios, "hspace": 0.05})
        axes = list(axes[:, 0])
        ax = axes.pop(0)
        residual_ax = axes.pop(0) if has_obs else None
        ratio_ax = axes.pop(0) if has_emu else None
    ax.scene_residual_ax = residual_ax if has_obs else None

    center_name = "best fit" if best_fit is not None else (
        "posterior median" if samples else "model")
    seds = [model, *samples]
    _draw_curves(ax, samples, _draw_indices(samples, N_samples, seed),
                 "total", "0.5", "posterior draws (total)")
    limits = []
    total = None
    for key, color, ls, lw, name in _component_styles(
            display_base, components, component_colors):
        if not all(_has_spectrum(s, key) for s in seds):
            continue
        center, low, high = _spectrum_summary(model, samples, best_fit, key,
                                              wave)
        if low is not None:
            ax.fill_between(wave, low, high, color=color, lw=0,
                            alpha=0.25 if key == "total" else 0.15)
        total_label = (f"{center_name} total"
                       + (" (aperture sum)"
                          if display_base.get("sed_kind") == "aperture" else ""))
        ax.plot(wave, center, color=color, ls=ls, lw=lw,
                label=total_label if key == "total" else name)
        if key == "total":
            total = center
        elif show_component_phot and fwave.size:
            point, low, high = _phot_summary(
                model, samples, best_fit,
                lambda s, key=key: _component_phot(s, key, apply_psf))
            if point is not None:
                _plot_model_phot(ax, fwave, point, low, high, color,
                                 f"{name} photometry", ".")

    if show_age_bins and all(_has_spectrum(s, "age_bins") for s in seds):
        age_wave = _source_wave(model, "age_bins")
        center, low, high = _spectrum_summary(model, samples, best_fit,
                                              "age_bins", age_wave)
        center = np.atleast_2d(center)
        if show_component_phot and fwave.size:
            age_phot = _phot_summary(
                model, samples, best_fit,
                lambda s: _component_phot(s, "age_bins", apply_psf))
        cmap = plt.get_cmap("plasma")
        n = len(center)
        for i, edges in enumerate(model["agebins"][:n]):
            color = cmap(i / max(n - 1, 1) * 0.85)
            if low is not None:
                ax.fill_between(age_wave, low[i], high[i], color=color, lw=0,
                                alpha=0.1)
            ax.plot(age_wave, center[i], color=color, lw=0.6, alpha=0.9,
                    label="stars " + _age_label(*edges))
            if show_component_phot and fwave.size and age_phot[0] is not None:
                _plot_model_phot(
                    ax, fwave, age_phot[0][i],
                    None if age_phot[1] is None else age_phot[1][i],
                    None if age_phot[2] is None else age_phot[2][i],
                    color, None, ".")

    phot = None
    band_colors = _band_colors(fwave)
    if fwave.size:
        phot, phot_low, phot_high = _phot_summary(
            model, samples, best_fit,
            lambda s: (_project_phot(s, "total", projection_filters)
                       if projection_filters else
                       _component_phot(s, "total", apply_psf)))
        if phot is not None:
            _plot_band_phot(ax, fwave, phot, phot_low, phot_high,
                            band_colors, f"{center_name} photometry"
                            + (" (PSF-matched)" if apply_psf else ""))
            limits += [phot, phot_low, phot_high]
    if has_obs:
        observed, uncertainty, good = _observed(display_base, fwave)
        _plot_observed(ax, fwave, observed, uncertainty, good, band_colors)
        limits += [observed[good], (observed + uncertainty)[good]]
        if residual_ax is not None and phot is not None:
            _plot_residuals(residual_ax, fwave, observed, uncertainty, good,
                            phot, band_colors, phot_low, phot_high)
    elif residual_ax is not None:
        residual_ax.set_visible(False)

    if has_emu:
        # Both totals use the same intrinsic spatial aperture and mass scale.
        ax.plot(model["emulator_wavelength"], model["emulator_spectrum"],
                color="0.5", lw=0.8, ls="--", label="total (emulator)")
        if ratio_ax is not None:
            emu_wave = np.asarray(model["emulator_wavelength"], dtype=float)
            log_ratio = np.asarray(model["emulator_log_ratio"], dtype=float)
            ratio_ax.plot(emu_wave, log_ratio, color="0.3", lw=0.6)
            ratio_ax.axhline(0, color="k", lw=0.5)
            visible = (np.isfinite(log_ratio) & (emu_wave >= wave_range[0])
                       & (emu_wave <= wave_range[1]))
            if np.any(visible):
                values = log_ratio[visible]
                offset = float(np.median(values))
                ratio_ax.axhline(
                    offset, color="C1", ls="--", lw=0.8,
                    label=f"median FSPS/emulator = {np.exp(offset):.3g}")
                lo = min(-0.3, float(values.min()))
                hi = max(0.3, float(values.max()))
                padding = 0.05 * (hi - lo)
                ratio_ax.set_ylim(lo - padding, hi + padding)
                ratio_ax.legend(fontsize=7, loc="best")
            ratio_ax.set_ylabel("ln(FSPS / emulator)")
    elif ratio_ax is not None:
        ratio_ax.set_visible(False)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*wave_range)
    if total is not None:
        _set_ylim(ax, wave, total, wave_range, dynamic_range, limits,
                  reserve=filter_height + 0.03 if show_filters else 0.0)
    if show_filters:
        _plot_bandpasses(ax, display_base, filters, filter_height)
    if show_lines:
        _plot_lines(ax, display_base.get("zred") if zred is None else zred,
                    wave_range)
    ax.set_ylabel(r"$f_\nu$ [maggies]")
    bottom = (ratio_ax if has_emu and ratio_ax is not None else
              residual_ax if has_obs and residual_ax is not None else ax)
    bottom.set_xlabel(r"observed wavelength [$\AA$]")
    title = _title(display_base) if label is None else label
    if title is not None:
        ax.set_title(title)
    ax.legend(fontsize=7, ncol=2, loc="upper left", framealpha=0.8)
    return ax, ratio_ax if has_emu else None
