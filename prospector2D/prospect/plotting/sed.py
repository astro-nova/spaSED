#!/usr/bin/env python
# -*- coding: utf-8 -*-

import warnings

import numpy as np

from sedpy.smoothing import smoothspec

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


def _draw_indices(samples, n_samples):
    if n_samples is None:
        return np.arange(len(samples))
    if isinstance(n_samples, bool) or not isinstance(n_samples, (int, np.integer)) or n_samples < 0:
        raise ValueError("N_samples must be a non-negative integer or None")
    return np.linspace(0, len(samples) - 1, min(n_samples, len(samples)),
                       dtype=int) if n_samples and samples else np.array([], dtype=int)


def _intrinsic(sed, field):
    if field == "spectrum":
        field = "spectrum_intrinsic" if "spectrum_intrinsic" in sed else "spectrum"
    elif field == "phot":
        field = "phot_intrinsic" if "phot_intrinsic" in sed else "phot"
    return np.asarray(sed[field], dtype=float)


def _on_wave(sed, field, wave):
    source_wave = np.asarray(sed["wavelength"], dtype=float)
    values = _intrinsic(sed, field)
    if source_wave.shape == wave.shape and np.array_equal(source_wave, wave):
        return values
    rows = values.reshape(-1, values.shape[-1])
    interpolated = np.stack([
        np.interp(wave, source_wave, row, left=np.nan, right=np.nan)
        for row in rows])
    return interpolated.reshape(values.shape[:-1] + wave.shape)


def _quantiles(values):
    return np.nanpercentile(np.stack(values), [16, 50, 84], axis=0)


def _resolve_apply_psf(model, base, apply_psf, psf_uncorrected, field):
    if psf_uncorrected:
        if apply_psf is True:
            raise ValueError("apply_psf=True conflicts with psf_uncorrected=True")
        return False
    if apply_psf is not None:
        return bool(apply_psf)
    if "apply_psf" in model:
        return bool(model["apply_psf"])
    if "apply_psf" in base:
        return bool(base["apply_psf"])
    return field in model


def _model_spectrum(sed, key, apply_psf, age_index=None):
    """Return a full intrinsic spectrum or one PSF-weighted row per band."""
    if apply_psf:
        if sed.get("apply_psf") is False:
            raise ValueError("apply_psf=True requires PSF-weighted draw outputs")
        if key == "spectrum":
            field = "band_spectra"
            value = sed.get(field)
        else:
            field = "band_components"
            value = sed.get(field, {}).get(key)
        if value is None:
            raise ValueError(f"apply_psf=True requires {field} for {key}")
        value = np.asarray(value, dtype=float)
        expected = 3 if age_index is not None else 2
        if value.ndim != expected:
            raise ValueError(f"{field}[{key}] must have {expected} dimensions")
        if age_index is not None:
            value = value[:, age_index, :]
        return value
    if age_index is not None:
        return np.atleast_2d(sed["age_bins"])[age_index].astype(float)
    return _intrinsic(sed, key)


def _model_phot(sed, apply_psf):
    if apply_psf:
        if "phot_model" in sed:
            return np.asarray(sed["phot_model"], dtype=float)
        if "phot" in sed:
            return np.asarray(sed["phot"], dtype=float)
        raise ValueError("apply_psf=True requires PSF-matched photometry")
    if "phot_intrinsic" in sed:
        return np.asarray(sed["phot_intrinsic"], dtype=float)
    if sed.get("apply_psf") is True:
        raise ValueError("apply_psf=False requires phot_intrinsic")
    return np.asarray(sed["phot"], dtype=float)


def _band_supports(base, filters, fwave, wave, nband):
    """Display each PSF-weighted band spectrum on its own throughput support."""
    objects = _filter_objects(base, filters)
    supports = []
    if len(objects) != nband:
        return [np.ones(wave.shape, dtype=bool) for _ in range(nband)]
    for filt in objects:
        filt_wave = np.asarray(getattr(filt, "wavelength", []), dtype=float)
        trans = np.asarray(getattr(filt, "transmission", []), dtype=float)
        if filt_wave.size < 2 or filt_wave.shape != trans.shape or not np.any(trans > 0):
            supports.append(np.ones(wave.shape, dtype=bool))
            continue
        transmission = np.interp(wave, filt_wave, trans, left=0, right=0)
        support = transmission > 0.01 * np.max(trans)
        supports.append(support if np.any(support) else
                        np.ones(wave.shape, dtype=bool))
    return supports


def _band_colors(fwave, nband):
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list(
        "bandpass_rgb", ["blue", "green", "red"])
    centers = np.asarray(fwave, dtype=float)
    order = (np.argsort(centers) if centers.size == nband else
             np.arange(nband))
    colors = [None] * nband
    for rank, band in enumerate(order):
        colors[band] = cmap(rank / max(nband - 1, 1))
    return colors


def _on_wave_mode(sed, key, wave, apply_psf, age_index=None):
    source_wave = np.asarray(sed["wavelength"], dtype=float)
    value = _model_spectrum(sed, key, apply_psf, age_index)
    if source_wave.shape == wave.shape and np.array_equal(source_wave, wave):
        return value
    rows = np.atleast_2d(value)
    result = np.stack([
        np.interp(wave, source_wave, row, left=np.nan, right=np.nan)
        for row in rows])
    return result if apply_psf else result[0]


def _draw_spectra(ax, samples, indices, key, color):
    """Add many draw curves as one artist for responsive plotting."""
    if not len(indices):
        return
    from matplotlib.collections import LineCollection
    segments = [np.column_stack((np.asarray(samples[i]["wavelength"]),
                                 _intrinsic(samples[i], key)))
                for i in indices]
    collection = LineCollection(segments, colors=[color], linewidths=0.5,
                                alpha=min(0.3, 3 / len(indices)),
                                label="posterior draws" if key == "spectrum" else None)
    ax.add_collection(collection)


def _draw_mode_spectra(ax, samples, indices, key, wave, apply_psf,
                       supports, colors, age_index=None):
    """Render all selected posterior curves with one collection."""
    if not len(indices):
        return
    from matplotlib.collections import LineCollection
    segments, segment_colors = [], []
    for i in indices:
        value = np.atleast_2d(_on_wave_mode(
            samples[i], key, wave, apply_psf, age_index))
        for band, row in enumerate(value):
            support = supports[band] & np.isfinite(row)
            if np.count_nonzero(support) > 1:
                segments.append(np.column_stack((wave[support], row[support])))
                segment_colors.append(colors[band])
    if segments:
        ax.add_collection(LineCollection(
            segments, colors=segment_colors, linewidths=0.5,
            alpha=min(0.3, 3 / len(indices)),
            label="posterior draws" if key == "spectrum" else None))


def _plot_mode_summary(ax, wave, center, low, high, supports, colors,
                       label, band_names=None, concise=False):
    """Plot intrinsic or per-band spectra; intervals retain the band axis."""
    center = np.atleast_2d(center)
    low = None if low is None else np.atleast_2d(low)
    high = None if high is None else np.atleast_2d(high)
    for band, row in enumerate(center):
        support = supports[band]
        name = (label if band == 0 else None) if concise else (
            f"{label} ({band_names[band]})"
            if band_names is not None and len(band_names) == len(center)
            else f"{label} (band {band + 1})" if len(center) > 1
            else label)
        if low is not None:
            ax.fill_between(wave, low[band], high[band], where=support,
                            color=colors[band], alpha=0.18, lw=0,
                            label=("16–84% spectra" if band == 0 and
                                   not concise else None))
        ax.plot(wave, np.where(support, row, np.nan),
                color=colors[band], lw=1.2, label=name)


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


def _plot_bandpasses(ax, base, filters, xlim):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    curves = []
    for filt in _filter_objects(base, filters):
        wave = np.asarray(getattr(filt, "wavelength", []), dtype=float)
        trans = np.asarray(getattr(filt, "transmission", []), dtype=float)
        if wave.size and wave.shape == trans.shape:
            valid = np.isfinite(wave) & np.isfinite(trans)
            if np.any(valid) and np.max(trans[valid]) > 0:
                effective = float(getattr(filt, "wave_effective", np.median(wave[valid])))
                curves.append((effective, wave[valid], trans[valid]))
    curves.sort(key=lambda curve: curve[0])
    cmap = LinearSegmentedColormap.from_list(
        "bandpass_rgb", ["blue", "green", "red"])
    for i, (_, wave, trans) in enumerate(curves):
        color = cmap(i / max(len(curves) - 1, 1))
        trans = trans / np.max(trans)
        ax.plot(wave, trans, color=color, lw=1.2)
        ax.fill_between(wave, 0, trans, color=color, alpha=0.14)
    ax.set_xlim(*xlim)
    ax.set_xscale("log")
    ax.set_ylim(0, 1.1)
    ax.set_yticks([0, 1])
    ax.set_ylabel("filter")
    ax.set_xlabel(r"observed wavelength [$\AA$]")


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


def _ylim(ax, wave, spectra, xlim, dynamic_range):
    flux = np.asarray(spectra, dtype=float)
    valid = (wave >= xlim[0]) & (wave <= xlim[1])
    in_range = flux[..., valid]
    positive = in_range[np.isfinite(in_range) & (in_range > 0)]
    if positive.size:
        peak = positive.max()
        ax.set_ylim(peak / dynamic_range, peak * 3)


def _extend_ylim(ax, values, xlim=None):
    """Include upper envelopes; only untagged photometry lowers the floor."""
    minimum = np.inf
    maximum = 0.0
    for item in values:
        if item is None:
            continue
        upper_only = isinstance(item, tuple)
        if upper_only:
            wavelengths, item = item
            wavelengths = np.asarray(wavelengths, dtype=float)
            arr = np.asarray(item, dtype=float)
            if xlim is not None:
                item = arr[..., (wavelengths >= xlim[0]) &
                           (wavelengths <= xlim[1])]
        arr = np.asarray(item, dtype=float)
        positive = arr[np.isfinite(arr) & (arr > 0)]
        if positive.size:
            if not upper_only:
                minimum = min(minimum, float(np.min(positive)))
            maximum = max(maximum, float(np.max(positive)))
    if maximum > 0:
        low, high = ax.get_ylim()
        ax.set_ylim(min(low, minimum * 0.8) if np.isfinite(minimum) else low,
                    max(high, maximum * 1.2))


def _bandpass_axis(ax, lower_ax, bandpass_ax):
    if bandpass_ax is None:
        from mpl_toolkits.axes_grid1 import make_axes_locatable
        bandpass_ax = make_axes_locatable(lower_ax).append_axes(
            "bottom", size=0.65, pad=0.35, sharex=ax)
    ax.scene_bandpass_ax = bandpass_ax
    return bandpass_ax


def plot_scene_sed(sed=None, samples=None, ax=None, residual_ax=None,
                   pad=2.0, label=None, *, best_fit=None, N_samples=None,
                   psf_uncorrected=False, filters=None, zred=None,
                   bandpass_ax=None, show_lines=True, apply_psf=None):
    """Plot observed photometry and fitted model SEDs.

    Parameters
    ----------
    sed : dict, optional
        Scene SED or observation/context dictionary. With samples, this does
        not imply a best fit.
    samples : sequence of dict, optional
        Draw SEDs. All draws determine 16/50/84 percentiles.
    ax, residual_ax, bandpass_ax : matplotlib Axes, optional
        Existing axes. Missing axes are created as needed. The bandpass axis
        is also available as ax.scene_bandpass_ax.
    pad : float
        Wavelength-axis padding around the filter effective wavelengths.
    label : str, optional
        Plot title, defaulting to the pixel and aperture radius.
    best_fit : dict, optional
        Center to draw instead of the sample median.
    N_samples : int or None
        Number of draw spectra to display; None displays all. The percentiles
        always use all samples.
    psf_uncorrected : bool
        Legacy alias for apply_psf=False.
    apply_psf : bool or None
        Use each band's PSF-weighted aperture spectrum and matched model
        photometry. None infers the mode from SED metadata or legacy
        band_spectra. In this mode each band's spectral curve is shown only
        over its filter's transmission support when filters are available.
        With False, intrinsic model spectra and photometry are shown; a
        warning accompanies any comparison with observed aperture data.
    filters : sequence of sedpy filters or names, optional
        Throughput curves; defaults to filters or filter_names in sed.
    zred : float, optional
        Redshift for rest-frame line markers; defaults to sed's zred. Without
        a redshift, line markers are omitted.
    show_lines : bool
        Whether to mark diagnostic emission lines.

    Returns
    -------
    ax, residual_ax : matplotlib Axes
        The residual axis is None when observed photometry is unavailable.
    """
    import matplotlib.pyplot as plt

    samples = list(samples) if samples is not None else []
    if sed is None and best_fit is None and not samples:
        raise ValueError("provide sed, samples, or best_fit")
    base = sed if sed is not None else best_fit if best_fit is not None else samples[0]
    model = best_fit if best_fit is not None else samples[0] if samples else base
    display_base = {**model, **base}
    wave = np.asarray(model["wavelength"], dtype=float)
    fwave = np.asarray(base.get("filter_wavelength",
                               model.get("filter_wavelength", [])), dtype=float)
    xlim = _xlim(wave, fwave, pad)
    apply_psf = _resolve_apply_psf(
        model, base, apply_psf, psf_uncorrected, "band_spectra")
    model_spectrum = _model_spectrum(model, "spectrum", apply_psf)
    nband = len(model_spectrum) if apply_psf else 1
    if apply_psf and fwave.size and fwave.size != nband:
        raise ValueError("band_spectra must have one row per filter wavelength")
    supports = (_band_supports(display_base, filters, fwave, wave, nband)
                if apply_psf else [np.ones(wave.shape, dtype=bool)])
    colors = _band_colors(fwave, nband) if apply_psf else ["k"]
    has_obs = ("phot_obs" in display_base and "phot_unc" in display_base and
               fwave.size > 0)
    if has_obs and not apply_psf:
        warnings.warn(
            "Observed photometry and the intrinsic, PSF-uncorrected model "
            "use different spatial responses; comparison is inconsistent.",
            UserWarning, stacklevel=2)
    if ax is None:
        if has_obs:
            if bandpass_ax is None:
                _, (ax, residual_ax, bandpass_ax) = plt.subplots(
                    3, 1, sharex=True, figsize=(8, 7),
                    gridspec_kw={"height_ratios": [3, 1, 0.55]})
            else:
                _, (ax, residual_ax) = plt.subplots(
                    2, 1, sharex=True, figsize=(8, 6),
                    gridspec_kw={"height_ratios": [3, 1]})
        else:
            if bandpass_ax is None:
                _, (ax, bandpass_ax) = plt.subplots(
                    2, 1, sharex=True, figsize=(8, 5.5),
                    gridspec_kw={"height_ratios": [3, 0.55]})
            else:
                _, ax = plt.subplots(figsize=(8, 4.5))
    bandpass_ax = _bandpass_axis(
        ax, residual_ax if has_obs and residual_ax is not None else ax,
        bandpass_ax)

    draw_indices = _draw_indices(samples, N_samples)
    _draw_mode_spectra(ax, samples, draw_indices, "spectrum", wave,
                       apply_psf, supports, colors)
    if samples:
        spec_low, spec_median, spec_high = _quantiles(
            [_on_wave_mode(s, "spectrum", wave, apply_psf) for s in samples])
        spectrum = (_on_wave_mode(best_fit, "spectrum", wave, apply_psf)
                    if best_fit is not None else spec_median)
        if fwave.size:
            phot_low, phot_median, phot_high = _quantiles(
                [_model_phot(s, apply_psf) for s in samples])
            phot = (_model_phot(best_fit, apply_psf) if best_fit is not None
                    else phot_median)
    else:
        spectrum = _on_wave_mode(model, "spectrum", wave, apply_psf)
        spec_low = spec_high = None
        if fwave.size:
            phot = _model_phot(model, apply_psf)
    center_name = "best fit" if best_fit is not None else (
        "posterior median" if samples else "model")
    _plot_mode_summary(
        ax, wave, spectrum, spec_low, spec_high, supports, colors,
        f"{center_name} spectrum",
        display_base.get("filter_names") if apply_psf else None)
    if fwave.size:
        if samples:
            _phot_interval(ax, fwave, phot, phot_low, phot_high, "C0",
                           f"{center_name} photometry (16–84%)")
        else:
            ax.plot(fwave, phot, "s", mfc="none", mec="C0", ms=7,
                    label=f"{center_name} photometry")
    if has_obs:
        observed = np.asarray(display_base["phot_obs"], dtype=float)
        uncertainty = np.asarray(display_base["phot_unc"], dtype=float)
        good = (np.isfinite(fwave) & np.isfinite(observed) &
                np.isfinite(uncertainty) & (uncertainty > 0))
        ax.errorbar(fwave[good], observed[good], yerr=uncertainty[good],
                    fmt="o", color="C3", label="observed photometry")
        if residual_ax is not None:
            with np.errstate(divide="ignore", invalid="ignore"):
                chi = (observed - phot) / uncertainty
            residual_ax.plot(fwave[good], chi[good], "o", color="C3")
            residual_ax.axhline(0, color="k", lw=0.5)
            residual_ax.set_ylabel(r"$\chi$")
    elif residual_ax is not None:
        residual_ax.set_visible(False)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*xlim)
    _ylim(ax, wave, spectrum, xlim, 1e3)
    limits = [phot if fwave.size else None]
    if samples:
        limits.extend([(wave, spec_low), (wave, spec_high),
                       phot_low if fwave.size else None,
                       phot_high if fwave.size else None])
    limits.extend((wave, _on_wave_mode(samples[i], "spectrum", wave, apply_psf))
                  for i in draw_indices)
    if has_obs:
        limits.extend([observed - uncertainty, observed + uncertainty])
    _extend_ylim(ax, limits, xlim)
    ax.set_ylabel(r"$f_\nu$ [maggies]")
    title = _title(display_base) if label is None else label
    if title is not None:
        ax.set_title(title)
    if show_lines:
        _plot_lines(ax, display_base.get("zred") if zred is None else zred, xlim)
    _plot_bandpasses(bandpass_ax, display_base, filters, xlim)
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


def plot_scene_components(sed=None, ax=None, ratio_ax=None, show_age_bins=True,
                          wave_range=(1e3, 3e5), dynamic_range=1e4,
                          label=None, *, samples=None, best_fit=None,
                          N_samples=None, psf_uncorrected=False, filters=None,
                          zred=None, bandpass_ax=None, show_lines=True,
                          apply_psf=None):
    """Plot physical components with draw and photometry intervals.

    Parameters
    ----------
    sed : dict, optional
        Component SED or observation/context dictionary; it is not treated
        as a best fit when samples are provided.
    ax, ratio_ax, bandpass_ax : matplotlib Axes, optional
        Existing axes. ratio_ax shows the paired FSPS/emulator ratio when
        present; the filter axis is also available as ax.scene_bandpass_ax.
    show_age_bins : bool
        Show each stellar age-bin spectrum and, when available, photometry.
    wave_range : pair of float
        Observed-frame wavelength limits in Angstroms.
    dynamic_range : float
        Lower flux limit is the total spectrum peak divided by this value.
    label : str, optional
        Plot title; defaults to pixel and aperture radius.
    samples : sequence of dict, optional
        Draws used for 16/50/84 percentiles of every available component.
    best_fit : dict, optional
        Explicit center instead of the posterior median.
    N_samples : int or None
        Number of draw curves to display; None displays all. Percentiles
        always use all samples.
    psf_uncorrected : bool
        Legacy alias for apply_psf=False.
    apply_psf : bool or None
        Use each band's PSF-weighted component spectrum and matched
        photometry. None infers this from SED metadata or band_components.
        In applied mode each band spectrum is displayed over its filter
        transmission support when available. Intrinsic comparisons with
        observed aperture data trigger a warning.
    filters : sequence of sedpy filters or names, optional
        Throughput curves; defaults to the SED's filters.
    zred : float, optional
        Redshift for rest-frame line markers; defaults to the SED's zred.
    show_lines : bool
        Whether to mark diagnostic emission lines.

    Returns
    -------
    ax, ratio_ax : matplotlib Axes
        ratio_ax is None when a paired emulator comparison is unavailable.
    """
    import matplotlib.pyplot as plt

    samples = list(samples) if samples is not None else []
    if sed is None and best_fit is None and not samples:
        raise ValueError("provide sed, samples, or best_fit")
    base = sed if sed is not None else best_fit if best_fit is not None else samples[0]
    model = best_fit if best_fit is not None else samples[0] if samples else base
    display_base = {**model, **base}
    wave = np.asarray(model["wavelength"], dtype=float)
    fwave = np.asarray(base.get("filter_wavelength",
                               model.get("filter_wavelength", [])), dtype=float)
    apply_psf = _resolve_apply_psf(
        model, base, apply_psf, psf_uncorrected, "band_components")
    total_spectrum = _model_spectrum(model, "total", apply_psf)
    nband = len(total_spectrum) if apply_psf else 1
    if apply_psf and fwave.size and fwave.size != nband:
        raise ValueError("band_components must have one row per filter wavelength")
    supports = (_band_supports(display_base, filters, fwave, wave, nband)
                if apply_psf else [np.ones(wave.shape, dtype=bool)])
    has_emu = (not apply_psf and "emulator_spectrum" in model and
               (not samples or best_fit is not None))
    has_obs = ("phot_obs" in display_base and "phot_unc" in display_base and
               fwave.size > 0)
    if has_obs and not apply_psf:
        warnings.warn(
            "Observed photometry and the intrinsic, PSF-uncorrected model "
            "use different spatial responses; comparison is inconsistent.",
            UserWarning, stacklevel=2)
    if ax is None:
        if has_emu:
            if bandpass_ax is None:
                _, (ax, ratio_ax, bandpass_ax) = plt.subplots(
                    3, 1, sharex=True, figsize=(9, 7.5),
                    gridspec_kw={"height_ratios": [3, 1, 0.55]})
            else:
                _, (ax, ratio_ax) = plt.subplots(
                    2, 1, sharex=True, figsize=(9, 7),
                    gridspec_kw={"height_ratios": [3, 1]})
        else:
            if bandpass_ax is None:
                _, (ax, bandpass_ax) = plt.subplots(
                    2, 1, sharex=True, figsize=(9, 6),
                    gridspec_kw={"height_ratios": [3, 0.55]})
            else:
                _, ax = plt.subplots(figsize=(9, 5))
    bandpass_ax = _bandpass_axis(
        ax, ratio_ax if has_emu and ratio_ax is not None else ax,
        bandpass_ax)

    styles = (
        ("total", "k", "total"), ("intrinsic", "C0", "stars + nebular, dust-free"),
        ("attenuated", "C1", "stars + nebular, attenuated"),
        ("dust_emission", "C3", "dust emission"), ("agn", "C4", "AGN torus"),
        ("nebular", "C2", "nebular"),
    )
    draw_indices = _draw_indices(samples, N_samples)
    center_name = "best fit" if best_fit is not None else (
        "posterior median" if samples else "model")
    ylim_values = []
    for key, color, name in styles:
        if key not in model or (samples and not all(key in s for s in samples)):
            continue
        component_colors = [color] * nband
        _draw_mode_spectra(ax, samples, draw_indices, key, wave,
                           apply_psf, supports, component_colors)
        if samples:
            low, median, high = _quantiles(
                [_on_wave_mode(s, key, wave, apply_psf) for s in samples])
            spectrum = (_on_wave_mode(best_fit, key, wave, apply_psf)
                        if best_fit is not None else median)
            ylim_values.extend([(wave, low), (wave, high)])
        else:
            spectrum = _on_wave_mode(model, key, wave, apply_psf)
            low = high = None
        _plot_mode_summary(
            ax, wave, spectrum, low, high, supports, component_colors,
            f"{center_name} total" if key == "total" else name,
            display_base.get("filter_names") if apply_psf else None,
            concise=True)
        ylim_values.append((wave, spectrum))
        ylim_values.extend((wave,
                            _on_wave_mode(samples[i], key, wave, apply_psf))
                           for i in draw_indices)

        if fwave.size:
            draw_phot = [_component_phot(s, key, apply_psf) for s in samples]
            if samples and all(p is not None for p in draw_phot):
                low, median, high = _quantiles(draw_phot)
                ylim_values.extend([low, high] if key == "total" else
                                   [(fwave, low), (fwave, high)])
                point = (_component_phot(best_fit, key, apply_psf)
                         if best_fit is not None else median)
                if point is not None:
                    _phot_interval(ax, fwave, point, low, high, color,
                                   f"{name} photometry (16–84%)", marker=".")
                    ylim_values.append(point if key == "total" else
                                       (fwave, point))
            elif not samples:
                point = _component_phot(model, key, apply_psf)
                if point is not None:
                    ax.plot(fwave, point, ".", color=color, ms=6,
                            label=f"{name} photometry")
                    ylim_values.append(point if key == "total" else
                                       (fwave, point))
        if key == "total":
            _ylim(ax, wave, spectrum, wave_range, dynamic_range)

    if show_age_bins and "age_bins" in model:
        age_bins = np.atleast_2d(model["age_bins"])
        cmap = plt.get_cmap("plasma")
        for i, edges in enumerate(model["agebins"]):
            if i >= len(age_bins):
                break
            color = cmap(i / max(len(age_bins) - 1, 1) * 0.85)
            age_colors = [color] * nband
            if samples and all("age_bins" in s for s in samples):
                _draw_mode_spectra(ax, samples, draw_indices, "age_bins", wave,
                                   apply_psf, supports, age_colors, age_index=i)
                low, median, high = _quantiles(
                    [_on_wave_mode(s, "age_bins", wave, apply_psf, age_index=i)
                     for s in samples])
                spectrum = (_on_wave_mode(best_fit, "age_bins", wave,
                                          apply_psf, age_index=i)
                            if best_fit is not None else median)
                ylim_values.extend([(wave, low), (wave, high)])
                if fwave.size:
                    row_phot = [_component_phot(s, "age_bins", apply_psf)
                                for s in samples]
                    if all(p is not None and i < len(p) for p in row_phot):
                        plow, pmedian, phigh = _quantiles(
                            [p[i] for p in row_phot])
                        best_phot = (_component_phot(best_fit, "age_bins",
                                                     apply_psf)
                                     if best_fit is not None else None)
                        point = (best_phot[i] if best_fit is not None and
                                 best_phot is not None and i < len(best_phot)
                                 else pmedian if best_fit is None else None)
                        if point is not None:
                            _phot_interval(ax, fwave, point, plow, phigh, color,
                                           "stars " + _age_label(*edges) + " photometry",
                                           marker=".")
                            ylim_values.extend([(fwave, plow), (fwave, phigh),
                                                (fwave, point)])
            else:
                spectrum = _on_wave_mode(model, "age_bins", wave, apply_psf,
                                         age_index=i)
                low = high = None
                if fwave.size:
                    phot_rows = _component_phot(model, "age_bins", apply_psf)
                    if phot_rows is not None and i < len(phot_rows):
                        ax.plot(fwave, phot_rows[i], ".", color=color, ms=5)
                        ylim_values.append((fwave, phot_rows[i]))
            _plot_mode_summary(ax, wave, spectrum, low, high, supports,
                               age_colors, "stars " + _age_label(*edges),
                               concise=True)
            ylim_values.append((wave, spectrum))

    if has_obs and fwave.size:
        observed = np.asarray(base["phot_obs"], dtype=float)
        uncertainty = np.asarray(base["phot_unc"], dtype=float)
        good = (np.isfinite(fwave) & np.isfinite(observed) &
                np.isfinite(uncertainty) & (uncertainty > 0))
        ax.errorbar(fwave[good], observed[good], yerr=uncertainty[good],
                    fmt="o", color="C6", label="observed photometry")
        ylim_values.extend([observed - uncertainty, observed + uncertainty])

    if has_emu:
        ax.plot(model["emulator_wavelength"], model["emulator_spectrum"],
                color="0.5", lw=0.8, ls="--", label="total (emulator)")
        if ratio_ax is not None:
            ratio_ax.plot(model["emulator_wavelength"],
                          model["emulator_log_ratio"], color="0.3", lw=0.6)
            ratio_ax.axhline(0, color="k", lw=0.5)
            ratio_ax.set_ylim(-0.3, 0.3)
            ratio_ax.set_ylabel("ln(FSPS / emulator)")
    elif ratio_ax is not None:
        ratio_ax.set_visible(False)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*wave_range)
    _extend_ylim(ax, ylim_values, wave_range)
    ax.set_ylabel(r"$f_\nu$ [maggies]")
    title = _title(display_base) if label is None else label
    if title is not None:
        ax.set_title(title)
    if show_lines:
        _plot_lines(ax, display_base.get("zred") if zred is None else zred,
                    wave_range)
    _plot_bandpasses(bandpass_ax, display_base, filters, wave_range)
    ax.legend(fontsize=7, ncol=2, loc="lower center")
    return ax, ratio_ax if has_emu else None
