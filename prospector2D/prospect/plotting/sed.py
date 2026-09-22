#!/usr/bin/env python
# -*- coding: utf-8 -*-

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


def plot_scene_sed(sed, samples=None, ax=None, residual_ax=None,
                   pad=2.0, label=None):
    """Plot a pixel or aperture SED from a 2D scene fit.

    Parameters
    ----------
    sed : dict
        Output of ``JaxSceneModel.pixel_sed`` or ``JaxSceneModel.aperture_sed``
        at the best-fit parameters.
    samples : list of dict, optional
        The same call evaluated at posterior draws. For a pixel SED a 16-84
        percentile band of the spectrum is shaded; for an aperture SED the
        16-84 range of the model photometry is drawn on the model points.
    ax, residual_ax : matplotlib Axes, optional
        Created if not given. The residual panel is only drawn for aperture
        SEDs (which carry observed photometry).
    pad : float, optional
        Wavelength-axis padding factor around the filter effective
        wavelengths.
    label : str, optional
        Title; defaults to the pixel (and aperture radius).

    Returns
    -------
    ax, residual_ax : matplotlib Axes (``residual_ax`` is None for pixel SEDs)
    """
    import matplotlib.pyplot as plt

    has_obs = "phot_obs" in sed
    if ax is None:
        if has_obs:
            _, (ax, residual_ax) = plt.subplots(
                2, 1, sharex=True, figsize=(8, 6),
                gridspec_kw=dict(height_ratios=[3, 1]))
        else:
            _, ax = plt.subplots(figsize=(8, 4.5))

    wave = sed["wavelength"]
    fwave = np.asarray(sed["filter_wavelength"])
    if has_obs:
        # One PSF-weighted spectrum per band; each band's model point lies on
        # its own spectrum.
        spectra = np.atleast_2d(sed["band_spectra"])
        for i, spec in enumerate(spectra):
            ax.plot(wave, spec, color="0.6", lw=0.5, alpha=0.7,
                    label="model spectrum (per-band PSF)" if i == 0 else None)
        ax.plot(wave, sed["spectrum_intrinsic"], color="k", lw=0.6, ls=":",
                label="model spectrum, no PSF")
        phot = np.asarray(sed["phot_model"])
        yerr = None
        if samples:
            lo, hi = np.percentile([s["phot_model"] for s in samples],
                                   [16, 84], axis=0)
            yerr = np.clip([phot - lo, hi - phot], 0, None)
        ax.errorbar(fwave, phot, yerr=yerr, fmt="s", mfc="none", mec="C0",
                    ecolor="C0", ms=8, label="model (PSF-convolved)")
        good = np.isfinite(sed["phot_obs"]) & (sed["phot_unc"] > 0)
        ax.errorbar(fwave[good], sed["phot_obs"][good], sed["phot_unc"][good],
                    fmt="o", color="C3", label="observed")
        if residual_ax is not None:
            with np.errstate(divide="ignore", invalid="ignore"):
                chi = (sed["phot_obs"] - phot) / sed["phot_unc"]
            residual_ax.plot(fwave, chi, "o", color="C3")
            residual_ax.axhline(0, color="k", lw=0.5)
            residual_ax.set_ylabel(r"$\chi$")
            residual_ax.set_xlabel(r"observed wavelength [$\AA$]")
        shown = spectra
    else:
        spec = sed["spectrum"]
        ax.plot(wave, spec, color="k", lw=0.8, label="model spectrum")
        if samples:
            lo, hi = np.percentile([s["spectrum"] for s in samples], [16, 84],
                                   axis=0)
            ax.fill_between(wave, lo, hi, color="k", alpha=0.2, lw=0)
        ax.plot(fwave, sed["phot"], "s", mfc="none", mec="C0", ms=8,
                label="model photometry")
        shown = spec[None, :]
    if residual_ax is None:
        ax.set_xlabel(r"observed wavelength [$\AA$]")

    lo_w, hi_w = fwave.min() / pad, fwave.max() * pad
    in_range = shown[:, (wave > lo_w) & (wave < hi_w)]
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo_w, hi_w)
    if in_range.size and in_range.max() > 0:
        ax.set_ylim(in_range.max() * 1e-3, in_range.max() * 3)
    ax.set_ylabel(r"$f_\nu$ [maggies]")
    if label is None:
        label = f"pixel {tuple(sed['pixel'])}"
        if "radius" in sed:
            label += f', r = {sed["radius"]:g}"'
    ax.set_title(label)
    ax.legend(fontsize=8)
    return ax, residual_ax


def _age_label(lo, hi):
    """Readable lookback-time range for log10(yr) bin edges."""
    def fmt(logt):
        t = 10**logt
        if logt <= 0:
            return "0"
        return f"{t / 1e9:.3g} Gyr" if t >= 1e9 else f"{t / 1e6:.3g} Myr"
    return f"{fmt(lo)}–{fmt(hi)}"


def plot_scene_components(sed, ax=None, ratio_ax=None, show_age_bins=True,
                          wave_range=(1e3, 3e5), dynamic_range=1e4,
                          label=None):
    """Plot the physical components of a pixel or aperture SED.

    Parameters
    ----------
    sed : dict
        Output of ``JaxSceneModel.component_sed``.
    ax, ratio_ax : matplotlib Axes, optional
        Created if not given. ``ratio_ax`` shows ln(FSPS / emulator) and is
        only drawn when ``sed`` carries the emulator comparison.
    show_age_bins : bool, optional
        Draw the attenuated light of each SFH age bin.
    wave_range : (float, float), optional
        Observed-frame wavelength limits in AA.
    dynamic_range : float, optional
        Lower y limit is the total spectrum's maximum divided by this.
    label : str, optional
        Title; defaults to the pixel (and aperture radius).

    Returns
    -------
    ax, ratio_ax : matplotlib Axes (``ratio_ax`` is None without emulator)
    """
    import matplotlib.pyplot as plt

    has_emu = "emulator_spectrum" in sed
    if ax is None:
        if has_emu:
            _, (ax, ratio_ax) = plt.subplots(
                2, 1, sharex=True, figsize=(9, 7),
                gridspec_kw=dict(height_ratios=[3, 1]))
        else:
            _, ax = plt.subplots(figsize=(9, 5))

    wave = sed["wavelength"]
    ax.plot(wave, sed["total"], color="k", lw=1.2, label="total (FSPS)")
    if has_emu:
        ax.plot(sed["emulator_wavelength"], sed["emulator_spectrum"],
                color="0.5", lw=0.8, ls="--", label="total (emulator)")
    ax.plot(wave, sed["intrinsic"], color="C0", lw=0.8, ls=":",
            label="stars + nebular, dust-free")
    ax.plot(wave, sed["attenuated"], color="C0", lw=1.0,
            label="stars + nebular, attenuated")
    ax.plot(wave, sed["dust_emission"], color="C3", lw=1.0,
            label="dust emission")
    ax.plot(wave, sed["agn"], color="C4", lw=1.0, label="AGN torus")
    if "nebular" in sed:
        ax.plot(wave, sed["nebular"], color="C2", lw=0.6, alpha=0.8,
                label="nebular")
    if show_age_bins:
        age_bins = np.atleast_2d(sed["age_bins"])
        cmap = plt.get_cmap("plasma")
        n = len(age_bins)
        for i, (spec, edges) in enumerate(zip(age_bins, sed["agebins"])):
            ax.plot(wave, spec, color=cmap(i / max(n - 1, 1) * 0.85), lw=0.6,
                    alpha=0.9, label="stars " + _age_label(*edges))

    peak = np.max(sed["total"][(wave > wave_range[0]) & (wave < wave_range[1])])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*wave_range)
    ax.set_ylim(peak / dynamic_range, peak * 3)
    ax.set_ylabel(r"$f_\nu$ [maggies]")
    if label is None:
        label = f"pixel {tuple(sed['pixel'])}"
        if sed.get("radius") is not None:
            label += f', r = {sed["radius"]:g}" ({sed["n_pixels"]} pixels)'
    ax.set_title(label)
    ax.legend(fontsize=7, ncol=2, loc="lower center")

    if has_emu and ratio_ax is not None:
        ratio_ax.plot(sed["emulator_wavelength"], sed["emulator_log_ratio"],
                      color="0.3", lw=0.6)
        ratio_ax.axhline(0, color="k", lw=0.5)
        ratio_ax.set_ylim(-0.3, 0.3)
        ratio_ax.set_ylabel("ln(FSPS / emulator)")
        ratio_ax.set_xlabel(r"observed wavelength [$\AA$]")
    else:
        ax.set_xlabel(r"observed wavelength [$\AA$]")
    return ax, ratio_ax
