"""Figures of the pipeline's stage reports.

Conventions shared by every figure: observed wavelength in microns, flux
density in microJansky, positions in arcsec relative to the common centre,
physical parameter labels with units. Data and model panels of a band share
a colour scale; residuals are ``(data - model) / adopted uncertainty`` on a
common symmetric scale (default -5..+5) with out-of-range pixels marked;
masked pixels are drawn in grey, never as zero flux. Weighted summaries use
:func:`spased.utils.stats.weighted_quantile`.

The functions return matplotlib figures and never change the objects they
plot.
"""

import numpy as np

from ..utils.stats import weighted_quantile, normalize_weights

__all__ = ["MAGGIE_TO_UJY", "plot_band_mosaic", "plot_psfs", "plot_observed_sed",
           "plot_emulator_histograms", "model_table", "plot_sed_fit", "plot_corner",
           "plot_maps", "plot_image_mosaic", "plot_traces", "plot_pairs", "plot_stability",
           "show"]

MAGGIE_TO_UJY = 3631e6           # 1 maggie = 3631 Jy
_MASK_RGBA = (0.6, 0.6, 0.6, 1.0)
_MAX_COLS = 6


def show(obj):
    """Display a table or figure in Jupyter (print outside it)."""
    try:
        from IPython.display import display
        display(obj)
    except ImportError:          # pragma: no cover
        print(obj)


def _plt():
    import matplotlib.pyplot as plt
    return plt


def _band_items(source):
    """Per band: name, flux, sigma (maggies), excluded mask, psf, psf scale,
    pixel scale, offset, filter."""
    items = []
    if hasattr(source, "bands"):
        for b in source.bands:
            items.append({"name": b["name"], "flux": b["flux"], "sigma": b["uncertainty"],
                          "excluded": source.mask(b["name"]), "psf": b["psf"],
                          "psf_scale": b["pixel_scale"] / b["psf_supersampling"],
                          "psf_shape": b["psf_shape"], "pixel_scale": b["pixel_scale"],
                          "offset": b["spatial_offset"], "filter": b["filter"]})
    else:
        from ..observation.observation_set import _psf_moments
        for o in source:
            items.append({"name": getattr(o, "name", o.filter_name), "flux": np.asarray(o.flux),
                          "sigma": np.asarray(o.uncertainty), "excluded": ~np.asarray(o.mask),
                          "psf": np.asarray(o.psf), "psf_scale": o.model_pixel_scale,
                          "psf_shape": _psf_moments(o.psf, o.model_pixel_scale)[1],
                          "pixel_scale": o.pixel_scale,
                          "offset": tuple(getattr(o, "spatial_offset", (0.0, 0.0))),
                          "filter": o._filter})
    return items


def _extent(shape, scale, offset=(0.0, 0.0)):
    ny, nx = shape
    return (offset[1] - 0.5 * nx * scale, offset[1] + 0.5 * nx * scale,
            offset[0] - 0.5 * ny * scale, offset[0] + 0.5 * ny * scale)


def _masked(image, excluded):
    return np.ma.array(np.asarray(image, float), mask=np.asarray(excluded, bool))


def _cmap(name):
    import matplotlib
    cm = matplotlib.colormaps[name].copy()
    cm.set_bad(_MASK_RGBA)
    return cm


def _image_limits(values):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return -1.0, 1.0
    lo, hi = np.percentile(v, [1, 99.7])
    if hi <= lo:
        hi = lo + max(abs(lo), 1e-30)
    return lo, hi


def _asinh_norm(lo, hi):
    from matplotlib import colors
    try:
        return colors.AsinhNorm(linear_width=max(hi - lo, 1e-30) * 0.05, vmin=lo, vmax=hi)
    except AttributeError:         # matplotlib < 3.6
        return colors.Normalize(vmin=lo, vmax=hi)


def _psf_ellipse(ax, shape_info, pixel_scale, xy=(0.12, 0.12), **ellipse_kwargs):
    """PSF FWHM ellipse centred at ``xy`` (axes fraction) on an image shown in pixel
    coordinates; ``pixel_scale`` (arcsec/pixel) is that of the displayed image."""
    from matplotlib.patches import Ellipse
    from mpl_toolkits.axes_grid1.anchored_artists import AnchoredAuxTransformBox
    box = AnchoredAuxTransformBox(ax.transData, loc="center", bbox_to_anchor=xy,
                                  bbox_transform=ax.transAxes, pad=0.0, borderpad=0.0,
                                  frameon=False)
    box.drawing_area.add_artist(
        Ellipse((0, 0), shape_info["fwhm_major"] / pixel_scale,
                shape_info["fwhm_minor"] / pixel_scale,
                angle=shape_info["angle_deg"], **ellipse_kwargs))
    ax.add_artist(box)

def _footprint_box(ax, footprint):
    from matplotlib.patches import Rectangle
    if footprint is None:
        return
    h, w = footprint["height_arcsec"], footprint["width_arcsec"]
    cy, cx = footprint.get("center", (0.0, 0.0))
    ax.add_patch(Rectangle((cx - w / 2, cy - h / 2), w, h, fill=False, ls="--", lw=1.0,
                           color="c"))


def _footprint_fraction(item, footprint):
    """Overlap weight of each pixel with the footprint (1 everywhere without)."""
    if footprint is None:
        return np.ones(item["flux"].shape)
    from ..models.image_geometry import overlap_matrix_1d
    ny, nx = item["flux"].shape
    s = item["pixel_scale"]
    cy, cx = footprint.get("center", (0.0, 0.0))
    wy = overlap_matrix_1d(ny, 1, s, footprint["height_arcsec"], item["offset"][0], cy)[0]
    wx = overlap_matrix_1d(nx, 1, s, footprint["width_arcsec"], item["offset"][1], cx)[0]
    return wy[:, None] * wx[None, :]


def _flux_text(flux, sigma):
    """AB magnitude of a positive flux, else flux +- sigma in microJansky."""
    if flux > 0:
        return f"m_AB = {-2.5 * np.log10(flux):.2f}"
    return f"F = {flux * MAGGIE_TO_UJY:.3g} ± {sigma * MAGGIE_TO_UJY:.2g} µJy"


def plot_band_mosaic(source, filters=None, footprint=None, ncols=None):
    """Band mosaic at native resolution: image above, per-pixel S/N below.

    Excluded pixels are grey; ``footprint`` (``{"height_arcsec",
    "width_arcsec", "center"}``) is drawn dashed and sets the aperture of the
    annotations (else each band's whole image). Annotations: pixel scale,
    the PSF's Gaussian-equivalent FWHM from its second moments (ellipse,
    lower left; an illustration of resolution, not the model pixel), the AB
    magnitude of the unmasked aperture (flux +- error when not positive), its
    integrated S/N and the masked share of the aperture. Bands beyond
    ``ncols`` (default 6) continue on further figures.
    """
    plt = _plt()
    items = _band_items(source)
    if filters is not None:
        items = [it for it in items if it["name"] in set(filters)]
    ncols = int(ncols or min(_MAX_COLS, max(1, len(items))))
    figs = []
    for page in range(0, len(items), ncols):
        chunk = items[page:page + ncols]
        fig, axes = plt.subplots(2, len(chunk), figsize=(2.6 * len(chunk), 5.4), squeeze=False)
        for j, it in enumerate(chunk):
            ext = _extent(it["flux"].shape, it["pixel_scale"], it["offset"])
            img = _masked(it["flux"] * MAGGIE_TO_UJY, it["excluded"])
            lo, hi = _image_limits(img.compressed())
            ax = axes[0, j]
            im = ax.imshow(img, origin="lower", extent=ext, cmap=_cmap("magma"),
                           norm=_asinh_norm(lo, hi), interpolation="nearest")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02, label="µJy / pixel")
            _footprint_box(ax, footprint)
            _psf_ellipse(ax, it["psf_shape"], ext)
            f = _footprint_fraction(it, footprint)
            good = ~it["excluded"]
            F = float(np.sum(f * np.where(good, it["flux"], 0.0)))
            S = float(np.sqrt(np.sum((f * np.where(good, it["sigma"], 0.0)) ** 2)))
            masked = float(np.sum(f * it["excluded"]) / max(np.sum(f), 1e-300))
            ax.set_title(it["name"], fontsize=9)
            ax.text(0.03, 0.97, f"{_flux_text(F, S)}\nS/N = {F / S if S > 0 else np.nan:.1f}\n"
                    f"masked {100 * masked:.1f}%", transform=ax.transAxes, va="top",
                    fontsize=7, color="w")
            ax.text(0.97, 0.03, f"{it['pixel_scale']:.3g}\"/pix\nPSF {it['psf_shape']['fwhm_major']:.2f}"
                    f"\"x{it['psf_shape']['fwhm_minor']:.2f}\"", transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=6.5, color="w")
            sn = _masked(it["flux"] / np.where(it["sigma"] > 0, it["sigma"], np.nan),
                         it["excluded"])
            vmax = max(5.0, float(np.nanpercentile(np.abs(sn.compressed()), 99))
                       if sn.count() else 5.0)
            ax = axes[1, j]
            im = ax.imshow(sn, origin="lower", extent=ext, cmap=_cmap("RdBu_r"), vmin=-vmax,
                           vmax=vmax, interpolation="nearest")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02, label="S/N per pixel")
            _footprint_box(ax, footprint)
            ax.set_xlabel("Δx [arcsec]", fontsize=8)
            if j == 0:
                axes[0, j].set_ylabel("Δy [arcsec]", fontsize=8)
                ax.set_ylabel("Δy [arcsec]", fontsize=8)
        fig.suptitle("Observed bands at native resolution (grey: excluded pixels; ellipse: "
                     "PSF FWHM from second moments" + ("; dashed: model footprint"
                                                       if footprint else "") + ")", fontsize=9)
        fig.tight_layout()
        figs.append(fig)
    return figs[0] if len(figs) == 1 else figs


def plot_psfs(source, filters=None):
    """Each band's PSF (log scale, normalized) with its measured FWHM."""
    plt = _plt()
    items = _band_items(source)
    if filters is not None:
        items = [it for it in items if it["name"] in set(filters)]
    n = len(items)
    fig, axes = plt.subplots(1, n, figsize=(2.4 * n, 2.6), squeeze=False)
    from matplotlib.colors import LogNorm
    for ax, it in zip(axes[0], items):
        p = np.asarray(it["psf"], float)
        p = p / p.sum()
        ext = _extent(p.shape, it["psf_scale"])
        ax.imshow(np.clip(p, p.max() * 1e-5, None), origin="lower", extent=ext,
                  norm=LogNorm(vmin=p.max() * 1e-5, vmax=p.max()), cmap="viridis")
        sh = it["psf_shape"]
        ax.set_title(f"{it['name']}\nFWHM {sh['fwhm_major']:.2f}\" x {sh['fwhm_minor']:.2f}\"",
                     fontsize=8)
        ax.set_xlabel("arcsec", fontsize=8)
    fig.suptitle("PSFs (log scale; FWHM: Gaussian-equivalent from second moments)", fontsize=9)
    fig.tight_layout()
    return fig


def _sed_yscale(ax, flux, sigma):
    """Log scale when every point is significantly positive, else symlog so
    negative and low-S/N measurements stay visible."""
    f, s = np.asarray(flux, float), np.asarray(sigma, float)
    if np.all(f - 2 * s > 0):
        ax.set_yscale("log")
    else:
        lin = float(np.nanmedian(s[s > 0])) if np.any(s > 0) else 1.0
        ax.set_yscale("symlog", linthresh=max(lin, 1e-12))


def _bandpass_strip(ax, filters, names):
    for k, f in enumerate(filters):
        w = np.asarray(f.wavelength, float) / 1e4
        t = np.asarray(f.transmission, float)
        t = t / t.max() if t.max() > 0 else t
        ax.fill_between(w, t, alpha=0.3)
        ax.plot(w, t, lw=0.8)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("norm.\nthroughput", fontsize=8)
    ax.set_xlabel("observed wavelength [µm]")
    ax.set_xscale("log")


def plot_observed_sed(wave_aa, flux, sigma, filters, names, show_bandpasses=True, title=None):
    """Observed photometry (µJy, 1-sigma error bars) against observed
    wavelength, with an aligned strip of normalized bandpasses. No fitted
    curve. Negative or low-S/N points are shown on a symlog scale."""
    plt = _plt()
    wave_um = np.asarray(wave_aa, float) / 1e4
    f = np.asarray(flux, float) * MAGGIE_TO_UJY
    s = np.asarray(sigma, float) * MAGGIE_TO_UJY
    if show_bandpasses:
        fig, (ax, ax2) = plt.subplots(2, 1, sharex=True, figsize=(7, 5),
                                      gridspec_kw={"height_ratios": [3, 1], "hspace": 0.05})
    else:
        fig, ax = plt.subplots(figsize=(7, 4))
    ax.errorbar(wave_um, f, yerr=s, fmt="o", color="k", ms=4, capsize=2)
    for x, y, n in zip(wave_um, f, names):
        ax.annotate(n, (x, y), textcoords="offset points", xytext=(3, 4), fontsize=6.5)
    ax.set_xscale("log")
    _sed_yscale(ax, f, s)
    ax.set_ylabel(r"$F_\nu$ [µJy]")
    if title:
        ax.set_title(title, fontsize=10)
    if show_bandpasses:
        _bandpass_strip(ax2, filters, names)
    else:
        ax.set_xlabel("observed wavelength [µm]")
    return fig


def plot_emulator_histograms(random, band_names, max_relative=None, max_noise=None):
    """Per-band distribution of the emulator's error on independent
    validation states: ``100 (emulated - reference) / reference`` where the
    reference flux is at least 1 sigma (top), and ``(emulated - reference) /
    sigma`` where it is below 10 sigma (bottom; percentages are unstable
    there). Zero and the configured accuracy requirement are marked; the
    median and 95th percentile of the absolute error are annotated."""
    plt = _plt()
    ref = np.asarray(random["reference"], float)
    emu = np.asarray(random["emulated"], float)
    sig = np.asarray(random["band_noise"], float)
    nb = ref.shape[1]
    ncols = min(nb, _MAX_COLS)
    nrows = int(np.ceil(nb / ncols))
    fig, axes = plt.subplots(2 * nrows, ncols, figsize=(2.6 * ncols, 4.4 * nrows), squeeze=False)
    verdict = []
    for b in range(nb):
        r, c = divmod(b, ncols)
        a_top, a_bot = axes[2 * r, c], axes[2 * r + 1, c]
        meas = ref[:, b] >= sig[b]
        pct = 100.0 * (emu[meas, b] - ref[meas, b]) / ref[meas, b]
        faint = ref[:, b] < 10 * sig[b]
        nz = (emu[faint, b] - ref[faint, b]) / sig[b]
        ok = True
        for ax, x, unit, req in ((a_top, pct, "%", None if max_relative is None
                                  else 100 * max_relative),
                                 (a_bot, nz, "σ", max_noise)):
            if x.size:
                lim = max(np.percentile(np.abs(x), 99.5), 1e-6)
                ax.hist(np.clip(x, -lim, lim), bins=60, color="0.4")
                med, p95 = np.median(np.abs(x)), np.percentile(np.abs(x), 95)
                ax.text(0.97, 0.95, f"|med| {med:.2g}{unit}\n|p95| {p95:.2g}{unit}",
                        transform=ax.transAxes, ha="right", va="top", fontsize=6.5)
                if req is not None:
                    for sgn in (-1, 1):
                        ax.axvline(sgn * req, color="r", ls="--", lw=0.8)
                    ok = ok and p95 <= req
            else:
                ax.text(0.5, 0.5, "no points in this range", ha="center", transform=ax.transAxes,
                        fontsize=7)
            ax.axvline(0, color="k", lw=0.8)
            ax.tick_params(labelsize=7)
        a_top.set_title(f"{band_names[b]} ({'pass' if ok else 'FAIL'})", fontsize=8,
                        color="k" if ok else "r")
        a_top.set_xlabel("100 (emu - ref) / ref  [ref ≥ 1σ]", fontsize=7)
        a_bot.set_xlabel("(emu - ref) / σ  [ref < 10σ]", fontsize=7)
        verdict.append(ok)
    for k in range(nb, nrows * ncols):
        r, c = divmod(k, ncols)
        axes[2 * r, c].set_visible(False)
        axes[2 * r + 1, c].set_visible(False)
    fig.suptitle(f"Emulator vs full spectral model on {ref.shape[0]} independent states "
                 "(uniform over the prior box); red: accuracy requirement", fontsize=9)
    fig.tight_layout()
    return fig, verdict


def _prior_text(prior):
    if prior is None:
        return ""
    params = {k: (np.round(np.asarray(v, float), 4).tolist() if np.ndim(v) else
                  round(float(v), 4)) for k, v in getattr(prior, "params", {}).items()}
    return f"{type(prior).__name__}({', '.join(f'{k}={v}' for k, v in params.items())})"


def model_table(model):
    """A table (pandas DataFrame when available) of every parameter: units,
    fixed value or prior, shared or spatial, and its spatial prior."""
    cover = {}
    sp = getattr(model, "spatial_priors", None)
    if sp is not None:
        for name, priors in sp.coverage().items():
            for p in priors:
                if hasattr(p, "pixel_sigma"):
                    s = np.asarray(p.pixel_sigma[name]).ravel()
                    width = f"{float(s[0]):g}" if s.size == 1 else str(s.tolist())
                    cover[name] = f"continuity, pixel_sigma {width} ({model.layout.spec(name).units or 'param. units'})"
                elif hasattr(p, "r_scale"):
                    cover[name] = (f"radial decay, r_scale {p.r_scale:g} model pix, off "
                                   f"{p.off_values[name]}")
                else:
                    cover[name] = type(p).__name__
    rows = []
    lay = model.layout
    for name in lay.names:
        spec = lay.spec(name)
        init = np.asarray(spec.init, float)
        derived = name in getattr(lay, "derived_names", ())
        if spec.free:
            value = _prior_text(spec.prior)
        elif derived:
            src = lay.derived_source(name)
            value = f"generated by {type(src).__name__}({', '.join(src.input_names())})"
        else:
            value = (f"{init.ravel()[0]:.6g}" if np.ptp(init) == 0 else
                     f"map {init.min():.4g} .. {init.max():.4g}")
        rows.append({"parameter": name, "units": spec.units or "",
                     "free": "derived" if derived else bool(spec.free),
                     "fixed value / prior": value,
                     "scope": "spatial" if spec.spatial else "shared",
                     "components": spec.n, "spatial prior": cover.get(name, "")})
    try:
        import pandas as pd
        return pd.DataFrame(rows).set_index("parameter")
    except ImportError:          # pragma: no cover
        return rows


def plot_sed_fit(wave_aa, filters, names, obs_flux, obs_sigma, spectrum_wave=None,
                 spectrum_q=None, phot_q=None, title=None, center_label="posterior median",
                 band_label="16–84%"):
    """SED panel with residuals: observed photometry (µJy), the model
    spectrum (``spectrum_q``: 16/50/84 rows, or one row for a point model)
    and model photometry (``phot_q`` likewise), bandpasses, and residuals
    ``(data - model) / sigma`` of the median (or point) photometry. A
    pointwise median spectrum is not the spectrum of one parameter vector;
    model photometry comes from each draw, not from the median spectrum."""
    plt = _plt()
    fig, (ax, axr, axb) = plt.subplots(3, 1, sharex=True, figsize=(7.5, 6.5),
                                        gridspec_kw={"height_ratios": [3, 1, 0.8],
                                                     "hspace": 0.06})
    w = np.asarray(wave_aa, float) / 1e4
    f = np.asarray(obs_flux, float) * MAGGIE_TO_UJY
    s = np.asarray(obs_sigma, float) * MAGGIE_TO_UJY
    if spectrum_q is not None:
        sw = np.asarray(spectrum_wave, float) / 1e4
        sq = np.atleast_2d(np.asarray(spectrum_q, float)) * MAGGIE_TO_UJY
        lo, hi = w.min() / 1.6, w.max() * 1.6
        sel = (sw >= lo) & (sw <= hi)
        if len(sq) == 3:
            ax.fill_between(sw[sel], sq[0][sel], sq[2][sel], color="C0", alpha=0.3, lw=0,
                            label=band_label)
            ax.plot(sw[sel], sq[1][sel], color="C0", lw=1, label=f"{center_label} spectrum")
        else:
            ax.plot(sw[sel], sq[0][sel], color="C0", lw=1, label=f"{center_label} spectrum")
    mid = None
    if phot_q is not None:
        pq = np.atleast_2d(np.asarray(phot_q, float)) * MAGGIE_TO_UJY
        mid = pq[1] if len(pq) == 3 else pq[0]
        if len(pq) == 3:
            ax.errorbar(w, mid, yerr=[mid - pq[0], pq[2] - mid], fmt="s", mfc="none",
                        color="C1", ms=6, label="model photometry (16/50/84)")
        else:
            ax.plot(w, mid, "s", mfc="none", color="C1", ms=6, label="model photometry")
    ax.errorbar(w, f, yerr=s, fmt="o", color="k", ms=4, capsize=2, label="observed")
    ax.set_xscale("log")
    _sed_yscale(ax, f, s)
    ax.set_ylabel(r"$F_\nu$ [µJy]")
    ax.legend(fontsize=7)
    if title:
        ax.set_title(title, fontsize=10)
    if mid is not None:
        r = (f - mid) / np.where(s > 0, s, np.nan)
        axr.axhline(0, color="k", lw=0.8)
        axr.plot(w, r, "o", color="k", ms=4)
        lim = max(3.0, float(np.nanmax(np.abs(r))) * 1.2 if np.any(np.isfinite(r)) else 3.0)
        axr.set_ylim(-lim, lim)
    axr.set_ylabel("(data−model)/σ", fontsize=8)
    _bandpass_strip(axb, filters, names)
    return fig


def _weighted_hist(x, w, bins, rng):
    h, e = np.histogram(x, bins=bins, range=rng, weights=w)
    return h, e


def plot_corner(X, labels, weights=None, ranges=None, prior_ranges=None, markers=None,
                title=None, max_points=20000, seed=0):
    """Weighted corner plot of a few physical quantities.

    Diagonal: weighted histograms with the median and 16–84% interval
    (titles); a note flags weight accumulating at a prior boundary
    (``prior_ranges``). Off-diagonal: weighted 2D histograms with 68% / 95%
    contours. ``markers``: ``{label: (k,) values or (m, k)}`` points drawn
    on every panel (e.g. selected starts)."""
    plt = _plt()
    X = np.asarray(X, float)
    n, k = X.shape
    w = normalize_weights(weights, n)
    if n > max_points:
        idx = np.random.default_rng(seed).choice(n, max_points, replace=False, p=w)
        X, w = X[idx], np.full(max_points, 1.0 / max_points)
    if ranges is None:
        q = weighted_quantile(X, [0.002, 0.998], w)
        ranges = [(q[0, j], q[1, j]) if q[1, j] > q[0, j] else (q[0, j] - 1, q[0, j] + 1)
                  for j in range(k)]
    fig, axes = plt.subplots(k, k, figsize=(2.2 * k + 0.6, 2.2 * k + 0.6), squeeze=False)
    notes = []
    for i in range(k):
        for j in range(k):
            ax = axes[i, j]
            if j > i:
                ax.set_visible(False)
                continue
            if i == j:
                h, e = _weighted_hist(X[:, i], w, 40, ranges[i])
                ax.stairs(h, e, color="k")
                q = weighted_quantile(X[:, i], [0.16, 0.5, 0.84], w)[:, ]
                for v in q:
                    ax.axvline(v, color="C0", ls="--", lw=0.8)
                ax.set_title(f"{q[1]:.3g} (+{q[2] - q[1]:.2g} / −{q[1] - q[0]:.2g})", fontsize=7)
                ax.set_yticks([])
                if prior_ranges is not None and prior_ranges[i] is not None:
                    a, b = prior_ranges[i]
                    span = (b - a) if np.isfinite(b - a) else np.inf
                    if np.isfinite(span):
                        edge = w[(X[:, i] < a + 0.01 * span) | (X[:, i] > b - 0.01 * span)].sum()
                        for v in (a, b):
                            ax.axvline(v, color="r", lw=0.8)
                        if edge > 0.05:
                            notes.append(f"{labels[i]}: {100 * edge:.0f}% of the weight within 1% "
                                         "of a prior bound")
            else:
                H, xe, ye = np.histogram2d(X[:, j], X[:, i], bins=30,
                                           range=[ranges[j], ranges[i]], weights=w)
                ax.imshow(H.T, origin="lower", extent=[xe[0], xe[-1], ye[0], ye[-1]],
                          aspect="auto", cmap="Greys")
                flat = np.sort(H.ravel())[::-1]
                cum = np.cumsum(flat) / max(flat.sum(), 1e-300)
                levels = sorted({flat[min(np.searchsorted(cum, p), len(flat) - 1)]
                                 for p in (0.95, 0.68)})
                if len(levels) == 2 and levels[0] < levels[1]:
                    ax.contour(0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1]), H.T,
                               levels=levels, colors="C0", linewidths=0.8)
                if markers:
                    for lab, pts in markers.items():
                        P = np.atleast_2d(pts)
                        ax.plot(P[:, j], P[:, i], "x", ms=5, label=lab)
            if i == k - 1:
                ax.set_xlabel(labels[j], fontsize=8)
            else:
                ax.set_xticklabels([])
            if j == 0 and i > 0:
                ax.set_ylabel(labels[i], fontsize=8)
            elif j > 0:
                ax.set_yticklabels([])
            ax.tick_params(labelsize=7)
    if markers and k > 1:
        axes[1, 0].legend(fontsize=6)
    if title or notes:
        fig.suptitle((title or "") + ("\n" + "; ".join(notes) if notes else ""), fontsize=9)
    fig.tight_layout()
    return fig


def plot_maps(maps, extent=None, title=None, ncols=4):
    """Parameter maps: ``maps`` is a list of ``(label, (n_y, n_x) array,
    cmap)`` (cmap may be None), drawn with physical-unit colour bars."""
    plt = _plt()
    n = len(maps)
    ncols = min(ncols, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.0 * ncols, 2.8 * nrows), squeeze=False)
    for k, (label, arr, cmap) in enumerate(maps):
        ax = axes.flat[k]
        a = np.asarray(arr, float)
        im = ax.imshow(a, origin="lower", extent=extent, cmap=_cmap(cmap or "viridis"),
                       interpolation="nearest")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        ax.set_title(label, fontsize=8)
        ax.tick_params(labelsize=7)
        if extent is not None:
            ax.set_xlabel("Δx [arcsec]", fontsize=7)
    for k in range(n, nrows * ncols):
        axes.flat[k].set_visible(False)
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig


def plot_image_mosaic(names, data, model, sigma, excluded, pixel_scales, offsets=None,
                      residual_range=5.0, fine=None, fine_scale=None, title=None,
                      correlated_noise=False):
    """Data / model / residual mosaic at each band's native pixel grid.

    Data and model share a colour scale per band; the residual row is
    ``(data - model) / sigma`` on ``[-residual_range, residual_range]``, with
    out-of-range pixels marked by dots and excluded pixels grey. With
    ``fine`` (one PSF-convolved model image per band on the model grid,
    ``fine_scale`` arcsec/pixel), a fourth row shows it; data, fine-grid and
    observed-grid model rows are then all in surface brightness (µJy /
    arcsec²) so that grids of different pixel areas share a scale. The
    residual is always computed on the observation grid.
    """
    plt = _plt()
    nb = len(names)
    offsets = offsets or [(0.0, 0.0)] * nb
    rows = 4 if fine is not None else 3
    ncols = min(nb, _MAX_COLS)
    figs = []
    for page in range(0, nb, ncols):
        sel = list(range(page, min(nb, page + ncols)))
        fig, axes = plt.subplots(rows, len(sel), figsize=(2.6 * len(sel), 2.5 * rows),
                                 squeeze=False)
        for c, b in enumerate(sel):
            s = pixel_scales[b]
            ext = _extent(np.shape(data[b]), s, offsets[b])
            unit_scale = MAGGIE_TO_UJY / (s * s if fine is not None else 1.0)
            unit = "µJy/arcsec²" if fine is not None else "µJy/pixel"
            d = _masked(np.asarray(data[b]) * unit_scale, excluded[b])
            m = _masked(np.asarray(model[b]) * unit_scale, excluded[b])
            lo, hi = _image_limits(np.concatenate([d.compressed(), m.compressed()]))
            norm = _asinh_norm(lo, hi)
            panels = [("data", d), ("model (observed grid)", m)]
            if fine is not None:
                fsc = MAGGIE_TO_UJY / (fine_scale * fine_scale)
                ext_f = _extent(np.shape(fine[b]), fine_scale)
                panels.insert(1, ("model, PSF-convolved (model grid)",
                                  np.asarray(fine[b]) * fsc))
            for r, (lab, img) in enumerate(panels):
                ax = axes[r, c]
                im = ax.imshow(img, origin="lower", extent=ext_f if "model grid" in lab else ext,
                               cmap=_cmap("magma"), norm=norm, interpolation="nearest")
                if c == len(sel) - 1:
                    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02, label=unit)
                ax.set_title(f"{names[b]}: {lab}" if r == 0 else lab, fontsize=7)
                ax.tick_params(labelsize=6)
            res = (np.asarray(data[b]) - np.asarray(model[b])) / np.where(
                np.asarray(sigma[b]) > 0, sigma[b], np.nan)
            ax = axes[rows - 1, c]
            rm = _masked(res, excluded[b])
            im = ax.imshow(np.clip(rm, -residual_range, residual_range), origin="lower",
                           extent=ext, cmap=_cmap("RdBu_r"), vmin=-residual_range,
                           vmax=residual_range, interpolation="nearest")
            out = np.abs(res) > residual_range
            out &= ~np.asarray(excluded[b], bool)
            if out.any():
                yy, xx = np.nonzero(out)
                ax.plot(ext[0] + (xx + 0.5) * s, ext[2] + (yy + 0.5) * s, ".", ms=2, color="k")
            if c == len(sel) - 1:
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02,
                             label="per-pixel residual [σ]" if correlated_noise
                             else "(data−model)/σ")
            good = ~np.asarray(excluded[b], bool)
            chi2 = float(np.nansum(res[good] ** 2)) / max(int(good.sum()), 1)
            ax.set_title(f"residual; χ²/pixel {chi2:.2f}", fontsize=7)
            ax.tick_params(labelsize=6)
        if title:
            fig.suptitle(title + f" (residuals clipped at ±{residual_range:g}σ; dots: beyond)",
                         fontsize=9)
        fig.tight_layout()
        figs.append(fig)
    return figs[0] if len(figs) == 1 else figs


def plot_traces(x, values, labels, chi2_per_pixel=None, failures=None, marks=None,
                xlabel="completed step", title=None, series=None):
    """Traces of physical quantities (one panel each) against step or time,
    with an optional χ²/pixel panel (total image χ² over the used pixels,
    not a reduced χ²; an array per step or ``(steps, values)`` for a
    subset), numerical-failure markers and vertical lines at adaptation
    changes. ``series``: optional labels of separate full-run repetitions
    (one colour each)."""
    plt = _plt()
    values = np.atleast_2d(np.asarray(values, float))
    k = values.shape[1]
    extra = chi2_per_pixel is not None
    fig, axes = plt.subplots(k + extra, 1, sharex=True, figsize=(8, 1.6 * (k + extra) + 0.6),
                             squeeze=False)
    x = np.asarray(x, float)
    groups = [(None, np.ones(len(x), bool))] if series is None else [
        (s, np.asarray(series) == s) for s in np.unique(series)]
    for j in range(k):
        ax = axes[j, 0]
        for lab, sel in groups:
            ax.plot(x[sel], values[sel, j], lw=0.7, label=lab)
        ax.set_ylabel(labels[j], fontsize=8)
        ax.tick_params(labelsize=7)
        if failures is not None and np.any(failures):
            f = np.asarray(failures, bool)
            ax.plot(x[f], values[f, j], "rx", ms=4, label="numerical failure")
    if extra:
        ax = axes[k, 0]
        if isinstance(chi2_per_pixel, tuple):          # evaluated at a subset of steps
            ax.plot(chi2_per_pixel[0], chi2_per_pixel[1], ".-", lw=0.7, ms=2, color="k")
        else:
            ax.plot(x, chi2_per_pixel, lw=0.7, color="k")
        ax.set_ylabel("χ²/pixel", fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in axes[:, 0]:
        for m in (marks or []):
            ax.axvline(m, color="0.6", lw=0.6, ls=":")
    axes[-1, 0].set_xlabel(xlabel)
    if series is not None or (failures is not None and np.any(failures)):
        axes[0, 0].legend(fontsize=7)
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig


def plot_pairs(X, labels, groups, title=None, group_names=None, max_points=5000, seed=0):
    """Pair plot of physical quantities coloured by candidate solution."""
    plt = _plt()
    X = np.asarray(X, float)
    groups = np.asarray(groups)
    if len(X) > max_points:
        idx = np.random.default_rng(seed).choice(len(X), max_points, replace=False)
        X, groups = X[idx], groups[idx]
    k = X.shape[1]
    fig, axes = plt.subplots(k, k, figsize=(2.1 * k + 0.6, 2.1 * k + 0.6), squeeze=False)
    ug = [g for g in np.unique(groups) if g >= 0] if groups.dtype.kind in "iu" else \
        list(np.unique(groups))
    for i in range(k):
        for j in range(k):
            ax = axes[i, j]
            if j > i:
                ax.set_visible(False)
                continue
            for c, g in enumerate(ug):
                sel = groups == g
                name = group_names.get(g, g) if group_names else g
                if i == j:
                    ax.hist(X[sel, i], bins=30, histtype="step", color=f"C{c}", density=True,
                            label=str(name))
                else:
                    ax.plot(X[sel, j], X[sel, i], ".", ms=1.5, color=f"C{c}", alpha=0.5)
            if i == k - 1:
                ax.set_xlabel(labels[j], fontsize=8)
            if j == 0 and i > 0:
                ax.set_ylabel(labels[i], fontsize=8)
            ax.tick_params(labelsize=7)
    axes[0, 0].legend(fontsize=7, title="candidate", title_fontsize=7)
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig


def plot_stability(window_centers, medians, errors, labels, probability=None, title=None):
    """Estimates of each quantity in consecutive eligible windows (and
    independent repetitions) with error bars; optional region probabilities
    against sampling time (``probability``: ``{"t", "p" (n_t, n_regions),
    "lo", "hi", "names"}``)."""
    plt = _plt()
    medians = np.atleast_2d(np.asarray(medians, float))
    errors = np.atleast_2d(np.asarray(errors, float))
    k = medians.shape[1]
    extra = probability is not None
    fig, axes = plt.subplots(k + extra, 1, sharex=False, figsize=(7, 1.5 * (k + extra) + 0.6),
                             squeeze=False)
    for j in range(k):
        ax = axes[j, 0]
        ax.errorbar(window_centers, medians[:, j], yerr=errors[:, j], fmt="o-", ms=3, lw=0.8)
        ax.set_ylabel(labels[j], fontsize=8)
        ax.tick_params(labelsize=7)
    axes[k - 1, 0].set_xlabel("eligible sampling window (time order)")
    if extra:
        ax = axes[k, 0]
        t = np.asarray(probability["t"], float)
        P = np.asarray(probability["p"], float)
        for r in range(P.shape[1]):
            ax.plot(t, P[:, r], "o-", ms=3, label=str(probability["names"][r]))
            if "lo" in probability:
                ax.fill_between(t, np.asarray(probability["lo"])[:, r],
                                np.asarray(probability["hi"])[:, r], alpha=0.2)
        ax.set_ylim(0, 1)
        ax.set_ylabel("region probability", fontsize=8)
        ax.set_xlabel("fraction of the production window used")
        ax.legend(fontsize=7)
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig
