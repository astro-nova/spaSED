"""Figures on the model grid and the observed pixels: parameter maps, and data / model / residual images."""

import matplotlib.pyplot as plt
import numpy as np

from ._common import _band_items, _cmap, _masked, _psf_ellipse

__all__ = ["plot_maps", "plot_model_images"]


def plot_maps(maps, extent=None, title=None, ncols=4):
    """Parameter maps: ``maps`` is a list of ``(label, (n_y, n_x) array,
    cmap)`` (cmap may be None), drawn with physical-unit colour bars."""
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


def plot_model_images(obs, preds, preds_fine, bands=None, subplot_size=1.5, vmin_mags=24.1,
                      vmax_mags=30.9, residual_range=5.0, cmap="inferno_r", zred=None,
                      seed=None, title=None):
    """Data, intrinsic model, observed model and residuals of every band, one column each.

    Rows, in AB magnitude per pixel on a shared scale: the data; the median
    intrinsic model on the model grid (before the PSF); the median model on
    the band's observed pixels plus one draw of the observational noise
    (``seed``). The last row is ``chi = (data - median model) / sigma`` on
    ``[-residual_range, residual_range]``, with ``sigma`` the uncertainty the
    fit used (error floor included) and the spread of the predicted images
    over the draws added in quadrature; pixels beyond the range are marked
    with dots, and the mean and standard deviation of ``chi`` over the used
    pixels are printed. The noise draw uses the uncertainty before the error
    floor (the floor is a model systematic, not noise). Masked pixels are grey.

    Parameters
    ----------
    obs : ObservationSet or list of ImageObservation
        The observations, in the order of ``preds``.
    preds : list of arrays
        Per band, the predicted images on its observed pixels (maggies) at
        equally weighted draws, ``(n_draws, n_y, n_x)``; one ``(n_y, n_x)``
        image is one draw.
    preds_fine : list of arrays
        Per band, the intrinsic images on the model grid (no PSF), maggies per
        model pixel, the same shapes on the model grid.
    bands : list of str, optional
        Band or filter names to show (default: all).
    zred : float, optional
        Redshift for the kpc/pixel label (default ``obs.zred`` when set).
    """
    items = _band_items(obs)
    if not (len(preds) == len(preds_fine) == len(items)):
        raise ValueError(f"{len(items)} bands but {len(preds)} predictions and "
                         f"{len(preds_fine)} intrinsic predictions")
    sel = [k for k, it in enumerate(items)
           if bands is None or it["name"] in bands or it["filter"].name in bands]
    if not sel:
        raise ValueError(f"none of {bands} among the bands {[it['name'] for it in items]}")
    zred = getattr(obs, "zred", None) if zred is None else zred
    rng = np.random.default_rng(seed)

    def mags(img, excluded=None):
        m = -2.5 * np.log10(np.abs(np.asarray(img, float)))
        return m if excluded is None else _masked(m, excluded)

    n = len(sel)
    fig, axs = plt.subplots(4, n, figsize=(n * subplot_size * 1.05, 4 * subplot_size),
                            squeeze=False)
    fig.subplots_adjust(wspace=0, hspace=0, left=0, right=0.95, top=1, bottom=0)
    mag_cmap, chi_cmap = _cmap(cmap), _cmap("bwr")
    for c, k in enumerate(sel):
        it = items[k]
        excluded = np.asarray(it["excluded"], bool)
        good = ~excluded
        P = np.asarray(preds[k], float)
        P = P[None] if P.ndim == 2 else P
        F = np.asarray(preds_fine[k], float)
        F = F[None] if F.ndim == 2 else F
        if P.shape[1:] != np.shape(it["flux"]):
            raise ValueError(f"band {it['name']!r}: predictions {P.shape[1:]} do not match "
                             f"the image {np.shape(it['flux'])}")
        pred_med, pred_std = np.median(P, axis=0), np.std(P, axis=0)
        pred_obs = pred_med + rng.normal(size=pred_med.shape) * it["sigma_noise"]

        sigma = np.hypot(it["sigma_fit"], pred_std)
        with np.errstate(divide="ignore", invalid="ignore"):
            chi = np.where(good & (sigma > 0), (it["flux"] - pred_med) / sigma, np.nan)

        im_mag = axs[0, c].imshow(mags(it["flux"], excluded), cmap=mag_cmap, vmin=vmin_mags,
                                  vmax=vmax_mags, interpolation="nearest")
        axs[1, c].imshow(mags(np.median(F, axis=0)), cmap=mag_cmap, vmin=vmin_mags,
                         vmax=vmax_mags, interpolation="nearest")
        axs[2, c].imshow(mags(pred_obs, excluded), cmap=mag_cmap, vmin=vmin_mags,
                         vmax=vmax_mags, interpolation="nearest")
        im_chi = axs[3, c].imshow(np.ma.masked_invalid(np.clip(chi, -residual_range,
                                                               residual_range)),
                                  cmap=chi_cmap, vmin=-residual_range, vmax=residual_range,
                                  interpolation="nearest")
        yy, xx = np.nonzero(np.abs(np.nan_to_num(chi)) > residual_range)
        if yy.size:
            axs[3, c].plot(xx, yy, ".", ms=2, color="k")

        _psf_ellipse(axs[0, c], it["psf_shape"], it["pixel_scale"], (0.1, 0.1),
                     color="w", lw=1, fill=None)
        axs[0, c].text(0.5, 1.02, it["name"], transform=axs[0, c].transAxes,
                       color="k", size=12, ha="center", va="bottom")
        used = chi[np.isfinite(chi)]
        if used.size:
            axs[3, c].text(0.03, 0.95, fr"$\langle \chi \rangle$={used.mean():0.2f}"
                           fr"$\pm${used.std():0.2f}", transform=axs[3, c].transAxes,
                           color="k", size=12, ha="left", va="top")
        axs[3, c].text(0.03, -0.03, f'{it["pixel_scale"]:0.2f} arcsec/px',
                       transform=axs[3, c].transAxes, color="k", size=12, ha="left", va="top")
        if zred is not None:
            from ..utils.cosmology import COSMOLOGY
            kpc_arcsec = 1 / COSMOLOGY.arcsec_per_kpc_proper(zred).value
            axs[3, c].text(0.03, -0.13, f'{kpc_arcsec * it["pixel_scale"]:0.2f} kpc/px',
                           transform=axs[3, c].transAxes, color="k", size=12,
                           ha="left", va="top")

    cbar_mag = fig.colorbar(im_mag, cax=fig.add_axes([0.95, 0.25, 0.007, 0.75]))
    cbar_chi = fig.colorbar(im_chi, cax=fig.add_axes([0.95, 0, 0.007, 0.25]))
    cbar_mag.set_label("AB mag", labelpad=7)
    cbar_chi.set_label(r"$\chi$", labelpad=7)
    for ax in axs.flat:
        ax.axis("off")
    for r, label in enumerate(["Data", "Model\n[intrinsic]", "Model\n[observed]", r"$\chi$"]):
        axs[r, 0].text(-0.04, 0.5, label, rotation=90, ha="right", va="center",
                       transform=axs[r, 0].transAxes)
    if title:
        fig.suptitle(title, y=1 + 0.35 / (4 * subplot_size), va="bottom", fontsize=10)
    return fig
