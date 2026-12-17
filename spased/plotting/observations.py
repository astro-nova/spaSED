"""Figures of the observations: images in AB magnitude and S/N per band, and the PSFs."""

import matplotlib.pyplot as plt
import numpy as np

from ._common import _band_items, _extent, _psf_ellipse

__all__ = ["plot_observations", "plot_psfs"]


def plot_observations(obs, subplot_size=2, vmin_mags=24.1, vmax_mags=30.9, vmin_snr=0, vmax_snr=99):
    """AB magnitude per pixel (top) and S/N per pixel (bottom) of every band of an ObservationSet ``obs``, with
    the PSF FWHM ellipse, total magnitude, pixel scale and, when ``obs.zred`` is set, kpc/pixel."""

    n_bands = len(obs.bands)

    fig, axs = plt.subplots(2, n_bands, figsize=(n_bands*subplot_size*1.05, 2*subplot_size), squeeze=False)
    plt.subplots_adjust(wspace=0, hspace=0, left=0, right=0.95, top=1, bottom=0)

    for i, band in enumerate(obs.bands):

        im1 = axs[0,i].imshow(-2.5*np.log10(np.abs(band['flux'])), cmap='inferno_r', vmin=vmin_mags, vmax=vmax_mags)
        im2 = axs[1,i].imshow(band['flux']/band['uncertainty'], cmap='gray_r', vmin=vmin_snr, vmax=vmax_snr)

        if i == n_bands-1:
            cax1 = fig.add_axes([0.95, 0.5, 0.007, 0.5])
            cbar1 = fig.colorbar(im1, cax=cax1)
            cax2 = fig.add_axes([0.95, 0, 0.007, 0.5])
            cbar2 = fig.colorbar(im2, cax=cax2)
            cbar1.set_label('AB mag', labelpad=7)
            cbar2.set_label('SNR', labelpad=7)

        # Plot PSF properties
        _psf_ellipse(axs[1,i], band['psf_shape'], band['pixel_scale'], (0.1, 0.1),  color='k', lw=1, fill=None)

        # Print some properties
        mag = -2.5*np.log10(np.sum(band['flux']))
        axs[1,i].text(0.03, 0.87, f'{mag:0.1f} mag',
                      transform=axs[1,i].transAxes, color='k', size=12, ha='left', va='top')
        axs[1,i].text(0.03, 0.96, f'{band["name"].replace("_"," ")}',
                      transform=axs[1,i].transAxes, color='k', size=12, ha='left', va='top')
        axs[1,i].text(0.97, 0.01, f'{band["pixel_scale"]:0.2f} arcsec/px',
                      transform=axs[1,i].transAxes, color='k', size=12, ha='right', va='bottom')
        if obs.zred is not None:
            from ..utils.cosmology import COSMOLOGY
            kpc_arcsec = 1/COSMOLOGY.arcsec_per_kpc_proper(obs.zred).value
            axs[1,i].text(0.97, 0.11, f'{kpc_arcsec*band["pixel_scale"]:0.2f} kpc/px',
                          transform=axs[1,i].transAxes, color='k', size=12, ha='right', va='bottom')
    for ax in axs.flatten():
        ax.axis('off')
    return axs


def plot_psfs(source, filters=None):
    """Each band's PSF (log scale, normalized) with its measured FWHM."""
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
