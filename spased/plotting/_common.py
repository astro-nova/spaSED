"""Shared helpers of the figures: display, extents, masked images, colour maps, PSF ellipses.

Conventions of every figure: flux density in microJansky, positions in arcsec relative to the common centre,
physical parameter labels with units; masked pixels are drawn in grey, never as zero flux.
"""

import matplotlib
import numpy as np

__all__ = ["show"]

_MASK_RGBA = (0.6, 0.6, 0.6, 1.0)
_MAX_COLS = 6


def show(obj):
    """Display a table or figure in Jupyter (print outside it)."""
    try:
        from IPython.display import display
        display(obj)
    except ImportError:          # pragma: no cover
        print(obj)


def _band_items(source):
    """Per band: name, flux, sigma (maggies; ``sigma_noise`` before the error floor,
    ``sigma_fit`` the one the fit uses), excluded mask, psf, psf scale, pixel scale,
    offset, filter."""
    items = []
    if hasattr(source, "bands"):
        for b in source.bands:
            noise = np.asarray(b["uncertainty"], float)
            fit = (np.hypot(noise, b["error_floor"] * np.abs(b["flux"])) if b["error_floor"]
                   else noise)
            items.append({"name": b["name"], "flux": b["flux"], "sigma": b["uncertainty"],
                          "sigma_noise": noise, "sigma_fit": fit,
                          "excluded": source.mask(b["name"]), "psf": b["psf"],
                          "psf_scale": b["pixel_scale"] / b["psf_supersampling"],
                          "psf_shape": b["psf_shape"], "pixel_scale": b["pixel_scale"],
                          "offset": b["spatial_offset"], "filter": b["filter"]})
    else:
        from ..observation.observation_set import _psf_moments
        for o in source:
            items.append({"name": getattr(o, "name", o.filter_name), "flux": np.asarray(o.flux),
                          "sigma": np.asarray(o.uncertainty),
                          "sigma_noise": np.asarray(getattr(o, "uncertainty_input",
                                                            o.uncertainty)),
                          "sigma_fit": np.asarray(o.uncertainty),
                          "excluded": np.asarray(o.mask),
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
