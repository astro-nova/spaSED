"""Geometry utilities for aligned, pixel-integrated images.

Pixel values are integrated fluxes.  Grids are axis aligned and described by
their pixel-centre midpoint, pixel spacing, and number of pixels.  Keeping the
midpoint explicit avoids the half-pixel ambiguity of shape-only resizing.
"""

import warnings

import numpy as np


def centered_edges(n, pixel_scale, center=0.0):
    """Return the ``n + 1`` edges of a grid centred on ``center``."""
    n = int(n)
    pixel_scale = float(pixel_scale)
    if n < 1 or not np.isfinite(pixel_scale) or pixel_scale <= 0:
        raise ValueError("n and pixel_scale must be positive")
    return center + (np.arange(n + 1, dtype=float) - 0.5 * n) * pixel_scale


def overlap_matrix_1d(n_in, n_out, input_scale=1.0, output_scale=None,
                      input_center=0.0, output_center=0.0):
    """Map integrated flux between two aligned physical pixel grids.

    Each coefficient is the physical overlap divided by the input pixel
    width.  A column therefore sums to one when the output footprint contains
    that input pixel, giving exact flux conservation.
    """
    n_in, n_out = int(n_in), int(n_out)
    if n_in < 1 or n_out < 1:
        raise ValueError("grid sizes must be positive integers")
    if output_scale is None:
        # Backwards-compatible shape-only contract: identical footprints.
        output_scale = float(input_scale) * int(n_in) / int(n_out)
    in_edges = centered_edges(n_in, input_scale, input_center)
    out_edges = centered_edges(n_out, output_scale, output_center)
    lo = np.maximum(out_edges[:-1, None], in_edges[None, :-1])
    hi = np.minimum(out_edges[1:, None], in_edges[None, 1:])
    return np.maximum(hi - lo, 0.0) / float(input_scale)



def pixel_center(index, n, pixel_scale, center=0.0):
    """Physical coordinate of the centre of pixel ``index`` on a centred grid."""
    edges = centered_edges(n, pixel_scale, center)
    return 0.5 * (edges[index] + edges[index + 1])


def observation_to_model_pixel(position, observation, pixel_grid):
    """Map a ``(y, x)`` pixel position on an observed image to the model grid.

    Both positions are fractional 0-based pixel indices with pixel centres
    at integers. Uses the observation's ``pixel_scale`` and
    ``spatial_offset`` and the grid's ``pixel_scale``, exactly as the
    forward model aligns the two grids. Useful for placing a
    :class:`~prospect.models.spatial_priors.RadialAGNPrior` centre on a peak
    measured in an observed image.
    """
    shape = np.shape(observation.flux)
    offset = getattr(observation, "spatial_offset", (0.0, 0.0))
    out = []
    for k, n_model in enumerate(pixel_grid.shape):
        # Physical position relative to the model grid midpoint.
        rel = (offset[k]
               + (float(position[k]) - 0.5 * (shape[k] - 1))
               * observation.pixel_scale)
        out.append(rel / pixel_grid.pixel_scale + 0.5 * (n_model - 1))
    return tuple(out)


def circular_aperture_weights(shape, pixel_scale, grid_center, position,
                              radius, oversample=16):
    """Fraction of each pixel's area inside a circular aperture.

    Parameters
    ----------
    shape : (int, int)
        ``(n_y, n_x)`` of the grid.
    pixel_scale : float
        Pixel size, in the same angular units as ``position`` and ``radius``.
    grid_center : (float, float)
        Physical ``(y, x)`` midpoint of the grid.
    position : (float, float)
        Physical ``(y, x)`` centre of the aperture.
    radius : float
        Aperture radius.
    oversample : int, optional
        Sub-pixel samples per axis used to estimate partial coverage.

    Returns
    -------
    weights : ndarray of shape ``shape``
        Values in ``[0, 1]``; the aperture sum of an integrated-flux image is
        ``(weights * image).sum()``.
    """
    radius = float(radius)
    oversample = int(oversample)
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("radius must be finite and positive")
    if oversample < 1:
        raise ValueError("oversample must be a positive integer")
    weights = np.zeros(tuple(shape), dtype=float)
    sub = (np.arange(oversample) + 0.5) / oversample
    ranges = []
    samples = []
    for n, c, p in zip(shape, grid_center, position):
        edges = centered_edges(n, pixel_scale, c)
        # Only pixels overlapping the aperture's bounding box.
        lo = max(int(np.searchsorted(edges, p - radius, side="right")) - 1, 0)
        hi = min(int(np.searchsorted(edges, p + radius, side="left")), n)
        if hi <= lo:
            return weights
        ranges.append(slice(lo, hi))
        samples.append((edges[lo:hi, None] + sub[None, :] * pixel_scale
                        ).ravel() - p)
    dy, dx = samples
    inside = (dy[:, None] ** 2 + dx[None, :] ** 2) <= radius ** 2
    ny, nx = ranges[0].stop - ranges[0].start, ranges[1].stop - ranges[1].start
    weights[ranges[0], ranges[1]] = inside.reshape(
        ny, oversample, nx, oversample).mean(axis=(1, 3))
    return weights

def covering_size(n_in, input_scale, output_scale, odd=False):
    """Smallest output size whose centred footprint covers the input."""
    if (int(n_in) < 1 or not np.isfinite(input_scale)
            or not np.isfinite(output_scale)
            or input_scale <= 0 or output_scale <= 0):
        raise ValueError("size and pixel scales must be positive")
    width = int(n_in) * float(input_scale)
    n_out = max(1, int(np.ceil(width / float(output_scale) - 1e-12)))
    if odd and n_out % 2 == 0:
        n_out += 1
    return n_out


def resample_flux(image, input_scale, output_scale, output_shape=None,
                  input_center=(0.0, 0.0), output_center=None):
    """Area-resample a 2D integrated-flux image on centred aligned grids."""
    image = np.asarray(image)
    if image.ndim != 2:
        raise ValueError("image must be a 2D array")
    if input_scale <= 0 or output_scale <= 0:
        raise ValueError("pixel scales must be positive")
    if output_center is None:
        output_center = input_center
    if output_shape is None:
        output_shape = tuple(
            covering_size(n, input_scale, output_scale) for n in image.shape)
    wy = overlap_matrix_1d(image.shape[0], output_shape[0], input_scale,
                           output_scale, input_center[0], output_center[0])
    wx = overlap_matrix_1d(image.shape[1], output_shape[1], input_scale,
                           output_scale, input_center[1], output_center[1])
    return wy @ image @ wx.T


def resample_psf(psf, input_scale, output_scale, normalize=True):
    """Resample a centred PSF at a fixed spacing onto odd-sized support.

    The output support is padded to contain the full input footprint rather
    than stretching that footprint to an independently rounded size.  Unlike
    science-image rebinning, a PSF is a sampled kernel: it is interpolated at
    physical output pixel centres.  This preserves its width when an even
    input kernel is moved to odd support.
    """
    psf = np.asarray(psf)
    if psf.ndim != 2:
        raise ValueError("psf must be a 2D array")
    if not np.all(np.isfinite(psf)) or psf.sum() <= 0:
        raise ValueError("PSF must be finite with a positive sum")
    if np.any(psf < 0):
        raise ValueError("PSF must be non-negative")
    if input_scale <= 0 or output_scale <= 0:
        raise ValueError("pixel scales must be positive")
    shape = tuple(covering_size(n, input_scale, output_scale, odd=True)
                  for n in psf.shape)
    input_sum = float(psf.sum())
    # Moving an even sampled kernel to pixel-centred odd support requires a
    # half-pixel phase interpolation.  That operation is poorly determined
    # when the response is narrower than a pixel, regardless of interpolant.
    undersampled_axes = []
    for axis, n in enumerate(psf.shape):
        if n % 2 == 0:
            coords = np.arange(n, dtype=float) - (n - 1) / 2
            marginal = psf.sum(axis=1 - axis)
            centroid = float(marginal @ coords / input_sum)
            rms = float(np.sqrt(marginal @ (coords - centroid) ** 2
                                / input_sum))
            if rms < 1.0:
                axis_name = "y" if axis == 0 else "x"
                undersampled_axes.append(f"{axis_name}={rms:.3g}")
    if undersampled_axes:
        warnings.warn(
            "Even PSF support requires half-pixel interpolation, but its RMS "
            f"width is under one input pixel ({', '.join(undersampled_axes)}). "
            "Supply a more highly supersampled PSF to avoid interpolation-"
            "dependent broadening or collapse.",
            UserWarning, stacklevel=2)
    from scipy.ndimage import map_coordinates
    y = ((np.arange(shape[0]) - (shape[0] - 1) / 2) * output_scale
         / input_scale + (psf.shape[0] - 1) / 2)
    x = ((np.arange(shape[1]) - (shape[1] - 1) / 2) * output_scale
         / input_scale + (psf.shape[1] - 1) / 2)
    yy, xx = np.meshgrid(y, x, indexing="ij")
    result = map_coordinates(psf.astype(float), (yy, xx), order=3,
                             mode="constant", cval=0.0, prefilter=True)
    # Cubic interpolation can ring slightly below zero near a compact PSF's
    # boundary.  A PSF is a non-negative response by definition.
    result = np.maximum(result, 0.0)
    result_sum = result.sum()
    if not np.isfinite(result_sum) or result_sum <= 0:
        raise ValueError("Interpolated PSF has no finite positive response")
    # Interpolation samples a surface brightness kernel; restore the original
    # discrete kernel sum so normalize=False remains flux preserving.
    result = result * (input_sum / result_sum)
    if normalize:
        result = result / input_sum
    return result
