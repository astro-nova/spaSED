"""Native-scale observations from images that were resampled onto a finer common grid.

Moved from the cell ``scripts/cells/setup_native_obs.py`` (2026-11-18). Input: full thumbnails of
every band, all on one fine grid (the same resampled images the fit cutout comes from), plus one
``(slice_y, slice_x)`` defining the cutout. For each band with a native pixel scale, the native-grid
phase and the sigma factor are measured from the noise of the whole thumbnail and applied to the
cutout (:func:`build_obs_list`). They replace the AGN host's hand-entered values from R0b (phase:
4 x 4 scan on the cutout) and M3 (sigma factor from residuals against a posterior-mean model).
Only the native pixel scales are inputs (instrument properties). The thumbnail needs plenty of sky:
the reported quadrant spread of f shows the actual scatter.

Definitions (fine = the resampled 0.1" grid, native = the band's original pixel grid):
- grid phase psi (per axis, in native pixels): native pixel edges lie at (psi + k) * s_native from
  the lower edge of fine pixel 0 of the image it was measured on. Criterion (R0's): the phase whose
  native area sums have the least correlated neighbouring noise, i.e. minimum lag-1 correlation of
  the standardized native sums along that axis (robust Gnanadesikan-Kettenring correlation, median
  absolute deviations of sums and differences). Search: one candidate per fine pixel, then Brent's
  bounded minimization within +-1 fine pixel of the best candidate.
- sigma factor sqrt(f): f = sum over all lags l of Cov(z_i, z_{i+l}), z = native sum / sqrt(summed
  variance map), on sky pixels. f * sigma_map^2 is the per-pixel variance that gives an
  independent-pixel likelihood the right information for signals smoother than the noise
  correlation (M3's f = v * A). Covariances: robust Gnanadesikan-Kettenring. The lag window R is
  Sokal's automatic window (smallest R with R >= c * sqrt(A(R)), A = f / v the correlation area),
  the 2D form of the rule emcee uses for integrated autocorrelation times.
- sky pixels: the stated mask, minus sources removed by iterative clipping at CLIP_SIGMA robust
  standard deviations around the median (first on the fine grid; native pixels touching a clipped
  fine pixel are excluded; then again on the native sums).

Defaults that are conventions, not measured (to be confirmed by the user):
  CLIP_SIGMA = 3: the background clipping level of SExtractor (Bertin & Arnouts 1996) and the
                  default of astropy.stats.sigma_clip.
  SOKAL_C = 5:    the window constant of emcee's integrated_time (Sokal 1989 windowing).

Only native pixels fully inside the cutout and free of masked fine pixels are kept (R0b kept edge
pixels with >= 5% coverage; f is measured on full native pixels, so partial ones would carry a
different noise factor).
"""
import os

import numpy as np
from scipy.optimize import minimize_scalar

from spased.models.image_geometry import covering_size
from spased.observation.image_observation import ImageObservation

__all__ = ["NATIVE_SCALE", "CLIP_SIGMA", "SOKAL_C", "estimate_native_noise", "to_native",
           "build_obs_list", "phase_from_centre_shift"]

# native pixel scale ["] by filter-name key (instrument properties: DECam 0.2637", Euclid NISP 0.3");
# a filter matches the first key contained in its name
NATIVE_SCALE = {
    "DECAM_g": 0.2637, "DECAM_r": 0.2637, "DECAM_i": 0.2637, "DECAM_z": 0.2637,
    "EUCLID_Y": 0.3, "EUCLID_J": 0.3, "EUCLID_H": 0.3,
}
CLIP_SIGMA = 3.0
SOKAL_C = 5.0
_MAD_TO_SIGMA = 1.482602218505602        # 1 / Phi^-1(3/4): MAD -> standard deviation for a Gaussian


# ---------------------------------------------------------------- robust statistics

def _robust_var(x):
    """Gaussian-consistent variance from the median absolute deviation."""
    x = np.asarray(x, float).ravel()
    if x.size == 0:
        return np.nan
    return (_MAD_TO_SIGMA * np.median(np.abs(x - np.median(x)))) ** 2


def _gk_cov(a, b):
    """Gnanadesikan-Kettenring robust covariance: (S^2(a+b) - S^2(a-b)) / 4."""
    return 0.25 * (_robust_var(a + b) - _robust_var(a - b))


def _clip(z, bad, k):
    """Iterative k-sigma clipping (median / MAD) to convergence; returns the kept (sky) pixels."""
    sky = ~bad
    zf = np.where(bad, 0.0, z)
    for _ in range(1000):                     # safety cap only; converges in a few passes
        m, s = np.median(zf[sky]), np.sqrt(_robust_var(zf[sky]))
        new = ~bad & (np.abs(zf - m) <= k * s)
        if np.array_equal(new, sky):
            return sky
        sky = new
    raise RuntimeError("source clipping did not converge")


# ---------------------------------------------------------------- exact area sums on a native grid

def _native_edges(n, ratio, phase):
    """Edges (in fine pixels from the lower edge of fine pixel 0) of the native bins fully inside
    [0, n]; native edges at (phase + k) * ratio, ratio = s_native / s_fine."""
    k0 = int(np.ceil(-phase - 1e-9))
    k1 = int(np.floor(n / ratio - phase + 1e-9))
    if k1 - k0 < 1:
        raise ValueError("image smaller than one native pixel")
    return np.clip((phase + np.arange(k0, k1 + 1)) * ratio, 0.0, n)


def _bin_sum(a, edges, axis):
    """Area sums between edges along one axis (flux uniform within a fine pixel), as resample_flux."""
    a = np.moveaxis(np.asarray(a, float), axis, 0)
    cs = np.concatenate([np.zeros((1,) + a.shape[1:]), np.cumsum(a, axis=0)], axis=0)
    i = np.minimum(np.floor(edges).astype(int), a.shape[0] - 1)
    w = (edges - i).reshape((-1,) + (1,) * (a.ndim - 1))
    c = cs[i] + w * a[i]
    return np.moveaxis(np.diff(c, axis=0), 0, axis)


def _bin_touched(bad, edges, axis):
    """True for native bins that touch (even partly) a flagged fine pixel along one axis."""
    b = np.moveaxis(np.asarray(bad, bool).astype(np.int64), axis, 0)
    cs = np.concatenate([np.zeros((1,) + b.shape[1:], np.int64), np.cumsum(b, axis=0)], axis=0)
    lo = np.floor(edges[:-1]).astype(int)
    hi = np.minimum(np.ceil(edges[1:]).astype(int), b.shape[0])
    return np.moveaxis((cs[hi] - cs[lo]) > 0, 0, axis)


def _native_maps(sci, var, bad, ratio, phase):
    """Native sums of flux and variance, and the bins touching a flagged pixel, at phase (y, x)."""
    ey = _native_edges(sci.shape[0], ratio, phase[0])
    ex = _native_edges(sci.shape[1], ratio, phase[1])
    d = _bin_sum(_bin_sum(sci, ey, 0), ex, 1)
    v = _bin_sum(_bin_sum(var, ey, 0), ex, 1)
    t = _bin_touched(_bin_touched(bad, ey, 0), ex, 1)
    return d, v, t, ey, ex


def _standardize(d, v, t):
    return np.where(t, 0.0, d / np.sqrt(np.where(t | (v <= 0), 1.0, v))), t | (v <= 0)


# ---------------------------------------------------------------- phase and noise factor

def _lag1_corr(sci, var, bad, ratio, phase, axis):
    """Robust correlation of neighbouring native sums along `axis` (the other axis stays fine)."""
    e = _native_edges(sci.shape[axis], ratio, phase)
    z, out = _standardize(_bin_sum(sci, e, axis), _bin_sum(var, e, axis), _bin_touched(bad, e, axis))
    z, ok = np.moveaxis(z, axis, 0), ~np.moveaxis(out, axis, 0)
    pair = ok[1:] & ok[:-1]
    a, b = z[1:][pair], z[:-1][pair]
    sp, sm = _robust_var(a + b), _robust_var(a - b)
    return (sp - sm) / (sp + sm)


def _find_phase(sci, var, bad, ratio, axis):
    step = 1.0 / ratio                                    # one fine pixel, in native pixels
    grid = np.arange(0.0, 1.0, step)
    crit = lambda p: _lag1_corr(sci, var, bad, ratio, p % 1.0, axis)
    scan = np.array([crit(p) for p in grid])
    p0 = grid[int(np.argmin(scan))]
    res = minimize_scalar(crit, bounds=(p0 - step, p0 + step), method="bounded")
    return float(res.x % 1.0), float(res.fun), grid, scan


def _shell_cov(z, sky, r):
    """2 x sum of the robust covariances over the half-plane lags with max(|ly|, |lx|) == r."""
    ny, nx = z.shape
    total = 0.0
    for ly in range(0, r + 1):
        for lx in range(-r, r + 1):
            if max(ly, abs(lx)) != r or (ly == 0 and lx <= 0):
                continue
            y0, y1 = 0, ny - ly
            x0, x1 = max(0, -lx), nx - max(0, lx)
            a, sa = z[y0:y1, x0:x1], sky[y0:y1, x0:x1]
            b, sb = z[y0 + ly:y1 + ly, x0 + lx:x1 + lx], sky[y0 + ly:y1 + ly, x0 + lx:x1 + lx]
            pair = sa & sb
            total += 2.0 * _gk_cov(a[pair], b[pair])
    return total


def _noise_factor(z, sky, c=SOKAL_C):
    """f = sum of all lag covariances, with Sokal's automatic window."""
    v = _robust_var(z[sky])
    f, r = v, 0
    while True:
        r += 1
        if 2 * r >= min(z.shape):
            raise ValueError(f"noise window reached the image size (R = {r}); pass a larger image")
        f += _shell_cov(z, sky, r)
        if r >= c * np.sqrt(max(f / v, 0.0)):
            return f, v, r


def _f_fixed_window(z, sky, r):
    return _robust_var(z[sky]) + sum(_shell_cov(z, sky, q) for q in range(1, r + 1))


def estimate_native_noise(sci, unc, bad, pxscale, native_scale,
                          clip_sigma=CLIP_SIGMA, sokal_c=SOKAL_C):
    """Native-grid phase (y, x) and noise factor f of one resampled band, measured on its noise.

    sci, unc : fine-grid flux and 1-sigma maps (any consistent unit; no error floor in unc)
    bad      : True = bad pixel (user convention)
    The phase refers to the lower edge of fine pixel 0 of this image.
    """
    sci, unc = np.asarray(sci, float), np.asarray(unc, float)
    bad = (np.asarray(bad, bool) if bad is not None else np.zeros(sci.shape, bool))
    bad = bad | ~np.isfinite(sci) | ~np.isfinite(unc) | (unc <= 0)
    ratio = float(native_scale) / float(pxscale)
    zf = np.where(bad, 0.0, sci / np.where(bad, 1.0, unc))
    src = ~_clip(zf, bad, clip_sigma)                      # bad pixels and fine-grid sources
    s0, v0 = np.where(bad, 0.0, sci), np.where(bad, 0.0, unc ** 2)
    phase, corr = [], []
    for axis in (0, 1):
        p, rho, _, _ = _find_phase(s0, v0, src, ratio, axis)
        phase.append(p)
        corr.append(rho)
    d, v, t, _, _ = _native_maps(s0, v0, src, ratio, phase)
    z, out = _standardize(d, v, t)
    sky = _clip(z, out, clip_sigma)
    f, var1, r = _noise_factor(z, sky, sokal_c)
    hy, hx = z.shape[0] // 2, z.shape[1] // 2
    quads = [_f_fixed_window(z[a:b, c_:d_], sky[a:b, c_:d_], r)
             for a, b in ((0, hy), (hy, None)) for c_, d_ in ((0, hx), (hx, None))]
    return dict(phase=tuple(phase), lag1_corr=tuple(corr), f=float(f), sigma_factor=float(np.sqrt(f)),
                v=float(var1), area=float(f / var1), window=int(r), n_sky=int(sky.sum()),
                f_quadrants=tuple(float(q) for q in quads), ratio=ratio)


# ---------------------------------------------------------------- old phase convention

def phase_from_centre_shift(shift, shape, pxscale, native_scale):
    """Convert a phase in the old cell's convention (native-grid centre shifted by ``shift`` native
    pixels from the cutout centre, on a ``covering_size + 1`` grid; R0b's hand-entered values, in git
    history of ``scripts/cells/setup_native_obs.py``) to this module's (native edges at
    ``(psi + k) * s_native`` from the cutout's lower edge)."""
    out = []
    for a in (0, 1):
        n_out = covering_size(shape[a], pxscale, native_scale) + 1
        out.append((shift[a] + 0.5 * shape[a] * pxscale / native_scale - 0.5 * n_out) % 1.0)
    return tuple(out)


# ---------------------------------------------------------------- native observation

def to_native(band, filter_name, pxscale, model_pixel_scale, native_scale, phase, sigma_factor,
              error_floor, spatial_offset=(0.0, 0.0)):
    """Area-sum one cutout band onto its native grid (phase in the cutout's frame)."""
    sci, unc = np.asarray(band['sci'], float), np.asarray(band['unc'], float)
    bad = np.asarray(band['mask'], bool) | ~np.isfinite(sci) | ~np.isfinite(unc) | (unc <= 0)
    ratio = float(native_scale) / float(pxscale)
    d, v, t, ey, ex = _native_maps(np.where(bad, 0.0, sci), np.where(bad, 0.0, unc ** 2), bad,
                                   ratio, phase)
    out = t | (v <= 0)
    s = np.sqrt(np.where(out, 1.0, v)) * sigma_factor
    # native grid centre (centred-grid convention, as ImageObservation.spatial_offset)
    lower = [spatial_offset[a] - 0.5 * sci.shape[a] * pxscale for a in (0, 1)]
    centre = tuple(lower[a] + 0.5 * (e[0] + e[-1]) * pxscale for a, e in ((0, ey), (1, ex)))
    return ImageObservation(
        flux=np.where(out, 0.0, d), uncertainty=np.where(out, 1.0, s), mask=out,   # mask: True = bad
        filter_name=filter_name, psf=band['psf'], pixel_scale=native_scale,
        model_pixel_scale=model_pixel_scale, psf_supersampling=native_scale / band['psf_pxscale'],
        zeropoint=band['zp'], error_floor=error_floor, spatial_offset=centre,
        allow_partial_overlap=True)


def _cut_offset(cut, shape):
    """Start (row, col) of the cutout; slices must be contiguous and inside the thumbnail."""
    out = []
    for sl, n in zip(cut, shape):
        start, stop, step = sl.indices(n)
        if step != 1 or stop - start < 1:
            raise ValueError(f"cutout slices must be contiguous and non-empty, got {sl}")
        if (sl.start is not None and not 0 <= sl.start < n) or (sl.stop is not None and not 0 < sl.stop <= n):
            raise ValueError(f"cutout slice {sl} lies outside the thumbnail (size {n})")
        out.append(start)
    return tuple(out)


def _load_filter(filt, filters):
    from sedpy.observate import Filter
    if isinstance(filters, (str, os.PathLike)):
        data = np.loadtxt(os.path.join(filters, f"{filt}.dat"))
        return Filter(filt, data=data.T)
    return filters[filt]


def build_obs_list(filts, thumbs, cut, pxscale, filters, native_scale=NATIVE_SCALE,
                   error_floor=0.02, verbose=True, return_diagnostics=False):
    """Observation list of the cutout ``cut = (slice_y, slice_x)`` of the thumbnails ``thumbs``.

    Parameters
    ----------
    filts : band names, in observation order.
    thumbs : ``{filt: {'sci', 'unc', 'mask' (True = bad), 'psf', 'pxscale', 'psf_pxscale', 'zp'}}``,
        the full fine-grid thumbnails (all bands on the same grid; no error floor in ``'unc'``).
    cut : ``(slice_y, slice_x)``, contiguous, shared by all bands; the model grid is the cut's shape.
    pxscale : the model grid's pixel scale (= the thumbnails' fine scale).
    filters : a directory holding ``<filt>.dat`` (two columns: wavelength, transmission) or a
        ``{filt: sedpy Filter}`` mapping.
    native_scale : ``{name key: native scale ["]}``; a band matching a key goes back to that native
        grid, the others are just cut. Pass ``{}`` for images whose bands are all at native scale.
    error_floor : fractional floor applied once by :class:`ImageObservation` (the setup's 0.02).

    Returns the observation list, and with ``return_diagnostics=True`` also ``{filt: estimate}``
    (see :func:`estimate_native_noise`, plus ``offset`` and ``phase_cutout``).
    """
    shapes = {np.shape(thumbs[f]['sci']) for f in filts}
    if len(shapes) != 1:
        raise ValueError(f"thumbnails must share one grid, got shapes {sorted(shapes)}")
    scales = {float(thumbs[f]['pxscale']) for f in filts}
    if scales != {float(pxscale)}:
        raise ValueError(f"thumbnail pixel scales {sorted(scales)} differ from the model grid's {pxscale}")
    offset = _cut_offset(cut, shapes.pop())
    obs_list, diag = [], {}
    for filt in filts:
        filter_name = _load_filter(filt, filters)
        t = thumbs[filt]
        b = dict(t, sci=np.asarray(t['sci'])[cut], unc=np.asarray(t['unc'])[cut],
                 mask=np.asarray(t['mask'], bool)[cut])
        key = next((k for k in native_scale if k in filt), None)
        if key is None:
            obs_list.append(ImageObservation(
                flux=b['sci'], uncertainty=b['unc'], mask=b['mask'], filter_name=filter_name,
                psf=b['psf'], pixel_scale=b['pxscale'], model_pixel_scale=pxscale,
                zeropoint=b['zp'], error_floor=error_floor,
                psf_supersampling=b['pxscale'] / b['psf_pxscale']))
            continue
        s_n = float(native_scale[key])
        est = estimate_native_noise(t['sci'], t['unc'], t['mask'], t['pxscale'], s_n)
        ratio = est['ratio']
        phase = tuple((est['phase'][a] - offset[a] / ratio) % 1.0 for a in (0, 1))
        est.update(offset=offset, phase_cutout=phase)
        diag[filt] = est
        if verbose:
            print(f"{filt:12s} phase(y,x) = ({phase[0]:.3f}, {phase[1]:.3f}) native px "
                  f"(lag-1 corr {est['lag1_corr'][0]:+.3f}, {est['lag1_corr'][1]:+.3f}); "
                  f"f = {est['f']:.3f} -> sigma x {est['sigma_factor']:.3f} "
                  f"(v {est['v']:.3f}, A {est['area']:.2f}, window R = {est['window']}, "
                  f"{est['n_sky']} sky px; quadrants {', '.join(f'{q:.3f}' for q in est['f_quadrants'])})")
        obs_list.append(to_native(b, filter_name, b['pxscale'], pxscale, s_n, phase,
                                  est['sigma_factor'], error_floor=error_floor))
    return (obs_list, diag) if return_diagnostics else obs_list
