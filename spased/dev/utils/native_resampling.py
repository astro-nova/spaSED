"""Native-scale observations from images that were resampled onto a finer common grid.

Moved from the cell ``scripts/cells/setup_native_obs.py`` (2026-11-18). Input: full thumbnails of
every band, all on one fine grid (the same resampled images the fit cutout comes from), plus one
``(slice_y, slice_x)`` defining the cutout. For each band with a native pixel scale, the native-grid
phase and the sigma factor are measured from the noise of the whole thumbnail and applied to the
cutout (:func:`native_cutouts`: obsdict of thumbnails in, obsdict of cutouts out). They replace
the AGN host's hand-entered values from R0b (phase: 4 x 4 scan on the cutout) and M3 (sigma factor
from residuals against a posterior-mean model).
Only the native pixel scales are inputs (instrument properties). The thumbnail needs plenty of sky:
the reported quadrant spread of f shows the actual scatter.

Definitions (fine = the resampled 0.1" grid, native = the band's original pixel grid):
- grid phase psi (per axis, in native pixels): native pixel edges lie at (psi + k) * s_native from
  the lower edge of fine pixel 0 of the image it was measured on. Criterion (R0's): the phase whose
  native area sums have the least correlated neighbouring noise, i.e. minimum lag-1 correlation of
  the standardized native sums along that axis (robust Gnanadesikan-Kettenring correlation, median
  absolute deviations of sums and differences). Search: one candidate per fine pixel, then Brent's
  bounded minimization within +-1 fine pixel of the best candidate. Bands from one original grid
  (``phase_groups``, e.g. ``NATIVE_GROUPS``) share one phase: the same search on the mean of their
  criteria (2026-11-25; per-band phases of one grid had scattered by up to half a native pixel).
  Any phase gives exact geometry as long as the returned ``spatial_offset`` is applied; the phase
  only decides which fine pixels are summed together (the noise model).
- sigma factor sqrt(f): f = sum over all lags l of Cov(z_i, z_{i+l}), z = native sum / sqrt(summed
  variance map), on sky pixels. f * sigma_map^2 is the per-pixel variance that gives an
  independent-pixel likelihood the right information for signals smoother than the noise
  correlation (M3's f = v * A). Covariances: robust Gnanadesikan-Kettenring. Short range only
  (2026-11-18, user): smooth large-scale structure in the sky (background residuals, faint extended
  light) is not noise of the resampling and is removed: a shell of lags r = max(|ly|, |lx|) is
  short-range while its mean covariance exceeds the straight-line extrapolation of the next two
  shells by more than SHORT_RANGE_Z standard errors; f sums the covariances inside that window
  minus the tail, the same straight line extrapolated inwards to every lag (lag 0 included).
- sky pixels: the stated mask, minus sources removed by iterative clipping at CLIP_SIGMA robust
  standard deviations around the median (first on the fine grid; native pixels touching a clipped
  fine pixel are excluded; then again on the native sums).

Defaults that are conventions, not measured (to be confirmed by the user):
  CLIP_SIGMA = 3: the background clipping level of SExtractor (Bertin & Arnouts 1996) and the
                  default of astropy.stats.sigma_clip.
  SHORT_RANGE_Z = 1.645: the one-sided 5% significance level, for the test that ends the short
                  range (a spurious extra shell costs little: it adds the tail's curvature only).

Only native pixels fully inside the cutout and free of masked fine pixels are kept (R0b kept edge
pixels with >= 5% coverage; f is measured on full native pixels, so partial ones would carry a
different noise factor).
"""
import numpy as np
from scipy.optimize import minimize_scalar

from spased.models.image_geometry import covering_size

__all__ = ["NATIVE_SCALE", "NATIVE_GROUPS", "CLIP_SIGMA", "SHORT_RANGE_Z", "estimate_native_noise",
           "estimate_shared_phase", "native_cutouts", "phase_from_centre_shift"]

# native pixel scale ["] by filter-name key (instrument properties: DECam 0.2637", Euclid NISP 0.3");
# a filter matches the first key contained in its name
NATIVE_SCALE = {
    "DECAM_g": 0.2637, "DECAM_r": 0.2637, "DECAM_i": 0.2637, "DECAM_z": 0.2637,
    "EUCLID_Y": 0.3, "EUCLID_J": 0.3, "EUCLID_H": 0.3,
}
# bands that share one original pixel grid (user 2026-11-25: the DECam coadds and the Euclid NISP images of
# different filters came from one grid per instrument), for ``native_cutouts(phase_groups=NATIVE_GROUPS)``
NATIVE_GROUPS = {
    "DECam": ("DECAM_g", "DECAM_r", "DECAM_i", "DECAM_z"),
    "NISP": ("EUCLID_Y", "EUCLID_J", "EUCLID_H"),
}
CLIP_SIGMA = 3.0
SHORT_RANGE_Z = 1.645
_MAD_TO_SIGMA = 1.482602218505602        # 1 / Phi^-1(3/4): MAD -> standard deviation for a Gaussian
_MAD_EFFICIENCY = 0.3675                 # asymptotic Gaussian efficiency of the MAD relative to the SD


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
    return _find_phase_joint([(sci, var, bad)], ratio, axis)


def _find_phase_joint(inputs, ratio, axis):
    """One phase for several bands on the same native grid: the criterion is the mean of the bands' lag-1
    correlations (each band's own standardization; equal weight per band)."""
    step = 1.0 / ratio                                    # one fine pixel, in native pixels
    grid = np.arange(0.0, 1.0, step)
    crit = lambda p: float(np.mean([_lag1_corr(s, v, b, ratio, p % 1.0, axis) for s, v, b in inputs]))
    scan = np.array([crit(p) for p in grid])
    p0 = grid[int(np.argmin(scan))]
    res = minimize_scalar(crit, bounds=(p0 - step, p0 + step), method="bounded")
    return float(res.x % 1.0), float(res.fun), grid, scan


def _lag_cov(z, sky, ly, lx):
    """Robust covariance of z at lag (ly, lx) over sky pairs, and the number of pairs."""
    ny, nx = z.shape
    y1, x0, x1 = ny - ly, max(0, -lx), nx - max(0, lx)
    a, sa = z[:y1, x0:x1], sky[:y1, x0:x1]
    b, sb = z[ly:y1 + ly, x0 + lx:x1 + lx], sky[ly:y1 + ly, x0 + lx:x1 + lx]
    pair = sa & sb
    return _gk_cov(a[pair], b[pair]), int(pair.sum())


class _Shells:
    """Robust lag covariances by square shell r = max(|ly|, |lx|) (half plane; C(-l) = C(l))."""

    def __init__(self, z, sky):
        self.z, self.sky = z, sky
        self.v = _robust_var(z[sky])
        self._lags = {0: [(self.v, int(sky.sum()))]}

    def lags(self, r):
        if r not in self._lags:
            if 2 * r >= min(self.z.shape):
                raise ValueError(f"lag {r} does not fit the native map {self.z.shape}")
            self._lags[r] = [_lag_cov(self.z, self.sky, ly, lx)
                             for ly in range(0, r + 1) for lx in range(-r, r + 1)
                             if max(ly, abs(lx)) == r and not (ly == 0 and lx <= 0)]
        return self._lags[r]

    def mean(self, r):
        """Mean covariance per lag over shell r (r = 0: the variance)."""
        return float(np.mean([c for c, _ in self.lags(r)]))

    def se(self, r, q):
        """Standard error of mean(r): Gaussian GK/MAD variance (v^2 q + C^2) / (eff N) per lag,
        q = sum of rho^2 over the lags (Bartlett), lags of the shell treated as independent."""
        lags = self.lags(r)
        return float(np.sqrt(sum((self.v ** 2 * q + c ** 2) / (_MAD_EFFICIENCY * max(n, 1))
                                 for c, n in lags)) / len(lags))

    def rho2(self, r_max):
        return 1.0 + 2.0 * sum((c / self.v) ** 2 for r in range(1, r_max + 1) for c, _ in self.lags(r))


def _n_lags(r):
    return 1 if r == 0 else 8 * r


def _short_range_f(sh, R):
    """f of the short-range correlation inside the window R: sum over |l| <= R of C(l) minus the
    smooth tail, a straight line through the mean covariances of shells R + 1 and R + 2
    extrapolated inwards (to every lag down to 0, so the tail's variance leaves v as well)."""
    c1, c2 = sh.mean(R + 1), sh.mean(R + 2)
    tail = lambda r: c1 + (R + 1 - r) * (c1 - c2)
    f = sum(_n_lags(r) * (sh.mean(r) - tail(r)) for r in range(R + 1))
    return f, tail(0)


def _noise_factor(z, sky, zcrit=SHORT_RANGE_Z):
    """Short-range noise factor f with an automatic window.

    Shell r (from 1 outwards) belongs to the short range while its mean covariance exceeds the
    straight-line extrapolation of the next two shells, 2 c(r+1) - c(r+2), by more than zcrit
    standard errors. A smooth tail (background structure, faint extended light) is locally linear
    and fails the test; R = the last shell that passes (0 if none). Returns f, v, R, the tail
    variance at lag 0 and the mean shell covariances c(0..R+2)."""
    sh = _Shells(z, sky)
    r = 1
    while True:
        try:
            c0, c1, c2 = sh.mean(r), sh.mean(r + 1), sh.mean(r + 2)
        except ValueError:
            raise ValueError(
                f"short-range window reached the image size (shell {r}, native map {z.shape}, "
                f"{int(sky.sum())} sky px); mean covariance per shell: "
                + ", ".join(f"c({q}) = {sh.mean(q) / sh.v:.3f} v" for q in sorted(sh._lags))
                + ". The excess never stops: pass a larger thumbnail or check the sky.") from None
        q = sh.rho2(r)
        se = np.sqrt(sh.se(r, q) ** 2 + 4 * sh.se(r + 1, q) ** 2 + sh.se(r + 2, q) ** 2)
        if c0 - (2 * c1 - c2) <= zcrit * se:
            break
        r += 1
    R = r - 1
    f, tail0 = _short_range_f(sh, R)
    return f, sh.v, R, tail0, np.array([sh.mean(q) for q in range(R + 3)]), sh


def _phase_inputs(sci, unc, bad, segmask, clip_sigma):
    """Fine-grid flux and variance with bad pixels zeroed, and the pixels left out of the sky (bad, detected,
    clipped): the inputs of the phase criterion."""
    sci, unc = np.asarray(sci, float), np.asarray(unc, float)
    bad = (np.asarray(bad, bool) if bad is not None else np.zeros(sci.shape, bool))
    bad = bad | ~np.isfinite(sci) | ~np.isfinite(unc) | (unc <= 0)
    seg = np.zeros(sci.shape, bool) if segmask is None else (np.asarray(segmask) != 0)
    if seg.shape != sci.shape:
        raise ValueError(f"segmask shape {seg.shape} differs from the image's {sci.shape}")
    zf = np.where(bad, 0.0, sci / np.where(bad, 1.0, unc))
    src = ~_clip(zf, bad | seg, clip_sigma)                # bad, detected and clipped pixels
    return np.where(bad, 0.0, sci), np.where(bad, 0.0, unc ** 2), src, int(seg.sum())


def estimate_shared_phase(bands, pxscale, native_scale, segmasks=None, clip_sigma=CLIP_SIGMA):
    """One native-grid phase (y, x) for several bands that share an original pixel grid (e.g. one survey's coadds
    of different filters), all on one fine grid: the phase minimizing the bands' mean lag-1 correlation of
    standardized native sums. ``bands``: list of (sci, unc, bad); ``segmasks``: None or one per band. Returns
    (phase, mean lag-1 correlation per axis)."""
    segmasks = [None] * len(bands) if segmasks is None else list(segmasks)
    inputs = [_phase_inputs(s, u, b, m, clip_sigma)[:3] for (s, u, b), m in zip(bands, segmasks)]
    ratio = float(native_scale) / float(pxscale)
    out = [_find_phase_joint(inputs, ratio, axis)[:2] for axis in (0, 1)]
    return tuple(p for p, _ in out), tuple(r for _, r in out)


def estimate_native_noise(sci, unc, bad, pxscale, native_scale, segmask=None,
                          clip_sigma=CLIP_SIGMA, short_range_z=SHORT_RANGE_Z, phase=None):
    """Native-grid phase (y, x) and short-range noise factor f of one resampled band.

    sci, unc : fine-grid flux and 1-sigma maps (any consistent unit; no error floor in unc)
    bad      : True = bad pixel (user convention)
    segmask  : detected sources (True or a nonzero segmentation id = source); excluded from the
               sky together with the bad pixels, before the clipping
    phase    : None (estimated from this band's noise) or a given (y, x) phase, e.g. a group's
               shared phase (:func:`estimate_shared_phase`); f is measured at it
    The phase refers to the lower edge of fine pixel 0 of this image.

    Returns a dict: phase, lag1_corr (phase criterion at that phase), f, sigma_factor = sqrt(f),
    v (variance of the standardized native sky), v_short = v - tail, area = f / v_short (short-range
    correlation area), window (R), tail (smooth component's variance at lag 0, in sigma_map^2 units;
    sqrt = its rms per native pixel), shell_cov (mean covariance per shell, r = 0..R+2), n_sky,
    f_quadrants (same window on the four quadrants), ratio, n_segmask.
    """
    s0, v0, src, n_seg = _phase_inputs(sci, unc, bad, segmask, clip_sigma)
    ratio = float(native_scale) / float(pxscale)
    if phase is None:
        phase, corr = [], []
        for axis in (0, 1):
            p, rho, _, _ = _find_phase(s0, v0, src, ratio, axis)
            phase.append(p)
            corr.append(rho)
    else:
        phase = [float(phase[0]) % 1.0, float(phase[1]) % 1.0]
        corr = [_lag1_corr(s0, v0, src, ratio, phase[a], a) for a in (0, 1)]
    d, v, t, _, _ = _native_maps(s0, v0, src, ratio, phase)
    z, out = _standardize(d, v, t)
    sky = _clip(z, out, clip_sigma)
    f, var1, R, tail0, shells, _ = _noise_factor(z, sky, short_range_z)
    hy, hx = z.shape[0] // 2, z.shape[1] // 2
    quads = []
    for a, b in ((0, hy), (hy, None)):
        for c_, d_ in ((0, hx), (hx, None)):
            try:
                quads.append(_short_range_f(_Shells(z[a:b, c_:d_], sky[a:b, c_:d_]), R)[0])
            except ValueError:
                quads.append(np.nan)
    if not f > 0:
        raise ValueError(f"short-range noise factor f = {f:.3g} is not positive (window R = {R})")
    return dict(phase=tuple(phase), lag1_corr=tuple(corr), f=float(f), sigma_factor=float(np.sqrt(f)),
                v=float(var1), v_short=float(var1 - tail0), area=float(f / (var1 - tail0)),
                window=int(R), tail=float(tail0), shell_cov=shells, n_sky=int(sky.sum()),
                f_quadrants=tuple(float(q) for q in quads), ratio=ratio, n_segmask=n_seg)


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

def _native_cutout(band, phase, sigma_factor, native_scale):
    """Area-sum one cutout band (fine-grid obsdict entry) onto its native grid; phase in the
    cutout's frame. Returns an obsdict entry with the native-scale maps."""
    sci, unc = np.asarray(band['sci'], float), np.asarray(band['unc'], float)
    bad = np.asarray(band['mask'], bool) | ~np.isfinite(sci) | ~np.isfinite(unc) | (unc <= 0)
    pxscale = float(band['pxscale'])
    d, v, t, ey, ex = _native_maps(np.where(bad, 0.0, sci), np.where(bad, 0.0, unc ** 2), bad,
                                   native_scale / pxscale, phase)
    out = t | (v <= 0)
    # native grid centre relative to the cutout centre ["] (centred-grid convention, (y, x))
    centre = tuple(0.5 * (e[0] + e[-1] - n) * pxscale for e, n in ((ey, sci.shape[0]), (ex, sci.shape[1])))
    return dict(band, sci=np.where(out, 0.0, d),
                unc=np.where(out, 1.0, np.sqrt(np.where(out, 1.0, v)) * sigma_factor),
                mask=out, pxscale=float(native_scale), spatial_offset=centre)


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


def _seg_array(seg):
    """A segmentation map as an array: a photutils ``SegmentationImage`` gives its label array
    (``.data``); arrays pass through (an ndarray's own ``.data`` is a raw buffer, not used)."""
    if seg is None or isinstance(seg, np.ndarray):
        return seg
    data = getattr(seg, "data", None)
    return np.asarray(data if isinstance(data, np.ndarray) else seg)


def _per_band(arg, filt):
    return arg.get(filt) if isinstance(arg, dict) else arg


def native_cutouts(obsdict, cut, native_scale=NATIVE_SCALE, segmask=None, segmap=None, verbose=True,
                   return_diagnostics=False, phase_groups=None):
    """Cut ``obsdict`` to ``cut = (slice_y, slice_x)``, putting resampled bands on their native grid.

    Parameters
    ----------
    obsdict : ``{filt: {'sci', 'unc', 'psf', 'mask' (True = bad), 'pxscale', 'psf_pxscale', 'zp'}}``
        full thumbnails, all bands on one fine grid (the resampled images the fit cutout comes
        from); ``'unc'`` without error floor.
    cut : ``(slice_y, slice_x)``, contiguous, shared by all bands; the model grid is the cut's shape
        at the thumbnails' pixel scale.
    native_scale : ``{name key: native scale ["]}``; a band whose name contains a key goes back to
        that native grid, the others are only cut. ``{}`` cuts every band.
    segmask : pixels to MASK on the thumbnail grid (True = another source; the target is not in it),
        one array for all bands or ``{filt: array}``; a band's ``obsdict[filt]['segmask']`` is used
        when this is None. Added to the cutout's bad-pixel mask before native binning (a native pixel
        touching one is masked) and excluded from the noise estimate's sky (user 2026-11-24).
    segmap : ALL detected sources on the thumbnail grid (nonzero label = source, the target included;
        a photutils ``SegmentationImage`` or a label / boolean array), one for all bands or
        ``{filt: map}``. Only excluded from the noise estimate's sky (not masked). Without segmask and
        segmap, sources are found by clipping alone.
    phase_groups : None (every native band's phase from its own noise) or ``{group name: [filters]}``: bands
        that share one original pixel grid (e.g. one survey's coadds in several filters, ``NATIVE_GROUPS``)
        get ONE phase, estimated from all of them (:func:`estimate_shared_phase`); a group's bands must have
        the same native scale. Each band's own estimate is still reported (``phase_own`` in the
        diagnostics), as a check of the estimator's scatter.

    Returns
    -------
    A new obsdict with the same keys per band (the input is not modified):

    - only cut: ``'sci'``, ``'unc'``, ``'mask'`` sliced; everything else unchanged.
    - native: ``'sci'`` = native-pixel area sums of the cutout (fully covered native pixels only;
      same units, so ``'zp'`` is unchanged), ``'unc'`` = sqrt(summed variance) x sigma factor (no
      error floor), ``'mask'`` (True = bad: touches a bad fine pixel), ``'pxscale'`` = native scale;
      ``'psf'`` and ``'psf_pxscale'`` unchanged. One added key, ``'spatial_offset'`` = the native
      grid's centre relative to the cutout's centre ["], (y, x). The native footprint lies inside
      the cutout, so build its observation with ``ImageObservation(...,
      pixel_scale=obs['pxscale'], psf_supersampling=obs['pxscale'] / obs['psf_pxscale'],
      spatial_offset=obs['spatial_offset'], allow_partial_overlap=True)``.

    With ``return_diagnostics=True`` also ``{filt: estimate}`` (see :func:`estimate_native_noise`,
    plus ``offset`` = the cut's start and ``phase_cutout``).
    """
    filts = list(obsdict)
    shapes = {np.shape(obsdict[f]['sci']) for f in filts}
    if len(shapes) != 1:
        raise ValueError(f"thumbnails must share one grid, got shapes {sorted(shapes)}")
    scales = np.array([float(obsdict[f]['pxscale']) for f in filts])
    if not np.allclose(scales, scales[0], rtol=1e-6, atol=0.0):     # header/WCS rounding only
        raise ValueError(f"thumbnail pixel scales differ: {dict(zip(filts, scales))}")
    offset = _cut_offset(cut, shapes.pop())
    group_of = {}
    for g, members in (phase_groups or {}).items():
        for filt in members:
            if filt not in obsdict:
                raise ValueError(f"phase group {g!r}: {filt!r} is not a band of obsdict")
            if filt in group_of:
                raise ValueError(f"{filt!r} is in two phase groups ({group_of[filt]!r}, {g!r})")
            if next((k for k in native_scale if k in filt), None) is None:
                raise ValueError(f"phase group {g!r}: {filt!r} has no native scale (it is only cut)")
            group_of[filt] = g
    for g, members in (phase_groups or {}).items():
        sc = {float(native_scale[next(k for k in native_scale if k in f)]) for f in members}
        if len(sc) != 1:
            raise ValueError(f"phase group {g!r}: native scales differ {sorted(sc)}")
    new, diag, sky_out_of, n_masked_of = {}, {}, {}, {}
    for filt in filts:                                   # sky exclusions per band (needed by the group phases)
        t = obsdict[filt]
        sm = _per_band(segmask, filt)
        if sm is None:
            sm = t.get('segmask')
        sg = _seg_array(_per_band(segmap, filt))
        sky_out = None
        if sm is not None or sg is not None:
            sky_out = np.zeros(np.shape(t['sci']), bool)
            if sm is not None:
                sm = np.asarray(sm) != 0
                if sm.shape != np.shape(t['sci']):
                    raise ValueError(f"{filt}: segmask shape {sm.shape} differs from the thumbnail's "
                                     f"{np.shape(t['sci'])}")
                sky_out |= sm
            if sg is not None:
                if np.shape(sg) != np.shape(t['sci']):
                    raise ValueError(f"{filt}: segmap shape {np.shape(sg)} differs from the thumbnail's "
                                     f"{np.shape(t['sci'])}")
                sky_out |= np.asarray(sg) != 0
        sky_out_of[filt] = sky_out
    group_phase = {}
    for g, members in (phase_groups or {}).items():
        s_n = float(native_scale[next(k for k in native_scale if k in members[0])])
        ph, rho = estimate_shared_phase([(obsdict[f]['sci'], obsdict[f]['unc'], obsdict[f]['mask']) for f in members],
                                        float(obsdict[members[0]]['pxscale']), s_n,
                                        segmasks=[sky_out_of[f] for f in members])
        group_phase[g] = ph
        if verbose:
            print(f"phase group {g}: shared phase (y, x) = ({ph[0]:.3f}, {ph[1]:.3f}) native px of the thumbnail "
                  f"(mean lag-1 corr {rho[0]:+.3f}, {rho[1]:+.3f}) for {', '.join(members)}")
    for filt in filts:
        t = obsdict[filt]
        b = dict(t, sci=np.asarray(t['sci'])[cut].copy(), unc=np.asarray(t['unc'])[cut].copy(),
                 mask=np.asarray(t['mask'], bool)[cut].copy())
        if 'segmask' in t:
            b['segmask'] = np.asarray(t['segmask'])[cut].copy()
        sm = _per_band(segmask, filt)                    # shapes were checked in the first pass
        if sm is None:
            sm = t.get('segmask')
        n_masked = 0
        if sm is not None:
            sm = np.asarray(sm) != 0
            n_masked = int((sm[cut] & ~b['mask']).sum())
            b['mask'] = b['mask'] | sm[cut]
            if verbose:
                print(f"{filt:12s} segmask: {n_masked} more fine px masked in the cutout")
        sky_out = sky_out_of[filt]
        key = next((k for k in native_scale if k in filt), None)
        if key is None:
            new[filt] = b
            continue
        s_n = float(native_scale[key])
        g = group_of.get(filt)
        est = estimate_native_noise(t['sci'], t['unc'], t['mask'], t['pxscale'], s_n, segmask=sky_out,
                                    phase=None if g is None else group_phase[g])
        if g is not None:                                # the band's own estimate: the estimator's scatter
            est['phase_own'] = estimate_shared_phase([(t['sci'], t['unc'], t['mask'])], t['pxscale'], s_n,
                                                     segmasks=[sky_out])[0]
        ratio = est['ratio']
        phase = tuple((est['phase'][a] - offset[a] / ratio) % 1.0 for a in (0, 1))
        est.update(offset=offset, phase_cutout=phase, n_segmask_masked=n_masked, phase_group=g)
        diag[filt] = est
        new[filt] = _native_cutout(b, phase, est['sigma_factor'], s_n)
        if verbose:
            ny, nx = new[filt]['sci'].shape
            print(f"{filt:12s} {ny}x{nx} at {s_n}\"  phase(y,x) = ({phase[0]:.3f}, {phase[1]:.3f}) native px "
                  f"(lag-1 corr {est['lag1_corr'][0]:+.3f}, {est['lag1_corr'][1]:+.3f}); "
                  f"f = {est['f']:.3f} -> sigma x {est['sigma_factor']:.3f} "
                  f"(short range R = {est['window']}, A {est['area']:.2f}; smooth tail rms "
                  f"{np.sqrt(max(est['tail'], 0.0)):.2f} sigma; {est['n_sky']} sky px; "
                  f"quadrants {', '.join(f'{q:.3f}' for q in est['f_quadrants'])})"
                  + ("" if g is None else f"; group {g}, own phase (thumbnail) ({est['phase_own'][0]:.3f}, "
                                          f"{est['phase_own'][1]:.3f}) vs shared ({est['phase'][0]:.3f}, "
                                          f"{est['phase'][1]:.3f})"))
    return (new, diag) if return_diagnostics else new
