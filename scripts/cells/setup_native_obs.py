"""AGN host: put the bands that were resampled onto the 0.1" grid back on their native pixel scale.

Rework (agent, 2026-11-18): the native-grid phase and the per-band sigma factor are now measured
automatically from the noise, on a full (uncropped) image of the band when one is given, otherwise on
the cutout itself (few sky pixels: noisier, see the printed spread). They replace the hand-entered
values from R0b (phase: 4 x 4 scan on the cutout) and M3 (sigma factor from residuals against a
posterior-mean model). Only the native pixel scales below are inputs (instrument properties).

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
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sedpy.observate import Filter
from spased.observation.image_observation import ImageObservation

# native pixel scale ["] of the bands that were resampled onto the fine grid (AGN host only)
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


# ---------------------------------------------------------------- cutout <-> full image

def locate_cutout(cutout, full):
    """(row, col) of cutout pixel 0 in the full image; the cutout must be an exact sub-array."""
    cut = np.asarray(cutout)
    full = np.asarray(full).astype(cut.dtype, copy=False)
    fin = np.isfinite(cut)
    i0, j0 = np.unravel_index(int(np.argmax(np.where(fin, cut, -np.inf))), cut.shape)
    hits = []
    for big_i, big_j in np.argwhere(full == cut[i0, j0]):
        r0, c0 = big_i - i0, big_j - j0
        if (r0 < 0 or c0 < 0 or r0 + cut.shape[0] > full.shape[0]
                or c0 + cut.shape[1] > full.shape[1]):
            continue
        if np.array_equal(full[r0:r0 + cut.shape[0], c0:c0 + cut.shape[1]], cut, equal_nan=True):
            hits.append((int(r0), int(c0)))
    if len(hits) != 1:
        raise ValueError(f"cutout found {len(hits)} times in the full image; pass full[filt]['offset'] "
                         "= (row, col) of cutout pixel 0 in the full image")
    return hits[0]


# ---------------------------------------------------------------- comparison with R0b

# The hand-entered R0b values (grid phase in R0b's convention, sigma factor from M3); printed next to
# the new estimates for comparison only, never used as inputs.
R0B = {
    "DECAM_g": ((0.25, 0.00), 1.21), "DECAM_r": ((0.25, 0.75), 1.23),
    "DECAM_i": ((0.25, 0.75), 1.12), "DECAM_z": ((0.50, 0.75), 1.05),
    "EUCLID_Y": ((0.50, 0.75), 0.91), "EUCLID_J": ((0.25, 0.50), 0.74),
    "EUCLID_H": ((0.75, 0.25), 0.91),
}


def r0b_phase(phi_old, shape, pxscale, native_scale):
    """R0b's phase (native-grid centre shift on a covering_size + 1 grid) in this file's convention
    (native edges at (psi + k) * s_native from the cutout's lower edge)."""
    from spased.models.image_geometry import covering_size
    out = []
    for a in (0, 1):
        n_out = covering_size(shape[a], pxscale, native_scale) + 1
        out.append((phi_old[a] + 0.5 * shape[a] * pxscale / native_scale - 0.5 * n_out) % 1.0)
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


def build_obs_list(filts, dset, pxscale, TAG, full=None, return_diagnostics=False):
    """Observation list; AGN-host bands in NATIVE_SCALE go back to their native grid.

    full : optional {filt: {'sci', 'unc', 'mask' (optional, True = bad), 'offset' (optional)}}, the
           uncropped fine-grid image of a band (same pixel scale as the cutout). Phase and sigma
           factor are measured on it; without it, on the cutout itself. 'offset' = (row, col) of
           cutout pixel 0 in the full image; found by exact matching when omitted.
    """
    obs_list, diag = [], {}
    for filt in filts:
        filter_df = pd.read_csv(f'../data/filters/{filt}.dat', sep=r'\s+', names=['wave', 'flux'])
        filter_name = Filter(filt, data=filter_df.values.T)
        b = dset[filt]
        key = next((k for k in NATIVE_SCALE if k in filt), None)
        if TAG != "agn" or key is None:
            obs_list.append(ImageObservation(
                flux=b['sci'], uncertainty=b['unc'], mask=b['mask'], filter_name=filter_name,
                psf=b['psf'], pixel_scale=b['pxscale'], model_pixel_scale=pxscale,
                zeropoint=b['zp'], error_floor=0.02,
                psf_supersampling=b['pxscale'] / b['psf_pxscale']))
            continue
        s_n = NATIVE_SCALE[key]
        src = (full or {}).get(filt)
        if src is None:
            src, offset = b, (0, 0)
        else:
            offset = src.get('offset') or locate_cutout(b['sci'], src['sci'])
        est = estimate_native_noise(src['sci'], src['unc'], src.get('mask'), b['pxscale'], s_n)
        ratio = est['ratio']
        phase = tuple((est['phase'][a] - offset[a] / ratio) % 1.0 for a in (0, 1))
        est.update(source="full image" if src is not b else "cutout", offset=tuple(offset),
                   phase_cutout=phase)
        diag[filt] = est
        print(f"{filt:12s} [{est['source']}] phase(y,x) = ({phase[0]:.3f}, {phase[1]:.3f}) native px "
              f"(lag-1 corr {est['lag1_corr'][0]:+.3f}, {est['lag1_corr'][1]:+.3f}); "
              f"f = {est['f']:.3f} -> sigma x {est['sigma_factor']:.3f} "
              f"(v {est['v']:.3f}, A {est['area']:.2f}, window R = {est['window']}, "
              f"{est['n_sky']} sky px; quadrants {', '.join(f'{q:.3f}' for q in est['f_quadrants'])})")
        old = R0B.get(key)
        if old is not None:
            old_phase = r0b_phase(old[0], b['sci'].shape, b['pxscale'], s_n)
            print(f"{'':12s} R0b (comparison only): phase ({old_phase[0]:.3f}, {old_phase[1]:.3f}), "
                  f"sigma x {old[1]:.3f}")
        obs_list.append(to_native(b, filter_name, b['pxscale'], pxscale, s_n, phase,
                                  est['sigma_factor'], error_floor=0.02))
    return (obs_list, diag) if return_diagnostics else obs_list
