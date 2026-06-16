#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Compare the image-degradation pipeline used to GENERATE the low-res mock
data (``nbs/03 TNG Data.ipynb``) against the JAX forward-model degradation
applied during fitting (``prospect/models/jax_scene_model.py``).

If these two pipelines disagree, the forward model is fitting data that was
produced by a *different* operator than the one it applies, which biases the
recovered maps. This script isolates the two steps and quantifies the
disagreement.

Two operations are compared independently.

1. PSF convolution
     - notebook  : ``scipy.ndimage.convolve``            (reflect boundary)  [what generated the data]
     - reference : ``astropy.convolution.convolve_fft``  (zero-pad boundary)
     - jax       : ``jax.scipy.signal.fftconvolve(mode='same')``             [forward model]

2. Resampling to the observation pixel scale
     - notebook  : ``skimage.transform.rescale(1/f) * f**2`` (anti_aliasing=True)  [what generated the data]
     - jax       : ``jax.image.resize(bilinear) * n_in/n_out``                     [forward model, ``_rebin``]
     - reference : ``reproject.reproject_exact``  (exact area overlap, flux-conserving) [gold standard]

For each it checks (a) flux conservation and (b) image-to-image agreement, plus
a few extra structural checks (PSF centering / half-pixel shift, high-frequency
aliasing, output-shape rounding). Everything is printed.

Notebook usage::

    import downscaling as ds          # (or %run downscaling.py)
    res = ds.run_all()                # prints the full report, returns a dict
    ds.plot_comparison(res["img"], res["conv"], res["resamp"])  # inline figure

    # or drive individual pieces with your own image / PSF:
    img = ds.build_test_image(n=240)
    _, psf = ds.build_psfs()
    conv = ds.run_convolution_report(img, psf)   # returns {scipy, astropy, jax}
    resamp = ds.run_resampling_report(img)        # returns {skimage, ..., jax}

The pytest-style ``test_*`` functions assert only on the things that *should*
hold (flux conservation within tolerance, astropy<->jax interior agreement);
the cross-method differences are reported but not asserted, because the methods
genuinely differ and the point of this file is to measure by how much.
"""

import numpy as np

from scipy.ndimage import convolve as ndi_convolve
from astropy.convolution import (Moffat2DKernel, Gaussian2DKernel,
                                 convolve_fft)
from skimage import transform as T

try:
    import jax
    import jax.numpy as jnp
    HAVE_JAX = True
except Exception as e:  # noqa: BLE001
    HAVE_JAX = False
    _JAX_ERR = e

try:
    from reproject import reproject_exact
    from astropy.wcs import WCS
    HAVE_REPROJECT = True
except Exception as e:  # noqa: BLE001
    HAVE_REPROJECT = False
    _REPROJECT_ERR = e


# Geometry from the notebook (nbs/03 TNG Data.ipynb)
PXSCALE = 0.04939       # native model/data pixel scale, arcsec/pix
NEW_PXSCALE = 0.2       # degraded ("seeing-limited") pixel scale, arcsec/pix
PSF_FWHM_OG = 0.15      # arcsec, original CASTOR PSF (Gaussian)
NEW_PSF_FWHM = 0.6      # arcsec, degraded Moffat PSF
MOFFAT_ALPHA = 1.5      # Moffat power-law index ("large wings")


# --------------------------------------------------------------------------
# Builders (mirror the notebook exactly)
# --------------------------------------------------------------------------
def build_psfs(size=90):
    """Return ``(psf_og, psf_new)`` exactly as constructed in the notebook."""
    psf_og = Gaussian2DKernel(PSF_FWHM_OG / PXSCALE / 2.3548)

    fwhm_px = NEW_PSF_FWHM / PXSCALE
    gamma = fwhm_px / 2 / np.sqrt(2 ** (1 / MOFFAT_ALPHA) - 1) / 3
    psf_new = Moffat2DKernel(gamma, MOFFAT_ALPHA, x_size=size, y_size=size)
    return psf_og, psf_new


def build_test_image(n=240, seed=0):
    """A galaxy-like test image with structure on a range of spatial scales.

    Exponential disk + a handful of bright compact clumps + a single-pixel
    point source. The compact features deliberately probe the high-frequency
    response (aliasing) of the resampling step; the point source probes PSF
    centering.
    """
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:n, 0:n]
    cy, cx = n / 2, n / 2
    r = np.hypot(x - cx, y - cy)

    # Smooth exponential disk (well-resolved component)
    img = 50.0 * np.exp(-r / (0.12 * n))

    # Compact clumps (high spatial frequency, ~1-2 px FWHM)
    for _ in range(8):
        clump_y = rng.uniform(0.25 * n, 0.75 * n)
        clump_x = rng.uniform(0.25 * n, 0.75 * n)
        amp = rng.uniform(20, 80)
        sig = rng.uniform(0.8, 2.0)
        img += amp * np.exp(-((x - clump_x) ** 2 + (y - clump_y) ** 2)
                            / (2 * sig ** 2))

    return img.astype(np.float64)


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def flux(a):
    return float(np.sum(np.asarray(a)))


def compare(name, a, b):
    """Print agreement metrics between two equal-shape images."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        print(f"  [{name}] SHAPE MISMATCH: {a.shape} vs {b.shape}")
        return None
    if a.size == 0:
        print(f"  [{name}] EMPTY (image too small for this comparison)")
        return None
    diff = a - b
    denom = np.maximum(np.abs(a).max(), 1e-30)
    max_abs = np.abs(diff).max()
    rms = np.sqrt(np.mean(diff ** 2))
    # relative L2
    rel_l2 = np.linalg.norm(diff) / max(np.linalg.norm(a), 1e-30)
    # correlation
    corr = np.corrcoef(a.ravel(), b.ravel())[0, 1]
    print(f"  [{name}]  max|Δ|/peak={max_abs/denom:.3e}  "
          f"relL2={rel_l2:.3e}  corr={corr:.6f}  "
          f"fluxΔ={(flux(a)-flux(b))/max(flux(a),1e-30):+.3e}")
    return dict(max_abs=max_abs, rms=rms, rel_l2=rel_l2, corr=corr)


def centroid(a):
    a = np.clip(np.asarray(a, dtype=np.float64), 0, None)
    s = a.sum()
    if s <= 0:
        return (np.nan, np.nan)
    y, x = np.mgrid[0:a.shape[0], 0:a.shape[1]]
    return (float((y * a).sum() / s), float((x * a).sum() / s))


def peak_residual(name, a, ref, half=2):
    """Report the local residual in a (2*half+1) box around ref's brightest
    pixel, relative to the peak value. This is the metric that matters for
    'how wrong is the model right where a bright compact source sits'."""
    a = np.asarray(a, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    iy, ix = np.unravel_index(np.argmax(ref), ref.shape)
    sl = (slice(max(iy - half, 0), iy + half + 1),
          slice(max(ix - half, 0), ix + half + 1))
    peak = max(ref.max(), 1e-30)
    local = np.abs(a[sl] - ref[sl]).max() / peak
    print(f"  [{name}]  peak-local max|Δ|/peak={local:.3e}  "
          f"(at pixel {iy},{ix})")
    return local


# --------------------------------------------------------------------------
# The three convolution paths
# --------------------------------------------------------------------------
def convolve_scipy(img, kernel):
    """What the notebook actually uses: scipy.ndimage.convolve (reflect)."""
    return ndi_convolve(img, np.asarray(kernel))


def convolve_astropy(img, kernel):
    """Reference linear (zero-padded) convolution via astropy."""
    return convolve_fft(img, np.asarray(kernel),
                        boundary='fill', fill_value=0.0,
                        normalize_kernel=False, allow_huge=True)


def convolve_jax(img, kernel):
    """What the forward model uses: jax fftconvolve(mode='same')."""
    out = jax.scipy.signal.fftconvolve(jnp.asarray(img, dtype=jnp.float64),
                                       jnp.asarray(np.asarray(kernel),
                                                   dtype=jnp.float64),
                                       mode='same')
    return np.asarray(out)


# --------------------------------------------------------------------------
# The two resampling paths
# --------------------------------------------------------------------------
def resample_skimage(img, factor, anti_aliasing=True):
    """What the notebook uses: skimage rescale(1/f) * f**2."""
    out = T.rescale(img, 1.0 / factor, order=1,
                    anti_aliasing=anti_aliasing, mode='reflect')
    factor_true = img.shape[0] / out.shape[0]
    return out * (factor_true ** 2)


def resample_jax(img, out_shape, method="bilinear", aa=True):
    """The FORMER forward-model resampler: jax.image.resize * n_in/n_out.

    Kept for comparison; the model now uses the exact area-overlap resampler
    (see resample_area_jax / jax_scene_model._rebin)."""
    img = jnp.asarray(img, dtype=jnp.float64)
    n_in = img.shape[0] * img.shape[1]
    n_out = out_shape[0] * out_shape[1]
    out = jax.image.resize(img, tuple(out_shape), method=method, antialias=aa)
    return np.asarray(out * (n_in / n_out))


def _make_wcs(shape, pxscale):
    """Minimal TAN WCS centered on (RA,Dec)=(0,0).

    ``pxscale`` is arcsec/pix, scalar or ``(py, px)``. ``crpix`` is placed at
    the image center so two grids built this way share the same sky footprint
    (required for a meaningful flux-conserving comparison).
    """
    py, px = (pxscale, pxscale) if np.isscalar(pxscale) else pxscale
    w = WCS(naxis=2)
    w.wcs.crpix = [shape[1] / 2 + 0.5, shape[0] / 2 + 0.5]
    w.wcs.cdelt = [-px / 3600.0, py / 3600.0]
    w.wcs.crval = [0.0, 0.0]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    return w


def resample_reproject(img, out_shape):
    """Exact area-overlap, flux-conserving resample (reproject_exact).

    This is the gold-standard reference: it integrates the exact overlap area
    between input and output pixels (spherical-polygon intersection), so total
    flux is conserved to machine precision and there is no aliasing. The output
    pixel scale is derived from the input footprint / ``out_shape`` so the two
    grids cover identical sky (per-axis, handling non-integer factors).
    """
    img = np.asarray(img, dtype=np.float64)
    out_py = img.shape[0] * PXSCALE / out_shape[0]
    out_px = img.shape[1] * PXSCALE / out_shape[1]
    wcs_in = _make_wcs(img.shape, PXSCALE)
    wcs_out = _make_wcs(out_shape, (out_py, out_px))
    arr, _ = reproject_exact((img, wcs_in), wcs_out,
                             shape_out=tuple(out_shape))
    factor = (img.shape[0] * img.shape[1]) / (out_shape[0] * out_shape[1])
    arr *= factor  # reproject_exact does not apply the n_in/n_out flux scaling
    return arr


def _overlap_matrix_1d(n_in, n_out):
    """1D flux-conserving area-overlap matrix ``W`` of shape ``(n_out, n_in)``.

    Output pixel ``j`` spans ``[j*s, (j+1)*s)`` in input-pixel coordinates with
    ``s = n_in/n_out``, so the output grid exactly tiles the input footprint
    (the same alignment ``resample_reproject`` uses). ``W[j, i]`` is the length
    of overlap between output pixel ``j`` and input pixel ``i``. Each column
    sums to 1 (every input pixel fully allocated) so ``y = W @ x`` conserves
    total flux exactly. Cost is ``O(n_out * s)`` to build; ``W`` is banded.
    """
    s = n_in / n_out
    W = np.zeros((n_out, n_in), dtype=np.float64)
    for j in range(n_out):
        lo, hi = j * s, (j + 1) * s
        i0 = int(np.floor(lo))
        i1 = min(int(np.ceil(hi)), n_in)
        idx = np.arange(i0, i1)
        ov = np.minimum(hi, idx + 1.0) - np.maximum(lo, idx.astype(np.float64))
        W[j, idx] = np.clip(ov, 0.0, None)
    return W


def build_overlap_matrices(in_shape, out_shape):
    """Separable exact-area-overlap operator ``(Wy, Wx)`` for axis-aligned
    rescaling. Precompute once (depends only on shapes); the resample is then
    the two matmuls ``Wy @ img @ Wx.T``."""
    Wy = _overlap_matrix_1d(in_shape[0], out_shape[0])
    Wx = _overlap_matrix_1d(in_shape[1], out_shape[1])
    return Wy, Wx


def resample_area_jax(img, out_shape, mats=None):
    """Exact area-overlap resample in JAX -- a candidate ``_rebin`` replacement.

    For axis-aligned grids the 2D pixel-area overlap factorizes into a product
    of two 1D overlaps, so exact reprojection reduces to ``Wy @ img @ Wx.T``
    with ``Wy, Wx`` precomputed. This is the separable, jit/grad-friendly
    equivalent of ``reproject_exact`` (which it should match to ~machine
    precision for these axis-aligned, near-equatorial grids): no per-pixel
    polygon clipping, two small dense matmuls, total flux conserved exactly.

    Pass precomputed ``mats=(Wy, Wx)`` (from :func:`build_overlap_matrices`) to
    avoid rebuilding them every call -- in the forward model these would be
    built once in ``prepare_obs`` per observation.
    """
    img = jnp.asarray(img, dtype=jnp.float64)
    if mats is None:
        mats = build_overlap_matrices(img.shape, tuple(out_shape))
    Wy = jnp.asarray(mats[0], dtype=jnp.float64)
    Wx = jnp.asarray(mats[1], dtype=jnp.float64)
    return Wy @ img @ Wx.T


# --------------------------------------------------------------------------
# Tests / report
# --------------------------------------------------------------------------
def run_convolution_report(img, psf):
    print("\n" + "=" * 70)
    print("CONVOLUTION")
    print("=" * 70)
    k = np.asarray(psf)
    print(f"  kernel shape={k.shape} (even-sized => center between pixels)")
    print(f"  kernel sum={k.sum():.8f}  (1.0 => flux-conserving)")
    print(f"  input total flux={flux(img):.6f}")

    c_sp = convolve_scipy(img, psf)
    c_ap = convolve_astropy(img, psf)
    print(f"\n  flux out / flux in:")
    print(f"    scipy.ndimage (reflect) : {flux(c_sp)/flux(img):.6f}")
    print(f"    astropy convolve_fft    : {flux(c_ap)/flux(img):.6f}")

    if HAVE_JAX:
        c_jx = convolve_jax(img, psf)
        print(f"    jax fftconvolve         : {flux(c_jx)/flux(img):.6f}")

    print("\n  pairwise image agreement:")
    compare("scipy  vs astropy", c_sp, c_ap)
    if HAVE_JAX:
        compare("astropy vs jax  ", c_ap, c_jx)
        compare("scipy  vs jax   ", c_sp, c_jx)

    # interior-only comparison: strip a kernel-half border so boundary
    # treatment (reflect vs zero-pad) doesn't dominate the metric. Cap the
    # border so a small image (smaller than the kernel) still leaves a region.
    b = max(k.shape) // 2 + 1
    b = min(b, min(img.shape) // 2 - 1)
    if b <= 0:
        print(f"\n  interior-only: skipped (image {img.shape} too small "
              f"relative to kernel {k.shape})")
    else:
        print(f"\n  interior-only (strip {b}px border, removes boundary effects):")
        compare("scipy  vs astropy (interior)",
                c_sp[b:-b, b:-b], c_ap[b:-b, b:-b])
        if HAVE_JAX:
            compare("astropy vs jax   (interior)",
                    c_ap[b:-b, b:-b], c_jx[b:-b, b:-b])

    # PSF centering: convolve a single-pixel point source, compare centroids.
    # (Even-sized kernels shift scipy.ndimage vs fftconvolve by 1px; use odd.)
    n = img.shape[0]
    pt = np.zeros((n, n))
    pt[n // 2, n // 2] = 1.0
    print("\n  point-source centroid:")
    p_sp = convolve_scipy(pt, psf)
    cy_sp, cx_sp = centroid(p_sp)
    print(f"    scipy   : ({cy_sp:.3f}, {cx_sp:.3f})")
    print(f"    astropy : ({centroid(convolve_astropy(pt, psf))[0]:.3f}, ...)")
    if HAVE_JAX:
        p_jx = convolve_jax(pt, psf)
        cy_jx, cx_jx = centroid(p_jx)
        shift = float(np.hypot(cy_jx - cy_sp, cx_jx - cx_sp))
        print(f"    jax     : ({cy_jx:.3f}, {cx_jx:.3f})  "
              f"[jax-vs-scipy shift = {shift:.3f} px]")

    return dict(scipy=c_sp, astropy=c_ap,
                jax=(c_jx if HAVE_JAX else None))


def run_resampling_report(img, factor=None, jax_method="bilinear", jax_aa=True):
    """Compare resampling backends. ``factor`` overrides the pixel-scale ratio
    (default ``NEW_PXSCALE/PXSCALE``); pass your own to downsample an arbitrary
    image by an arbitrary amount."""
    print("\n" + "=" * 70)
    print("RESAMPLING / DOWNSAMPLING")
    print("=" * 70)
    img = np.asarray(img, dtype=np.float64)
    if factor is None:
        factor = NEW_PXSCALE / PXSCALE
    print(f"  downsample factor = {factor:.6f}")
    print(f"  input shape={img.shape}  total flux={flux(img):.6f}")

    # skimage path (anti-aliased, as in the notebook) defines the data shape.
    r_sk = resample_skimage(img, factor, anti_aliasing=True)
    r_sk_noaa = resample_skimage(img, factor, anti_aliasing=False)
    out_shape = r_sk.shape
    print(f"  output shape={out_shape}")

    n_in = img.shape[0] * img.shape[1]
    n_out = out_shape[0] * out_shape[1]
    area_ratio = n_in / n_out
    # The correct flux-conserving scaling is the pixel-COUNT ratio n_in/n_out
    # (= what _rebin and this test's resample_skimage use). The NOTEBOOK instead
    # scales by the pixel-SCALE ratio squared, factor**2. For a non-integer
    # factor these disagree once out_shape is rounded -> a global flux offset
    # baked into the generated data that the model does not have.
    norm_mismatch = factor ** 2 / area_ratio
    print(f"  n_in/n_out={area_ratio:.6f}   factor**2={factor**2:.6f}")
    print(f"  >> NOTEBOOK FLUX OFFSET: notebook scales by factor**2, correct is "
          f"n_in/n_out;\n     data is {(norm_mismatch - 1) * 100:+.2f}% off vs "
          f"the model (ratio={norm_mismatch:.4f}). Fix: scale by n_in/n_out.")

    r_rp = resample_reproject(img, out_shape) if HAVE_REPROJECT else None

    print(f"\n  flux out / flux in:")
    print(f"    skimage (anti_aliasing=True ) : {flux(r_sk)/flux(img):.6f}")
    print(f"    skimage (anti_aliasing=False) : {flux(r_sk_noaa)/flux(img):.6f}")
    if HAVE_REPROJECT:
        print(f"    reproject_exact (REFERENCE)   : {flux(r_rp)/flux(img):.6f}")
    else:
        print(f"    reproject_exact               : (unavailable: "
              f"{_REPROJECT_ERR})")
    if HAVE_JAX:
        r_jx = resample_jax(img, out_shape, method=jax_method, aa=jax_aa)
        print(f"    jax _rebin ({jax_method})         : {flux(r_jx)/flux(img):.6f}")
        r_ja = resample_area_jax(img, out_shape)
        print(f"    jax area-overlap (NEW)        : {flux(r_ja)/flux(img):.6f}")

    # reproject_exact is the gold standard (exact area overlap, no aliasing);
    # measure every other method against it.
    if HAVE_REPROJECT:
        print("\n  agreement vs reproject_exact (the reference):")
        compare("skimage(AA)   vs reproject", r_sk, r_rp)
        compare("skimage(noAA) vs reproject", r_sk_noaa, r_rp)
        if HAVE_JAX:
            compare("jax _rebin    vs reproject", r_jx, r_rp)
            # Should match reproject to ~machine precision (separable exact area).
            compare("jax area-ovl  vs reproject", r_ja, r_rp)

    if HAVE_JAX:
        print("\n  agreement vs jax _rebin (the forward model):")
        compare("skimage(AA)   vs jax", r_sk, r_jx)
        compare("skimage(noAA) vs jax", r_sk_noaa, r_jx)
        print("\n  Note: with antialias=True, jax _rebin DOES average over the\n"
              "  downsample footprint, but with a triangle kernel; skimage uses\n"
              "  a Gaussian pre-filter and reproject a box (exact area). All\n"
              "  conserve total flux; they differ in effective kernel shape, so\n"
              "  residuals concentrate at compact/high-frequency features.")

    # Aliasing probe: downsample a checkerboard-modulated image. A proper
    # area-average -> ~uniform; bilinear point sampling -> moire/aliasing.
    n = img.shape[0]
    yy, xx = np.mgrid[0:n, 0:img.shape[1]]
    checker = (1.0 + 0.5 * np.cos(np.pi * xx) * np.cos(np.pi * yy))
    print("\n  high-frequency aliasing probe (Nyquist checkerboard, "
          "true mean=1.0):")
    a_sk = resample_skimage(checker, factor, anti_aliasing=True) / area_ratio
    print(f"    skimage(AA)     mean={a_sk.mean():.4f} std={a_sk.std():.4f} "
          "(low std = aliasing suppressed)")
    if HAVE_REPROJECT:
        a_rp = resample_reproject(checker, out_shape) / (n_in / n_out)
        print(f"    reproject_exact mean={a_rp.mean():.4f} std={a_rp.std():.4f} "
              "(reference: exact area average)")
    if HAVE_JAX:
        a_jx = resample_jax(checker, out_shape) / (n_in / n_out)
        print(f"    jax _rebin      mean={a_jx.mean():.4f} std={a_jx.std():.4f} "
              "(low std = anti-aliased; antialias=True)")
        a_ja = resample_area_jax(checker, out_shape) / area_ratio
        print(f"    jax area-overlap mean={a_ja.mean():.4f} std={a_ja.std():.4f} "
              "(matches reproject; exact area average)")

    return dict(skimage=r_sk, skimage_noaa=r_sk_noaa,
                reproject=r_rp,
                jax=(r_jx if HAVE_JAX else None),
                jax_area=(r_ja if HAVE_JAX else None))


def run_pipeline_report(img, psf=None, factor=None):
    """Realistic regime: PSF-convolve *then* resample, as both the notebook
    data-generation and the jax forward model actually do.

    The standalone resampling report deliberately downsamples the RAW image,
    which is the worst case (full power above the output Nyquist). In practice
    the resampling input is PSF-smoothed, which should suppress the kernel-shape
    (box vs triangle vs Gaussian) disagreement. This function quantifies the
    residual that actually reaches the likelihood.

    All three resamplers are fed the SAME convolved fine image (scipy/reflect,
    matching the notebook) so the comparison isolates the resampling step.
    """
    print("\n" + "=" * 70)
    print("FULL PIPELINE (convolve -> resample), the regime the model uses")
    print("=" * 70)
    img = np.asarray(img, dtype=np.float64)
    if psf is None:
        _, psf = build_psfs()
    if factor is None:
        factor = NEW_PXSCALE / PXSCALE

    # Shared PSF-convolved fine image (notebook uses scipy.ndimage.convolve).
    conv_fine = convolve_scipy(img, psf)

    r_sk = resample_skimage(conv_fine, factor, anti_aliasing=True)
    out_shape = r_sk.shape
    r_rp = resample_reproject(conv_fine, out_shape) if HAVE_REPROJECT else None
    r_jx = resample_jax(conv_fine, out_shape) if HAVE_JAX else None
    r_ja = resample_area_jax(conv_fine, out_shape) if HAVE_JAX else None

    print(f"  PSF FWHM ~ {NEW_PSF_FWHM/PXSCALE:.1f} fine-px "
          f"(~{NEW_PSF_FWHM/NEW_PXSCALE:.1f} output-px); output Nyquist is "
          "2 output-px.\n  If FWHM >> 2 output-px the resampling kernel choice "
          "should barely matter.")

    if HAVE_REPROJECT:
        print("\n  vs reproject_exact (whole-image and peak-local):")
        if HAVE_JAX:
            compare("jax _rebin   vs reproject", r_jx, r_rp)
            peak_residual("jax _rebin   vs reproject", r_jx, r_rp)
            compare("jax area-ovl vs reproject", r_ja, r_rp)
            peak_residual("jax area-ovl vs reproject", r_ja, r_rp)
        compare("skimage      vs reproject", r_sk, r_rp)
        peak_residual("skimage      vs reproject", r_sk, r_rp)

    if HAVE_JAX:
        print("\n  data (skimage) vs model -- the actual fit mismatch:")
        compare("skimage vs jax _rebin  ", r_sk, r_jx)
        peak_residual("skimage vs jax _rebin  ", r_sk, r_jx)
        compare("skimage vs jax area-ovl", r_sk, r_ja)
        peak_residual("skimage vs jax area-ovl", r_sk, r_ja)

    return dict(conv_fine=conv_fine, skimage=r_sk,
                reproject=r_rp, jax=r_jx, jax_area=r_ja)


def plot_comparison(img, conv, resamp):
    """Build an inline comparison figure and return ``(fig, axs)``.

    Intended for interactive/notebook use: the figure is returned (and shown
    by the notebook's inline backend), not saved. Convolution and resampling
    panels are auto-scaled independently; difference panels use a symmetric
    diverging scale so sign is visible.
    """
    import matplotlib.pyplot as plt

    panels = [("input", img, "img"),
              ("conv scipy", conv["scipy"], "img"),
              ("conv astropy", conv["astropy"], "img")]
    if conv["jax"] is not None:
        panels.append(("conv jax", conv["jax"], "img"))
        panels.append(("conv astropy-jax", conv["astropy"] - conv["jax"], "diff"))
    panels += [("resamp skimage(AA)", resamp["skimage"], "img"),
               ("resamp skimage(noAA)", resamp["skimage_noaa"], "img")]
    if resamp.get("reproject") is not None:
        panels.append(("resamp reproject (ref)", resamp["reproject"], "img"))
    if resamp["jax"] is not None:
        panels.append(("resamp jax _rebin", resamp["jax"], "img"))
        panels.append(("resamp skimage-jax", resamp["skimage"] - resamp["jax"],
                       "diff"))
        if resamp.get("reproject") is not None:
            panels.append(("resamp jax_rebin-reproject",
                           resamp["jax"] - resamp["reproject"], "diff"))
    if resamp.get("jax_area") is not None:
        panels.append(("resamp jax area-overlap", resamp["jax_area"], "img"))
        if resamp.get("reproject") is not None:
            panels.append(("resamp area-overlap-reproject",
                           resamp["jax_area"] - resamp["reproject"], "diff"))

    ncol = 4
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(3 * ncol, 3 * nrow))
    axs = np.atleast_1d(axs).ravel()
    for ax, (title, arr, kind) in zip(axs, panels):
        arr = np.asarray(arr)
        if kind == "diff":
            vmax = np.abs(arr).max() or 1.0
            im = ax.imshow(arr, origin="lower", cmap="RdBu_r",
                           vmin=-vmax, vmax=vmax)
        else:
            im = ax.imshow(arr, origin="lower", cmap="viridis")
        ax.set_title(title, fontsize=8)
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046)
    for ax in axs[len(panels):]:
        ax.axis("off")
    fig.tight_layout()
    return fig, axs


# --------------------------------------------------------------------------
# pytest entry points (lenient: assert only what must hold)
# --------------------------------------------------------------------------
def test_convolution_flux_conserved():
    """Interior flux is conserved by a sum-1 kernel for all methods."""
    img = build_test_image(n=160)
    _, psf = build_psfs()
    # scipy reflect conserves total; astropy zero-pad loses edge flux only.
    assert abs(flux(convolve_scipy(img, psf)) / flux(img) - 1.0) < 1e-3
    if HAVE_JAX:
        # jax fftconvolve = linear convolution; interior must match astropy.
        c_ap = convolve_astropy(img, psf)
        c_jx = convolve_jax(img, psf)
        b = max(np.asarray(psf).shape) // 2 + 1
        rel = (np.linalg.norm(c_ap[b:-b, b:-b] - c_jx[b:-b, b:-b])
               / np.linalg.norm(c_ap[b:-b, b:-b]))
        assert rel < 1e-4, f"astropy vs jax interior rel L2 = {rel:.2e}"


def test_resampling_flux_conserved():
    """Both resamplers conserve total flux to ~percent level."""
    img = build_test_image(n=160)
    factor = NEW_PXSCALE / PXSCALE
    r_sk = resample_skimage(img, factor)
    assert abs(flux(r_sk) / flux(img) - 1.0) < 0.05
    if HAVE_JAX:
        r_jx = resample_jax(img, r_sk.shape)
        assert abs(flux(r_jx) / flux(img) - 1.0) < 0.05
    if HAVE_REPROJECT:
        # Exact area overlap: flux conserved to ~machine precision.
        r_rp = resample_reproject(img, r_sk.shape)
        assert abs(flux(r_rp) / flux(img) - 1.0) < 1e-4


def test_area_overlap_matches_reproject():
    """The separable JAX area-overlap resampler should reproduce reproject_exact
    (both are exact area overlap on axis-aligned grids) and conserve flux to
    machine precision."""
    if not HAVE_JAX:
        return
    img = build_test_image(n=160)
    out_shape = resample_skimage(img, NEW_PXSCALE / PXSCALE).shape
    r_ja = np.asarray(resample_area_jax(img, out_shape))
    # Flux conserved exactly.
    assert abs(flux(r_ja) / flux(img) - 1.0) < 1e-6
    # Matches reproject_exact (allow a little slack for reproject's TAN
    # projection distortion / edge polygon handling).
    if HAVE_REPROJECT:
        r_rp = resample_reproject(img, out_shape)
        rel = np.linalg.norm(r_ja - r_rp) / np.linalg.norm(r_rp)
        assert rel < 5e-3, f"area-overlap vs reproject rel L2 = {rel:.2e}"


def print_summary():
    print("\n" + "=" * 70)
    print("SUMMARY OF LIKELY ISSUES")
    print("=" * 70)
    print("""\
  1. FLUX NORMALIZATION (global, real): the notebook scales the resampled
     image by factor**2 (pixel-SCALE ratio), but the flux-conserving constant
     is n_in/n_out (pixel-COUNT ratio). For a non-integer factor with rounded
     out_shape these differ by ~1%, so the generated data carries a global
     flux offset the model does not -> fix the notebook to use n_in/n_out.
  2. Resampling kernel shape (per-pixel, small): skimage=Gaussian, jax _rebin=
     triangle (antialias=True), reproject=exact box. All conserve total flux;
     they differ at compact features (~10% on a RAW image) but this cancels to
     ~0.1% once the image is PSF-convolved first -- see the FULL PIPELINE
     report for the residual that actually reaches the fit.
  3. Convolution boundary: notebook scipy.ndimage uses 'reflect', jax
     fftconvolve zero-pads -> differs only in a ~kernel-half border.""")


def run_all(img=None, n=240, factor=None, psf=None, plot=False, **kwargs):
    """Run the full comparison and return everything for interactive use.

    Parameters
    ----------
    img : ndarray, optional
        Fine-grid test image. Defaults to ``build_test_image(n)``. Pass your
        own (e.g. a real high-res band) to test convolution + resampling on
        actual data.
    n : int
        Size of the synthetic image when ``img`` is None.
    factor : float, optional
        Downsample factor for the resampling step. Defaults to
        ``NEW_PXSCALE/PXSCALE``. Pass your own to rescale by an arbitrary
        amount.
    psf : ndarray, optional
        Convolution kernel. Defaults to the notebook's degraded Moffat PSF.
    plot : bool
        If True, also build the inline comparison figure (needs matplotlib).

    Returns
    -------
    dict with keys ``img``, ``psf_og``, ``psf_new``, ``conv``, ``resamp``,
    ``pipeline`` and (if ``plot``) ``fig``, ``axs``. ``conv``/``resamp``/
    ``pipeline`` hold the per-backend output images (incl. ``reproject``) so
    you can inspect/diff them yourself. ``pipeline`` is the realistic
    convolve->resample regime; ``resamp`` is the raw-image worst case.
    """
    print("=" * 70)
    print("DOWNSCALING PIPELINE COMPARISON")
    print("data-generation (notebook) vs forward model (jax_scene_model)")
    print("=" * 70)
    if not HAVE_JAX:
        print(f"\n!! JAX / prospect import failed: {_JAX_ERR}")
        print("!! jax forward-model paths skipped.")
    if not HAVE_REPROJECT:
        print(f"!! reproject unavailable ({_REPROJECT_ERR}); "
              "reference path skipped. `pip install reproject`")

    if img is None:
        img = build_test_image(n=n)
    img = np.asarray(img, dtype=np.float64)
    psf_og, psf_new = build_psfs()
    if psf is None:
        psf = psf_new

    conv = run_convolution_report(img, psf)
    resamp = run_resampling_report(img, factor=factor, **kwargs)
    pipeline = run_pipeline_report(img, psf=psf, factor=factor)
    print_summary()

    out = dict(img=img, psf_og=psf_og, psf_new=psf_new,
               conv=conv, resamp=resamp, pipeline=pipeline)
    if plot:
        out["fig"], out["axs"] = plot_comparison(img, conv, resamp)
    return out


if __name__ == "__main__":
    run_all()
