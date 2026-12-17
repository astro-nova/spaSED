"""Mock observations of a quasar in a post-merger pair of galaxies (tests/mock_quasar/description.md).

The scene: two Sersic galaxies at z = 2 with the same delayed-tau stellar population (so their overlapping
light is one per-pixel SED with the summed mass), and a QSOGen quasar at the image centre (spaSED PointSource),
imaged by Rubin LSST (ugrizy) and Euclid (VIS + NISP Y, J, H).

The images are made with spaSED's own forward model on the 0.1"/px model grid (the full spectral model: exact
FSPS SSP basis at full table resolution, nebular lines and continuum, Calzetti dust, QSOGen with QSOGen's quasar
curve on the AGN screen, IGM; no photometry emulator), so a fit with the same components has no model mismatch.
The pipeline per band (filter projection, PSF convolution on the model grid, flux-conserving resampling) is the one
the fit uses.

Noise (per band, independent per pixel):
  * sky: Gaussian, sigma_sky from the survey depth (5 sigma point source for LSST and NISP, 10 sigma extended source
    for VIS; see `sky_sigma`), i.e. a background-limited image at that depth;
  * source: Poisson in electrons, K = 10**(0.4 ZP_1e/s) * t_exp electrons per maggie.
  image = Poisson(K f) / K + N(0, sigma_sky^2);  error map = sqrt(sigma_sky^2 + f / K), from the noiseless model f.

Outputs (default ./data/):
  observations/<band>.fits  one file per band (LSST_u ... LSST_y, Euclid_VIS, Euclid_Y/J/H): extensions SCI (data),
                            ERR (1-sigma error map), PSF, and the noiseless truth MODEL, HOST, QSO, all maggies per
                            pixel; the header has the filter file, pixel scale and PSF supersampling.
                            Load as an ObservationSet with `load_observations()` (this module).
  truth.fits                parameter maps (LOGMASS, MASS_SOURCE1/2, LOG_LAGN_5500; shared values in the header) and
                            the pre-PSF model-grid images <band>_MODEL_GRID / _HOST_GRID / _QSO_GRID
  summary.json              configuration, model, per-band depths, noise, magnitudes and S/N diagnostics;
                            `load_model()` (this module) rebuilds the true scene model from it and truth.fits
  thumbnails.png            with --plot

Run on the GPU server (needs the FSPS SSP table in $SPASED_DATA):  python generate_mock.py [--seed N] [--plot]

Numbers marked UNVERIFIED below were not checked against a primary source when this script was written; check
them before relying on the noise level.
"""

import argparse
import json
import math
import os
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

# =====================================================================================================================
# Configuration (description.md unless noted)
# =====================================================================================================================

ZRED = 2.0
# Angular scale: from spaSED's own cosmology (WMAP9, spased.utils.cosmology, the one behind the forward model's
# luminosity distances), so geometry and fluxes use one cosmology (user, 2026-11-26): 8.55 kpc/" at z = 2
# (description.md's first draft had 8.4).

# Model grid: GRID_N x GRID_N at MODEL_SCALE "/px; the footprint must be whole LSST (0.2") and NISP (0.3") pixels
# (checked in main). Derived numbers (footprint, source centres in pixels, the light on the grid) are not written
# here by hand: `describe()` computes them and `--describe` writes them into description.md.
GRID_N = 48
MODEL_SCALE = 0.1               # arcsec / px

# Geometry conventions (model-grid pixel coordinates, pixel centres at integers, grid centre (N - 1) / 2 as for
# spaSED's PointSource / RadialDecayPrior):
#   offsets dyx_kpc = (dy, dx) along (axis 0, axis 1);
#   PA counter-clockwise from +y (axis 0) towards -x: the astronomical "north through east" for an image shown
#   with origin="lower", north up, east left; major-axis direction (dy, dx) = (cos PA, -sin PA);
#   r_e along the semi-major axis, q = b / a.
# Masses: total stellar mass formed (log10 Msun) of the whole galaxy before cropping (user, 2026-11-26); the mass
# falling off the grid is lost (spaSED models zero emission outside the footprint).
SOURCES = {
    "source1": dict(log_mass=10.5, dyx_kpc=(0.0, 0.0), n=1.0, re_kpc=5.0, q=0.3, pa_deg=30.0),
    "source2": dict(log_mass=10.5, dyx_kpc=(8.0, 2.5), n=3.0, re_kpc=6.0, q=0.5, pa_deg=115.0),
}

# Stellar population, both galaxies: delayed tau SFR ~ t exp(-t/tau), t since the start tage ago (Gyr), solar
# metallicity, Calzetti tau_V = dust2, no birth-cloud dust. The SFR peaks tau after the start; with tage < tau it is
# still rising at z = 2. The SFR relative to its peak and the mass-weighted age are computed by `describe()`.
STELLAR = dict(tage=0.5, tau=1.0, logzsol=0.0, dust2=0.3, dust_ratio=0.0)

# Nebular emission: FSPS/Cloudy tables shipped with spaSED, gas_logz tied to logzsol, gas_logu at its default.
# Ly-alpha (observed 3647 A, in LSST u) is kept as in FSPS/Prospector; list it here to drop it.
NEBULAR_EXCLUDE = []            # e.g. ["Ly-alpha 1215"]
GAS_LOGU = -2.0                 # NebularLines / NebularContinuum default

# Quasar: QSOGen with its defaults, log10 lambda L_lambda(5500 A) / Lsun of the pre-line continuum
# (log_lagn_5500), at the image centre; dust4 on QSOGen's quasar curve (user, 2026-11-26), on top of the host's
# dust2 (spaSED default screens for the "agn" channel: diffuse + agn).
QUASAR = dict(log_lagn_5500=12.5, dyx_kpc=(0.0, 0.0), dust4=1.0)

# PSFs
MOFFAT_FWHM = 0.7               # arcsec, LSST, all bands (description.md)
MOFFAT_BETA = 4.765             # Trujillo et al. (2001), the Moffat beta of Kolmogorov seeing (not in description.md)
MOFFAT_TRUNCATION = 1e-3        # stamp radius: Moffat flux outside it = this fraction (renormalized afterwards)
LSST_PSF_SUPERSAMPLING = 2      # LSST PSF rendered on 0.1" pixels (= the model grid; no resampling)

# --- Rubin LSST: SMTN-002 (smtn-002.lsst.io, updated 2026-08-12; throughputs v1.9) ---------------------------------
#   zp_1s: AB mag giving 1 e-/s; m5_visit: single 30 s visit, 5 sigma point source, dark sky, zenith, at SMTN-002's
#   fiducial FWHM_eff (0.76-0.92"; our PSF is 0.7", so the depth is slightly conservative).
#   n_visits: 10-year baseline numbers of visits, Ivezic et al. (2019) Table 1 -- UNVERIFIED (from memory).
#   10-year coadd depth m5 = m5_visit + 1.25 log10(n_visits) (background-limited stacking); t_exp = n_visits x 30 s.
LSST_VISIT_S = 30.0
LSST = {
    "u": dict(zp_1s=26.52, m5_visit=23.70, n_visits=56),
    "g": dict(zp_1s=28.51, m5_visit=24.97, n_visits=80),
    "r": dict(zp_1s=28.36, m5_visit=24.52, n_visits=184),
    "i": dict(zp_1s=28.17, m5_visit=24.13, n_visits=184),
    "z": dict(zp_1s=27.78, m5_visit=23.56, n_visits=160),
    "y": dict(zp_1s=26.82, m5_visit=22.55, n_visits=160),
}

# --- Euclid Wide Survey ------------------------------------------------------------------------------------------
#   depths: euclid.caltech.edu/page/euclid-wide-survey (user, 2026-11-26): VIS 24.5 AB at 10 sigma for an extended
#   source, NISP 24.0 AB at 5 sigma for a point source. The VIS extended source is the VIS requirement's
#   (Euclid Collaboration: Cropper et al. 2025, abstract): a galaxy of FWHM 0.3" in a 1.3" diameter aperture; taken
#   here as an intrinsic circular Gaussian of FWHM 0.3" convolved with the VIS PSF, centred on the aperture.
#   NISP zp_1s: Euclid Collaboration: Schirmer et al. (2022), Table 3 (AB mag for 1 e-/s).
#   VIS zp_1s: not found in a primary source; derived in `euclid_vis_zeropoint` from the VIS filter curve and the
#   offset between the NISP Table 3 values and the same calculation for the NISP curves.
#   t_exp: 4 dithers x 566 s (VIS) and 4 x 87.2 s (NISP, each band) -- UNVERIFIED (reference observing sequence,
#   Scaramella et al. 2022, not re-read).
EUCLID = {
    "VIS": dict(depth=24.5, nsigma=10.0, kind="extended", ext_fwhm=0.3, ext_aperture_diameter=1.3,
                zp_1s=None, t_exp=4 * 566.0, pixel_scale=0.1, psf_supersampling=1),
    "Y": dict(depth=24.0, nsigma=5.0, kind="point", zp_1s=25.04, t_exp=4 * 87.2, pixel_scale=0.3,
              psf_supersampling=3),
    "J": dict(depth=24.0, nsigma=5.0, kind="point", zp_1s=25.26, t_exp=4 * 87.2, pixel_scale=0.3,
              psf_supersampling=3),
    "H": dict(depth=24.0, nsigma=5.0, kind="point", zp_1s=25.21, t_exp=4 * 87.2, pixel_scale=0.3,
              psf_supersampling=3),
}

# Sersic pixel integration: subsampling doubled until no pixel holding > SERSIC_MIN_FRACTION of a galaxy's light
# changes by more than SERSIC_RTOL (relative) -- far below the noise and the emulator's ~1% accuracy.
SERSIC_RTOL = 1e-4
SERSIC_MIN_FRACTION = 1e-8
SERSIC_MAX_SUB = 256            # the n = 3 cusp converges at 128 (checked 2026-12-09)

# Component images: the other component's amplitude set to this (log10; spaSED's "off" value for log_lagn_5500)
OFF_LOG = -10.0

DEFAULT_SEED = 20261126

AB_ZERO_JY = 3631.0
H_CGS = 6.62607015e-27


# =====================================================================================================================
# Helpers
# =====================================================================================================================

def band_list():
    """All bands in order: name, filter file, survey settings."""
    out = []
    for f in "ugrizy":
        out.append(dict(name=f"LSST_{f}", filter_file=DATA / "filters" / f"LSST.{f}.dat", survey="LSST",
                        pixel_scale=0.2, psf_supersampling=LSST_PSF_SUPERSAMPLING, **LSST[f]))
    for f in ("VIS", "Y", "J", "H"):
        out.append(dict(name=f"Euclid_{f}", filter_file=DATA / "filters" / f"Euclid.{f}.dat", survey="Euclid",
                        psf_file=DATA / "psfs" / f"Euclid.{f}.PSF.fits", **EUCLID[f]))
    return out


def maggies_to_ab(f):
    f = float(f)
    return -2.5 * math.log10(f) if f > 0 else float("inf")


def sersic_b(n):
    from scipy.special import gammaincinv
    return float(gammaincinv(2.0 * n, 0.5))


def sersic_total(n, re, q):
    """Total luminosity of I(r) = exp(-b ((r / re)^(1/n) - 1)) (I_e = 1), elliptical radius, axis ratio q."""
    from scipy.special import gamma
    b = sersic_b(n)
    return 2.0 * math.pi * q * re ** 2 * n * math.exp(b) * b ** (-2.0 * n) * gamma(2.0 * n)


def sersic_pixel_fractions(shape, yc, xc, n, re, q, pa_deg):
    """Fraction of a Sersic galaxy's total light in each pixel (pixel units, centres at integers), by
    subsampling each pixel S x S (S doubled to convergence). Returns (fractions, S)."""
    b = sersic_b(n)
    pa = math.radians(pa_deg)
    uy, ux = math.cos(pa), -math.sin(pa)            # major axis (dy, dx)
    ny, nx = shape
    yy, xx = np.meshgrid(np.arange(ny, dtype=float), np.arange(nx, dtype=float), indexing="ij")
    total = sersic_total(n, re, q)

    def integrate(s):
        acc = np.zeros(shape)
        offs = (np.arange(s) + 0.5) / s - 0.5
        for oy in offs:
            dy = yy + oy - yc
            for ox in offs:
                dx = xx + ox - xc
                a = dy * uy + dx * ux                # along the major axis
                m = -dy * ux + dx * uy               # along the minor axis
                r = np.sqrt(a * a + (m / q) ** 2)
                acc += np.exp(-b * ((r / re) ** (1.0 / n) - 1.0))
        return acc / (s * s) / total

    s = 4
    prev = integrate(s)
    while True:
        s2 = 2 * s
        cur = integrate(s2)
        sig = cur > SERSIC_MIN_FRACTION
        change = np.max(np.abs(cur[sig] - prev[sig]) / cur[sig]) if np.any(sig) else 0.0
        if change < SERSIC_RTOL:
            return cur, s2
        if s2 >= SERSIC_MAX_SUB:
            warnings.warn(f"Sersic integration not converged at S={s2} (max relative change {change:.2e})")
            return cur, s2
        prev, s = cur, s2


def moffat_stamp(fwhm, beta, pixel_scale, truncation=MOFFAT_TRUNCATION, oversample=11):
    """Pixel-integrated, centred Moffat PSF on an odd stamp (sum 1)."""
    alpha = fwhm / (2.0 * math.sqrt(2.0 ** (1.0 / beta) - 1.0))
    r_out = alpha * math.sqrt(truncation ** (1.0 / (1.0 - beta)) - 1.0)
    half = int(math.ceil(r_out / pixel_scale))
    size = 2 * half + 1
    c = np.arange(size, dtype=float) - half
    offs = ((np.arange(oversample) + 0.5) / oversample - 0.5)
    g = (c[:, None] + offs[None, :]).ravel() * pixel_scale
    r2 = g[:, None] ** 2 + g[None, :] ** 2
    fine = (1.0 + r2 / alpha ** 2) ** (-beta)
    psf = fine.reshape(size, oversample, size, oversample).sum(axis=(1, 3))
    return psf / psf.sum()


def psf_centroid_offset(psf):
    p = np.clip(np.asarray(psf, float), 0.0, None)
    p = p / p.sum()
    yy, xx = np.mgrid[0:p.shape[0], 0:p.shape[1]]
    return ((p * yy).sum() - 0.5 * (p.shape[0] - 1), (p * xx).sum() - 0.5 * (p.shape[1] - 1))


def shift_integer(a, dy, dx):
    """Shift by whole pixels with zero fill (no wrap-around)."""
    out = np.zeros_like(a)
    ny, nx = a.shape
    ys, yd = (slice(0, ny - dy), slice(dy, ny)) if dy >= 0 else (slice(-dy, ny), slice(0, ny + dy))
    xs, xd = (slice(0, nx - dx), slice(dx, nx)) if dx >= 0 else (slice(-dx, nx), slice(0, nx + dx))
    out[yd, xd] = a[ys, xs]
    return out


def load_euclid_psf(path):
    """The empirical PSF (0.1" pixels), negatives clipped to 0 (spaSED's PSF resampling refuses negative
    values), recentred by whole pixels so its centroid is within half a pixel of the array centre (the stamps'
    centroids sit ~1 px off; spaSED takes the array centre as the PSF origin), normalized to 1."""
    from astropy.io import fits
    with fits.open(path) as h:
        raw = np.asarray(h[0].data, dtype=float)
        header = {k: h[0].header.get(k) for k in ("FWHM", "PIXSCALE", "FILTER")}
    n_negative = int((raw < 0).sum())
    psf = np.clip(raw, 0.0, None)
    off0 = psf_centroid_offset(psf)
    shift = (-int(round(off0[0])), -int(round(off0[1])))
    psf = shift_integer(psf, *shift)
    off1 = psf_centroid_offset(psf)
    info = dict(file=str(path.name), raw_sum=float(raw.sum()), n_negative_clipped=n_negative,
                centroid_offset_before_px=[float(v) for v in off0], integer_shift_px=list(shift),
                centroid_offset_after_px=[float(v) for v in off1], header=header)
    return psf / psf.sum(), info


def block_sum_odd(psf, factor):
    """A centred odd PSF summed into factor x factor blocks, the centre pixel at the centre of the centre block
    (zero-padded symmetrically as needed; factor odd)."""
    if factor == 1:
        return psf
    if factor % 2 == 0:
        raise ValueError("block_sum_odd needs an odd factor")
    n = psf.shape[0]
    pad = 0
    while ((n + 2 * pad) % factor) or (((n + 2 * pad) // factor) % 2 == 0):
        pad += 1
    p = np.pad(psf, pad)
    m = p.shape[0] // factor
    return p.reshape(m, factor, m, factor).sum(axis=(1, 3))


def psf_on_observed_pixels(band, fine_psf):
    """The PSF integrated over the band's own pixels, centred on a pixel (for the depth -> sky noise)."""
    if band["survey"] == "LSST":
        return moffat_stamp(MOFFAT_FWHM, MOFFAT_BETA, band["pixel_scale"])
    return block_sum_odd(fine_psf, int(band["psf_supersampling"]))


def gaussian_stamp(fwhm, pixel_scale, size):
    """Pixel-integrated circular Gaussian (sum 1) on an odd stamp."""
    from scipy.special import erf
    sig = fwhm / (2.0 * math.sqrt(2.0 * math.log(2.0))) / pixel_scale
    e = (np.arange(size + 1) - 0.5 * size) / (math.sqrt(2.0) * sig)
    w = 0.5 * np.diff(erf(e))
    g = w[:, None] * w[None, :]
    return g / g.sum()


def aperture_fraction(image, pixel_scale, diameter, oversample=21):
    """Fraction of a centred image's flux in a circle of the given diameter (sub-pixel area weights)."""
    n = image.shape[0]
    c = (np.arange(n) - 0.5 * (n - 1)) * pixel_scale
    offs = ((np.arange(oversample) + 0.5) / oversample - 0.5) * pixel_scale
    g = (c[:, None] + offs[None, :]).ravel()
    inside = (g[:, None] ** 2 + g[None, :] ** 2) <= (0.5 * diameter) ** 2
    w = inside.reshape(n, oversample, n, oversample).mean(axis=(1, 3))
    return float((w * image).sum() / image.sum())


def sky_sigma(band, fine_psf):
    """Per-pixel Gaussian sky sigma (maggies) giving the band's depth for a background-limited image.

    point: a point source of magnitude m_lim has PSF-weighted (optimal) S/N = nsigma:
        S/N = F sqrt(sum p_i^2) / sigma  ->  sigma = F_lim sqrt(sum p_i^2) / nsigma   (p on the band's pixels)
    extended: aperture photometry of the extended source in the given aperture has S/N = nsigma:
        S/N = f_ap F / (sigma sqrt(N_ap))  ->  sigma = f_ap F_lim / (nsigma sqrt(N_ap))
    """
    from scipy.signal import fftconvolve
    f_lim = 10.0 ** (-0.4 * band["depth"])
    s = band["pixel_scale"]
    if band["kind"] == "point":
        p = psf_on_observed_pixels(band, fine_psf)
        p = p / p.sum()
        n_eff = 1.0 / float(np.sum(p ** 2))
        return f_lim / (band["nsigma"] * math.sqrt(n_eff)), dict(n_eff_pixels=n_eff)
    # extended: Gaussian x PSF on the PSF's fine pixels, then on the band's pixels
    fine_scale = s / band["psf_supersampling"]
    size = 2 * int(math.ceil(1.5 * band["ext_aperture_diameter"] / fine_scale)) + 1
    gal = gaussian_stamp(band["ext_fwhm"], fine_scale, size)
    img = block_sum_odd(fftconvolve(gal, fine_psf, mode="full"), int(band["psf_supersampling"]))
    f_ap = aperture_fraction(img, s, band["ext_aperture_diameter"])
    n_ap = math.pi * (0.5 * band["ext_aperture_diameter"] / s) ** 2
    return (f_ap * f_lim / (band["nsigma"] * math.sqrt(n_ap)),
            dict(aperture_flux_fraction=f_ap, aperture_pixels=n_ap))


def photon_zeropoint_unobscured(filter_file, diameter_cm=120.0):
    """AB mag giving 1 e-/s through the curve (photon counting) for an unobscured aperture."""
    w, t = np.loadtxt(filter_file, unpack=True)
    integral = np.trapezoid(t / w, w) if hasattr(np, "trapezoid") else np.trapz(t / w, w)
    rate = AB_ZERO_JY * 1e-23 / H_CGS * integral * math.pi * (0.5 * diameter_cm) ** 2
    return 2.5 * math.log10(rate)


def euclid_vis_zeropoint(bands):
    """VIS zeropoint (1 e-/s) = the curve's unobscured-aperture value + the mean offset of the published NISP
    zeropoints from the same calculation for their curves (obscuration and any throughput not in the curves)."""
    nisp = [b for b in bands if b["survey"] == "Euclid" and b["name"] != "Euclid_VIS"]
    offs = [b["zp_1s"] - photon_zeropoint_unobscured(b["filter_file"]) for b in nisp]
    vis = next(b for b in bands if b["name"] == "Euclid_VIS")
    zp = photon_zeropoint_unobscured(vis["filter_file"]) + float(np.mean(offs))
    return zp, dict(nisp_offsets=[float(o) for o in offs], offset_spread=float(np.ptp(offs)))


# =====================================================================================================================
# The generated part of description.md (numpy / astropy only: runs without JAX or a GPU)
# =====================================================================================================================

DESCRIPTION = HERE / "description.md"
_GEN_BEGIN = "<!-- generated by generate_mock.py --describe from its configuration: do not edit by hand -->"
_GEN_END = "<!-- end of the generated configuration -->"


def _kpc_per_arcsec(zred):
    """Proper kpc per arcsec in WMAP9 (astropy's, the definition behind spased.utils.cosmology; that module's
    own integration agrees to < 3e-7 and is what `main` uses)."""
    from astropy.cosmology import WMAP9
    return float(WMAP9.angular_diameter_distance(zred).to("kpc").value) * math.pi / 648000.0


def _delayed_tau_summary(tage, tau):
    """SFR(now) / SFR(peak), whether the peak has passed, the mass-weighted lookback age of the stars formed
    (Gyr) and the SFR now per 1e10 Msun formed (Msun / yr), for SFR ~ t exp(-t / tau) begun tage ago."""
    x = tage / tau
    ratio = x * math.exp(1.0 - x)
    I = tau ** 2 * (1.0 - (1.0 + x) * math.exp(-x))                        # int_0^tage t e^(-t/tau) dt
    J = tau ** 3 * (2.0 - (x * x + 2.0 * x + 2.0) * math.exp(-x))         # int_0^tage t^2 e^(-t/tau) dt
    sfr_now = 1e10 * tage * math.exp(-x) / I / 1e9                          # Msun / yr per 1e10 Msun formed
    return dict(sfr_over_peak=ratio, peak_passed=tage > tau, mass_weighted_age_gyr=tage - J / I,
                sfr_per_1e10_msun_yr=sfr_now)


def describe():
    """The mock's configuration and the numbers derived from it, as markdown (the generated block of
    description.md). Everything here is computed from the module's constants, so the description cannot drift
    from the generator."""
    kpa = _kpc_per_arcsec(ZRED)
    kpp = kpa * MODEL_SCALE
    c0 = 0.5 * (GRID_N - 1)
    fov = GRID_N * MODEL_SCALE
    lines = [_GEN_BEGIN, "", "### Scene (generated)", "",
             "| Item | Value |", "| --- | --- |",
             f"| Redshift | {ZRED:g} |",
             f"| Angular scale (WMAP9) | {kpa:.3f} kpc/\" ({kpp * 1e3:.0f} pc per {MODEL_SCALE:g}\" pixel) |",
             f"| Model grid | {GRID_N} x {GRID_N} at {MODEL_SCALE:g}\"/px = {fov:.3g}\" ({fov * kpa:.1f} kpc); "
             f"centre ({c0:g}, {c0:g}) |"]
    for b in band_list():
        lines.append(f"| {b['name']} footprint | {fov / b['pixel_scale']:.4g} x {fov / b['pixel_scale']:.4g} "
                     f"pixels of {b['pixel_scale']:g}\" |")
    lines += ["", "### Sources (generated)", "",
              "| Source | log M formed | n | r_e [kpc] | r_e [px] | q | PA [deg] | offset (y, x) [kpc] | "
              "centre (y, x) [px] | light on the grid |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for name, s in SOURCES.items():
        yc, xc = c0 + s["dyx_kpc"][0] / kpp, c0 + s["dyx_kpc"][1] / kpp
        frac, _ = sersic_pixel_fractions((GRID_N, GRID_N), yc, xc, s["n"], s["re_kpc"] / kpp, s["q"],
                                         s["pa_deg"])
        lines.append(f"| {name} | {s['log_mass']:g} | {s['n']:g} | {s['re_kpc']:g} | {s['re_kpc'] / kpp:.2f} | "
                     f"{s['q']:g} | {s['pa_deg']:g} | ({s['dyx_kpc'][0]:g}, {s['dyx_kpc'][1]:g}) | "
                     f"({yc:.2f}, {xc:.2f}) | {100 * frac.sum():.2f}% |")
    sfh = _delayed_tau_summary(STELLAR["tage"], STELLAR["tau"])
    lines += ["", "### Stellar population, both sources (generated)", "",
              "| Item | Value |", "| --- | --- |",
              f"| SFH | delayed-tau, SFR ~ t exp(-t/tau), t_age = {STELLAR['tage']:g} Gyr, "
              f"tau = {STELLAR['tau']:g} Gyr |",
              f"| SFR at z = {ZRED:g} | {100 * sfh['sfr_over_peak']:.0f}% of the peak; "
              + ("past the peak" if sfh["peak_passed"] else "still rising (the peak is at t = tau)") + " |",
              f"| Mass-weighted age of the stars formed | {sfh['mass_weighted_age_gyr']:.3f} Gyr |",
              f"| SFR now per 1e10 Msun formed | {sfh['sfr_per_1e10_msun_yr']:.1f} Msun/yr |",
              f"| Metallicity | log Z/Zsun = {STELLAR['logzsol']:g} |",
              f"| Dust | Calzetti, dust2 = tau_V = {STELLAR['dust2']:g}, dust_ratio = {STELLAR['dust_ratio']:g} |",
              f"| Nebular | gas_logu = {GAS_LOGU:g}, gas_logz tied to logzsol, excluded lines: "
              f"{NEBULAR_EXCLUDE or 'none'} |",
              "", "### Quasar (generated)", "",
              "| Item | Value |", "| --- | --- |",
              f"| log lambda L_lambda(5500 A) / Lsun (log_lagn_5500) | {QUASAR['log_lagn_5500']:g} |",
              f"| dust4 (temple21_qso curve) | {QUASAR['dust4']:g}, on top of the host's dust2 |",
              f"| Centre (y, x) [px] | ({c0 + QUASAR['dyx_kpc'][0] / kpp:.2f}, "
              f"{c0 + QUASAR['dyx_kpc'][1] / kpp:.2f}) |",
              "", "### Bands (generated)", "",
              "| Band | Pixel scale [\"] | PSF | Depth (AB) |", "| --- | --- | --- | --- |"]
    for b in band_list():
        if b["survey"] == "LSST":
            depth = b["m5_visit"] + 1.25 * math.log10(b["n_visits"])
            psf = f"Moffat FWHM {MOFFAT_FWHM:g}\", beta {MOFFAT_BETA:g}"
            dtxt = f"{depth:.2f} (5 sigma point, {b['n_visits']} visits)"
        else:
            psf = f"empirical ({b['psf_file'].name}"
            if b["psf_file"].exists():
                from astropy.io import fits
                with fits.open(b["psf_file"]) as h:
                    fw = h[0].header.get("FWHM")
                psf += f", FWHM {float(fw):.2f}\"" if fw is not None else ""
            psf += f", supersampled x{b['psf_supersampling']})" if b["psf_supersampling"] > 1 else ")"
            dtxt = f"{b['depth']:g} ({b['nsigma']:g} sigma {b['kind']})"
        lines.append(f"| {b['name']} | {b['pixel_scale']:g} | {psf} | {dtxt} |")
    lines += ["", _GEN_END]
    return "\n".join(lines)


def _split_description(text):
    if _GEN_BEGIN not in text or _GEN_END not in text:
        raise ValueError(f"{DESCRIPTION.name} has no generated block (markers {_GEN_BEGIN!r} ... {_GEN_END!r})")
    head, rest = text.split(_GEN_BEGIN, 1)
    block, tail = rest.split(_GEN_END, 1)
    return head, _GEN_BEGIN + block + _GEN_END, tail


def update_description(path=DESCRIPTION):
    """Rewrite the generated block of description.md from the current configuration."""
    path = Path(path)
    head, _, tail = _split_description(path.read_text())
    path.write_text(head + describe() + tail)
    return path


def description_is_current(path=DESCRIPTION):
    """True when description.md's generated block equals what the configuration gives now."""
    _, block, _ = _split_description(Path(path).read_text())
    return block == describe()


# =====================================================================================================================
# Inputs: what a fresh checkout needs to regenerate the mock (data/MANIFEST.json)
# =====================================================================================================================

MANIFEST = DATA / "MANIFEST.json"


def _sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_inputs(manifest=MANIFEST, verbose=True):
    """Check every input of the generator against ``data/MANIFEST.json``: the filter curves and PSFs by sha256,
    the QSOGen table and the FSPS SSP table by presence (they are built locally; see each entry's ``build``).
    Returns ``{"ok": bool, "problems": [str]}``; never downloads or builds anything."""
    with open(manifest) as f:
        man = json.load(f)
    problems = []
    for e in man["files"]:
        p = HERE / e["path"]
        if not p.exists():
            problems.append(f"missing {e['path']} ({e.get('source', 'source not recorded')})")
        elif e.get("sha256") and _sha256(p) != e["sha256"]:
            problems.append(f"{e['path']}: sha256 differs from the manifest (a different file)")
    for e in man.get("built", []):
        raw = e["path"].replace("$SPASED_DATA", os.environ.get("SPASED_DATA", "~/.spased"))
        p = Path(os.path.expanduser(raw))
        if not p.is_absolute():
            p = HERE.parents[1] / p
        if not p.exists():
            problems.append(f"missing {e['name']} at {p}: build it with `{e['build']}`")
    if verbose:
        print("mock inputs: all present and matching" if not problems else
              "mock inputs: " + "; ".join(problems))
    return {"ok": not problems, "problems": problems}


# =====================================================================================================================
# Model and data loaders

def build_model(zred, stellar, quasar, gas_logu, nebular_exclude, grid_n, pixel_scale, logmass, quasar_centre_px):
    """The scene model of the mock: the spectral components and parameters of the truth, ``logmass`` (model-grid
    map, log10 Msun per pixel) free, the quasar's total luminosity free at ``quasar["log_lagn_5500"]``, its centre
    ``quasar_centre_px`` (y, x model pixels) fixed. ``model.theta`` is the truth."""
    from spased import priors
    from spased.models import Model, PixelGrid
    from spased.spectral import (ModelComponents, SSPStars, DelayedTauSFH, NebularLines, NebularContinuum,
                                 DustAttenuation, Screen, QSOGenAGN, IGMAbsorption)
    sm = ModelComponents(
        [SSPStars(basis="ssp", sfh=DelayedTauSFH()),                   # full table resolution
         NebularLines(exclude=list(nebular_exclude) or None),
         NebularContinuum(),
         QSOGenAGN(),
         DustAttenuation("calzetti", birth="ratio", screens={"agn": Screen("dust4", "temple21_qso")}),
         IGMAbsorption()],
        param_ties={"gas_logz": "logzsol"})
    T = lambda lo, hi: priors.TopHat(mini=lo, maxi=hi)                 # wide: lets the script switch components
    params = {
        "shared": {
            "zred": {"init": zred},
            "tage": {"init": stellar["tage"]},
            "tau": {"init": stellar["tau"]},
            "logzsol": {"init": stellar["logzsol"]},
            "dust2": {"init": stellar["dust2"]},
            "dust_ratio": {"init": stellar["dust_ratio"]},
            "dust4": {"init": quasar["dust4"]},
            "gas_logu": {"init": gas_logu},
            "igm_factor": {"init": 1.0},
        },
        "spatial": {
            "logmass": {"free": True, "init": np.asarray(logmass, dtype=float), "prior": T(-30.0, 30.0)},
        },
        "parametric": {"log_lagn_5500": {"model": "point", "model_params": {
            "total": {"free": True, "init": quasar["log_lagn_5500"], "prior": T(-30.0, 30.0)},
            "yc": {"free": False, "init": float(quasar_centre_px[0])},
            "xc": {"free": False, "init": float(quasar_centre_px[1])}}}},
    }
    grid = PixelGrid(n_x=grid_n, n_y=grid_n, pixel_scale=pixel_scale)
    return Model(sm, params, grid, verbose=False)


def load_model(summary=DATA / "summary.json", truth=None):
    """The mock's true scene model from a run's ``summary.json`` (its configuration) and ``truth.fits`` (the
    logmass map; default: next to the summary). ``model.theta`` is the truth and ``model.components`` the spectral
    model, e.g.

        from photutils.aperture import CircularAperture
        model = load_model()
        pred = model.predict_scene(model.theta, load_observations())
        centre = (0.5 * (model.pixel_grid.n_x - 1), 0.5 * (model.pixel_grid.n_y - 1))   # the quasar
        sed = pred.aperture_sed(CircularAperture(centre, r=0.5 / model.pixel_grid.pixel_scale))
        plot_sed_breakdown(sed)

    Built in the current JAX precision: for a run made with --x64, enable x64 before importing spased."""
    from astropy.io import fits
    summary = Path(summary)
    with open(summary) as fh:
        c = json.load(fh)["config"]
    truth = summary.parent / "truth.fits" if truth is None else Path(truth)
    with fits.open(truth) as h:
        logmass = np.asarray(h["LOGMASS"].data, dtype=float)
    if c.get("x64"):
        import jax
        if not jax.config.jax_enable_x64:
            warnings.warn("the mock was made in float64 (--x64); this model is evaluated in float32")
    return build_model(c["zred"], c["stellar"], c["quasar"], c["gas_logu"], c["nebular_exclude"],
                       c["grid"]["n"], c["grid"]["pixel_scale"], logmass, c["quasar_centre_px"])


def load_observations(obs_dir=DATA / "observations", filter_dir=DATA / "filters", bands=None, **band_kwargs):
    """ObservationSet from the per-band FITS files (extra kwargs go to add_band, e.g. error_floor=0.02).

    ``bands``: the band names to load (default: every band of `band_list`). Every requested band must have its
    file: a missing one is an error, never skipped silently (a fit on fewer bands is a different benchmark)."""
    from astropy.io import fits
    from sedpy.observate import Filter
    from spased.observation import ObservationSet
    known = [b["name"] for b in band_list()]
    wanted = known if bands is None else list(bands)
    unknown = [n for n in wanted if n not in known]
    if unknown:
        raise ValueError(f"unknown bands {unknown}; the mock has {known}")
    missing = [n for n in wanted if not (Path(obs_dir) / f"{n}.fits").exists()]
    if missing:
        raise FileNotFoundError(f"band files missing in {obs_dir}: {missing} (run generate_mock.py, or pass "
                                "bands= to load a deliberate subset)")
    obs = ObservationSet()
    for b in band_list():
        if b["name"] not in wanted:
            continue
        path = Path(obs_dir) / f"{b['name']}.fits"
        with fits.open(path) as h:
            hdr = h[0].header
            filt = Filter(hdr["BAND"], data=tuple(np.loadtxt(Path(filter_dir) / hdr["FILTFILE"], unpack=True)))
            obs.add_band(name=hdr["BAND"], image=h["SCI"].data, uncertainty=h["ERR"].data, psf=h["PSF"].data,
                         filter=filt, pixel_scale=hdr["PIXSCALE"], psf_supersampling=hdr["PSFSUPER"],
                         flux_unit=hdr["BUNIT"], **band_kwargs)
    if not len(obs):
        raise FileNotFoundError(f"no band files in {obs_dir}")
    return obs


# =====================================================================================================================
# Main
# =====================================================================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED, help="noise realisation seed")
    ap.add_argument("--outdir", type=Path, default=DATA,
                    help="band files go to <outdir>/observations/, truth and summary to <outdir>")
    ap.add_argument("--x64", action="store_true", help="evaluate the forward model in float64")
    ap.add_argument("--plot", action="store_true", help="save the ObservationSet thumbnails")
    ap.add_argument("--describe", action="store_true",
                    help="only rewrite description.md's generated block (no JAX, no GPU) and stop")
    ap.add_argument("--verify", action="store_true", help="only check the inputs against data/MANIFEST.json")
    args = ap.parse_args()
    if args.describe:
        print(f"wrote {update_description()}")
        return
    if args.verify:
        raise SystemExit(0 if verify_inputs()["ok"] else 1)
    if not verify_inputs()["ok"]:
        raise SystemExit("inputs missing or different from data/MANIFEST.json (see above)")

    # scipy's compiled modules before JAX (the project's notebooks need this order)
    import scipy.optimize, scipy.signal, scipy.special  # noqa: F401
    import jax
    if args.x64:
        jax.config.update("jax_enable_x64", True)
    from astropy.io import fits
    from sedpy.observate import Filter
    from spased.observation import ObservationSet
    from spased.utils.cosmology import luminosity_distance_mpc, age_of_universe_yr

    args.outdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    bands = band_list()

    # ---------------------------------------------------------------- geometry
    d_l = float(luminosity_distance_mpc(ZRED))
    kpc_per_arcsec = d_l / (1 + ZRED) ** 2 * 1e3 * math.pi / 648000.0      # angular-diameter distance
    print(f"z = {ZRED} (spaSED WMAP9): d_L = {d_l:.1f} Mpc, {kpc_per_arcsec:.3f} kpc/\", "
          f"age of the universe {age_of_universe_yr(ZRED) / 1e9:.2f} Gyr")
    if STELLAR["tage"] > age_of_universe_yr(ZRED) / 1e9:
        raise ValueError("tage exceeds the age of the universe")
    kpc_per_px = kpc_per_arcsec * MODEL_SCALE
    c0 = 0.5 * (GRID_N - 1)

    mass_maps, sersic_info = {}, {}
    for name, s in SOURCES.items():
        yc = c0 + s["dyx_kpc"][0] / kpc_per_px
        xc = c0 + s["dyx_kpc"][1] / kpc_per_px
        re_px = s["re_kpc"] / kpc_per_px
        frac, sub = sersic_pixel_fractions((GRID_N, GRID_N), yc, xc, s["n"], re_px, s["q"], s["pa_deg"])
        mass_maps[name] = 10.0 ** s["log_mass"] * frac
        sersic_info[name] = dict(yc_px=yc, xc_px=xc, re_px=re_px, subsampling=sub,
                                 fraction_on_grid=float(frac.sum()))
        print(f"{name}: centre (y, x) = ({yc:.2f}, {xc:.2f}) px, r_e = {re_px:.2f} px, "
              f"{100 * frac.sum():.2f}% of the light on the grid (subsampling {sub} x {sub})")
    mass_total = sum(mass_maps.values())
    if not np.all(mass_total > 0):
        raise ValueError("a pixel has no stellar mass (underflow); the per-pixel log mass would be -inf")
    logmass = np.log10(mass_total)
    print(f"logmass per pixel: {logmass.min():.2f} .. {logmass.max():.2f} "
          f"(on-grid total {np.log10(mass_total.sum()):.3f})")
    if logmass.min() <= -30.0:
        raise ValueError("logmass below the script's wide prior (-30)")
    qso_yc = c0 + QUASAR["dyx_kpc"][0] / kpc_per_px
    qso_xc = c0 + QUASAR["dyx_kpc"][1] / kpc_per_px

    # ---------------------------------------------------------------- PSFs and noise settings
    vis_zp, vis_zp_info = euclid_vis_zeropoint(bands)
    print(f"Euclid VIS zeropoint (1 e-/s) derived: {vis_zp:.3f} (NISP offsets {vis_zp_info['nisp_offsets']})")
    psf_info = {}
    for b in bands:
        b["filter"] = Filter(b["name"], data=tuple(np.loadtxt(b["filter_file"], unpack=True)))
        if b["survey"] == "LSST":
            b["psf"] = moffat_stamp(MOFFAT_FWHM, MOFFAT_BETA, b["pixel_scale"] / b["psf_supersampling"])
            b["depth"] = b["m5_visit"] + 1.25 * math.log10(b["n_visits"])
            b["nsigma"], b["kind"] = 5.0, "point"
            b["t_exp"] = b["n_visits"] * LSST_VISIT_S
            psf_info[b["name"]] = dict(type="Moffat", fwhm=MOFFAT_FWHM, beta=MOFFAT_BETA,
                                       stamp=list(b["psf"].shape))
        else:
            b["psf"], psf_info[b["name"]] = load_euclid_psf(b["psf_file"])
            if b["zp_1s"] is None:
                b["zp_1s"] = vis_zp
        b["sigma_sky"], b["depth_info"] = sky_sigma(b, b["psf"])
        b["k_e_per_maggie"] = 10.0 ** (0.4 * b["zp_1s"]) * b["t_exp"]
        ratio = GRID_N * MODEL_SCALE / b["pixel_scale"]
        if abs(ratio - round(ratio)) > 1e-9:
            raise ValueError(f"{b['name']}: the {GRID_N * MODEL_SCALE}\" footprint is not whole "
                             f"{b['pixel_scale']}\" pixels")
        b["shape"] = (int(round(ratio)),) * 2

    # ---------------------------------------------------------------- spectral model and scene
    model = build_model(ZRED, STELLAR, QUASAR, GAS_LOGU, NEBULAR_EXCLUDE, GRID_N, MODEL_SCALE, logmass,
                        (qso_yc, qso_xc))
    print(model)

    # placeholder observations on the final geometry (data enter only after the prediction)
    placeholder = ObservationSet()
    for b in bands:
        placeholder.add_band(name=b["name"], image=np.zeros(b["shape"]), uncertainty=np.ones(b["shape"]),
                             psf=b["psf"], filter=b["filter"], pixel_scale=b["pixel_scale"],
                             psf_supersampling=b["psf_supersampling"], flux_unit="maggies")
    obs_list = placeholder.prepare(model.pixel_grid)

    theta = np.asarray(model.theta, dtype=float)
    i_mass = model.theta_index["logmass"]
    i_lagn = model.theta_index["log_lagn_5500_total"]
    th_host = theta.copy()
    th_host[i_lagn] = OFF_LOG
    th_qso = theta.copy()
    th_qso[i_mass] = OFF_LOG

    def predict(th, grid_only=False):
        fn = model.predict_model_grid if grid_only else model.predict
        out, _ = fn(th, obs_list)
        return [np.asarray(o, dtype=float) for o in out]

    host = predict(th_host)
    qso = predict(th_qso)
    host_grid = predict(th_host, grid_only=True)
    qso_grid = predict(th_qso, grid_only=True)
    total = predict(theta)            # last, so model.params holds the truth
    total_grid = predict(theta, grid_only=True)
    lagn_field = np.asarray(model.params["log_lagn_5500"], dtype=float)
    # the set orders its bands by effective wavelength; back to the order of `bands` (noise draws)
    order = [placeholder.names.index(b["name"]) for b in bands]
    host, qso, host_grid, qso_grid, total, total_grid = (
        [x[i] for i in order] for x in (host, qso, host_grid, qso_grid, total, total_grid))
    for b, t, h, q in zip(bands, total, host, qso):
        dev = np.max(np.abs(t - h - q)) / np.max(t)
        if dev > 1e-4:
            warnings.warn(f"{b['name']}: host + quasar differs from the total by {dev:.1e} of the peak")

    # ---------------------------------------------------------------- noise
    obs = ObservationSet()
    summary = {}
    print(f"\n{'band':>10s} {'depth':>6s} {'sky sig':>9s} {'m_tot':>6s} {'m_host':>6s} {'m_qso':>6s} "
          f"{'SNR_opt':>8s} {'SNR_ap':>7s} {'pix SNR max':>11s}")
    for b, f, h, q in zip(bands, total, host, qso):
        k = b["k_e_per_maggie"]
        fp = np.clip(f, 0.0, None)
        electrons = rng.poisson(k * fp).astype(float)
        image = electrons / k + rng.normal(0.0, b["sigma_sky"], size=f.shape)
        err = np.sqrt(b["sigma_sky"] ** 2 + fp / k)
        b["image"], b["err"] = image, err
        obs.add_band(name=b["name"], image=image, uncertainty=err, psf=b["psf"], filter=b["filter"],
                     pixel_scale=b["pixel_scale"], psf_supersampling=b["psf_supersampling"], flux_unit="maggies")
        snr_opt = float(np.sqrt(np.sum((f / err) ** 2)))
        snr_ap = float(f.sum() / np.sqrt(np.sum(err ** 2)))
        snr_host = float(np.sqrt(np.sum((h / err) ** 2)))
        row = dict(depth_ab=b["depth"], depth_nsigma=b["nsigma"], depth_kind=b["kind"], **b["depth_info"],
                   zp_1e_per_s=b["zp_1s"], t_exp_s=b["t_exp"], sigma_sky_maggies=b["sigma_sky"],
                   k_e_per_maggie=k, mag_total=maggies_to_ab(f.sum()), mag_host=maggies_to_ab(h.sum()),
                   mag_qso=maggies_to_ab(q.sum()), qso_flux_fraction=float(q.sum() / f.sum()),
                   snr_total_matched=snr_opt, snr_total_aperture_stamp=snr_ap, snr_host_matched=snr_host,
                   snr_pixel_max=float(np.max(f / err)),
                   poisson_variance_fraction_at_peak=float((fp / k / err ** 2).max()),
                   shape=list(f.shape), pixel_scale=b["pixel_scale"])
        summary[b["name"]] = row
        print(f"{b['name']:>10s} {b['depth']:6.2f} {b['sigma_sky']:9.2e} {row['mag_total']:6.2f} "
              f"{row['mag_host']:6.2f} {row['mag_qso']:6.2f} {snr_opt:8.0f} {snr_ap:7.0f} "
              f"{row['snr_pixel_max']:11.0f}")
    print("SNR_opt: matched-filter total S/N sqrt(sum (f/err)^2); SNR_ap: whole-stamp aperture S/N "
          "(description.md proposed 1000 per band).")

    # ---------------------------------------------------------------- write
    config = dict(zred=ZRED, cosmology="WMAP9 (spased.utils.cosmology)", luminosity_distance_mpc=d_l,
                  kpc_per_arcsec=kpc_per_arcsec, grid=dict(n=GRID_N, pixel_scale=MODEL_SCALE),
                  sources=SOURCES, sersic=sersic_info, stellar=STELLAR, quasar=QUASAR,
                  quasar_centre_px=[qso_yc, qso_xc], nebular_exclude=NEBULAR_EXCLUDE, gas_logu=GAS_LOGU,
                  moffat=dict(fwhm=MOFFAT_FWHM, beta=MOFFAT_BETA, truncation=MOFFAT_TRUNCATION),
                  vis_zeropoint=dict(value=vis_zp, **vis_zp_info), psfs=psf_info, seed=args.seed,
                  x64=bool(args.x64), off_log=OFF_LOG,
                  components=("SSPStars(ssp, DelayedTauSFH, full resolution), NebularLines, NebularContinuum, "
                              "QSOGenAGN(defaults), DustAttenuation(calzetti, birth=ratio, "
                              "agn=Screen(dust4, temple21_qso)), IGMAbsorption; gas_logz tied to logzsol"),
                  coordinates=("model pixels, centres at integers, grid centre (N-1)/2; PA counter-clockwise "
                               "from +y towards -x; r_e semi-major"))
    # per band: data, error map, PSF and the noiseless truth on the observed pixels
    obs_dir = args.outdir / "observations"
    obs_dir.mkdir(parents=True, exist_ok=True)
    for k, b in enumerate(bands):
        hdr = fits.Header()
        hdr["BAND"], hdr["SURVEY"], hdr["BUNIT"] = b["name"], b["survey"], "maggies"
        hdr["FILTFILE"] = (b["filter_file"].name, "transmission curve in data/filters")
        hdr["PIXSCALE"] = (b["pixel_scale"], "arcsec/pixel")
        hdr["PSFSUPER"] = (b["psf_supersampling"], "PSF pixel scale = PIXSCALE / PSFSUPER")
        hdr["ZRED"], hdr["SEED"] = ZRED, args.seed
        hdr["DEPTH"] = (b["depth"], f"AB, {b['nsigma']:g} sigma {b['kind']}")
        hdr["SKYSIG"] = (b["sigma_sky"], "maggies per pixel")
        hdr["EPERMAG"] = (b["k_e_per_maggie"], "electrons per maggie (Poisson term)")
        hdr["COMMENT"] = "SCI = data, ERR = 1-sigma error map, PSF; MODEL/HOST/QSO = noiseless truth"
        hdus = [fits.PrimaryHDU(header=hdr)]
        for ext, arr in (("SCI", b["image"]), ("ERR", b["err"]), ("PSF", b["psf"]), ("MODEL", total[k]),
                         ("HOST", host[k]), ("QSO", qso[k])):
            hdus.append(fits.ImageHDU(np.asarray(arr, dtype=np.float64), name=ext))
        fits.HDUList(hdus).writeto(obs_dir / f"{b['name']}.fits", overwrite=True)
    print(f"\nwrote {len(bands)} band files to {obs_dir}/")

    # truth: parameter maps (model grid) and the pre-PSF model-grid images per band
    hdr = fits.Header()
    hdr["BUNIT"] = "maggies per model pixel (images)"
    hdr["PIXSCALE"] = (MODEL_SCALE, "arcsec/pixel of the model grid")
    for key in ("zred", "tage", "tau", "logzsol", "dust2", "dust_ratio", "dust4"):
        hdr[key.upper()[:8]] = float(np.ravel(model.params[key])[0])
    hdr["LAGNTOT"] = (QUASAR["log_lagn_5500"], "log_lagn_5500_total")
    hdr["LAGN_YC"], hdr["LAGN_XC"] = (qso_yc, "quasar centre, model px"), (qso_xc, "quasar centre, model px")
    hdr["OFFLOG"] = (OFF_LOG, "log amplitude of the switched-off component")
    hdr["SEED"] = args.seed
    hdr["COMMENT"] = "configuration and model: summary.json"
    hdus = [fits.PrimaryHDU(header=hdr), fits.ImageHDU(logmass, name="LOGMASS")]
    for name, m in mass_maps.items():
        hdus.append(fits.ImageHDU(m, name=f"MASS_{name.upper()}"))
    hdus.append(fits.ImageHDU(lagn_field, name="LOG_LAGN_5500"))
    for k, b in enumerate(bands):
        for key, arr in (("MODEL_GRID", total_grid[k]), ("HOST_GRID", host_grid[k]), ("QSO_GRID", qso_grid[k])):
            hdus.append(fits.ImageHDU(np.asarray(arr, dtype=np.float64), name=f"{b['name']}_{key}"))
    truth_path = args.outdir / "truth.fits"
    fits.HDUList(hdus).writeto(truth_path, overwrite=True)
    print(f"wrote {truth_path}")

    # round trip through the FITS files
    back = load_observations(obs_dir)
    if back.names != obs.names:
        raise RuntimeError(f"band files {back.names} differ from the bands {obs.names}")
    for b in bands:
        if not (np.array_equal(back.band(b["name"])["flux"], b["image"])
                and np.array_equal(back.band(b["name"])["uncertainty"], b["err"])):
            raise RuntimeError(f"{b['name']}: the FITS round trip changed the image or error map")

    with open(args.outdir / "summary.json", "w") as fh:
        json.dump(dict(config=config, model=repr(model), bands=summary,
                       inputs={e["path"]: e.get("sha256")
                               for e in json.loads(MANIFEST.read_text())["files"]}),
                  fh, indent=1, default=float)
    print(f"wrote {args.outdir / 'summary.json'}")
    if args.outdir == DATA:
        print(f"wrote {update_description()} (generated block)")

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        fig = obs.plot_thumbnails()[0, 0].figure
        fig.savefig(args.outdir / "thumbnails.png", dpi=120, bbox_inches="tight")
        print(f"wrote {args.outdir / 'thumbnails.png'}")


if __name__ == "__main__":
    main()
