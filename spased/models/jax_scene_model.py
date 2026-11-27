import warnings
import hashlib
import numpy as np
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from .parameter_layout import (ParameterLayout, pixel_block_indices,
                               free_shared_indices)
from ..likelihood.image_noise import image_noise
from ..priors import SpatialPriorSet
from .image_geometry import (overlap_matrix_1d as _physical_overlap_matrix_1d,
                             circular_aperture_weights, pixel_center,
                             covering_size, resample_flux, resample_psf)
from ..utils.jax_dtype import float_dtype as _float_dtype
from ..spectral.base import ModelComponents, OPTIONAL, pixel_param, is_model_components
from ..spectral.speculator import LN_MAGGIES_10PC_OFFSET
from ..spectral.dust_emission import _nu_weights
from ..sources.constants import to_cgs_at_10pc, ckms

# ln(Lsun / (4 pi (10 pc)^2)): line luminosity [Lsun] -> flux [erg/s/cm^2] at 10 pc
_LN_TO_CGS = float(np.log(to_cgs_at_10pc))

# FWHM (km/s) -> Gaussian sigma, for ChannelInfo.width (see spectral/base.py).
_FWHM_TO_SIGMA = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))

# ~12-point Gauss-Hermite quadrature nodes/weights (physicist's convention,
# weight function exp(-x^2)); normalized so they sum to 1, i.e. approximate
# the standard Gaussian density under x -> x0 + sqrt(2) sigma * node.
_GH_NODES_NP, _GH_WEIGHTS_NP = np.polynomial.hermite.hermgauss(12)
_GH_NORM_NP = _GH_WEIGHTS_NP / np.sqrt(np.pi)


# WMAP9 cosmology parameters for JAX-compatible luminosity distance
_H0 = 69.32  # km/s/Mpc
_Om0 = 0.2865
_c_km_s = 299792.458  # speed of light in km/s


def _luminosity_distance_mpc(z):
    """JAX-compatible luminosity distance for flat LCDM (WMAP9 parameters).

    Uses Simpson's rule integration for the comoving distance.

    Parameters
    ----------
    z : float or jnp.ndarray
        Redshift.

    Returns
    -------
    d_L : same type as z
        Luminosity distance in Mpc.
    """
    # Comoving distance via numerical integration of 1/E(z)
    # d_c = (c/H0) * integral_0^z dz' / sqrt(Om0*(1+z')^3 + (1-Om0))
    n_steps = 101  # Simpson's rule requires an even number of intervals.
    # Force the working dtype: jnp.linspace always returns the default float
    # (float64 under jax_enable_x64) regardless of `z`'s dtype, which would
    # make d_L a strong float64 scalar and promote the whole spectrum array to
    # float64 downstream (doubling memory). _float_dtype() keeps it float32
    # when sampling/estimating in single precision.
    z_grid = jnp.linspace(0.0, z, n_steps, dtype=_float_dtype())
    dz = z / (n_steps - 1)

    def e_inv(zp):
        return 1.0 / jnp.sqrt(_Om0 * (1 + zp)**3 + (1 - _Om0))

    # Simpson's rule
    y = e_inv(z_grid)
    integral = (dz / 3.0) * (y[0] + y[-1] + 4 * jnp.sum(y[1:-1:2]) + 2 * jnp.sum(y[2:-1:2]))

    d_c = (_c_km_s / _H0) * integral  # comoving distance in Mpc
    d_L = (1 + z) * d_c
    return d_L


__all__ = ["Model", "rebin_to_pixel_scale", "coarse_patch_basis"]


def array_fingerprint(a):
    """Short content hash of an array (float32 bytes), for transform checks."""
    if a is None:
        return None
    data = np.ascontiguousarray(np.asarray(a, dtype=np.float32))
    return hashlib.sha1(data.tobytes()).hexdigest()[:16]


def coarse_patch_basis(block_indices, grid_shape, patch):
    """Piecewise-constant coarse basis ``V`` of the coarse-grid correction.

    One basis vector per (block slot, patch): constant over the pixels of a
    ``patch x patch`` cell of the model grid in that slot, normalized by the
    cell's actual pixel count (edge cells may be smaller), so ``V^T V = I``.

    Parameters
    ----------
    block_indices : ndarray of shape ``(n_pix, n_block)``
        Sampling-vector index of each pixel's block entries (the
        ``mass_chol`` block layout).
    grid_shape : tuple ``(n_y, n_x)``
    patch : int
        Cell size in model pixels.

    Returns
    -------
    rows : ndarray ``(n_pix * n_block,)``
        Sampling-vector indices covered by ``V`` (slot-major).
    dof : ndarray ``(n_pix * n_block,)``
        Coarse unknown of each entry: ``slot * n_cell + cell``.
    scale : ndarray ``(n_pix * n_block,)``
        ``1 / sqrt(cell pixel count)``.
    n_coarse : int
        ``n_block * n_cell``.
    """
    idx = np.asarray(block_indices)
    n_pix, n_block = idx.shape
    n_y, n_x = grid_shape
    patch = int(patch)
    if patch < 1:
        raise ValueError("coarse correction: patch must be a positive integer")
    yy, xx = np.divmod(np.arange(n_pix), n_x)
    n_xc = -(-n_x // patch)
    n_cell = -(-n_y // patch) * n_xc
    cell = (yy // patch) * n_xc + (xx // patch)
    count = np.bincount(cell, minlength=n_cell)
    rows = idx.T.reshape(-1)
    dof = (np.arange(n_block)[:, None] * n_cell + cell[None, :]).reshape(-1)
    scale = np.tile(1.0 / np.sqrt(count[cell]), n_block)
    return rows, dof, scale, n_block * n_cell


# --- Pure JAX functions for the forward model ---

def _overlap_matrix_1d(n_in, n_out, input_scale=1.0, output_scale=None,
                       input_center=0.0, output_center=0.0):
    """1D flux-conserving area-overlap weights of shape ``(n_out, n_in)``.

    Grid edges are defined in physical coordinates by their pixel scales and
    centres. ``W[j, i]`` is physical overlap divided by ``input_scale``;
    covered input columns sum to one.  Omitting ``output_scale`` retains the
    legacy equal-footprint shape-only behavior.  Pure NumPy: prepare this
    matrix outside traced code and bake it into the compiled graph.
    """
    return _physical_overlap_matrix_1d(
        n_in, n_out, input_scale, output_scale,
        input_center, output_center)


def _rebin(model_image, wy, wx):
    """Flux-conserving exact area-overlap resampling: ``Wy @ image @ Wx.T``.

    For axis-aligned grids the 2D pixel-area overlap separates into a product
    of two 1D overlaps, so resampling reduces to two matmuls with the per-axis
    overlap matrices. This matches an exact reprojection and conserves total
    flux exactly, unlike interpolation (``jax.image.resize``) which redistributes
    flux at compact/high-frequency features.

    ``wy`` (``(ny_out, ny)``) and ``wx`` (``(nx_out, nx)``) depend only on the
    grid shapes and are precomputed once per observation in
    :meth:`Model.prepare_obs` (see :func:`_overlap_matrix_1d`).

    Parameters
    ----------
    model_image : jnp.ndarray of shape ``(ny, nx)``
    wy, wx : jnp.ndarray
        Per-axis overlap matrices.

    Returns
    -------
    rebinned : jnp.ndarray of shape ``(ny_out, nx_out)``
    """
    # Precision.HIGHEST: keep true fp32 (TF32 tensor cores add ~1e-3 relative
    # error that would poison the chi2/NUTS energy in float32 runs).
    p = jax.lax.Precision.HIGHEST
    return jnp.matmul(jnp.matmul(wy, model_image, precision=p), wx.T,
                      precision=p)


def _nearest_odd(x):
    """Nearest odd integer to ``x`` (>= 1).

    Used to keep a rebinned PSF centered: an odd kernel has its symmetric
    center on a pixel, so ``fftconvolve(mode='same')`` applies no net shift
    (an even kernel would shift the convolved image by half a pixel).
    """
    n = int(round(x))
    if n % 2 == 0:
        n = n - 1 if x < n else n + 1
    return max(1, n)


def rebin_to_pixel_scale(image, psf, new_pixel_scale, pixel_scale,
                         renormalize_psf=True, psf_odd=True):
    """Flux-conservingly rebin an image *and* its PSF to a new pixel scale.

    The science image uses exact area overlaps, while the PSF is interpolated
    at physical pixel centres to preserve its width.  This is a host-side
    preprocessing utility returning NumPy arrays, not a JIT-traced operation.
    Works in either direction.

    Output pixels have exactly ``new_pixel_scale``.  The centred output
    footprint is padded to the smallest whole-pixel shape that contains the
    input footprint.  The PSF uses the same physical scale and odd support,
    preventing the half-pixel shift caused by even convolution kernels.

    Parameters
    ----------
    image : array of shape ``(ny, nx)``
        Image to rebin, in flux (maggies) units.
    psf : array of shape ``(ky, kx)``
        PSF on the *same* ``pixel_scale`` as ``image``.
    new_pixel_scale : float
        Target pixel scale (same units as ``pixel_scale``, e.g. arcsec/pix).
    pixel_scale : float
        Current pixel scale shared by ``image`` and ``psf``.
    renormalize_psf : bool, optional
        Renormalise the rebinned PSF to sum to 1 (default True).
    psf_odd : bool, optional
        Force the rebinned PSF to odd dimensions (default True). A centered
        PSF has its peak at the footprint midpoint, which maps to a pixel
        *center* only when the output size is odd; an even output puts the
        peak on a pixel boundary and ``fftconvolve(mode='same')`` then shifts
        the convolved image by half an output pixel. Keep this on whenever the
        PSF will be convolved (the half-pixel error is largest at big
        downsample factors, where the PSF lands on a small grid).

    Returns
    -------
    image_out : np.ndarray
        Rebinned image (flux conserved).
    psf_out : np.ndarray
        Rebinned PSF (renormalised by default).
    output_pixel_scale : float
        Exactly ``new_pixel_scale`` for both returned arrays.
    """
    image = np.asarray(image, dtype=float)
    psf = np.asarray(psf, dtype=float)
    if image.ndim != 2 or psf.ndim != 2:
        raise ValueError("image and psf must both be 2D arrays")
    if new_pixel_scale <= 0 or pixel_scale <= 0:
        raise ValueError("pixel scales must be positive")

    out_shape = tuple(covering_size(n, pixel_scale, new_pixel_scale)
                      for n in image.shape)
    image_out = resample_flux(image, pixel_scale, new_pixel_scale, out_shape)
    if psf_odd:
        psf_out = resample_psf(psf, pixel_scale, new_pixel_scale,
                               normalize=renormalize_psf)
    else:
        psf_shape = tuple(covering_size(n, pixel_scale, new_pixel_scale)
                          for n in psf.shape)
        psf_out = resample_flux(psf, pixel_scale, new_pixel_scale, psf_shape)
        if renormalize_psf:
            s = psf_out.sum()
            if not np.isfinite(s) or s <= 0:
                raise ValueError("PSF must have a finite positive sum")
            psf_out = psf_out / s

    out_ky, out_kx = psf_out.shape
    if min(out_ky, out_kx) < 5:
        warnings.warn(
            f"Rebinned PSF is only {out_ky}x{out_kx} pixels: at this "
            f"downsample factor it is likely undersampled (FWHM approaching "
            f"the pixel scale), so the convolution kernel is coarse. This is a "
            f"resolution limit of the data, not a bug.",
            stacklevel=2)

    return np.asarray(image_out), np.asarray(psf_out), float(new_pixel_scale)


def _compute_filter_weights(filt_wavelength, filt_transmission, obs_wave):
    """Photon-counting (dlambda/lambda) filter weights, NOT yet normalized.

    Weights encode ``T(lambda) * dw / lambda`` for the trapezoidal rule,
    appropriate for AB photon-counting filter averaging of a spectrum
    already in maggies (per Msun, at 10 pc, rest-frame).

    Parameters
    ----------
    filt_wavelength : array
        Filter transmission curve wavelengths.
    filt_transmission : array
        Filter transmission values.
    obs_wave : jnp.ndarray of shape ``(n_wave,)``
        Observed-frame wavelengths.

    Returns
    -------
    weights : jnp.ndarray of shape ``(n_wave,)``
        Integration weights: T * dw / lambda. Caller should normalize by
        the sum to get a true filter average.
    """
    trans = jnp.interp(obs_wave,
                       jnp.array(filt_wavelength, dtype=_float_dtype()),
                       jnp.array(filt_transmission, dtype=_float_dtype()),
                       left=0.0, right=0.0)
    dw = jnp.zeros_like(obs_wave)
    dx = jnp.diff(obs_wave)
    dw = dw.at[:-1].add(dx / 2)
    dw = dw.at[1:].add(dx / 2)
    return trans * dw / obs_wave


@dataclass(frozen=True)
class PreparedFilterProjection:
    """Immutable filter constants captured by a compiled scene prediction.

    Free-redshift projections retain the full wavelength grid. Fixed-redshift
    projections may reconstruct only wavelengths with nonzero filter weights.
    """

    matrix: object
    rest_wave: object
    filters: tuple
    free_redshift: bool = False
    spectrum_fn: object = None
    luminosity_distance: object = None
    ab_zero_counts: tuple = ()
    fit_sps: object = None          # ModelComponents on a trimmed grid, if any
    full_rest_wave: object = None   # the untrimmed grid (SED photometry)
    emulator: object = None         # PhotometryEmulator replacing the SED step

    def weights_at(self, zred, full=False):
        """Filter weights at ``zred``; ``full`` for the untrimmed grid."""
        if not self.free_redshift:
            return self.matrix
        rest = (self.full_rest_wave if full and self.full_rest_wave is not None
                else self.rest_wave)
        obs_wave = rest * (1.0 + zred)
        columns = []
        for wave, transmission in self.filters:
            weights = _compute_filter_weights(wave, transmission, obs_wave)
            total = jnp.sum(weights)
            # An unsupported passband must not silently predict zero flux.
            columns.append(jnp.where(total > 0,
                                      weights / jnp.maximum(total, 1e-30),
                                      jnp.nan))
        return jnp.stack(columns, axis=1)


def _filter_project_all(log_spec_normed, combined_filter_matrix):
    """Project all pixel spectra through ALL filters in one matmul.

    Works in log-space to avoid float32 overflow: exponentiates the
    log spectrum once, then dots with normalized photon-counting filter
    weights to get observed maggies.

    Parameters
    ----------
    log_spec_normed : jnp.ndarray of shape ``(n_pix, n_wave)``
        ln of per-pixel observed-frame maggies (rest-frame sampled),
        already scaled by mass * (1+z) / (d_L/10pc)^2.
    combined_filter_matrix : jnp.ndarray of shape ``(n_wave, n_filters)``
        Stacked photon-counting filter weights T*dw/lambda, normalized
        per filter so the matmul gives filter-averaged maggies.

    Returns
    -------
    all_phot : jnp.ndarray of shape ``(n_pix, n_filters)``
        Photometric flux for every pixel in every filter, in maggies.
    """
    spec_batch = jnp.exp(jnp.clip(log_spec_normed, -87.0, 87.0))
    # Precision.HIGHEST: keep true fp32 here — the default lets Ampere+ GPUs
    # run this in TF32 (~1e-3 relative error), which is larger than sigma for
    # high-SNR pixels and poisons the chi2 / NUTS energy in float32 runs.
    return jnp.matmul(spec_batch, combined_filter_matrix,
                      precision=jax.lax.Precision.HIGHEST)


def _unpack_scene_params(theta, layout, xp=None):
    """Split theta into the per-pixel parameter dicts of the spectral model.

    The spectral model evaluates a batch of pixels, so the spatial fields
    are flattened here (a free reshape of the ``(n_y, n_x[, N])`` field, in
    pixel-major order).

    Parameters
    ----------
    theta : array of shape ``(ndim,)``
    layout : ParameterLayout
    xp : module, optional
        ``numpy`` or (default) ``jax.numpy``; see ``ParameterLayout.unpack``.

    Returns
    -------
    params : dict
        Every parameter (free from ``theta``, fixed from its ``init``):
        shared ones as ``(N,)`` arrays, spatial ones as flat
        ``(n_pix * N,)`` arrays.
    pixel_params : dict
        The same, with single-valued shared parameters as scalars, ready for
        a legacy ``sps.build_theta_batch``.
    """
    fields = layout.unpack(theta, xp=xp)
    params, pixel_params = {}, {}
    for name in layout.names:
        value = fields[name].reshape(-1)
        params[name] = value
        pixel_params[name] = (value[0] if name in layout.shared_names
                              and value.size == 1 else value)
    return params, pixel_params


def _scene_zred(params):
    """Scalar redshift from a parameter dict (0 when absent)."""
    zred_val = params.get("zred", jnp.array([0.0], dtype=_float_dtype()))
    return jnp.where(zred_val.size > 0, zred_val[0], 0.0)


def _log_flux_normalization(params, zred, lumdist=None):
    """Per-pixel ln normalization from speculator units to observed maggies.

    Converts rest-frame maggies-at-10pc per Msun to observed-frame maggies:
    ``maggies_obs = spec * mass * (1+z) / (d_L/10pc)^2``. The ``(1+z)`` is
    the L_nu -> F_nu redshift factor.

    Returns
    -------
    log_norms : jnp.ndarray of shape ``(n_pix,)``
    """
    if lumdist is None:
        lumdist = _luminosity_distance_mpc(zred)
    # Floor at 1e-5 Mpc (= 10 pc) to avoid div by zero at z=0.
    lumdist = jnp.where(lumdist > 1e-5, lumdist, 1e-5)

    # Prefer logmass (log10 Msun) to avoid exp->log round-trip.
    if "logmass" in params:
        log_mass = params["logmass"] * jnp.log(10.0)   # log10 -> ln
    else:
        log_mass = jnp.log(params["mass"])

    return log_mass + jnp.log1p(zred) - 2.0 * jnp.log(lumdist * 1e5)


def _line_filter_matrix(line_wave_obs, filters, ab_zero_counts, sigma_wave_obs=None):
    """``(n_lines, n_filters)`` weights: line flux [erg/s/cm^2] -> maggies.

    Delta-function line (``sigma_wave_obs=None``): sedpy's photon-counting
    convention, ``F T(lambda_obs) lambda_obs / ab_zero_counts``. This is the
    fast path used whenever no line in the model declares a width; it is
    unconditionally cheap, and at fixed ``zred`` is a compile-time constant.

    Finite Gaussian width (``sigma_wave_obs``, observed-frame Angstrom, one
    per line): the same photon-counting weight, convolved with a Gaussian of
    that sigma centered on ``line_wave_obs``, evaluated by ~12-point
    Gauss-Hermite quadrature. The quadrature weights sum to 1, so
    ``sigma_wave_obs = 0`` reproduces the delta-function result exactly.
    """
    if sigma_wave_obs is None:
        cols = [jnp.interp(line_wave_obs, wave, trans, left=0.0, right=0.0)
                * line_wave_obs / abc
                for (wave, trans), abc in zip(filters, ab_zero_counts)]
        return jnp.stack(cols, axis=1)

    nodes = jnp.asarray(_GH_NODES_NP * np.sqrt(2.0), dtype=_float_dtype())
    gh_norm = jnp.asarray(_GH_NORM_NP, dtype=_float_dtype())
    # (n_lines, n_nodes) quadrature abscissae around each line center.
    lam = line_wave_obs[:, None] + sigma_wave_obs[:, None] * nodes[None, :]
    cols = []
    for (wave, trans), abc in zip(filters, ab_zero_counts):
        t = jnp.interp(lam, wave, trans, left=0.0, right=0.0)   # (n_lines, n_nodes)
        weight = (t * lam / abc) * gh_norm[None, :]
        cols.append(jnp.sum(weight, axis=1))
    return jnp.stack(cols, axis=1)


def _line_sigma_wave_obs(sm, params, line_wave_obs):
    """Per-union-line Gaussian sigma in observed-frame Angstrom, or ``None``.

    ``None`` when every line in the model is a delta function
    (``ChannelInfo.width`` all ``None``), so callers can take the cheap path.
    Otherwise returns a ``(n_lines,)`` array built from ``sm.line_width``:
    ``None`` entries get sigma 0 (still exact, see :func:`_line_filter_matrix`),
    a float entry is a fixed FWHM (km/s), and a str entry is read from
    ``params`` inside the trace (a shared parameter, enforced by
    :class:`~spased.spectral.base.ModelComponents`), so gradients w.r.t. it
    work. FWHM -> sigma in wavelength is rest/observed-frame invariant
    (Delta lambda / lambda = FWHM_kms / c), so the observed-frame sigma is
    ``line_wave_obs * FWHM_kms / c / (2 sqrt(2 ln2))``.
    """
    widths = sm.line_width
    if not any(w is not None for w in widths):
        return None
    dtype = _float_dtype()
    fwhm_kms = jnp.stack([
        pixel_param(params, sm.parameters[w], 1, jnp).astype(dtype) if isinstance(w, str)
        else jnp.asarray(0.0 if w is None else float(w), dtype=dtype)
        for w in widths])
    return line_wave_obs * (fwhm_kms * (_FWHM_TO_SIGMA / ckms))


def _spectral_distance_terms(zred, lumdist=None):
    """ln continuum and ln line normalizations for a ModelComponents.

    Continuum: ``F_nu [maggies] = L_nu [Lsun/Hz] e^LN_MAGGIES_10PC (1+z) / (d_L/10pc)^2``.
    Lines: ``F [erg/s/cm^2] = L [Lsun] Lsun / (4 pi d_L^2)`` (no 1+z).
    """
    if lumdist is None:
        lumdist = _luminosity_distance_mpc(zred)
    lumdist = jnp.where(lumdist > 1e-5, lumdist, 1e-5)
    ln_dfactor = 2.0 * jnp.log(lumdist * 1e5)
    return (LN_MAGGIES_10PC_OFFSET + jnp.log1p(zred) - ln_dfactor,
            _LN_TO_CGS - ln_dfactor)


def _spectral_model_fluxes(params, sm, projection, n_pix):
    """Filter fluxes ``(n_pix, n_filters)`` in maggies from a ModelComponents.

    The spectral model returns absolute rest-frame ``L_nu`` (mass applied)
    and line luminosities. The continuum is projected with the normalized
    photon-counting weights and scaled afterwards, so the matmul stays in
    float32-safe magnitudes. Lines are delta functions in each filter unless
    a channel declares a width (``ChannelInfo.width``), in which case those
    lines are Gauss-Hermite quadrature-integrated against a Gaussian of that
    width (see :func:`_line_filter_matrix`); ``sm.line_width`` is static, so
    this adds no cost when no line in the model has a width.
    """
    # A photometry emulator (model.emulator) replaces the whole SED step.
    emulator = getattr(projection, "emulator", None)
    if emulator is not None:
        return emulator.photometry(params, n_pix, sm=sm, projection=projection)
    # The fit may run on a copy restricted to the filters' wavelength range
    # (prepare_obs); the projection matrix is built on that grid.
    if getattr(projection, "fit_sps", None) is not None:
        sm = projection.fit_sps
    out = sm.evaluate(params, n_pix=n_pix, xp=jnp)
    zred = _scene_zred(params)
    ln_cont, ln_line = _spectral_distance_terms(zred, projection.luminosity_distance)
    p = jax.lax.Precision.HIGHEST
    all_phot = jnp.matmul(out.lnu, projection.weights_at(zred),
                          precision=p) * jnp.exp(ln_cont)
    if out.line_lum is not None:
        line_obs = jnp.asarray(out.line_wave, dtype=_float_dtype()) * (1.0 + zred)
        sigma_obs = _line_sigma_wave_obs(sm, params, line_obs)
        lmat = _line_filter_matrix(line_obs, projection.filters,
                                   projection.ab_zero_counts, sigma_obs)
        all_phot = all_phot + jnp.matmul(out.line_lum, lmat,
                                         precision=p) * jnp.exp(ln_line)
    return all_phot


def _compute_filter_fluxes(theta, sps, layout, combined_filter_matrix,
                           n_pix=None):
    """Evaluate SEDs and project through filters for all pixels.

    This is the shared first half of the forward model: theta unpacking,
    spectral model (or legacy speculator) evaluation, flux normalization,
    and filter projection.

    Parameters
    ----------
    theta : jnp.ndarray of shape ``(ndim,)``
    sps : ModelComponents or JaxSpeculatorBasis
    layout : ParameterLayout
    combined_filter_matrix : PreparedFilterProjection or jnp.ndarray
    n_pix : int, optional
        Number of model pixels (default ``layout.n_pix``).

    Returns
    -------
    all_phot : jnp.ndarray of shape ``(n_pix, n_filters)``
        Photometric flux for every pixel in every filter, in maggies.
    """
    params, pixel_params = _unpack_scene_params(theta, layout)
    if n_pix is None:
        n_pix = layout.n_pix

    if is_model_components(sps):
        return _spectral_model_fluxes(params, sps, combined_filter_matrix, n_pix)

    # Pure call: build_theta_batch reads only its argument, so no traced
    # values leak into sps.params during jit tracing.
    theta_batch = sps.build_theta_batch(pixel_params)
    # Speculator returns ln of (rest-frame maggies at 10pc per Msun) at each
    # rest-frame wavelength.
    projection = combined_filter_matrix
    spectrum_fn = (projection.spectrum_fn
                   if isinstance(projection, PreparedFilterProjection) else None)
    log_spec_batch = (spectrum_fn or sps.log_spectrum_batch)(theta_batch)

    zred = _scene_zred(params)
    if isinstance(projection, PreparedFilterProjection):
        combined_filter_matrix = projection.weights_at(zred)
        lumdist = projection.luminosity_distance
    else:
        lumdist = None
    log_norms = _log_flux_normalization(params, zred, lumdist)
    log_spec_normed = log_spec_batch + log_norms[:, None]

    # Batched filter projection: one matmul for all filters.
    # combined_filter_matrix has photon-counting weights T*dw/lambda,
    # normalized so the matmul gives filter-averaged maggies directly.
    all_phot = _filter_project_all(log_spec_normed, combined_filter_matrix)

    return all_phot


def _fast_len(n):
    """Smallest 2-3-5-7-smooth integer >= ``n`` (a fast FFT length)."""
    m = max(int(n), 1)
    while True:
        k = m
        for p in (2, 3, 5, 7):
            while k % p == 0:
                k //= p
        if k == 1:
            return m
        m += 1


def _fft_shape(image_shape, psf_shape):
    """FFT grid for a linear convolution: at least the full output size (no
    wrap-around), rounded up to fast lengths."""
    return tuple(_fast_len(a + b - 1) for a, b in zip(image_shape, psf_shape))


def psf_spectrum(psf, image_shape):
    """``rfft2`` of ``psf`` on the FFT grid used for images of ``image_shape``
    (precomputed once per band in ``prepare_obs``)."""
    return jnp.fft.rfft2(psf, s=_fft_shape(image_shape, psf.shape))


def _fftconvolve_same(image, psf, psf_rfft=None):
    """``fftconvolve(image, psf, mode="same")`` on fast FFT lengths.

    Zero padding to at least the full linear-convolution size keeps it an
    exact linear convolution; the crop is ``mode="same"``'s (centred on the
    full output, offset ``(k - 1) // 2`` for a kernel of size ``k``). With
    ``psf_rfft`` (from :func:`psf_spectrum`) the PSF transform is reused.
    """
    shape = _fft_shape(image.shape, psf.shape)
    if psf_rfft is None:
        psf_rfft = jnp.fft.rfft2(psf, s=shape)
    full = jnp.fft.irfft2(jnp.fft.rfft2(image, s=shape) * psf_rfft, s=shape)
    y0, x0 = (psf.shape[0] - 1) // 2, (psf.shape[1] - 1) // 2
    return full[y0:y0 + image.shape[0], x0:x0 + image.shape[1]]


def _convolve_all(images, obs_data_list):
    """Every band's PSF convolution; bands whose PSFs share a shape (and so an
    FFT grid) go through one batched transform."""
    out = [None] * len(images)
    groups = {}
    for i, od in enumerate(obs_data_list):
        if od.get("psf_rfft") is None:
            out[i] = _fftconvolve_same(images[i], od["psf"])
        else:
            groups.setdefault(tuple(od["psf"].shape), []).append(i)
    for kshape, idx in groups.items():
        imgs = jnp.stack([images[i] for i in idx])
        shape = _fft_shape(imgs.shape[1:], kshape)
        spec = jnp.stack([obs_data_list[i]["psf_rfft"] for i in idx])
        full = jnp.fft.irfft2(jnp.fft.rfft2(imgs, s=shape) * spec, s=shape)
        y0, x0 = (kshape[0] - 1) // 2, (kshape[1] - 1) // 2
        conv = full[:, y0:y0 + imgs.shape[1], x0:x0 + imgs.shape[2]]
        for j, i in enumerate(idx):
            out[i] = conv[j]
    return out


def _integrate_pixels(convolved, obs_data):
    """The band's physical pixel integration of a convolved model image."""
    block_shape = obs_data.get("block_shape")
    if block_shape is not None:
        return convolved.reshape(block_shape).sum(axis=(1, 3))
    if obs_data["rebin_wy"] is not None:
        return _rebin(convolved, obs_data["rebin_wy"], obs_data["rebin_wx"])
    return convolved


def _project_image(model_image, obs_data):
    """Apply the band's linear convolution and physical pixel integration."""
    return _integrate_pixels(
        _fftconvolve_same(model_image, obs_data["psf"], obs_data.get("psf_rfft")), obs_data)


def jax_predict(theta, sps, obs_data_list, layout,
                combined_filter_matrix=None):
    """Pure-JAX forward model: theta -> list of predicted images.

    This function is designed to be wrapped with ``jax.jit`` and
    differentiated with ``jax.grad`` for use in HMC sampling.

    Parameters
    ----------
    theta : jnp.ndarray of shape ``(ndim,)``
        Free parameter vector.

    sps : ModelComponents or JaxSpeculatorBasis
        Per-pixel spectral model (or a legacy emulator basis).

    obs_data_list : list of dict
        Precomputed observation metadata. Each dict contains JAX arrays for
        ``psf``, ``filter_weights``, ``output_shape``.

    layout : ParameterLayout
        The scene's parameters (``Model.layout``).

    combined_filter_matrix : PreparedFilterProjection or jnp.ndarray

    Returns
    -------
    predictions : list of jnp.ndarray
        One predicted image per observation.
    """
    n_y, n_x = layout.grid_shape
    all_phot = _compute_filter_fluxes(theta, sps, layout,
                                      combined_filter_matrix)

    # PSF convolution (batched over bands with equal PSF shapes) and rebinning
    images = [all_phot[:, i].reshape(n_y, n_x) for i in range(len(obs_data_list))]
    convolved = _convolve_all(images, obs_data_list)
    return [_integrate_pixels(c, od) for c, od in zip(convolved, obs_data_list)]


def jax_predict_on_grid(theta, sps, n_filters, layout,
                        combined_filter_matrix):
    """Pure-JAX forward model on the fine model grid (no PSF or rebinning).

    Same as ``jax_predict`` but skips PSF convolution and resampling,
    returning flux images at the native model pixel scale.

    Parameters
    ----------
    theta : jnp.ndarray of shape ``(ndim,)``
    sps : ModelComponents or JaxSpeculatorBasis
    n_filters : int
        Number of filters/observations.
    layout : ParameterLayout
    combined_filter_matrix : PreparedFilterProjection or jnp.ndarray

    Returns
    -------
    predictions : list of jnp.ndarray
        One ``(n_y, n_x)`` image per filter, in maggies on the model grid.
    """
    n_y, n_x = layout.grid_shape
    all_phot = _compute_filter_fluxes(theta, sps, layout,
                                      combined_filter_matrix)
    return [all_phot[:, i].reshape(n_y, n_x) for i in range(n_filters)]


# The per-pixel block and shared-axis index tables live with the parameter
# layout (their single source of truth); these names are kept for importers.
_build_pixel_block_indices = pixel_block_indices
_free_shared_indices = free_shared_indices


def _aperture_weights(shape, scale, grid_center, position, radius,
                      oversample, label):
    """Circular-aperture pixel weights, warning if the grid truncates it."""
    half = (0.5 * shape[0] * scale, 0.5 * shape[1] * scale)
    if any(abs(p - c) + radius > h + 1e-9 * scale
           for p, c, h in zip(position, grid_center, half)):
        warnings.warn(f"Aperture extends beyond the {label} footprint; it is "
                      "truncated there.", UserWarning, stacklevel=4)
    w = circular_aperture_weights(shape, scale, grid_center, position,
                                  radius, oversample)
    if not np.any(w):
        raise ValueError(f"Aperture covers no {label} pixels")
    return w


def _sedpy_phot(wave, spectra, filters):
    """``(n_rows, n_filters)`` maggies of observed-frame f_nu ``spectra``.

    sedpy expects f_lambda in erg/s/cm^2/Angstrom and returns maggies with
    ``linear_flux=True``, as in ``SpecModel.predict_phot``.
    """
    from sedpy.observate import getSED
    from ..sources.constants import lightspeed, jansky_cgs

    wave = np.asarray(wave, dtype=float)
    spectra = np.atleast_2d(np.asarray(spectra, dtype=float))
    conversion = lightspeed / wave**2 * (3631.0 * jansky_cgs)
    return np.asarray(getSED(wave, spectra * conversion, filters,
                             linear_flux=True)).reshape(len(spectra),
                                                        len(filters))


_PARAM_SECTIONS = ("shared", "spatial", "parametric")


def _scene_param_sections(components, params):
    """``(flat, sources, shared_entries)`` from a model's params: the flat ``scene_configs`` settings, the
    parametric sources and their parameters' shared-config entries. Takes the sectioned form
    ``{"shared", "spatial", "parametric"}`` or the former flat form ``{name: {"spatial", ...}}``."""
    if not isinstance(params, dict):
        raise TypeError("Model: params must be a dict {'shared': ..., 'spatial': ..., 'parametric': ...}")
    sectioned = bool(params) and set(params) <= set(_PARAM_SECTIONS) and all(
        isinstance(v, dict) for v in params.values())
    if not sectioned:
        return dict(params), [], {}
    flat = {}
    for section, spatial in (("shared", False), ("spatial", True)):
        for name, st in (params.get(section) or {}).items():
            if not isinstance(st, dict):
                raise TypeError(f"params[{section!r}][{name!r}] must be a dict with keys free, init, prior")
            if "spatial" in st and bool(st["spatial"]) != spatial:
                other = "spatial" if st["spatial"] else "shared"
                raise ValueError(f"params[{section!r}][{name!r}]: 'spatial' {st['spatial']} contradicts its "
                                 f"section; move it to params[{other!r}]")
            if name in flat:
                raise ValueError(f"{name!r} is in both params['shared'] and params['spatial']")
            flat[name] = {**{k: v for k, v in st.items() if k != "spatial"}, "spatial": spatial}
    sources, extra = [], {}
    if params.get("parametric"):
        from .source_profiles import parametric_configs
        sources, extra = parametric_configs(params["parametric"])
        sm_params = getattr(components, "parameters", {}) or {}
        for src in sources:
            if src.field in flat:
                raise ValueError(f"{src.field!r} is generated by a parametric source; remove it from "
                                 "params['shared'] / params['spatial']")
            if src.field not in sm_params:
                raise KeyError(f"params['parametric']: {src.field!r} is not a parameter of the spectral model")
            clash = sorted(n for n in src.input_names() if n in flat or n in sm_params)
            if clash:
                raise ValueError(f"params['parametric'][{src.field!r}]: its parameter names {clash} are "
                                 "spectral-model parameters")
            flat[src.field] = {"spatial": True, "free": False, "init": 0.0}     # generated; init unused
    return flat, sources, extra


class Model:
    """The scene model: spectral components, parameters, grid and spatial priors.

    A JAX-differentiable, spatially resolved SED model. Parameters are stored
    in their field shapes by a
    :class:`~spased.models.parameter_layout.ParameterLayout` (``model.layout``):
    shared ones as ``(N,)`` vectors, spatial ones as ``(n_y, n_x)`` maps
    (``(n_y, n_x, N)`` with ``N`` components per pixel). Flattening happens
    only at the numerical boundary, the free-parameter vector ``theta`` that
    the samplers and optimizers work on.

    Parameters
    ----------
    components : ModelComponents
        The per-pixel spectral model (emitters, stages and ties).

    params : dict
        ``{"shared": {...}, "spatial": {...}, "parametric": {...}}`` (each
        section optional):

        - ``shared`` / ``spatial``: ``{name: {"free", "init", "prior"}}`` per
          spectral-model parameter, one value for the scene / one per pixel
          (settings as in :meth:`ModelComponents.scene_configs`, without the
          ``spatial`` key). Fixed ``init`` values are the model's actual values;
          free ``init`` values are provisional starting values (finite and
          inside the prior) until initialization replaces them. ``init`` of a
          spatial parameter may be an ``(n_y, n_x[, N])`` array.
        - ``parametric``: ``{field: {"model": ..., "model_params": {...}}}``, a
          per-pixel field generated by a parametric source
          (:mod:`spased.models.source_profiles`; ``"model"``: ``"point"``, a
          profile class or instance), with the source's parameters as
          ``{parameter: {"free", "init", "prior"}}`` (e.g. ``total``, ``yc``,
          ``xc``). They become shared scene parameters named
          ``<field>_<parameter>``; the field itself is never sampled.

        The former flat form ``{name: {"spatial", "free", "init", "prior"}}``
        is still accepted.

    pixel_grid : PixelGrid
        Model pixel grid (shape, pixel scale, sky footprint).

    spatial_priors : SpatialPrior, list or SpatialPriorSet, optional
        Priors over the parameter maps (:class:`~spased.priors.ContinuityPrior`,
        :class:`~spased.priors.RadialDecayPrior`, ...). Checked against the
        parameters here: at most one spatial prior per parameter, each on a
        free spatial map.

    emulator : PhotometryEmulator, optional
        An already-built per-run photometry emulator replacing the spectral
        calculation in the forward model (``prepare_model`` builds, loads or
        validates one; None: the full spectral model).

    extra_shared : dict, optional
        Additional shared-config entries outside the spectral model (e.g.
        :func:`~spased.priors.radial_center_config`, or the luminosity and
        centre of a parametric source).


    verbose : int or bool, optional
        Default output level of the fitting functions this model is passed
        to (their ``verbose=None``): 0 / False silent, 1 / True (default)
        progress bars and short summaries, 2 / ``"debug"`` full diagnostics.

    trim_wavelengths : bool, optional
        Fit the spectral model on the rest-frame range the filters can see
        (default); displayed spectra keep the full grid.

    Attributes
    ----------
    layout : ParameterLayout
    params : dict of str -> ndarray
        Current parameter values, field-shaped. :meth:`set_parameters` writes
        the free ones; :attr:`theta` packs them. Fixed parameters always
        enter the model at their configured ``init``.
    components : ModelComponents
    spatial_priors : SpatialPriorSet or None
    """

    def __init__(self, components, params, pixel_grid, spatial_priors=None,
                 emulator=None, extra_shared=None, verbose=True, trim_wavelengths=True):
        if not hasattr(components, "scene_configs"):
            raise TypeError("Model: components must be a ModelComponents (spectral "
                            "components and their ties); for prepared shared/spatial "
                            "configs use Model.from_configs")
        if not isinstance(params, dict):
            raise TypeError("Model: params must be a dict {name: settings}")
        flat, derived_fields, extra = _scene_param_sections(components, params)
        clash = sorted(set(extra) & set(extra_shared or {}))
        if clash:
            raise ValueError(f"Model: {clash} given both by a parametric source and in extra_shared")
        shared, spatial = components.scene_configs(flat, extra_shared={**dict(extra_shared or {}), **extra})
        self._setup(shared, spatial, pixel_grid, components, spatial_priors, emulator,
                    verbose, trim_wavelengths, derived_fields)
        self.param_settings = {k: dict(v) for k, v in params.items()}

    @classmethod
    def from_configs(cls, shared_config, spatial_config, pixel_grid, components=None,
                     spatial_priors=None, emulator=None, verbose=True,
                     trim_wavelengths=True, derived_fields=None):
        """A model from prepared ``(shared_config, spatial_config)``
        (Prospector-style specs, e.g. from
        :meth:`ModelComponents.scene_configs`). ``components`` may be omitted
        when the spectral source is passed to every call (legacy emulator
        bases). ``derived_fields``: bound parametric sources
        (:mod:`spased.models.source_profiles`) whose parameters are already in
        ``shared_config`` and whose fields are fixed spatial entries."""
        self = cls.__new__(cls)
        self._setup(shared_config, spatial_config, pixel_grid, components, spatial_priors,
                    emulator, verbose, trim_wavelengths, derived_fields)
        self.param_settings = None
        return self

    def _setup(self, shared, spatial, pixel_grid, components, spatial_priors, emulator,
               verbose, trim_wavelengths, derived_fields=None):
        from ..priors.base import SpatialPriorSet
        self.pixel_grid = pixel_grid
        self.verbose = verbose
        self.trim_wavelengths = trim_wavelengths
        self.components = components
        # Optional PhotometryEmulator (build_photometry_emulator) replacing
        # the spectral model in the forward model; None = full model.
        self.emulator = emulator
        self.layout = ParameterLayout(shared, spatial,
                                      (pixel_grid.n_y, pixel_grid.n_x),
                                      derived=derived_fields)
        self.params = self.layout.initial_params()
        self.initial_theta = self.theta.copy()
        if spatial_priors is not None and not isinstance(spatial_priors, SpatialPriorSet):
            spatial_priors = SpatialPriorSet(spatial_priors)
        if spatial_priors is not None:
            spatial_priors.validate(self.layout)
        self.spatial_priors = spatial_priors

        # Cache for precomputed observation data (populated by prepare_obs)
        self._obs_data_cache = None
        self._combined_filter_matrix = None
        self._obs_cache_key = None
        # bands that see a component outside its valid_wave (set by prepare_obs)
        self.wave_support = []

    # ------------------------------------------------------------------
    # Parameter state
    # ------------------------------------------------------------------

    @property
    def ndim(self):
        """Number of free parameters (length of ``theta``)."""
        return self.layout.ndim

    @property
    def theta_index(self):
        """``{name: slice}`` of the free parameters in ``theta``."""
        return self.layout.theta_index

    @property
    def theta(self):
        """Current free parameters as the flat vector (see ``ParameterLayout``)."""
        return self.layout.pack(self.params)

    def set_parameters(self, theta):
        """Write the free parameters in ``theta`` into :attr:`params` (and the
        derived fields generated from them).

        Parameters
        ----------
        theta : array of shape ``(ndim,)``
        """
        fields = self.layout.unpack(np.asarray(theta, dtype=float), xp=np)
        for name in self.layout.free_names + self.layout.derived_names:
            self.params[name] = fields[name]

    @property
    def free_params(self):
        return list(self.layout.free_names)

    @property
    def fixed_params(self):
        return [n for n in self.layout.names if not self.layout.is_free(n)]

    def theta_labels(self):
        """One label per ``theta`` entry (``name[iy,ix]`` for maps)."""
        return self.layout.labels()

    @property
    def _shared_param_names(self):
        return list(self.layout.shared_names)

    @property
    def _spatial_param_names(self):
        return list(self.layout.spatial_names)

    @property
    def _spatial_n_per_pixel(self):
        return self.layout.n_per_pixel

    @property
    def _n_pix(self):
        return self.layout.n_pix

    def __repr__(self):
        return f"Model\n{self.layout.describe()}"

    _CACHES = ("_obs_data_cache", "_combined_filter_matrix", "_obs_cache_key", "_sps_ref",
               "_full_filter_matrix")

    def __getstate__(self):
        # prepared observation constants are rebuilt on demand (prepare_obs)
        state = dict(self.__dict__)
        for k in self._CACHES:
            state.pop(k, None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._obs_data_cache = None
        self._combined_filter_matrix = None
        self._obs_cache_key = None

    def fingerprint(self):
        """Content hash of everything that defines the model's posterior
        apart from the data: parameter layout (names, shapes, fixed values,
        free/fixed, priors), current free values, grid, spectral components,
        spatial priors and the emulator. Used for stage compatibility and
        compiled-target reuse (an in-place change gives a new value)."""
        from ..utils.fingerprint import model_fingerprint
        return model_fingerprint(self)

    def prepare_obs(self, observations, sps):
        """Validate physical grids and cache immutable projection constants.

        Grids share their midpoint unless ``spatial_offset`` is specified.
        Different footprints require ``allow_partial_overlap=True``; this
        explicitly permits a model halo or a cropped observation. There is
        zero emission outside the model footprint, including for convolution.
        Content-based cache keys detect changed filters, PSFs, scales, shapes,
        and SPS wavelength grids on every public prediction call.
        """
        if not observations:
            raise ValueError("At least one image observation is required")
        if sps is None:
            sps = self.components
        if sps is None:
            raise ValueError("A spectral source is required to prepare observations")
        layout = self.layout
        if "zred" in layout.spatial_names:
            raise ValueError("zred must be a shared scalar parameter")
        zred_init = (float(layout.spec("zred").init[0]) if "zred" in layout
                     else 0.0)
        if not np.isfinite(zred_init) or zred_init < 0:
            raise ValueError("zred must be finite and nonnegative")
        free_zred = layout.is_free("zred")
        spectral = is_model_components(sps)
        rest_wave = np.asarray(sps.wave if spectral else sps.wavelengths)
        if (rest_wave.ndim != 1 or rest_wave.size < 2
                or not np.all(np.isfinite(rest_wave))
                or rest_wave[0] <= 0 or np.any(np.diff(rest_wave) <= 0)):
            raise ValueError("SPS wavelengths must be finite, positive and increasing")
        grid = self.pixel_grid
        n_y, n_x = grid.n_y, grid.n_x
        center = getattr(grid, "center", (0.0, 0.0))
        digest = hashlib.sha256()

        def hash_array(value):
            array = np.ascontiguousarray(value)
            digest.update(str((array.shape, array.dtype.str)).encode())
            digest.update(array.tobytes())

        hash_array(rest_wave)
        hash_array([n_y, n_x, grid.pixel_scale, *center, zred_init, free_zred])
        digest.update(str((id(sps), str(_float_dtype()),
                           bool(getattr(self, "trim_wavelengths", False)),
                           id(getattr(self, "emulator", None)))).encode())
        for obs in observations:
            obs.rectify()
            if not np.isclose(obs.model_pixel_scale, grid.pixel_scale,
                              rtol=1e-8, atol=0):
                raise ValueError("Observation model_pixel_scale differs from PixelGrid")
            if obs.pixel_scale < grid.pixel_scale * (1.0 - 1e-8):
                raise ValueError("The model grid must be at least as fine as each observation")
            offset = getattr(obs, "spatial_offset", (0.0, 0.0))
            if len(offset) != 2 or not np.all(np.isfinite(offset)):
                raise ValueError("spatial_offset must be a finite (y, x) pair")
            hash_array([*obs.flux.shape, obs.pixel_scale, obs.model_pixel_scale,
                        *offset, getattr(obs, "allow_partial_overlap", False)])
            hash_array(obs.psf)
            hash_array(obs._filter.wavelength)
            hash_array(obs._filter.transmission)
        key = digest.digest()
        if key == self._obs_cache_key:
            self._sps_ref = sps
            return

        ref_wave = jnp.asarray(rest_wave, dtype=_float_dtype()) * (1 + zred_init)
        if spectral:
            self.wave_support = self._check_wave_support(sps, observations, zred_init,
                                                         free_zred)
        fit_sps = None
        if spectral and getattr(self, "trim_wavelengths", False):
            fit_sps = self._trimmed_spectral_model(sps, observations, zred_init,
                                                   free_zred)
        fit_wave = rest_wave if fit_sps is None else np.asarray(fit_sps.wave)
        ref_wave_fit = jnp.asarray(fit_wave, dtype=_float_dtype()) * (1 + zred_init)
        obs_data_list = []
        combined_cols = []
        combined_fit_cols = []
        filters = []
        ab_zero_counts = []
        for obs in observations:
            filt = obs._filter
            ab_zero_counts.append(float(filt.ab_zero_counts))
            filter_wave = np.asarray(filt.wavelength)
            transmission = np.asarray(filt.transmission)
            if (filter_wave.ndim != 1 or filter_wave.size < 2
                    or transmission.shape != filter_wave.shape
                    or not np.all(np.isfinite(filter_wave))
                    or not np.all(np.isfinite(transmission))
                    or np.any(np.diff(filter_wave) <= 0)
                    or np.any(transmission < 0)):
                raise ValueError("Filter wavelengths/transmission must be finite and ordered")
            filters.append((jnp.asarray(filter_wave, dtype=_float_dtype()),
                            jnp.asarray(transmission, dtype=_float_dtype())))
            weights = _compute_filter_weights(
                filter_wave, transmission, ref_wave)
            wsum = float(jnp.sum(weights))
            if not np.isfinite(wsum) or wsum <= 0:
                raise ValueError(f"Filter {obs.filter_name!r} has no SPS wavelength coverage")
            norm_weights = weights / wsum
            norm_fit = norm_weights
            if fit_sps is not None:
                weights_fit = _compute_filter_weights(
                    filter_wave, transmission, ref_wave_fit)
                wsum_fit = float(jnp.sum(weights_fit))
                if not np.isfinite(wsum_fit) or wsum_fit <= 0:
                    raise ValueError(f"Filter {obs.filter_name!r} has no coverage "
                                     "on the trimmed fit grid")
                norm_fit = weights_fit / wsum_fit
            out_shape = tuple(obs.flux.shape)
            offset = getattr(obs, "spatial_offset", (0.0, 0.0))
            wy = _overlap_matrix_1d(n_y, out_shape[0], grid.pixel_scale,
                                    obs.pixel_scale, center[0], center[0] + offset[0])
            wx = _overlap_matrix_1d(n_x, out_shape[1], grid.pixel_scale,
                                    obs.pixel_scale, center[1], center[1] + offset[1])
            if not getattr(obs, "allow_partial_overlap", False):
                ratio = obs.pixel_scale / grid.pixel_scale
                equal_footprints = all(
                    np.allclose(w.sum(axis=0), 1, rtol=1e-8, atol=1e-8)
                    and np.allclose(w.sum(axis=1), ratio, rtol=1e-8, atol=1e-8)
                    for w in (wy, wx))
                if not equal_footprints:
                    raise ValueError(
                        "Model and observation footprints differ. Check shapes, "
                        "pixel scales and spatial_offset, or explicitly set "
                        "allow_partial_overlap=True for a halo/crop.")
            if not np.any(wy) or not np.any(wx):
                raise ValueError("Model and observation footprints do not overlap")
            identity = (wy.shape[0] == wy.shape[1] and wx.shape[0] == wx.shape[1]
                        and np.allclose(wy, np.eye(n_y), rtol=0, atol=1e-12)
                        and np.allclose(wx, np.eye(n_x), rtol=0, atol=1e-12))
            if identity:
                rebin_wy = rebin_wx = None
            else:
                rebin_wy = jnp.asarray(wy, dtype=_float_dtype())
                rebin_wx = jnp.asarray(wx, dtype=_float_dtype())
            block_shape = None
            if n_y % out_shape[0] == 0 and n_x % out_shape[1] == 0:
                fy, fx = n_y // out_shape[0], n_x // out_shape[1]
                if (np.allclose(wy, np.repeat(np.eye(out_shape[0]), fy, axis=1), rtol=0, atol=1e-12)
                        and np.allclose(wx, np.repeat(np.eye(out_shape[1]), fx, axis=1), rtol=0, atol=1e-12)):
                    block_shape = (out_shape[0], fy, out_shape[1], fx)
            psf_j = jnp.array(obs.psf, dtype=_float_dtype())
            obs_data_list.append({
                "psf": psf_j,
                "psf_rfft": psf_spectrum(psf_j, (n_y, n_x)),
                "filter_weights": norm_fit,
                "output_shape": out_shape,
                "rebin_wy": rebin_wy,
                "rebin_wx": rebin_wx,
                "block_shape": block_shape,
            })
            combined_cols.append(norm_weights)
            combined_fit_cols.append(norm_fit)

        # (n_wave, n_filters) — one matmul replaces N per-filter projections.
        # Cast to the working dtype so the projection matmul keeps the big
        # (n_pix, n_wave) spectrum array in float32 (no float64 promotion).
        matrix = jnp.stack(combined_cols, axis=1).astype(_float_dtype())
        # Retain full-grid weights for extracting SED photometry. The fit may
        # use a wavelength subset, but displayed spectra use the full grid.
        self._full_filter_matrix = matrix
        if fit_sps is not None:
            matrix = jnp.stack(combined_fit_cols, axis=1).astype(_float_dtype())
        spectrum_fn = None
        # Legacy emulator bases can evaluate only the in-filter wavelengths.
        # A ModelComponents needs its full grid (energy balance, young split).
        if (not free_zred and not spectral
                and hasattr(sps, "prepare_wavelength_subset")):
            indices = np.flatnonzero(np.any(np.asarray(matrix) != 0, axis=1))
            spectrum_fn = sps.prepare_wavelength_subset(indices)
            matrix = matrix[indices]
        self._combined_filter_matrix = PreparedFilterProjection(
            matrix, jnp.asarray(fit_wave, dtype=_float_dtype()), tuple(filters),
            free_zred, spectrum_fn,
            None if free_zred else _luminosity_distance_mpc(zred_init),
            tuple(ab_zero_counts), fit_sps=fit_sps,
            full_rest_wave=(None if fit_sps is None
                            else jnp.asarray(rest_wave, dtype=_float_dtype())),
            emulator=self._checked_emulator(observations, zred_init, free_zred))
        self._obs_data_cache = tuple(obs_data_list)
        self._obs_cache_key = key
        self._sps_ref = sps

    def predict(self, theta, observations, sps=None, **extras):
        """Generate 2D model image predictions using JAX.

        This host-side adapter validates/caches observations and updates the
        parameter state (:attr:`params`). For JIT/autodiff use
        ``jax_predict`` with prepared constants, or ``build_log_posterior_fn``
        for inference.

        Parameters
        ----------
        theta : ndarray or jnp.ndarray of shape ``(ndim,)``
        observations : list of ImageObservation
        sps : ModelComponents or JaxSpeculatorBasis

        Returns
        -------
        predictions : list of jnp.ndarray
        mfrac : float
        """
        if sps is None:
            sps = getattr(self, "_sps_ref", None)
            sps = self.components if sps is None else sps

        self.prepare_obs(observations, sps)

        self.set_parameters(np.asarray(theta))

        theta_jax = jnp.array(theta, dtype=_float_dtype())

        predictions = jax_predict(theta_jax, sps, self._obs_data_cache,
                                  self.layout, self._combined_filter_matrix)

        return predictions, 1.0

    def predict_model_grid(self, theta, observations, sps=None, **extras):
        """Predict flux images on the fine model grid (no PSF or rebinning).

        Parameters
        ----------
        theta : ndarray or jnp.ndarray of shape ``(ndim,)``
        observations : list of ImageObservation
        sps : ModelComponents or JaxSpeculatorBasis

        Returns
        -------
        predictions : list of jnp.ndarray
            One ``(n_y, n_x)`` image per observation, in maggies.
        mfrac : float
        """
        if sps is None:
            sps = getattr(self, "_sps_ref", None)
            sps = self.components if sps is None else sps

        self.prepare_obs(observations, sps)

        self.set_parameters(np.asarray(theta))

        theta_jax = jnp.array(theta, dtype=_float_dtype())

        predictions = jax_predict_on_grid(
            theta_jax, sps, len(observations), self.layout,
            self._combined_filter_matrix)

        return predictions, 1.0

    def build_log_posterior_fn(self, observations, sps, spatial_priors=None,
                               barrier_k=None,
                               mass_chol=None,
                               shared_coupling=None,
                               coarse_correction=None,
                               u_ref=None,
                               include_transform_jacobian=True,
                               amplitude_map=None):
        """Build a pure JAX log-posterior function for HMC sampling.

        The returned log-posterior operates in **unconstrained space** via
        smooth bijections (sigmoid for doubly-bounded, exp/neg-exp for
        one-sided bounds). NUTS samples over all of R^n; the transform
        and its log-Jacobian are applied internally.

        Optional reparameterizations can be layered on top of the bijection
        to improve HMC geometry on correlated posteriors:

        - ``mass_chol`` applies a per-pixel block-diagonal linear transform
          ``u = L^{-T} w`` to the spatial parameter axis. With ``L`` chosen
          as the Cholesky of an estimated per-pixel mass matrix, this makes
          NUTS effectively use a block-diagonal IMM while it still sees
          identity. Two block layouts are accepted and auto-detected from
          ``mass_chol.shape[1]``: the single-component block (one row per
          ``n_per_pixel == 1`` spatial param) or the **full** per-pixel block
          (``sum(n_per_pixel)`` rows, including multi-component params such as
          ``logsfr_ratios``), as produced by ``estimate_gn_block_diag_imm``.

        - ``shared_coupling`` (experimental; requires ``mass_chol``) extends
          the block transform to the free shared parameters and their
          coupling to every pixel:

              ``u_s = L_S^{-T} w_s``,  ``u_i = L_i^{-T} w_i - K_i u_s``.

          ``K_i`` is the change in pixel ``i``'s parameters that compensates
          a unit change of the shared parameters at the photometry level, so
          moving ``w_s`` moves along the shared-population/pixel degeneracy
          (e.g. a global mass-to-light shift) instead of across it. ``L_S`` is
          the Cholesky factor of the curvature along those combined
          directions. The transform is linear with a constant Jacobian (the
          posterior is unchanged). Build it with
          ``estimate_gn_block_diag_imm_fast(..., shared_coupling=True)``.

        - ``coarse_correction`` applies a coarse-grid (two-level) correction
          in the sampling coordinates, before ``mass_chol``:

              ``z = T y``,  ``T = I + V (S^{-1/2} - I) V^T``,

          with ``V`` piecewise constant over ``patch x patch`` cells of the
          model grid, one column per (block slot, cell)
          (:func:`coarse_patch_basis`), and ``S = V^T A V`` the coarse
          curvature of the posterior in the ``mass_chol`` coordinates. It
          gives span(V) unit curvature and leaves its complement unchanged.
          Per-pixel blocks cannot see curvature that adds up coherently over
          many pixels (through the PSF, or a GMRF holding smooth faint-region
          modes); this targets those smooth, extended directions. ``T`` is
          linear (constant Jacobian), so the posterior is unchanged. Build it
          with :func:`~spased.fitting.jax_sampling.estimate_coarse_correction`
          using the same ``mass_chol`` (and reference point).

        - ``u_ref`` recenters everything on a reference point (typically the
          MAP). This is a pure numerical-precision device — the posterior is
          unchanged — but it is what makes **float32 sampling** viable:

          * The sampling variable becomes the *offset* from ``u_ref``, so
            leapfrog positions are O(posterior width) instead of
            O(|u_map|) (or O(|L^T u_map|) under ``mass_chol``, which can
            reach 1e3-1e4 where float32 position updates quantize badly).
          * The data term is evaluated in **delta-chi2 form**: with
            reference predictions ``pred_ref`` precomputed at ``u_ref``,
            ``lnp_data = -sum[r_ref*(pred-pred_ref)/sigma^2
            + 0.5*(pred-pred_ref)^2/sigma^2]``, which equals
            ``-0.5*(chi2 - chi2_ref)`` exactly but never forms the O(1e4-1e6)
            chi2 total, so every summand stays small in float32.
          * The (constant) parameter-prior, jacobian, and spatial-prior values
            at ``u_ref`` are subtracted, so the returned log-posterior is ~0
            at the reference instead of O(1e4).

          The dropped constant is exposed as ``log_posterior_fn.lnp_offset``
          (raw lnp = returned lnp + offset).

        Parameters
        ----------
        observations : list of ImageObservation
        sps : ModelComponents or JaxSpeculatorBasis
        spatial_priors : SpatialPriorSet, optional
            Spatial priors (GMRF, radial AGN, etc.)
        barrier_k : ignored, kept for backward compatibility
        mass_chol : ndarray of shape ``(n_pix, n_block, n_block)``, optional
            Lower-triangular Cholesky factors of per-pixel mass matrix
            blocks. If supplied, the spatial axes of the sampling
            variable are interpreted in ``w`` coordinates and converted via
            ``u = L^{-T} w`` before the bijection.
        shared_coupling : dict, optional
            ``info["shared_coupling"]`` from
            ``estimate_gn_block_diag_imm_fast(..., shared_coupling=True)``;
            needs keys ``K`` ``(n_pix, n_block, n_shared)``, ``L_S``
            ``(n_shared, n_shared)`` lower-triangular, ``shared_indices`` and
            ``block_param_layout`` (validated against this model and
            ``mass_chol``).
        coarse_correction : dict, optional
            From :func:`~spased.fitting.jax_sampling.estimate_coarse_correction`:
            ``S`` ``(n_coarse, n_coarse)``, ``patch``, ``grid_shape``,
            ``block_param_layout`` and optionally ``eig_floor`` (eigenvalues
            of ``S`` below it are raised to it; default 1e-6) and
            ``mass_chol_fingerprint`` (a warning is issued if it does not
            match the supplied ``mass_chol``).
        u_ref :ndarray of shape ``(ndim,)`` or ``"init"``, optional
            Reference point in **bare-bijection** unconstrained space (e.g.
            ``opt_result["u_map"]`` from :func:`run_jax_optimize`). The
            string ``"init"`` uses the model's current ``theta``. Enables
            the centering described above. Default None (no centering).
        include_transform_jacobian : bool, optional
            Include ``log|d theta / d u|`` in the returned density. Keep the
            default ``True`` for sampling in unconstrained coordinates. Set
            it to ``False`` to optimize the posterior density defined in
            physical parameter space while retaining this parameterization.
        amplitude_map : dict, optional
            From :func:`~spased.models.amplitude_map.build_amplitude_map`:
            amplitude parameters (``logmass``, ``log_lagn_5500``, ...) get a
            flux-level bare coordinate, ``~`` their bijection coordinate below
            the noise and linear in the amplitude above it (an exact,
            triangular change of variables; the posterior is unchanged). It
            becomes the bare ``u`` of those entries, so ``mass_chol``,
            ``shared_coupling``, ``coarse_correction`` and ``u_ref`` must be
            estimated with the same map.

        Returns
        -------
        log_posterior_fn : callable
            ``f(u) -> float`` where ``u`` lives in (sampling) unconstrained
            space. When ``u_ref`` is set, carries an ``lnp_offset`` float
            attribute (the dropped constant). Its ``physical`` callable
            evaluates the posterior directly at ``theta``, without a
            transform Jacobian. It carries its own ``lnp_offset`` and
            ``bounds`` for bounded MAP optimization. Its ``log_prior`` and
            ``log_likelihood`` callables take the same ``u`` and sum to it:
            the priors plus the bijection log-Jacobian, and the data term
            (both relative to the reference when centered).
        constrain_fn : callable
            ``f(u) -> theta`` maps unconstrained to physical parameters.
        unconstrain_fn : callable
            ``f(theta) -> u`` maps physical parameters to unconstrained.
            For doubly bounded parameters, numerical endpoints are moved
            inward by 1e-4 of the interval before conversion. Interior
            values retain their inverse; the sampling transform is unchanged.
        """
        self.prepare_obs(observations, sps)
        layout = self.layout

        # Independent Gaussian pixel noise is the only image noise model;
        # image_noise rejects anything it cannot represent (covariance,
        # outliers, parameter-dependent variance) rather than ignoring it.
        # Masked pixels get zero flux (masked NaNs removed) and zero weight.
        obs_flux_list, obs_w_list = [], []
        for obs in observations:
            noise = image_noise(obs, layout)
            obs_flux_list.append(noise.flux_image(obs))
            obs_w_list.append(noise.weight_image(obs))

        # Prior bounds over all of theta (the layout is their one definition).
        all_lo, all_hi = layout.bounds()

        # ---- Build per-dimension transform type as an integer code ----
        # 0 = unbounded (identity), 1 = both bounds (sigmoid),
        # 2 = lower-only (exp shift), 3 = upper-only (neg-exp shift)
        fin_lo = np.isfinite(all_lo)
        fin_hi = np.isfinite(all_hi)
        invalid_bounds = fin_lo & fin_hi & (all_hi <= all_lo)
        if np.any(invalid_bounds):
            bad = np.flatnonzero(invalid_bounds).tolist()
            raise ValueError(f"Prior upper bound must exceed lower bound at {bad}")
        ttype = np.zeros(layout.ndim, dtype=np.int32)
        ttype[fin_lo & fin_hi] = 1
        ttype[fin_lo & ~fin_hi] = 2
        ttype[~fin_lo & fin_hi] = 3
        ttype_j = jnp.array(ttype)

        # Precompute widths for doubly-bounded dims (safe default 1 elsewhere)
        widths = np.where(ttype == 1, all_hi - all_lo, 1.0)
        # XLA evaluates both arms of ``where``. Keep inactive expressions
        # finite so an identity transform cannot acquire NaN tangents from an
        # unused expression involving an infinite bound.
        safe_lo = np.where(fin_lo, all_lo, 0.0)
        safe_hi = np.where(fin_hi, all_hi, 0.0)
        lo_j = jnp.array(safe_lo, dtype=_float_dtype())
        hi_j = jnp.array(safe_hi, dtype=_float_dtype())
        w_j = jnp.array(widths, dtype=_float_dtype())
        log_w_j = jnp.log(w_j)  # precompute for Jacobian

        # ---- Bijection: unconstrained u <-> constrained theta ----
        def constrain(u):
            """Map unconstrained u -> constrained theta (per-element)."""
            sig_u = jax.nn.sigmoid(u)
            # type 0: theta = u
            # type 1: theta = lo + width * sigmoid(u)
            # type 2: theta = lo + exp(u)
            # type 3: theta = hi - exp(-u)
            lower_exp = jnp.exp(jnp.where(ttype_j == 2, u, 0.0))
            upper_exp = jnp.exp(jnp.where(ttype_j == 3, -u, 0.0))
            theta = jnp.where(ttype_j == 1, lo_j + w_j * sig_u,
                    jnp.where(ttype_j == 2, lo_j + lower_exp,
                    jnp.where(ttype_j == 3, hi_j - upper_exp,
                              u)))
            return theta

        def unconstrain(theta):
            """Map theta -> u, using finite interior starts at endpoints."""
            # Normalized position in [0,1] for doubly-bounded dims
            t = (theta - lo_j) / w_j
            limits = jnp.finfo(theta.dtype)
            t_safe = jnp.clip(t, limits.tiny, 1.0 - limits.eps / 2)
            # A boundary MAP has no finite logit. Using finfo.tiny at the
            # lower bound gives u ~ -87 in float32, deep in a numerically
            # saturated tail. Use a modest interior initialization on BOTH
            # sides (|u| ~ 9.21), without clipping valid near-boundary values.
            # This only chooses a start/reference for numerical endpoints;
            # constrain() and the NUTS log-Jacobian still allow all real u.
            boundary_fraction = 1e-4
            t_safe = jnp.where(t <= 0.0, boundary_fraction,
                              jnp.where(t >= 1.0, 1.0 - boundary_fraction,
                                        t_safe))
            u = jnp.where(ttype_j == 1, jnp.log(t_safe) - jnp.log1p(-t_safe),
                jnp.where(ttype_j == 2, jnp.log(jnp.maximum(theta - lo_j, 1e-30)),
                jnp.where(ttype_j == 3, -jnp.log(jnp.maximum(hi_j - theta, 1e-30)),
                          theta)))
            return u

        def ldj_terms(u):
            """log|d(theta_i)/d(u_i)| per dimension."""
            # type 1 (sigmoid): log(width) + log(sig(u)) + log(1-sig(u))
            #   = log(width) - softplus(-u) - softplus(u)
            # type 2 (exp): log(exp(u)) = u
            # type 3 (neg-exp): log(exp(-u)) = -u
            # type 0: log(1) = 0
            return jnp.where(ttype_j == 1,
                             log_w_j - jax.nn.softplus(-u) - jax.nn.softplus(u),
                   jnp.where(ttype_j == 2, u,
                   jnp.where(ttype_j == 3, -u,
                             0.0)))

        def log_det_jacobian(u):
            """Sum of log|d(theta_i)/d(u_i)| over all dimensions."""
            return jnp.sum(ldj_terms(u))

        # Capture references for the closure. The layout is immutable, so a
        # posterior already built cannot change under it.
        obs_data_list = self._obs_data_cache
        combined_filter_matrix = self._combined_filter_matrix
        spatial_names = layout.spatial_names
        spatial_npp = layout.n_per_pixel
        theta_index = layout.theta_index
        parameter_log_prior = layout.build_log_prior()
        n_pix = layout.n_pix
        n_y, n_x = layout.grid_shape
        if spatial_priors is not None and not isinstance(spatial_priors,
                                                         SpatialPriorSet):
            spatial_priors = SpatialPriorSet(spatial_priors)

        def spatial_log_prior(theta):
            return spatial_priors.log_prior(layout.unpack(theta), layout)

        # ---- Band parameters ----
        # The arrays that distinguish one preconditioner from another (the
        # amplitude map's temperature, mass_chol, shared coupling, coarse
        # correction, reference point and the log-Jacobian there) live in one
        # pytree ``P_self``. The sampling functions take it as an argument
        # (``*_p(..., P)``) and the usual closures bind this build's own, so
        # builds that differ only in these arrays (replica-exchange bands)
        # can run one function, compiled once, with each build's arrays as
        # data (``log_posterior.parametric``).
        P_self = {}
        sig_parts = {"grid": tuple(int(g) for g in layout.grid_shape), "ndim": int(layout.ndim),
                     "jacobian": bool(include_transform_jacobian)}
        base_constrain, base_unconstrain = constrain, unconstrain
        base_log_det_jacobian = log_det_jacobian

        # ---- Flux-level coordinate for amplitude parameters ----
        # Replaces the bare coordinate of each mapped entry (triangular in the
        # pixel's other parameters; see models/amplitude_map.py). Everything
        # below (reparameterizations, centering) sees it as the bare u.
        if amplitude_map is not None:
            if not is_model_components(sps):
                raise NotImplementedError(
                    "amplitude_map needs a ModelComponents (not a legacy basis)")
            from .amplitude_map import make_amplitude_transform
            amp_constrain_ldj, amp_unconstrain, _ = make_amplitude_transform(
                amplitude_map, layout, ttype, safe_lo, safe_hi, widths,
                lambda th: _unpack_scene_params(th, layout)[0],
                lambda p, proj: _spectral_model_fluxes(p, sps, proj, n_pix),
                combined_filter_matrix, sps, len(observations))
            P_self["ln_beta"] = jnp.asarray(np.log(float(amplitude_map["beta"])),
                                            dtype=_float_dtype())
            sig_parts["amplitude_map"] = (
                tuple(amplitude_map["names"]), amplitude_map.get("shared", "reference"),
                tuple(sorted((k, float(v)) for k, v in amplitude_map["x_d"].items())),
                array_fingerprint(amplitude_map["sqrt_w"]),
                tuple(sorted((k, array_fingerprint(v))
                             for k, v in amplitude_map.get("shared_values", {}).items())))

            def constrain_ldj_p(u, P):
                # (theta, ldj, projection or None): a projection whose emulator
                # tables the map already evaluated, for the likelihood to reuse
                return amp_constrain_ldj(u, base_constrain, ldj_terms, ln_beta=P["ln_beta"])

            def constrain_p(u, P):
                return constrain_ldj_p(u, P)[0]

            def unconstrain_p(theta, P):
                return amp_unconstrain(theta, base_unconstrain, ln_beta=P["ln_beta"])
        else:
            def constrain_ldj_p(u, P):
                return base_constrain(u), base_log_det_jacobian(u), None

            def constrain_p(u, P):
                return base_constrain(u)

            def unconstrain_p(theta, P):
                return base_unconstrain(theta)

        def constrain_ldj(u):
            return constrain_ldj_p(u, P_self)

        def constrain(u):
            return constrain_p(u, P_self)

        def unconstrain(theta):
            return unconstrain_p(theta, P_self)

        def log_det_jacobian(u):
            return constrain_ldj(u)[1]

        # ---- Block-diagonal mass-matrix transform (per-pixel) ----
        # Two layouts supported, auto-detected from mass_chol.shape[1]:
        #   - "full":   all spatial params (the _build_pixel_block_indices
        #               layout, including multi-component params)
        #   - "single": only the n_per_pixel==1 columns of that layout
        if mass_chol is not None:
            mass_chol = jnp.asarray(mass_chol, dtype=_float_dtype())
            n_block_received = int(mass_chol.shape[1])
            indices_full, layout_full = layout.pixel_blocks()
            single_cols = [k for k, (name, _c) in enumerate(layout_full)
                           if spatial_npp[name] == 1]
            n_block_full = len(layout_full)
            n_block_single = len(single_cols)

            if n_block_received == n_block_full:
                pixel_block_indices = indices_full
                n_block = n_block_full
                block_layout = list(layout_full)
            elif n_block_received == n_block_single:
                if n_block_single == 0:
                    raise ValueError(
                        "mass_chol provided but no n_per_pixel==1 spatial "
                        "params exist; nothing to transform")
                pixel_block_indices = indices_full[:, single_cols]
                n_block = n_block_single
                block_layout = [layout_full[k] for k in single_cols]
            else:
                raise ValueError(
                    f"mass_chol shape {tuple(mass_chol.shape)}: second axis "
                    f"({n_block_received}) does not match number of "
                    f"single-component spatial params ({n_block_single}) or "
                    f"the full per-pixel block size including multi-component "
                    f"params ({n_block_full}).")

            if mass_chol.shape != (n_pix, n_block, n_block):
                raise ValueError(
                    f"mass_chol shape {tuple(mass_chol.shape)} does not match "
                    f"expected ({n_pix}, {n_block}, {n_block}).")
            pixel_block_indices_j = jnp.asarray(pixel_block_indices)
            P_self["mass_chol"] = mass_chol
            sig_parts["mass_chol"] = (int(n_block), tuple(tuple(x) for x in block_layout))
        else:
            pixel_block_indices_j = None
            n_block = 0

        # ---- Shared-spatial coupling (extends the block transform) ----
        coupled = shared_coupling is not None
        if coupled:
            if mass_chol is None:
                raise ValueError("shared_coupling requires mass_chol (the "
                                 "per-pixel factors it extends)")
            sc_indices, _ = layout.shared_indices()
            given = np.asarray(shared_coupling["shared_indices"])
            if given.shape != sc_indices.shape or not np.array_equal(
                    given, sc_indices):
                raise ValueError(
                    "shared_coupling: shared_indices do not match this "
                    "model's free shared parameters (estimated for a "
                    "different configuration?)")
            given_layout = [tuple(x) for x in
                            shared_coupling["block_param_layout"]]
            if given_layout != [tuple(x) for x in block_layout]:
                raise ValueError(
                    "shared_coupling: block_param_layout "
                    f"{given_layout} does not match the mass_chol block "
                    f"layout {block_layout}")
            n_shared = sc_indices.size
            sc_K = np.asarray(shared_coupling["K"])
            sc_L = np.asarray(shared_coupling["L_S"])
            if sc_K.shape != (n_pix, n_block, n_shared):
                raise ValueError(
                    f"shared_coupling: K shape {sc_K.shape} does not match "
                    f"expected ({n_pix}, {n_block}, {n_shared})")
            if (sc_L.shape != (n_shared, n_shared)
                    or not np.all(np.isfinite(sc_L))
                    or not np.all(np.isfinite(sc_K))
                    or np.any(np.triu(sc_L, 1) != 0)
                    or np.any(np.diag(sc_L) <= 0)):
                raise ValueError(
                    "shared_coupling: L_S must be a finite lower-triangular "
                    f"({n_shared}, {n_shared}) matrix with positive diagonal")
            sc_indices_j = jnp.asarray(sc_indices)
            P_self["sc_K"] = jnp.asarray(sc_K, dtype=_float_dtype())
            P_self["sc_L"] = jnp.asarray(sc_L, dtype=_float_dtype())
            sig_parts["shared_coupling"] = tuple(int(i) for i in sc_indices)

        # ---- Coarse-grid correction (sampling space, before mass_chol) ----
        # Its basis spans the same per-pixel block entries mass_chol acts on
        # (all spatial entries when there is no mass_chol).
        if mass_chol is not None:
            coarse_blocks = (np.asarray(pixel_block_indices), list(block_layout))
        else:
            _idx, _lay = layout.pixel_blocks()
            coarse_blocks = (np.asarray(_idx), list(_lay))
        coarse = coarse_correction is not None
        if coarse:
            cc = coarse_correction
            cc_patch = int(cc["patch"])
            if tuple(cc.get("grid_shape", (n_y, n_x))) != (n_y, n_x):
                raise ValueError(
                    f"coarse_correction: grid_shape {tuple(cc['grid_shape'])} "
                    f"does not match the model grid {(n_y, n_x)}")
            if "block_param_layout" in cc and (
                    [tuple(x) for x in cc["block_param_layout"]]
                    != [tuple(x) for x in coarse_blocks[1]]):
                raise ValueError(
                    "coarse_correction: block_param_layout "
                    f"{[tuple(x) for x in cc['block_param_layout']]} does not "
                    f"match this model's block layout "
                    f"{[tuple(x) for x in coarse_blocks[1]]}")
            fp = cc.get("mass_chol_fingerprint")
            if fp is not None and fp != array_fingerprint(mass_chol):
                warnings.warn(
                    "coarse_correction was estimated with a different "
                    "mass_chol than the one supplied; the posterior is "
                    "unchanged but the correction may precondition poorly. "
                    "Re-estimate it with this mass_chol.", stacklevel=2)
            cc_rows, cc_dof, cc_scale, n_coarse = coarse_patch_basis(
                coarse_blocks[0], (n_y, n_x), cc_patch)
            S_c = np.asarray(cc["S"], dtype=np.float64)
            if S_c.shape != (n_coarse, n_coarse) or not np.all(np.isfinite(S_c)):
                raise ValueError(
                    f"coarse_correction: S must be a finite ({n_coarse}, "
                    f"{n_coarse}) matrix for patch={cc_patch}; got shape "
                    f"{S_c.shape}")
            ev_c, U_c = np.linalg.eigh(0.5 * (S_c + S_c.T))
            ev_c = np.maximum(ev_c, float(cc.get("eig_floor", 1e-6)))
            eye_c = np.eye(n_coarse)
            P_self["cc_C"] = jnp.asarray((U_c * ev_c ** -0.5) @ U_c.T - eye_c,
                                         dtype=_float_dtype())
            P_self["cc_Ci"] = jnp.asarray((U_c * ev_c ** 0.5) @ U_c.T - eye_c,
                                          dtype=_float_dtype())
            sig_parts["coarse"] = (cc_patch, int(n_coarse),
                                   tuple(tuple(x) for x in coarse_blocks[1]))
            cc_rows_j = jnp.asarray(cc_rows)
            cc_dof_j = jnp.asarray(cc_dof)
            cc_scale_j = jnp.asarray(cc_scale, dtype=_float_dtype())

        def _coarse_apply(y, M):
            """y + V M V^T y."""
            vt_y = jax.ops.segment_sum(y[cc_rows_j] * cc_scale_j, cc_dof_j,
                                       num_segments=n_coarse)
            c = jnp.matmul(M, vt_y, precision=jax.lax.Precision.HIGHEST)
            return y.at[cc_rows_j].add(c[cc_dof_j] * cc_scale_j)

        def apply_coarse(y, P):
            """Sampling y -> z = T y (identity without a coarse correction)."""
            return _coarse_apply(y, P["cc_C"]) if coarse else y

        def apply_inverse_coarse(z, P):
            """z -> y = T^{-1} z; exact since V^T V = I."""
            return _coarse_apply(z, P["cc_Ci"]) if coarse else z

        def apply_mass_transform(u, P):
            """Apply per-pixel u_spatial = L^{-T} w_spatial (sampling -> existing u)."""
            if mass_chol is None:
                return u
            # Gather the block-eligible spatial entries into (n_pix, n_block).
            w_pix = u[pixel_block_indices_j]
            # u_pix = L^{-T} w_pix  per pixel; vmap over pixels.
            u_pix = jax.vmap(
                lambda L, w: jax.scipy.linalg.solve_triangular(
                    L, w, lower=True, trans="T"))(P["mass_chol"], w_pix)
            if coupled:
                # u_s = L_S^{-T} w_s; each pixel then moves by -K_i u_s so a
                # shared step follows the compensating per-pixel change.
                u_s = jax.scipy.linalg.solve_triangular(
                    P["sc_L"], u[sc_indices_j], lower=True, trans="T")
                u_pix = u_pix - jnp.einsum(
                    "pbs,s->pb", P["sc_K"], u_s,
                    precision=jax.lax.Precision.HIGHEST)
                u = u.at[sc_indices_j].set(u_s)
            return u.at[pixel_block_indices_j].set(u_pix)

        def apply_inverse_mass_transform(u, P):
            """Apply per-pixel w_spatial = L^T u_spatial (existing u -> sampling)."""
            if mass_chol is None:
                return u
            u_pix = u[pixel_block_indices_j]
            if coupled:
                u_s = u[sc_indices_j]
                u_pix = u_pix + jnp.einsum(
                    "pbs,s->pb", P["sc_K"], u_s,
                    precision=jax.lax.Precision.HIGHEST)
                u = u.at[sc_indices_j].set(P["sc_L"].T @ u_s)
            w_pix = jax.vmap(lambda L, x: L.T @ x)(P["mass_chol"], u_pix)
            return u.at[pixel_block_indices_j].set(w_pix)

        # ---- Reference-point centering (u_ref) ----
        # Everything here is a constant shift / change of origin: the
        # posterior is identical, but float32 arithmetic sees small numbers.
        if isinstance(u_ref, str):
            if u_ref != "init":
                raise ValueError(
                    f"u_ref must be an array, 'init', or None; got {u_ref!r}")
            u_ref = unconstrain(jnp.array(self.theta, dtype=_float_dtype()))
        centered = u_ref is not None

        chi2_ref = 0.0
        ldj_ref = 0.0
        lnp_spatial_ref = 0.0
        lnp_parameter_ref = 0.0
        u_ref_j = None
        preds_ref = None
        a_ref_list = None
        if centered:
            u_ref_j = jnp.asarray(u_ref, dtype=_float_dtype())
            theta_ref = constrain(u_ref_j)
            preds_ref = jax_predict(theta_ref, sps, obs_data_list, layout,
                                    combined_filter_matrix)
            ldj_ref = float(log_det_jacobian(u_ref_j))
            P_self["u_ref"] = u_ref_j
            lnp_parameter_ref = float(parameter_log_prior(theta_ref))
            if spatial_priors is not None:
                lnp_spatial_ref = float(spatial_log_prior(theta_ref))
            # a_ref = w * (pred_ref - flux): linear coefficient of the
            # delta-chi2 expansion. chi2_ref is the dropped constant.
            a_ref_list = []
            for pred_r, flux, w in zip(preds_ref, obs_flux_list, obs_w_list):
                r = pred_r - flux
                a_ref_list.append(w * r)
                chi2_ref += float(jnp.sum(w * r * r))
        P_self["ldj_ref"] = jnp.asarray(ldj_ref, dtype=_float_dtype())
        sig_parts["centered"] = bool(centered)

        def physical_log_likelihood(theta, projection=None):
            # --- Forward model (operates on physical theta) ---
            predictions = jax_predict(theta, sps, obs_data_list, layout,
                                      combined_filter_matrix if projection is None
                                      else projection)

            # --- Chi-squared likelihood ---
            # The Gaussian normalization terms -- n_data*log(2*pi) and
            # sum(log(var)) -- are theta-INDEPENDENT constants in this 2D path
            # (the uncertainties are fixed; there is no jitter/outlier noise
            # parameter). They are intentionally omitted: dropping a constant
            # leaves the posterior shape, gradients, and samples unchanged, but
            # keeps |log p| small (~0.5*dof) instead of ~1e6 for maggie-scale
            # fluxes. If a theta-DEPENDENT noise parameter is ever added,
            # the log(var) term becomes informative and must be restored here.
            #
            # When centered, the data term is the delta-chi2 expansion around
            # the reference predictions:
            #   chi2 - chi2_ref = sum[ 2*w*r_ref*delta + w*delta^2 ],
            #   delta = pred - pred_ref,  r_ref = pred_ref - flux.
            # Algebraically identical to -0.5*(chi2 - chi2_ref) but never
            # forms the O(dof) chi2 total, so each summand stays O(1) and
            # float32 retains the information NUTS needs.
            lnp_data = 0.0
            if centered:
                for pred, pred_r, a_ref, w in zip(predictions, preds_ref,
                                                  a_ref_list, obs_w_list):
                    delta = pred - pred_r
                    lnp_data = lnp_data - jnp.sum((a_ref + 0.5 * w * delta)
                                                  * delta)
            else:
                for pred, flux, w in zip(predictions, obs_flux_list,
                                         obs_w_list):
                    residual = pred - flux
                    lnp_data = lnp_data - 0.5 * jnp.sum(w * residual**2)
            return lnp_data

        def physical_log_prior(theta):
            lnp = parameter_log_prior(theta) - lnp_parameter_ref
            # --- Spatial priors (operate on physical theta) ---
            if spatial_priors is not None:
                lnp = lnp + spatial_log_prior(theta) - lnp_spatial_ref
            return lnp

        def physical_log_posterior(theta, projection=None):
            # Direct evaluation avoids saturated sigmoid derivatives during
            # MAP optimization, including at an exact physical boundary.
            return physical_log_prior(theta) + physical_log_likelihood(theta, projection)

        def _sampler_point_p(u, P):
            # Coarse correction, mass transform, reference shift.
            u_eff = apply_mass_transform(apply_coarse(u, P), P)
            if centered:
                u_eff = P["u_ref"] + u_eff
            if not include_transform_jacobian:
                return constrain_p(u_eff, P), 0.0, None
            theta, ldj, projection = constrain_ldj_p(u_eff, P)
            return theta, ldj - P["ldj_ref"], projection

        def _sampler_point(u):
            return _sampler_point_p(u, P_self)

        def log_posterior_p(u, P):
            theta, lnp_jacobian, projection = _sampler_point_p(u, P)
            return physical_log_posterior(theta, projection) + lnp_jacobian

        def sampler_log_prior_p(u, P):
            theta, lnp_jacobian, _ = _sampler_point_p(u, P)
            return physical_log_prior(theta) + lnp_jacobian

        def sampler_log_likelihood_p(u, P):
            theta, _, projection = _sampler_point_p(u, P)
            return physical_log_likelihood(theta, projection)

        def sampler_log_prior_and_likelihood_p(u, P):
            theta, lnp_jacobian, projection = _sampler_point_p(u, P)
            return (physical_log_prior(theta) + lnp_jacobian,
                    physical_log_likelihood(theta, projection))

        def log_posterior(u):
            return log_posterior_p(u, P_self)

        def sampler_log_prior(u):
            """Prior part of ``log_posterior(u)``: parameter + spatial
            priors + bijection log-Jacobian, relative to the reference."""
            return sampler_log_prior_p(u, P_self)

        def sampler_log_likelihood(u):
            """Data part of ``log_posterior(u)`` (-0.5 chi2, in delta-chi2
            form when centered). ``log_prior(u) + log_likelihood(u)`` equals
            ``log_posterior(u)``; tempered samplers use the split."""
            return sampler_log_likelihood_p(u, P_self)

        def sampler_log_prior_and_likelihood(u):
            """``(log_prior(u), log_likelihood(u))`` from one evaluation of the
            sampling transform (tempered targets ``a + beta * b``)."""
            return sampler_log_prior_and_likelihood_p(u, P_self)

        obs_sqrt_w = [jnp.sqrt(jnp.asarray(w, dtype=_float_dtype())) for w in obs_w_list]

        def sampler_weighted_predictions(u):
            """``sqrt(w) * prediction`` per observation at sampler point ``u``:
            the Gauss-Newton likelihood curvature is ``J^T J`` of this map
            (preconditioner estimation away from a mode)."""
            theta, _, projection = _sampler_point(u)
            preds = jax_predict(theta, sps, obs_data_list, layout,
                                combined_filter_matrix if projection is None else projection)
            return [p * s for p, s in zip(preds, obs_sqrt_w)]

        log_posterior.log_prior = sampler_log_prior
        log_posterior.log_likelihood = sampler_log_likelihood
        log_posterior.log_prior_and_likelihood = sampler_log_prior_and_likelihood
        log_posterior.weighted_predictions = sampler_weighted_predictions

        physical_log_posterior.lnp_offset = (
            -0.5 * chi2_ref + lnp_parameter_ref + lnp_spatial_ref
            if centered else 0.0)
        physical_log_posterior.bounds = (all_lo.copy(), all_hi.copy())
        # The same split in physical coordinates (tempered moves in theta).
        physical_log_posterior.log_prior = physical_log_prior
        physical_log_posterior.log_likelihood = physical_log_likelihood
        log_posterior.physical = physical_log_posterior

        # Constant dropped by the centering: raw lnp = returned lnp + offset.
        log_posterior.lnp_offset = (
            (-0.5 * chi2_ref + lnp_parameter_ref + lnp_spatial_ref
             + (ldj_ref if include_transform_jacobian else 0.0))
            if centered else 0.0)
        log_posterior.chi2_ref = chi2_ref
        log_posterior.u_ref = (np.asarray(u_ref_j) if centered else None)
        # Block entries a coarse correction spans in these coordinates
        # (estimate_coarse_correction builds V from them).
        log_posterior.coarse_blocks = coarse_blocks

        def log_prior_u(u):
            """Parameter + spatial log-prior + bijection log-Jacobian.

            Evaluated at a **bare-bijection** ``u`` (no reparameterization,
            no centering); the log-Jacobian is always included. Lets the
            curvature estimators differentiate exactly the prior the sampler
            sees, without the data term.
            """
            theta, ldj, _ = constrain_ldj(u)
            lnp = parameter_log_prior(theta) + ldj
            if spatial_priors is not None:
                lnp = lnp + spatial_log_prior(theta)
            return lnp

        log_posterior.log_prior_u = log_prior_u
        # Bare-coordinate bijection log-Jacobian (amplitude map included).
        log_posterior.log_det_jacobian_u = log_det_jacobian
        log_posterior.amplitude_map = amplitude_map

        # Wrap the elementwise bijection so callers convert in/out of the
        # sampling space (coarse + per-pixel-w + u_ref offset) rather than
        # the bare-bijection u.
        has_reparam = (mass_chol is not None) or centered or coarse

        def constrain_with_reparam_p(u, P):
            u_eff = apply_mass_transform(apply_coarse(u, P), P)
            if centered:
                u_eff = P["u_ref"] + u_eff
            return constrain_p(u_eff, P)

        def unconstrain_with_reparam_p(theta, P):
            u_eff = unconstrain_p(theta, P)
            if centered:
                u_eff = u_eff - P["u_ref"]
            u_eff = apply_inverse_mass_transform(u_eff, P)
            return apply_inverse_coarse(u_eff, P)

        log_posterior.parametric = {
            "params": dict(P_self),
            "signature": tuple(sorted(sig_parts.items())),
            "log_posterior": log_posterior_p,
            "log_prior": sampler_log_prior_p,
            "log_likelihood": sampler_log_likelihood_p,
            "log_prior_and_likelihood": sampler_log_prior_and_likelihood_p,
            "to_theta": constrain_with_reparam_p if has_reparam else constrain_p,
            "to_u": unconstrain_with_reparam_p if has_reparam else unconstrain_p}

        if has_reparam:
            def constrain_with_reparam(u):
                return constrain_with_reparam_p(u, P_self)

            def unconstrain_with_reparam(theta):
                return unconstrain_with_reparam_p(theta, P_self)

            def u_to_z(u):
                """Map bare-bijection u-space to sampler-space z (forward reparam).

                Use this to transform an unconstrained-space point (e.g. a u_map
                from MAP optimization run without reparam) into the coordinates
                that the reparam-enabled log_posterior actually consumes.
                """
                if centered:
                    u = u - u_ref_j
                z = apply_inverse_mass_transform(u, P_self)
                return apply_inverse_coarse(z, P_self)

            def z_to_u(z):
                """Map sampler-space z to bare-bijection u-space (inverse reparam)."""
                u = apply_mass_transform(apply_coarse(z, P_self), P_self)
                if centered:
                    u = u_ref_j + u
                return u

            unconstrain_with_reparam.u_to_z = u_to_z
            unconstrain_with_reparam.z_to_u = z_to_u
            constrain_with_reparam.u_to_z = u_to_z
            constrain_with_reparam.z_to_u = z_to_u

            return log_posterior, constrain_with_reparam, unconstrain_with_reparam

        identity = lambda x: x
        unconstrain.u_to_z = identity
        unconstrain.z_to_u = identity
        constrain.u_to_z = identity
        constrain.z_to_u = identity
        return log_posterior, constrain, unconstrain

    def _checked_emulator(self, observations, zred_init, free_zred):
        """``self.emulator`` if it matches these observations and parameters."""
        emu = getattr(self, "emulator", None)
        if emu is None:
            return None
        names = [getattr(o, "filter_name", f"band{k}") for k, o in enumerate(observations)]
        if list(emu.band_names) != names:
            raise ValueError(f"emulator bands {emu.band_names} differ from the "
                             f"observations {names}; rebuild it")
        if free_zred or not np.isclose(emu.zred, zred_init, rtol=1e-6, atol=1e-7):
            raise ValueError(f"emulator built at z = {emu.zred:g}; the model has "
                             f"{'a free zred' if free_zred else f'z = {zred_init:g}'}")
        # a model evaluated with another model's tables (the integrated fit's one-zone model) needs its boxes
        # inside the built ones, not equal to them
        emu.check_model(self.layout, self.theta_index, within=bool(getattr(self, "emulator_within", False)))
        return emu

    def _check_wave_support(self, sm, observations, zred_init, free_zred):
        """Warn for every band that sees a component outside its ``valid_wave``.

        A component may declare ``valid_wave = (lo, hi)`` (rest frame, AA): it
        emits nothing outside. Convention: a band is affected when any of its
        nonzero transmission falls outside ``[lo, hi]`` after dividing by
        ``1 + z``, for ``z`` at the ends of the redshift range (the fixed ``zred``
        or the prior bounds of a free one). The reported fraction is the band's
        photon-weighted response (transmission x wavelength) outside, the larger
        of the two ends. Returns one record per affected (component, band).
        """
        comps = [c for c in getattr(sm, "components", ())
                 if getattr(c, "valid_wave", None) is not None]
        if not comps:
            return []
        zs = [float(zred_init)]
        if free_zred:
            ends = [float(np.ravel(b)[0]) for b in self.layout.field_bounds("zred")]
            if all(np.isfinite(ends)):
                zs = sorted({max(z, 0.0) for z in ends})
        trapz = getattr(np, "trapezoid", None) or np.trapz
        records = []
        for c in comps:
            lo, hi = (float(v) for v in c.valid_wave)
            for k, obs in enumerate(observations):
                w = np.asarray(obs._filter.wavelength, dtype=float)
                t = np.asarray(obs._filter.transmission, dtype=float)
                resp = t * w
                total = float(trapz(resp, w))
                name = getattr(obs, "filter_name", f"band{k}")
                on = t > 0
                worst, rest = 0.0, None
                for z in zs:
                    r = w / (1.0 + z)
                    out = (r < lo) | (r > hi)
                    if np.any(on & out):
                        frac = float(trapz(resp * out, w)) / total if total > 0 else 1.0
                        if rest is None or frac >= worst:
                            worst, rest = frac, (float(r[on].min()), float(r[on].max()), z)
                if rest is None:
                    continue
                rec = {"component": c.name, "band": name, "valid_wave": (lo, hi),
                       "band_rest_wave": rest[:2], "zred": rest[2],
                       "response_outside": worst}
                records.append(rec)
                warnings.warn(
                    f"{c.name}: band '{name}' responds at rest {rest[0]:.0f}-{rest[1]:.0f} AA "
                    f"(z = {rest[2]:g}); the component contributes 0 outside "
                    f"{lo:.1f}-{hi:.0f} AA ({100 * worst:.3g}% of the band's "
                    f"photon-weighted response outside)")
        return records

    def _trimmed_spectral_model(self, sm, observations, zred_init, free_zred,
                                margin=1.1):
        """``sm`` restricted to the rest-frame range the filters can see, or None.

        The range spans the filters' transmission (above 1e-3 of the peak)
        divided by ``1 + z`` over the redshift range (the prior bounds of a
        free ``zred``), widened by ``margin`` on each side. With energy
        balance (a component requires ``L_absorbed*``) the blue end stays at
        the grid's start (all absorbed UV and ionizing light) and the red end
        reaches at least 5 micron. Returns None when that keeps > 95% of the
        grid or the model cannot be restricted (components that integrate
        over the full grid refuse; a message says so).
        """
        lo_obs, hi_obs = np.inf, 0.0
        for obs in observations:
            w = np.asarray(obs._filter.wavelength, dtype=float)
            t = np.asarray(obs._filter.transmission, dtype=float)
            on = w[t > 1e-3 * t.max()]
            lo_obs, hi_obs = min(lo_obs, on.min()), max(hi_obs, on.max())
        if free_zred:
            zlo, zhi = (float(np.ravel(b)[0]) for b in self.layout.field_bounds("zred"))
            if not (np.isfinite(zlo) and np.isfinite(zhi)):
                return None
            zlo = max(zlo, 0.0)
        else:
            zlo = zhi = float(zred_init)
        lo = lo_obs / (1.0 + zhi) / margin
        hi = hi_obs / (1.0 + zlo) * margin
        energy = any(str(r).startswith("L_absorbed")
                     for c in sm.components for r in (getattr(c, "requires", None) or []))
        if energy:
            lo = min(lo, float(sm.wave.min()))
            hi = max(hi, 5e4)
        n_keep = int(np.count_nonzero((sm.wave >= min(lo, 5000.0))
                                      & (sm.wave <= max(hi, 6000.0))))
        if n_keep > 0.95 * len(sm.wave):
            return None
        try:
            fit = sm.restrict_wave(lo, hi)
        except (NotImplementedError, ValueError) as err:
            if self.verbose:
                print(f"[scene] full wavelength grid kept for the fit: {err}")
            return None
        if self.verbose:
            print(f"[scene] fit wavelength grid {fit.wave.min():.0f}-"
                  f"{fit.wave.max():.0f} AA rest: {len(fit.wave)} of "
                  f"{len(sm.wave)} points (trim_wavelengths=False keeps all)")
        return fit

    def get_pixel_map(self, param_name):
        """Current map of a spatial parameter, ``(n_y, n_x[, N])`` (a copy)."""
        if param_name not in self.layout.spatial_names:
            raise ValueError(f"{param_name} is not a spatial parameter")
        return np.array(self.params[param_name], dtype=float).reshape(
            self.layout.field_shape(param_name))

    # ------------------------------------------------------------------
    # SED extraction
    # ------------------------------------------------------------------

    def _check_pixel(self, pixel):
        iy, ix = (int(i) for i in pixel)
        if not (0 <= iy < self.pixel_grid.n_y and 0 <= ix < self.pixel_grid.n_x):
            raise IndexError(f"pixel {pixel} outside the "
                             f"{self.pixel_grid.shape} model grid")
        return iy, ix

    def _pixel_position(self, iy, ix):
        """Physical ``(y, x)`` centre of model pixel ``(iy, ix)``."""
        grid = self.pixel_grid
        center = getattr(grid, "center", (0.0, 0.0))
        return (pixel_center(iy, grid.n_y, grid.pixel_scale, center[0]),
                pixel_center(ix, grid.n_x, grid.pixel_scale, center[1]))

    def _weighted_spectrum(self, theta, sps, flat_indices, weights,
                           chunk_size=1024):
        """Weighted sum of observed-frame model-pixel spectra.

        Uses the full SPS wavelength grid (the fit itself may evaluate only
        the in-filter subset) and the same unpacking and flux normalization
        as the forward model.

        Returns
        -------
        wave : ndarray of shape ``(n_wave,)``
            Observed-frame wavelength in Angstroms.
        spectrum : ndarray of shape ``(n_wave,)`` or ``(n_rows, n_wave)``
            ``sum_k weights[..., k] * f_nu[k]`` in maggies; ``weights`` may
            be ``(n_sel,)`` or ``(n_rows, n_sel)``. Chunk reductions happen
            on device; only the summed spectrum is copied to NumPy.
        """
        theta_jax = jnp.asarray(theta, dtype=_float_dtype())
        params, pixel_params = _unpack_scene_params(theta_jax, self.layout)
        if is_model_components(sps):
            return self._weighted_spectral_model_spectrum(
                params, sps, flat_indices, weights, chunk_size)
        theta_batch = sps.build_theta_batch(pixel_params)
        if theta_batch.shape[0] == 1:
            theta_batch = jnp.broadcast_to(
                theta_batch, (self._n_pix, theta_batch.shape[1]))
        zred = _scene_zred(params)
        log_norms = jnp.broadcast_to(
            _log_flux_normalization(params, zred), (self._n_pix,))

        flat_indices = np.asarray(flat_indices, dtype=int)
        weights = np.asarray(weights, dtype=float)
        spectrum = None
        for start in range(0, flat_indices.size, chunk_size):
            idx = flat_indices[start:start + chunk_size]
            log_spec = (sps.log_spectrum_batch(theta_batch[idx])
                        + log_norms[idx][:, None])
            spec = jnp.exp(jnp.clip(log_spec, -87.0, 87.0))
            chunk_weights = jnp.asarray(
                weights[..., start:start + chunk_size], dtype=_float_dtype())
            chunk_spectrum = jnp.matmul(
                chunk_weights, spec, precision=jax.lax.Precision.HIGHEST)
            spectrum = (chunk_spectrum if spectrum is None
                        else spectrum + chunk_spectrum)
        wave = np.asarray(sps.wavelengths, dtype=float) * (1.0 + float(zred))
        return wave, np.asarray(spectrum, dtype=float)

    def _pixel_subset_params(self, params, idx):
        """Parameters restricted to the model pixels ``idx`` (shared ones kept)."""
        sub = {}
        for name, value in params.items():
            if name in self._spatial_n_per_pixel:
                npp = self._spatial_n_per_pixel[name]
                sub[name] = value.reshape(self._n_pix, npp)[idx].reshape(-1)
            else:
                sub[name] = value
        return sub

    @staticmethod
    def _line_render_matrix(sm):
        """``(n_lines, n_wave)``: line L [Lsun] -> L_nu [Lsun/Hz] in its grid bin.

        Each line is spread over the single rest-frame bin that contains it
        (dividing by the bin's width in frequency), so a filter projection of
        the rendered spectrum matches the delta-function line photometry of
        the fit whenever the transmission is smooth over one bin.
        """
        wave = np.asarray(sm.wave, dtype=float)
        dnu = _nu_weights(wave)
        render = np.zeros((len(sm.line_wave), len(wave)))
        inside = (sm.line_wave >= wave[0]) & (sm.line_wave <= wave[-1])
        idx = np.abs(wave[None, :] - sm.line_wave[inside, None]).argmin(axis=1)
        render[np.flatnonzero(inside), idx] = 1.0 / dnu[idx]
        return jnp.asarray(render, dtype=_float_dtype())

    def _weighted_spectral_model_spectrum(self, params, sm, flat_indices,
                                          weights, chunk_size):
        """:meth:`_weighted_spectrum` for a ModelComponents (lines included)."""
        zred = _scene_zred(params)
        ln_cont, _ = _spectral_distance_terms(zred)
        norm = jnp.exp(ln_cont)
        render = self._line_render_matrix(sm) if sm.has_lines else None
        flat_indices = np.asarray(flat_indices, dtype=int)
        weights = np.asarray(weights, dtype=float)
        p = jax.lax.Precision.HIGHEST
        spectrum = None
        for start in range(0, flat_indices.size, chunk_size):
            idx = flat_indices[start:start + chunk_size]
            out = sm.evaluate(self._pixel_subset_params(params, idx),
                              n_pix=idx.size, xp=jnp)
            lnu = out.lnu
            if render is not None and out.line_lum is not None:
                lnu = lnu + jnp.matmul(out.line_lum, render, precision=p)
            chunk_weights = jnp.asarray(
                weights[..., start:start + chunk_size], dtype=_float_dtype())
            chunk_spectrum = jnp.matmul(chunk_weights, lnu * norm, precision=p)
            spectrum = (chunk_spectrum if spectrum is None
                        else spectrum + chunk_spectrum)
        wave = np.asarray(sm.wave, dtype=float) * (1.0 + float(zred))
        return wave, np.asarray(spectrum, dtype=float)

    def _spectrum_photometry(self, spectrum, zred):
        """Project a full-grid observed-frame spectrum with fit filter weights."""
        projection = self._combined_filter_matrix
        matrix = (projection.weights_at(jnp.asarray(zred, dtype=_float_dtype()),
                                        full=True)
                  if projection.free_redshift else self._full_filter_matrix)
        return np.asarray(spectrum) @ np.asarray(matrix)

    def _aperture_sed_geometry(self, observations, pixel, radius, oversample,
                               apply_psf, obs_data_list=None):
        """Observed aperture sums and model-grid weights for each band."""
        grid = self.pixel_grid
        center = getattr(grid, "center", (0.0, 0.0))
        position = self._pixel_position(*pixel)
        intrinsic = _aperture_weights(
            grid.shape, grid.pixel_scale, center, position, radius,
            oversample, "model grid")
        phot_obs, phot_unc, masked_fraction, band_weights = [], [], [], []
        zero_image = jnp.zeros(grid.shape, dtype=_float_dtype())
        for i, obs in enumerate(observations):
            obs.rectify()
            if not np.isclose(obs.model_pixel_scale, grid.pixel_scale,
                              rtol=1e-8, atol=0):
                raise ValueError("Observation model_pixel_scale differs from PixelGrid")
            if obs.pixel_scale < grid.pixel_scale * (1.0 - 1e-8):
                raise ValueError(
                    "The model grid must be at least as fine as each observation")
            offset = getattr(obs, "spatial_offset", (0.0, 0.0))
            w = _aperture_weights(
                obs.flux.shape, obs.pixel_scale,
                (center[0] + offset[0], center[1] + offset[1]),
                position, radius, oversample, f"{obs.filter_name} image")
            good = np.asarray(obs.mask, dtype=bool)
            w_good = np.where(good, w, 0.0)
            phot_obs.append(float(np.sum(
                w_good * np.where(good, obs.flux, 0.0))))
            variance = np.sum(
                w_good**2 * np.where(good, obs.uncertainty, 0.0)**2)
            phot_unc.append(float(np.sqrt(variance)))
            masked_fraction.append(1.0 - w_good.sum() / w.sum())
            if not apply_psf:
                continue
            if obs_data_list is None:
                wy = _overlap_matrix_1d(
                    grid.n_y, obs.flux.shape[0], grid.pixel_scale,
                    obs.pixel_scale, center[0], center[0] + offset[0])
                wx = _overlap_matrix_1d(
                    grid.n_x, obs.flux.shape[1], grid.pixel_scale,
                    obs.pixel_scale, center[1], center[1] + offset[1])
                if not getattr(obs, "allow_partial_overlap", False):
                    ratio = obs.pixel_scale / grid.pixel_scale
                    equal_footprints = all(
                        np.allclose(mat.sum(axis=0), 1,
                                    rtol=1e-8, atol=1e-8)
                        and np.allclose(mat.sum(axis=1), ratio,
                                        rtol=1e-8, atol=1e-8)
                        for mat in (wy, wx))
                    if not equal_footprints:
                        raise ValueError(
                            "Model and observation footprints differ. Check "
                            "shapes, pixel scales and spatial_offset, or set "
                            "allow_partial_overlap=True.")
                if not np.any(wy) or not np.any(wx):
                    raise ValueError(
                        "Model and observation footprints do not overlap")
                obs_data = {
                    "psf": jnp.asarray(obs.psf, dtype=_float_dtype()),
                    "rebin_wy": jnp.asarray(wy, dtype=_float_dtype()),
                    "rebin_wx": jnp.asarray(wx, dtype=_float_dtype()),
                    "block_shape": None,
                }
            else:
                obs_data = obs_data_list[i]
            _, pullback = jax.vjp(
                lambda img: _project_image(img, obs_data), zero_image)
            w_model, = pullback(jnp.asarray(w_good, dtype=_float_dtype()))
            band_weights.append(np.asarray(w_model, dtype=float))
        return {
            "intrinsic_weights": intrinsic,
            "band_weights": np.asarray(band_weights),
            "phot_obs": np.asarray(phot_obs),
            "phot_unc": np.asarray(phot_unc),
            "masked_fraction": np.asarray(masked_fraction),
        }

    def pixel_sed(self, theta, observations, sps, pixel):
        """Intrinsic ("perfect") SED of a single model pixel.

        This is the pixel's own emission before PSF convolution and
        resampling, i.e. what the model says is physically there. It is not
        directly comparable to observed pixel values; use
        :meth:`aperture_sed` with ``apply_psf=True`` for a matched model-data
        comparison over an observed aperture.

        Parameters
        ----------
        theta : ndarray of shape ``(ndim,)``
            Parameter vector (e.g. the MAP, or one posterior sample).
        observations : list of ImageObservation
            Defines the filters for the synthetic photometry.
        sps : ModelComponents or JaxSpeculatorBasis
        pixel : (int, int)
            Model-grid ``(iy, ix)``, same indexing as :meth:`get_pixel_map`.

        Returns
        -------
        sed : dict
            ``wavelength`` (observed frame, AA), ``spectrum`` (f_nu,
            maggies), ``zred``, ``sed_kind`` (``"model_pixel"``),
            ``apply_psf`` (``False``), ``filters``, ``filter_names``,
            ``filter_wavelength`` (effective,
            AA), ``phot`` (maggies; filter projection of ``spectrum``,
            consistent with :meth:`predict_model_grid` to numerical
            precision), ``pixel``.

        Notes
        -----
        Updates the model's parameter state to ``theta`` (as :meth:`predict`
        does).
        """
        iy, ix = self._check_pixel(pixel)
        self.prepare_obs(observations, sps)
        self.set_parameters(np.asarray(theta))
        wave, spectrum = self._weighted_spectrum(
            theta, sps, [iy * self.pixel_grid.n_x + ix], [1.0])
        zred = float(_scene_zred(self.params))
        return {
            "wavelength": wave,
            "spectrum": spectrum,
            "zred": zred,
            "sed_kind": "model_pixel",
            "apply_psf": False,
            "filters": [obs._filter for obs in observations],
            "filter_names": [obs.filter_name for obs in observations],
            "filter_wavelength": np.array(
                [obs._filter.wave_effective for obs in observations]),
            "phot": self._spectrum_photometry(spectrum, zred),
            "pixel": (iy, ix),
        }

    def aperture_sed(self, theta, observations, sps, pixel, radius,
                     oversample=16, psf=None, apply_psf=True):
        """Extract an aperture SED with the observational PSF by default.

        Each observed band's masked, fractional-pixel aperture is pulled back
        through the exact image projection. Its weighted model spectrum thus
        includes light scattered into the aperture from outside it. The
        intrinsic aperture spectrum is also returned for reference.

        Parameters
        ----------
        theta : ndarray of shape ``(ndim,)``
        observations : list of ImageObservation
        sps : ModelComponents or JaxSpeculatorBasis
        pixel : (int, int)
            Model-grid aperture centre.
        radius : float
            Aperture radius in the angular units of the pixel scales.
        oversample : int, optional
            Sub-pixel samples per axis for aperture coverage.
        psf : bool, optional
            Legacy alias for ``apply_psf``; when supplied it takes precedence.
        apply_psf : bool, optional
            Use the observational PSF and resampling (default ``True``).
            With ``False``, observed photometry is only a visual reference.

        Returns
        -------
        sed : dict
            ``spectrum_intrinsic``, ``phot_intrinsic``, observed
            ``phot_obs`` and ``phot_unc``, filter metadata, and
            ``apply_psf``. With PSF, ``band_spectra`` has one row per
            filter and ``phot_model``/``phot`` are its diagonal filter
            projections. ``spectrum`` is always ``spectrum_intrinsic``:
            the sum of the physical model spectra in the aperture, without
            wavelength-dependent rescaling. Its filter projection is
            ``phot_intrinsic``. For apertures containing the PSF spread,
            this approximates ``phot_model``; the per-band predictions are
            retained to quantify any remaining spatial-response difference.
            Without PSF, ``phot`` is ``phot_intrinsic``.
            Source pixels with pulled-back weight below 1e-7 of each row's
            maximum are omitted to suppress FFT round-off. Observed
            uncertainty assumes independent image pixels.
        """
        if psf is not None:
            apply_psf = bool(psf)
        iy, ix = self._check_pixel(pixel)
        self.prepare_obs(observations, sps)
        self.set_parameters(np.asarray(theta))
        geometry = self._aperture_sed_geometry(
            observations, (iy, ix), radius, oversample, apply_psf,
            self._obs_data_cache)
        intrinsic = geometry.pop("intrinsic_weights").ravel()
        bands = geometry.pop("band_weights")
        rows = ([*bands, intrinsic.reshape(self.pixel_grid.shape)]
                if apply_psf else [intrinsic.reshape(self.pixel_grid.shape)])
        weights = np.stack([row.ravel() for row in rows])
        scale = np.abs(weights).max(axis=1, keepdims=True)
        inside = np.flatnonzero(np.any(
            np.abs(weights) > 1e-7 * scale, axis=0))
        wave, spectra = self._weighted_spectrum(
            theta, sps, inside, weights[:, inside])
        zred = float(_scene_zred(self.params))
        spectrum_intrinsic = spectra[-1]
        phot_intrinsic = self._spectrum_photometry(spectrum_intrinsic, zred)
        out = dict(geometry,
                   wavelength=wave,
                   spectrum=spectrum_intrinsic,
                   spectrum_intrinsic=spectrum_intrinsic,
                   phot_intrinsic=phot_intrinsic,
                   zred=zred, sed_kind="aperture",
                   apply_psf=bool(apply_psf),
                   filters=[obs._filter for obs in observations],
                   filter_names=[obs.filter_name for obs in observations],
                   filter_wavelength=np.array(
                       [obs._filter.wave_effective for obs in observations]),
                   pixel=(iy, ix), radius=float(radius))
        if apply_psf:
            out["band_spectra"] = spectra[:-1]
            out["phot_model"] = np.diag(
                self._spectrum_photometry(out["band_spectra"], zred))
            out["phot"] = out["phot_model"]
            # The aperture is assumed to contain the PSF spread. Keep the
            # physical aperture spectrum; fitting wavelength-dependent
            # corrections to band fluxes can manufacture spectral features.
        else:
            warnings.warn(
                "Intrinsic aperture model photometry and observed photometry "
                "have different spatial responses without the PSF.",
                UserWarning, stacklevel=2)
            out["phot"] = phot_intrinsic
        return out

    def _weighted_component_spectra(self, params, sm, flat_indices, weights,
                                    chunk_size=256):
        """Per-emitter :meth:`_weighted_spectral_model_spectrum`.

        Channels are taken after every stage and summed per emitting
        component, so the returned spectra add up to the total.

        Returns
        -------
        wave : ndarray of shape ``(n_wave,)``
            Observed-frame wavelength in Angstroms.
        spectra : dict
            Component name -> ``(n_rows, n_wave)`` maggies, in model order.
        """
        zred = _scene_zred(params)
        ln_cont, _ = _spectral_distance_terms(zred)
        norm = jnp.exp(ln_cont)
        render = self._line_render_matrix(sm) if sm.has_lines else None
        flat_indices = np.asarray(flat_indices, dtype=int)
        weights = np.asarray(weights, dtype=float)
        p = jax.lax.Precision.HIGHEST
        sums = {}
        for start in range(0, flat_indices.size, chunk_size):
            idx = flat_indices[start:start + chunk_size]
            out = sm.evaluate(self._pixel_subset_params(params, idx),
                              n_pix=idx.size, xp=jnp, return_channels=True)
            chunk_weights = jnp.asarray(
                weights[..., start:start + chunk_size], dtype=_float_dtype())
            for ch, value in out.channels.items():
                owner, info = sm.channels.get(ch, (ch, None))
                if info is not None and info.kind == "lines":
                    if render is None:
                        continue
                    lum = jnp.matmul(value, sm.const_line_map(ch, jnp),
                                     precision=p)
                    lnu = jnp.matmul(lum, render, precision=p)
                else:
                    lnu = jnp.exp(value)
                chunk = jnp.matmul(chunk_weights, lnu * norm, precision=p)
                sums[owner] = chunk if owner not in sums else sums[owner] + chunk
        wave = np.asarray(sm.wave, dtype=float) * (1.0 + float(zred))
        order = [c.name for c in sm.components if c.name in sums]
        order += [name for name in sums if name not in order]
        return wave, {name: np.asarray(sums[name], dtype=float)
                      for name in order}

    def _spectral_component_sed(self, theta, sm, pixel, radius, observations,
                                apply_psf, geometry, intrinsic_flat,
                                band_weights, flat, age_ranges, age_model,
                                max_pixels):
        """:meth:`component_sed` for a ModelComponents: one spectrum per emitter."""
        if observations is not None:
            self.prepare_obs(observations, sm)
        theta = np.asarray(theta, dtype=float)
        self.set_parameters(theta)
        params, _ = _unpack_scene_params(
            jnp.asarray(theta, dtype=_float_dtype()), self.layout)
        zred = float(_scene_zred(params))
        rows = ([*band_weights, intrinsic_flat] if apply_psf
                else [intrinsic_flat])
        weights = np.stack(rows)[:, flat]
        wave, spectra = self._weighted_component_spectra(params, sm, flat,
                                                         weights)
        names = list(spectra)
        reserved = {"total", "wavelength", "zred", "sed_kind", "apply_psf",
                    "pixel", "radius", "n_pixels", "n_psf_pixels", "phot",
                    "phot_intrinsic", "phot_model", "phot_obs", "phot_unc",
                    "masked_fraction", "filters", "filter_names",
                    "filter_wavelength", "components", "component_types",
                    "component_phot", "component_phot_intrinsic",
                    "band_components", "band_spectra", "age_bins",
                    "age_wavelength", "agebins", "sfh_mass"}
        clash = reserved.intersection(names)
        if clash:
            raise ValueError(f"Component names {sorted(clash)} clash with SED "
                             "keys; rename those components")
        total = sum(spectra.values())
        out = {name: spectra[name][-1] for name in names}
        out.update(
            total=total[-1], wavelength=wave, zred=zred,
            sed_kind="model_pixel" if radius is None else "aperture",
            apply_psf=apply_psf, pixel=pixel,
            radius=None if radius is None else float(radius),
            n_pixels=int(np.count_nonzero(intrinsic_flat > 0)),
            components=names,
            component_types={name: type(sm._by_name[name]).__name__
                             if name in sm._by_name else name
                             for name in names})
        keys = ["total", *names]
        if apply_psf:
            out["n_psf_pixels"] = int(flat.size)
            out["band_components"] = {"total": total[:-1]}
            out["band_components"].update(
                {name: spectra[name][:-1] for name in names})
            out["band_spectra"] = total[:-1]

        if age_ranges is not None:
            if age_model is None:
                raise ValueError("age_ranges with a ModelComponents needs "
                                 "age_model= (a ProspectorAlphaComponents)")
            if flat.size > max_pixels:
                raise ValueError(
                    f"Aperture and PSF require {flat.size} model pixels "
                    f"(> max_pixels={max_pixels}); each needs one FSPS call "
                    "per age range. Use a smaller radius or raise max_pixels.")
            self._add_fsps_age_bins(out, params, sm, age_model, age_ranges,
                                    flat, weights, zred)

        if observations is not None:
            filters = [obs._filter for obs in observations]
            out["filters"] = filters
            out["filter_names"] = [obs.filter_name for obs in observations]
            out["filter_wavelength"] = np.array(
                [f.wave_effective for f in filters])
            phot = self._spectrum_photometry(
                np.stack([out[key] for key in keys]), zred)
            out["component_phot_intrinsic"] = dict(zip(keys, phot))
            if "age_bins" in out:
                out["component_phot_intrinsic"]["age_bins"] = _sedpy_phot(
                    out["age_wavelength"], out["age_bins"], filters)
            if apply_psf:
                out["component_phot"] = {
                    key: np.diag(self._spectrum_photometry(
                        out["band_components"][key], zred))
                    for key in keys}
                if "age_bins" in out:
                    band_age = out["band_components"]["age_bins"]
                    n_band, n_age = band_age.shape[:2]
                    fluxes = _sedpy_phot(
                        out["age_wavelength"],
                        band_age.reshape(n_band * n_age, -1),
                        filters).reshape(n_band, n_age, n_band)
                    out["component_phot"]["age_bins"] = np.stack(
                        [fluxes[b, :, b] for b in range(n_band)], axis=1)
            else:
                out["component_phot"] = out["component_phot_intrinsic"]
            out["phot_intrinsic"] = out["component_phot_intrinsic"]["total"]
            out["phot"] = out["component_phot"]["total"]
            if apply_psf:
                out["phot_model"] = out["phot"]
            if radius is not None:
                out["phot_obs"] = geometry["phot_obs"]
                out["phot_unc"] = geometry["phot_unc"]
                out["masked_fraction"] = geometry["masked_fraction"]
                if not apply_psf:
                    warnings.warn(
                        "Intrinsic aperture model photometry and observed "
                        "photometry have different spatial responses without "
                        "the PSF.", UserWarning, stacklevel=4)
        return out

    def _add_fsps_age_bins(self, out, params, sm, age_model, age_ranges, flat,
                           weights, zred):
        """FSPS age-range spectra of the pixels ``flat`` into ``out``.

        ``weights`` rows are the PSF band pullbacks (if any), then the
        intrinsic aperture. Parameters absent from the scene take the
        ModelComponents defaults, and ``param_ties`` are applied, so FSPS sees
        what the ModelComponents evaluated.
        """
        params = {k: np.atleast_1d(np.asarray(v, dtype=float))
                  for k, v in params.items()}
        log_norms = np.broadcast_to(
            np.asarray(_log_flux_normalization(params, zred), dtype=float),
            (self._n_pix,))
        if "logmass" in params:
            masses = np.broadcast_to(10 ** params["logmass"], (self._n_pix,))
        else:
            masses = np.broadcast_to(params["mass"], (self._n_pix,))
        age_bins = band_age = sfh_mass = 0.0
        for j, k in enumerate(flat):
            p = {}
            for name in self._shared_param_names:
                val = params[name]
                p[name] = val[0] if val.size == 1 else val
            for name in self._spatial_param_names:
                npp = self._spatial_n_per_pixel[name]
                p[name] = params[name].reshape(self._n_pix, npp)[k]
            for name, spec in sm.parameters.items():
                if (name not in p and spec.default is not None
                        and spec.default is not OPTIONAL):
                    p[name] = np.asarray(spec.default, dtype=float)
            for name, src in sm.param_ties.items():
                p[name] = np.asarray(p[src] if isinstance(src, str)
                                     else src(p, np), dtype=float)
            comps = age_model.age_components(p, zred, age_ranges=age_ranges)
            spec = np.exp(log_norms[k]) * comps["age_bins"]
            age_bins = age_bins + weights[-1, j] * spec
            if weights.shape[0] > 1:
                band_age = (band_age
                            + weights[:-1, j, None, None] * spec[None])
            sfh_mass = sfh_mass + weights[-1, j] * masses[k] * comps["mass"]
            out["agebins"] = comps["agebins"]
        out["age_bins"] = np.atleast_2d(age_bins)
        out["age_wavelength"] = (np.asarray(age_model.wavelengths, dtype=float)
                                 * (1.0 + zred))
        out["sfh_mass"] = sfh_mass
        if weights.shape[0] > 1:
            out["band_components"]["age_bins"] = band_age

    def component_sed(self, theta, components, pixel, radius=None, sps=None,
                      oversample=16, nebular=True, max_pixels=100,
                      observations=None, apply_psf=None, age_ranges=None,
                      age_model=None):
        """Physical-component SED of a pixel or aperture.

        With a :class:`~spased.spectral.ModelComponents` as ``components``
        (normally the fitted ``sps``), every emitter of the model
        (``SpeculatorContinuum``, ``NebularLines``, ``AGNDisk``,
        ``DustEmission``, ...) gets its own spectrum, after all stages (dust
        attenuation, IGM), with lines drawn into their wavelength bins as in
        :meth:`pixel_sed`. They sum to ``total``, which equals the
        :meth:`pixel_sed`/:meth:`aperture_sed` spectrum; see Notes for
        the output keys.

        With a :class:`~spased.sources.fsps_components.ProspectorAlphaComponents`
        the components are recomputed with FSPS at each pixel's parameters
        (for the emulator-only model, which predicts only the total), then
        normalized exactly like the forward model.

        Either way the named one-dimensional spectra retain intrinsic
        aperture sums. When requested, each band's component spectrum uses
        the same PSF and aperture pullback as :meth:`aperture_sed`.

        Parameters
        ----------
        theta : ndarray of shape ``(ndim,)`` or ``(n_draws, ndim)``
            One parameter vector, or a stack of posterior draws. For a stack
            the aperture and PSF geometry is computed once and one SED per
            draw is returned (a list), ready for
            ``plot_scene_components(samples=...)``, which shows their
            medians and 16-84% ranges. Prefer draws to a per-parameter
            median: the median parameter vector is not a posterior state and
            its prediction is not the median prediction.
        components : ModelComponents or ProspectorAlphaComponents
        pixel : (int, int)
            Model-grid ``(iy, ix)``.
        radius : float, optional
            Aperture radius (arcsec). ``None`` decomposes the single pixel.
        sps : ModelComponents or JaxSpeculatorBasis, optional
            If given, the emulator total over the same pixels is returned
            too, with an FSPS-vs-emulator check (see Returns). Recommended:
            the check verifies the FSPS setup matches the emulator training.
        oversample : int, optional
            Sub-pixel samples per axis for aperture coverage.
        nebular : bool, optional
            Also compute the nebular contribution (one extra FSPS call per
            pixel).
        max_pixels : int, optional
            Refuse larger unions of intrinsic and PSF-contributing pixels
            (each pixel costs ``~6 + nbins`` FSPS calls, 0.1-1 s each).
        observations : list of ImageObservation, optional
            Filters for synthetic photometry of every component. For an
            aperture, also extract observed photometry and uncertainty with
            the same fractional-pixel weights and masks as
            :meth:`aperture_sed`. A single model pixel has no comparable
            observed-pixel photometry.
        apply_psf : bool, optional
            For apertures, apply each observation's PSF and resampling before
            summing its aperture (default). A model pixel defaults to the
            intrinsic spectrum. ``False`` gives an intrinsic aperture SED;
            observed photometry then has a different spatial response.
        age_ranges : sequence of ``(lo, hi)``, optional
            Lookback-time ranges in yr for ``age_bins``, e.g.
            ``[(0, 1e8), (1e8, 14e9)]`` (clipped to the age of the universe).
            Each costs one FSPS call per pixel. Default: no age breakdown
            (``age_bins``, ``agebins`` and ``sfh_mass`` are omitted).
        age_model : ProspectorAlphaComponents, optional
            With a ModelComponents, the FSPS model that computes ``age_bins``
            (the emulator cannot split the SFH); required with
            ``age_ranges``. Ignored for the FSPS decomposition.

        Returns
        -------
        sed : dict, or list of dict for a stack of ``theta``
            ``wavelength`` (observed frame, AA) and, in maggies:
            ``total``, ``agn``, ``dust_emission``, ``attenuated``,
            ``intrinsic``, ``dust_absorbed``, ``nebular`` (if requested);
            with ``age_ranges``, ``age_bins`` ``(n_age, n_wave)``, ``agebins``
            (the age ranges, log10 yr) and ``sfh_mass`` (Msun formed in each
            age range, summed over the aperture); and
            ``pixel``, ``radius``, ``n_pixels``. With ``sps``:
            ``emulator_wavelength``, ``emulator_spectrum``,
            ``emulator_log_ratio`` (ln FSPS/emulator on the emulator grid)
            and ``emulator_mismatch`` (median absolute log ratio in the
            emulator's UV, optical and IR ranges). ``zred`` and ``sed_kind``
            identify the rest-frame mapping and extraction scale. With
            ``observations``, ``filters``, ``filter_names``,
            ``filter_wavelength``, ``phot`` (synthetic total) and
            ``component_phot`` (selected-mode synthetic photometry for each
            named spectrum) and ``component_phot_intrinsic`` are included.
            With PSF, ``band_components`` contains per-band spectra of shape
            ``(n_band, n_wave)`` (or ``(n_band, n_age, n_wave)`` for age bins),
            and ``band_spectra`` aliases its total. The named component
            spectra always retain their physical aperture sums, without
            wavelength-dependent corrections. For apertures containing the
            PSF spread, their filter projections approximate the PSF-matched
            photometry. Pulled-back weights below
            1e-7 of each row maximum are omitted as FFT round-off. For an
            aperture, ``phot_obs`` and ``phot_unc`` are also included, in
            maggies; the latter assumes independent pixels.

        Notes
        -----
        With a ModelComponents, ``components`` lists the emitter names in model order and
        ``component_types`` maps each to its class name; each name is a key
        holding that emitter's spectrum (maggies), e.g. ``sed["agn_disk"]``.
        ``total``, ``wavelength``, ``zred``, ``sed_kind``, ``apply_psf``,
        ``pixel``, ``radius`` and ``n_pixels`` are as above, and
        ``component_phot``, ``component_phot_intrinsic``, ``phot``,
        ``phot_intrinsic``, ``band_components`` and the observed photometry
        follow the same rules, using the fit's filter projection (as
        :meth:`pixel_sed`). ``sps`` and ``nebular`` do not apply (nebular
        emission is an emitter of the model). With ``age_ranges``,
        ``age_bins`` are the attenuated stars (with their nebular emission)
        formed in each range, from FSPS through ``age_model``, on their own
        grid ``age_wavelength``; ``max_pixels`` limits only these FSPS calls.
        They follow the FSPS dust model, so their sum only approximates the
        attenuated stellar and nebular emitters.

        With ``sps``, ``emulator_normalization_ratio`` is the median
        FSPS/emulator flux ratio over the finite, overlapping wavelength
        samples. ``emulator_shape_mismatch`` is the median absolute log
        ratio after subtracting that median log offset. These distinguish
        a constant scale difference from a wavelength-dependent mismatch;
        neither spectrum is rescaled. The plot also reports the median
        ratio over its displayed wavelength range.

        Updates the model's parameter state to ``theta`` (the last draw for a
        stack).
        """
        thetas = np.asarray(theta, dtype=float)
        if thetas.ndim not in (1, 2):
            raise ValueError("theta must have shape (ndim,) or (n_draws, ndim)")
        if thetas.ndim == 2 and thetas.shape[0] == 0:
            raise ValueError("theta holds no draws")
        iy, ix = self._check_pixel(pixel)
        grid = self.pixel_grid
        if apply_psf is None:
            apply_psf = radius is not None
        apply_psf = bool(apply_psf)
        if apply_psf and radius is None:
            raise ValueError("A PSF-matched SED requires an aperture radius")
        if apply_psf and observations is None:
            raise ValueError(
                "A PSF-matched aperture requires observations=; pass "
                "apply_psf=False for an intrinsic aperture SED")
        if observations is not None:
            if len(observations) == 0:
                raise ValueError("At least one image observation is required")
            for obs in observations:
                obs.rectify()
        geometry = None
        if radius is None:
            intrinsic = np.zeros(grid.shape, dtype=float)
            intrinsic[iy, ix] = 1.0
        else:
            if observations is not None:
                geometry = self._aperture_sed_geometry(
                    observations, (iy, ix), radius, oversample, apply_psf)
                intrinsic = geometry["intrinsic_weights"]
            else:
                intrinsic = _aperture_weights(
                    grid.shape, grid.pixel_scale,
                    getattr(grid, "center", (0.0, 0.0)),
                    self._pixel_position(iy, ix), radius, oversample,
                    "model grid")
        intrinsic_flat = intrinsic.ravel()
        band_weights = (geometry["band_weights"].reshape(
            len(observations), self._n_pix) if apply_psf else None)
        if apply_psf:
            all_weights = np.vstack([band_weights, intrinsic_flat])
            scale = np.abs(all_weights).max(axis=1, keepdims=True)
            flat = np.flatnonzero(np.any(
                np.abs(all_weights) > 1e-7 * scale, axis=0))
        else:
            flat = np.flatnonzero(intrinsic_flat > 0)
        args = (components, (iy, ix), radius, sps, nebular, max_pixels,
                observations, apply_psf, age_ranges, age_model, geometry,
                intrinsic_flat, band_weights, flat)
        if thetas.ndim == 2:
            return [self._component_sed_at(t, *args) for t in thetas]
        return self._component_sed_at(thetas, *args)

    def _component_sed_at(self, theta, components, pixel, radius, sps,
                          nebular, max_pixels, observations, apply_psf,
                          age_ranges, age_model, geometry, intrinsic_flat,
                          band_weights, flat):
        """:meth:`component_sed` at one ``theta``, geometry precomputed."""
        iy, ix = pixel
        if is_model_components(components):
            if sps is not None:
                raise ValueError(
                    "sps= compares FSPS components with the emulator; with a "
                    "ModelComponents the components are the model itself")
            return self._spectral_component_sed(
                theta, components, (iy, ix), radius, observations, apply_psf,
                geometry, intrinsic_flat, band_weights, flat, age_ranges,
                age_model, max_pixels)
        weights = intrinsic_flat[flat]
        if flat.size > max_pixels:
            raise ValueError(
                f"Aperture and PSF require {flat.size} model pixels "
                f"(> max_pixels={max_pixels}); each needs several FSPS "
                "calls. Use a smaller radius or raise max_pixels.")

        theta = np.asarray(theta, dtype=float)
        self.set_parameters(theta)
        params, _ = _unpack_scene_params(theta, self.layout, xp=np)
        params = {k: np.atleast_1d(np.asarray(v, dtype=float))
                  for k, v in params.items()}
        zred = float(_scene_zred(params))
        log_norms = np.broadcast_to(
            np.asarray(_log_flux_normalization(params, zred), dtype=float),
            (self._n_pix,))
        if "logmass" in params:
            masses = np.broadcast_to(10 ** params["logmass"], (self._n_pix,))
        else:
            masses = np.broadcast_to(params["mass"], (self._n_pix,))

        def params_at(k):
            p = {}
            for name in self._shared_param_names:
                val = params[name]
                p[name] = val[0] if val.size == 1 else val
            for name in self._spatial_param_names:
                npp = self._spatial_n_per_pixel[name]
                p[name] = params[name].reshape(self._n_pix, npp)[k]
            return p

        with_age = age_ranges is not None
        spectra = (["total", "agn", "dust_emission", "attenuated", "intrinsic",
                    "dust_absorbed"] + (["nebular"] if nebular else [])
                   + (["age_bins"] if with_age else []))
        out = {key: 0.0 for key in spectra}
        band_components = ({key: 0.0 for key in spectra} if apply_psf else None)
        sfh_mass = 0.0
        for k, wk in zip(flat, weights):
            comps = components.components(params_at(k), zred, nebular=nebular,
                                          age_ranges=age_ranges,
                                          age_bins=with_age)
            normalization = np.exp(log_norms[k])
            scale = wk * normalization
            for key in spectra:
                out[key] = out[key] + scale * comps[key]
                if apply_psf:
                    shape = ((len(observations), 1, 1) if key == "age_bins"
                             else (len(observations), 1))
                    band_components[key] = (band_components[key]
                        + (band_weights[:, k] * normalization).reshape(shape)
                        * comps[key])
            if with_age:
                sfh_mass = sfh_mass + wk * masses[k] * comps["mass"]
                out["agebins"] = comps["agebins"]

        out["wavelength"] = np.asarray(components.wavelengths) * (1.0 + zred)
        out["zred"] = zred
        out["sed_kind"] = "model_pixel" if radius is None else "aperture"
        out["apply_psf"] = apply_psf
        if with_age:
            out["sfh_mass"] = sfh_mass
        out["pixel"] = (iy, ix)
        out["radius"] = None if radius is None else float(radius)
        out["n_pixels"] = int(np.count_nonzero(intrinsic_flat > 0))
        if apply_psf:
            out["n_psf_pixels"] = int(flat.size)
            out["band_components"] = band_components
            out["band_spectra"] = band_components["total"]

        if observations is not None:
            from sedpy.observate import getSED
            from ..sources.constants import lightspeed, jansky_cgs

            filters = [obs._filter for obs in observations]
            out["filters"] = filters
            out["filter_names"] = [obs.filter_name for obs in observations]
            out["filter_wavelength"] = np.array(
                [f.wave_effective for f in filters])

            # Component spectra are observed-frame f_nu in maggies. sedpy
            # expects f_lambda in erg/s/cm^2/Angstrom and returns maggies
            # when linear_flux=True, as in SpecModel.predict_phot.
            wave = out["wavelength"]
            conversion = lightspeed / wave**2 * (3631.0 * jansky_cgs)

            component_keys = [key for key in spectra if key != "age_bins"]
            component_spectra = np.stack([out[key] for key in component_keys])
            if with_age:
                component_spectra = np.concatenate(
                    [component_spectra, np.atleast_2d(out["age_bins"])],
                    axis=0)
            component_fluxes = np.asarray(getSED(
                wave, component_spectra * conversion, filters,
                linear_flux=True)).reshape(component_spectra.shape[0],
                                           len(filters))
            out["component_phot_intrinsic"] = {
                key: component_fluxes[i] for i, key in enumerate(component_keys)
            }
            if with_age:
                out["component_phot_intrinsic"]["age_bins"] = (
                    component_fluxes[len(component_keys):])
            out["phot_intrinsic"] = out["component_phot_intrinsic"]["total"]
            if apply_psf:
                n_band = len(observations)
                band_rows = np.concatenate(
                    [band_components[key] for key in component_keys], axis=0)
                if with_age:
                    n_age = np.atleast_2d(out["age_bins"]).shape[0]
                    band_rows = np.concatenate(
                        [band_rows, band_components["age_bins"].reshape(
                            n_band * n_age, wave.size)], axis=0)
                band_fluxes = np.asarray(getSED(
                    wave, band_rows * conversion, filters,
                    linear_flux=True)).reshape(band_rows.shape[0], n_band)
                out["component_phot"] = {}
                for i, key in enumerate(component_keys):
                    rows = band_fluxes[i * n_band:(i + 1) * n_band]
                    out["component_phot"][key] = np.diag(rows)
                if with_age:
                    age_fluxes = band_fluxes[len(component_keys) * n_band:]
                    age_fluxes = age_fluxes.reshape(n_band, n_age, n_band)
                    out["component_phot"]["age_bins"] = np.stack(
                        [age_fluxes[b, :, b] for b in range(n_band)], axis=1)
            else:
                out["component_phot"] = out["component_phot_intrinsic"]
            out["phot"] = out["component_phot"]["total"]
            if apply_psf:
                out["phot_model"] = out["phot"]

            if radius is not None:
                out["phot_obs"] = geometry["phot_obs"]
                out["phot_unc"] = geometry["phot_unc"]
                out["masked_fraction"] = geometry["masked_fraction"]
                if not apply_psf:
                    warnings.warn(
                        "Intrinsic aperture model photometry and observed "
                        "photometry have different spatial responses without "
                        "the PSF.", UserWarning, stacklevel=3)

        if sps is not None:
            emu_wave, emu_spec = self._weighted_spectrum(theta, sps, flat,
                                                         weights)
            with np.errstate(divide="ignore", invalid="ignore"):
                fsps_on_emu = np.interp(emu_wave, out["wavelength"],
                                        out["total"], left=np.nan, right=np.nan)
                log_ratio = np.log(fsps_on_emu / emu_spec)
            finite = np.isfinite(log_ratio)
            log_offset = (float(np.median(log_ratio[finite]))
                          if np.any(finite) else np.nan)
            normalization_ratio = float(np.exp(log_offset))
            shape_mismatch = (
                float(np.median(np.abs(log_ratio[finite] - log_offset)))
                if np.any(finite) else np.nan)
            rest = emu_wave / (1.0 + zred)
            mismatch = {}
            for name, lo, hi in (("uv", 0.0, 4000.0),
                                 ("optical", 4000.0, 11000.0),
                                 ("ir", 11000.0, np.inf)):
                sel = (rest >= lo) & (rest < hi) & np.isfinite(log_ratio)
                mismatch[name] = (float(np.median(np.abs(log_ratio[sel])))
                                  if np.any(sel) else np.nan)
            if any(v > 0.05 for v in mismatch.values()):
                warnings.warn(
                    "FSPS components differ from the emulator total by more "
                    f"than 5% (median |ln ratio| {mismatch}; median "
                    f"FSPS/emulator scale {normalization_ratio:.4g}; "
                    f"median |ln ratio - ln scale| {shape_mismatch:.4g}). "
                    "The FSPS setup "
                    "may not match the emulator training: check the fixed "
                    "dust-emission parameters (IR), gas_logu (lines) and "
                    "units (a constant offset).", UserWarning, stacklevel=3)
            out["emulator_wavelength"] = emu_wave
            out["emulator_spectrum"] = emu_spec
            out["emulator_log_ratio"] = log_ratio
            out["emulator_mismatch"] = mismatch
            # Diagnose the scale separately; do not normalize away a real
            # discrepancy between the two physical predictions.
            out["emulator_normalization_ratio"] = normalization_ratio
            out["emulator_shape_mismatch"] = shape_mismatch
        return out
