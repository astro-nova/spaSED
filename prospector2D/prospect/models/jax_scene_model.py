import warnings
import numpy as np
from copy import deepcopy

import jax
import jax.numpy as jnp
from jax.scipy.signal import fftconvolve

from .parameters import ProspectorParams
from .spatial_priors import (gmrf_dct_eigenvalues,
                             gmrf_whiten_inverse, gmrf_whiten_forward)
from ..utils.jax_dtype import float_dtype as _float_dtype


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
    n_steps = 100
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
    integral = (dz / 3.0) * (y[0] + y[-1] + 4 * jnp.sum(y[1:-1:2]) + 2 * jnp.sum(y[2:-2:2]))

    d_c = (_c_km_s / _H0) * integral  # comoving distance in Mpc
    d_L = (1 + z) * d_c
    return d_L


__all__ = ["JaxSceneModel", "rebin_to_pixel_scale"]


# --- Pure JAX functions for the forward model ---

def _overlap_matrix_1d(n_in, n_out):
    """1D flux-conserving area-overlap weights of shape ``(n_out, n_in)``.

    Output pixel ``j`` spans ``[j*s, (j+1)*s)`` in input-pixel coordinates with
    ``s = n_in/n_out``, so the output grid exactly tiles the input footprint.
    ``W[j, i]`` is the overlap length between output pixel ``j`` and input pixel
    ``i``; each input column sums to 1, so ``y = W @ x`` conserves total flux
    exactly. Pure NumPy: depends only on shapes, so it is evaluated once at
    trace time and baked into the compiled graph as a constant.
    """
    s = n_in / n_out
    W = np.zeros((n_out, n_in))
    for j in range(n_out):
        lo, hi = j * s, (j + 1) * s
        i0 = int(np.floor(lo))
        i1 = min(int(np.ceil(hi)), n_in)
        idx = np.arange(i0, i1)
        ov = np.minimum(hi, idx + 1.0) - np.maximum(lo, idx.astype(float))
        W[j, idx] = np.clip(ov, 0.0, None)
    return W


def _rebin(model_image, wy, wx):
    """Flux-conserving exact area-overlap resampling: ``Wy @ image @ Wx.T``.

    For axis-aligned grids the 2D pixel-area overlap separates into a product
    of two 1D overlaps, so resampling reduces to two matmuls with the per-axis
    overlap matrices. This matches an exact reprojection and conserves total
    flux exactly, unlike interpolation (``jax.image.resize``) which redistributes
    flux at compact/high-frequency features.

    ``wy`` (``(ny_out, ny)``) and ``wx`` (``(nx_out, nx)``) depend only on the
    grid shapes and are precomputed once per observation in
    :meth:`JaxSceneModel.prepare_obs` (see :func:`_overlap_matrix_1d`).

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

    Both arrays are resampled with the same exact area-overlap operator the
    forward model uses (:func:`_rebin`), so total flux is conserved exactly
    and the result is jit/grad-clean. Works in either direction: a coarser
    ``new_pixel_scale`` (> ``pixel_scale``) downsamples, a finer one upsamples.

    Resolving the "different sizes" complication
    --------------------------------------------
    The image and the PSF share the *same* starting ``pixel_scale`` but have
    different extents (e.g. a 120x120 image and a 25x25 PSF). To stay
    physically consistent for convolution they must be rescaled by the **same
    factor**, and each must end on a **whole** number of pixels. Those two
    requirements only coexist exactly when the factor divides both sizes.

    The key fact that dissolves most of the tension: ``_overlap_matrix_1d``
    (hence ``_rebin``) is exact for *arbitrary, non-integer* factors -- the
    factor itself need not be an integer, only each output *shape* must be a
    whole pixel count. So the scheme is:

    1. Round the **image** output shape to the nearest integer at the
       requested scale. The image is the larger array, so its realised factor
       ``n_in / n_out`` lands closest to the request (rounding error ~ 1/n).
       This realised factor defines the *actual* common scale returned.
    2. Rescale the **PSF** by that same realised factor, rounding its (small)
       output shape to the nearest integer. Its residual rounding is at most
       half an output pixel; because area-overlap conserves flux exactly and
       the PSF is renormalised to unit sum, that sub-pixel scale slack is
       harmless (and well inside the PSF's own ~few-percent accuracy).

    The realised scale is returned so the caller uses one consistent value
    everywhere instead of the (slightly unrealisable) requested one.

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
    realised_pixel_scale : float
        The pixel scale actually achieved, ``pixel_scale * ny / out_ny`` where
        ``out_ny = round(ny / (new_pixel_scale / pixel_scale))``. It differs
        from ``new_pixel_scale`` by less than one output pixel because the
        output must be a whole number of pixels (e.g. a 120 px, 0.06"/px image
        asked for 0.13" gives out_ny=55 -> 0.1309", not exactly 0.13"). Use
        *this* value downstream (WCS, the next observation's ``pixel_scale``)
        rather than the unrealisable request.
    """
    image = jnp.asarray(image, dtype=_float_dtype())
    psf = jnp.asarray(psf, dtype=_float_dtype())
    if image.ndim != 2 or psf.ndim != 2:
        raise ValueError("image and psf must both be 2D arrays")
    if new_pixel_scale <= 0 or pixel_scale <= 0:
        raise ValueError("pixel scales must be positive")

    factor = new_pixel_scale / pixel_scale  # >1 down-sample, <1 up-sample

    # 1. Image: nearest whole pixel count at the requested scale.
    ny, nx = image.shape
    out_ny = max(1, int(round(ny / factor)))
    out_nx = max(1, int(round(nx / factor)))
    # Realised per-axis factors (the actual scale achieved).
    fy, fx = ny / out_ny, nx / out_nx
    image_out = _rebin(
        image,
        jnp.asarray(_overlap_matrix_1d(ny, out_ny), dtype=_float_dtype()),
        jnp.asarray(_overlap_matrix_1d(nx, out_nx), dtype=_float_dtype()),
    )

    # 2. PSF: rescale by the image's *realised* factor so both end on the same
    # physical grid; its own integer rounding is sub-pixel. Snap to odd dims
    # (when requested) so a centered PSF stays peak-on-pixel for convolution.
    ky, kx = psf.shape
    if psf_odd:
        out_ky, out_kx = _nearest_odd(ky / fy), _nearest_odd(kx / fx)
    else:
        out_ky, out_kx = max(1, int(round(ky / fy))), max(1, int(round(kx / fx)))
    psf_out = _rebin(
        psf,
        jnp.asarray(_overlap_matrix_1d(ky, out_ky), dtype=_float_dtype()),
        jnp.asarray(_overlap_matrix_1d(kx, out_kx), dtype=_float_dtype()),
    )
    if renormalize_psf:
        s = jnp.sum(psf_out)
        psf_out = jnp.where(s > 0, psf_out / s, psf_out)

    # Warn if the achieved scale is meaningfully anisotropic (non-square inputs
    # whose axes round differently) or if the small PSF can't co-scale tightly.
    realised_y, realised_x = pixel_scale * fy, pixel_scale * fx
    if abs(realised_y - realised_x) > 0.01 * realised_y:
        warnings.warn(
            f"Rebinned scale is anisotropic: y={realised_y:.4g}, "
            f"x={realised_x:.4g}. Returning the y-axis value.",
            stacklevel=2)
    psf_realised = pixel_scale * ky / out_ky
    if abs(psf_realised - realised_y) > 0.02 * realised_y:
        warnings.warn(
            f"PSF could not match the image scale within 2% "
            f"(PSF {psf_realised:.4g} vs image {realised_y:.4g}); the PSF is "
            f"too small for clean rebinning to this scale.",
            stacklevel=2)
    if min(out_ky, out_kx) < 5:
        warnings.warn(
            f"Rebinned PSF is only {out_ky}x{out_kx} pixels: at this "
            f"downsample factor it is likely undersampled (FWHM approaching "
            f"the pixel scale), so the convolution kernel is coarse. This is a "
            f"resolution limit of the data, not a bug.",
            stacklevel=2)

    return np.asarray(image_out), np.asarray(psf_out), realised_y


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


def _compute_filter_fluxes(theta, sps, shared_param_names,
                           spatial_param_names, theta_index,
                           config_dict, combined_filter_matrix):
    """Evaluate SEDs and project through filters for all pixels.

    This is the shared first half of the forward model: theta unpacking,
    speculator evaluation, flux normalization, and filter projection.

    Parameters
    ----------
    theta : jnp.ndarray of shape ``(ndim,)``
    sps : JaxSpeculatorBasis
    shared_param_names : list of str
    spatial_param_names : list of str
    theta_index : dict of str -> slice
    config_dict : dict
    combined_filter_matrix : jnp.ndarray of shape ``(n_wave, n_filters)``

    Returns
    -------
    all_phot : jnp.ndarray of shape ``(n_pix, n_filters)``
        Photometric flux for every pixel in every filter, in maggies.
    """
    # Unpack theta into parameter dict
    params = {}
    for k, inds in theta_index.items():
        params[k] = theta[inds]

    # Propagate fixed (non-free) parameters
    for k, info in config_dict.items():
        if k not in theta_index:
            params[k] = jnp.atleast_1d(jnp.array(info["init"],
                                                   dtype=_float_dtype()))

    # Build per-pixel parameter dict for speculator
    pixel_params = {}
    for name in shared_param_names:
        val = params[name]
        pixel_params[name] = val[0] if val.size == 1 else val
    for name in spatial_param_names:
        pixel_params[name] = params[name]

    # Pure call: build_theta_batch reads only its argument, so no traced
    # values leak into sps.params during jit tracing.
    theta_batch = sps.build_theta_batch(pixel_params)
    # Speculator returns ln of (rest-frame maggies at 10pc per Msun) at each
    # rest-frame wavelength.
    log_spec_batch = sps.log_spectrum_batch(theta_batch)

    # Per-pixel normalization to convert rest-frame maggies-at-10pc per Msun
    # to observed-frame maggies:
    #   maggies_obs = spec * mass * (1+z) / (d_L/10pc)^2
    # The (1+z) is the L_nu -> F_nu redshift factor.
    zred_val = params.get("zred", jnp.array([0.0], dtype=_float_dtype()))
    zred = jnp.where(zred_val.size > 0, zred_val[0], 0.0)

    lumdist = _luminosity_distance_mpc(zred)
    # Floor at 1e-5 Mpc (= 10 pc) to avoid div by zero at z=0.
    lumdist = jnp.where(lumdist > 1e-5, lumdist, 1e-5)

    # Prefer logmass (log10 Msun) to avoid exp->log round-trip.
    _LN10 = jnp.log(10.0)
    if "logmass" in params:
        log_mass = params["logmass"] * _LN10   # log10 -> ln
    else:
        mass = params["mass"]
        log_mass = jnp.log(mass)

    log_norms = (log_mass
                 + jnp.log1p(zred)
                 - 2.0 * jnp.log(lumdist * 1e5))
    log_spec_normed = log_spec_batch + log_norms[:, None]

    # Batched filter projection: one matmul for all filters.
    # combined_filter_matrix has photon-counting weights T*dw/lambda,
    # normalized so the matmul gives filter-averaged maggies directly.
    all_phot = _filter_project_all(log_spec_normed, combined_filter_matrix)

    return all_phot


def jax_predict(theta, sps, obs_data_list, shared_param_names,
                spatial_param_names, theta_index,
                config_dict, n_y, n_x,
                combined_filter_matrix=None):
    """Pure-JAX forward model: theta -> list of predicted images.

    This function is designed to be wrapped with ``jax.jit`` and
    differentiated with ``jax.grad`` for use in HMC sampling.

    Parameters
    ----------
    theta : jnp.ndarray of shape ``(ndim,)``
        Free parameter vector.

    sps : JaxSpeculatorBasis
        JAX spectral source (weights are accessed but not modified).

    obs_data_list : list of dict
        Precomputed observation metadata. Each dict contains JAX arrays for
        ``psf``, ``filter_weights``, ``output_shape``.

    shared_param_names : list of str
    spatial_param_names : list of str
    theta_index : dict of str -> slice
    config_dict : dict
    n_y, n_x : int

    Returns
    -------
    predictions : list of jnp.ndarray
        One predicted image per observation.
    """
    all_phot = _compute_filter_fluxes(
        theta, sps, shared_param_names, spatial_param_names,
        theta_index, config_dict, combined_filter_matrix,
    )

    # Per-observation PSF convolution and rebinning
    predictions = []
    for i, obs_d in enumerate(obs_data_list):
        model_image = all_phot[:, i].reshape(n_y, n_x)
        model_image = fftconvolve(model_image, obs_d["psf"], mode='same')
        if obs_d["rebin_wy"] is not None:
            model_image = _rebin(model_image, obs_d["rebin_wy"],
                                 obs_d["rebin_wx"])
        predictions.append(model_image)

    return predictions


def jax_predict_on_grid(theta, sps, n_filters, shared_param_names,
                        spatial_param_names, theta_index,
                        config_dict, n_y, n_x,
                        combined_filter_matrix):
    """Pure-JAX forward model on the fine model grid (no PSF or rebinning).

    Same as ``jax_predict`` but skips PSF convolution and resampling,
    returning flux images at the native model pixel scale.

    Parameters
    ----------
    theta : jnp.ndarray of shape ``(ndim,)``
    sps : JaxSpeculatorBasis
    n_filters : int
        Number of filters/observations.
    shared_param_names : list of str
    spatial_param_names : list of str
    theta_index : dict of str -> slice
    config_dict : dict
    n_y, n_x : int
        Model grid dimensions.
    combined_filter_matrix : jnp.ndarray of shape ``(n_wave, n_filters)``

    Returns
    -------
    predictions : list of jnp.ndarray
        One ``(n_y, n_x)`` image per filter, in maggies on the model grid.
    """
    all_phot = _compute_filter_fluxes(
        theta, sps, shared_param_names, spatial_param_names,
        theta_index, config_dict, combined_filter_matrix,
    )

    return [all_phot[:, i].reshape(n_y, n_x) for i in range(n_filters)]


def _build_pixel_block_indices(spatial_names, spatial_npp, theta_index, n_pix):
    """Build the (n_pix, n_block) index table for per-pixel block transforms.

    Single source of truth for the per-pixel block layout, shared by
    ``JaxSceneModel.build_log_posterior_fn`` (the ``mass_chol`` transform)
    and the block-IMM estimators in ``fitting.jax_sampling``.

    Layout: spatial params in declaration order; each multi-component param
    contributes its components in order. For pixel ``i`` and block column ``k``
    corresponding to ``(name, c)``, the index into flat ``theta`` is

    - ``theta_index[name].start + i``               if ``n_per_pixel == 1``
    - ``theta_index[name].start + i * npp + c``     if ``n_per_pixel > 1``

    Returns
    -------
    indices : ndarray of shape ``(n_pix, n_block)`` and dtype int32
    layout : list of (name, component_index) of length n_block
    """
    cols = []
    layout = []
    for name in spatial_names:
        npp = spatial_npp[name]
        start = int(theta_index[name].start)
        if npp == 1:
            cols.append(start + np.arange(n_pix, dtype=np.int32))
            layout.append((name, 0))
        else:
            for c in range(npp):
                cols.append(start + np.arange(n_pix, dtype=np.int32) * npp + c)
                layout.append((name, c))
    return np.stack(cols, axis=1), layout


class JaxSceneModel(ProspectorParams):
    """JAX-differentiable 2D spatially-resolved SED model.

    This is the JAX equivalent of ``SceneModel``. It inherits from
    ``ProspectorParams`` for compatibility with the existing fitting
    infrastructure, but its ``predict`` method uses pure JAX operations
    that support ``jax.jit`` and ``jax.grad``.

    Parameters
    ----------
    shared_config : dict
        Shared (global) parameter specifications.

    spatial_config : dict
        Per-pixel parameter specifications.

    pixel_grid : PixelGrid
        Model pixel grid.
    """

    def __init__(self, shared_config, spatial_config, pixel_grid,
                 verbose=True, **kwargs):
        self.pixel_grid = pixel_grid
        self._shared_param_names = list(shared_config.keys())
        self._spatial_param_names = list(spatial_config.keys())
        self._n_pix = pixel_grid.n_pix

        self._spatial_n_per_pixel = {}
        for name, spec in spatial_config.items():
            self._spatial_n_per_pixel[name] = spec.get("N", 1)

        # Build combined config (same as SceneModel)
        combined_config = {}
        for name, spec in shared_config.items():
            combined_config[name] = deepcopy(spec)

        for name, spec in spatial_config.items():
            expanded = deepcopy(spec)
            n_per_pixel = spec.get("N", 1)
            n_total = self._n_pix * n_per_pixel
            expanded["N"] = n_total

            init = np.atleast_1d(spec.get("init", 0.0))
            if init.size < n_total:
                expanded["init"] = np.tile(init,
                                           n_total // init.size)[:n_total]
            else:
                expanded["init"] = init[:n_total]

            prior = spec.get("prior", None)
            if prior is not None:
                expanded["prior"] = self._expand_prior(prior, n_total)

            if "init_disp" in spec:
                d = np.atleast_1d(spec["init_disp"])
                if d.size < n_total:
                    expanded["init_disp"] = np.tile(
                        d, n_total // max(d.size, 1))[:n_total]

            combined_config[name] = expanded

        param_order = self._shared_param_names + self._spatial_param_names
        super().__init__(combined_config, verbose=verbose,
                         param_order=param_order, **kwargs)

        # Cache for precomputed observation data (populated by prepare_obs)
        self._obs_data_cache = None
        self._combined_filter_matrix = None

    @staticmethod
    def _expand_prior(prior, n_total):
        """Expand a scalar prior to vector length n_total."""
        new_prior = deepcopy(prior)
        for k in new_prior.prior_params:
            val = np.atleast_1d(new_prior.params.get(k, 0.0))
            if val.size < n_total:
                new_prior.params[k] = np.tile(
                    val, n_total // max(val.size, 1))[:n_total]
        return new_prior

    def prepare_obs(self, observations, sps):
        """Precompute observation metadata for the JAX forward model.

        This must be called once before fitting. It converts PSFs, filter
        weights, and other per-observation constants into JAX arrays and
        caches them for use in the jitted forward model.

        Parameters
        ----------
        observations : list of ImageObservation
        sps : JaxSpeculatorBasis
        """
        # Use a reference wavelength grid for filter weight computation.
        # NOTE: the weights are frozen at the *initial* redshift. The forward
        # model handles a varying zred only through the (1+z)/d_L^2 flux
        # normalization, NOT by re-shifting the bands, so a free zred is
        # only valid for tiny excursions around init.
        zred_init = float(np.atleast_1d(
            self.config_dict.get("zred", {}).get("init", 0.0))[0])
        if self.config_dict.get("zred", {}).get("isfree", False):
            warnings.warn(
                "zred is a free parameter, but the filter projection weights "
                "are computed once at zred_init and NOT updated as zred "
                "varies. Only the flux normalization responds to zred; the "
                "filter band-shifting does not. Fix zred, or expect biased "
                "results for excursions beyond ~1% in (1+z).",
                stacklevel=2)
        ref_wave = jnp.array(sps.wavelengths, dtype=_float_dtype()) * (1 + zred_init)

        n_y, n_x = self.pixel_grid.n_y, self.pixel_grid.n_x
        obs_data_list = []
        combined_cols = []
        for obs in observations:
            filt = obs._filter
            weights = _compute_filter_weights(
                filt.wavelength, filt.transmission, ref_wave)
            # Normalize so the matmul gives photon-counting filter average
            # of a spectrum already in maggies units.
            wsum = float(jnp.sum(weights))
            norm_weights = weights / wsum if wsum > 0 else weights
            # Precompute the flux-conserving area-overlap resampling matrices
            # once per observation (they depend only on the model->obs grid
            # shapes). None when no resampling is needed.
            out_shape = tuple(obs.flux.shape)
            if out_shape == (n_y, n_x):
                rebin_wy = rebin_wx = None
            else:
                rebin_wy = jnp.array(_overlap_matrix_1d(n_y, out_shape[0]),
                                     dtype=_float_dtype())
                rebin_wx = jnp.array(_overlap_matrix_1d(n_x, out_shape[1]),
                                     dtype=_float_dtype())
            obs_data_list.append({
                "psf": jnp.array(obs.psf, dtype=_float_dtype()),
                "filter_weights": norm_weights,
                "output_shape": out_shape,
                "rebin_wy": rebin_wy,
                "rebin_wx": rebin_wx,
            })
            combined_cols.append(norm_weights)

        # (n_wave, n_filters) — one matmul replaces N per-filter projections.
        # Cast to the working dtype so the projection matmul keeps the big
        # (n_pix, n_wave) spectrum array in float32 (no float64 promotion).
        self._combined_filter_matrix = jnp.stack(combined_cols, axis=1).astype(
            _float_dtype())
        self._obs_data_cache = obs_data_list
        self._sps_ref = sps

    def predict(self, theta, observations, sps=None, **extras):
        """Generate 2D model image predictions using JAX.

        Parameters
        ----------
        theta : ndarray or jnp.ndarray of shape ``(ndim,)``
        observations : list of ImageObservation
        sps : JaxSpeculatorBasis

        Returns
        -------
        predictions : list of jnp.ndarray
        mfrac : float
        """
        if sps is None:
            sps = self._sps_ref

        if self._obs_data_cache is None:
            self.prepare_obs(observations, sps)

        self.set_parameters(np.asarray(theta))

        theta_jax = jnp.array(theta, dtype=_float_dtype())

        predictions = jax_predict(
            theta_jax, sps, self._obs_data_cache,
            self._shared_param_names, self._spatial_param_names,
            self.theta_index, self.config_dict,
            self.pixel_grid.n_y, self.pixel_grid.n_x,
            self._combined_filter_matrix,
        )

        return predictions, 1.0

    def predict_model_grid(self, theta, observations, sps=None, **extras):
        """Predict flux images on the fine model grid (no PSF or rebinning).

        Parameters
        ----------
        theta : ndarray or jnp.ndarray of shape ``(ndim,)``
        observations : list of ImageObservation
        sps : JaxSpeculatorBasis

        Returns
        -------
        predictions : list of jnp.ndarray
            One ``(n_y, n_x)`` image per observation, in maggies.
        mfrac : float
        """
        if sps is None:
            sps = self._sps_ref

        if self._obs_data_cache is None:
            self.prepare_obs(observations, sps)

        self.set_parameters(np.asarray(theta))

        theta_jax = jnp.array(theta, dtype=_float_dtype())

        predictions = jax_predict_on_grid(
            theta_jax, sps, len(observations),
            self._shared_param_names, self._spatial_param_names,
            self.theta_index, self.config_dict,
            self.pixel_grid.n_y, self.pixel_grid.n_x,
            self._combined_filter_matrix,
        )

        return predictions, 1.0

    def build_log_posterior_fn(self, observations, sps, spatial_priors=None,
                               barrier_k=None,
                               whiten_gmrf=None,
                               mass_chol=None,
                               u_ref=None):
        """Build a pure JAX log-posterior function for HMC sampling.

        The returned log-posterior operates in **unconstrained space** via
        smooth bijections (sigmoid for doubly-bounded, exp/neg-exp for
        one-sided bounds). NUTS samples over all of R^n; the transform
        and its log-Jacobian are applied internally.

        Three optional reparameterizations can be layered on top of the
        bijection to improve HMC geometry on correlated posteriors:

        - ``whiten_gmrf`` applies a 2D-DCT-based non-centered
          reparameterization for spatial parameters with a GMRF prior.
          The sampling-space coordinate is whitened to ``z ~ N(0, I)``;
          the inverse-whitening transform absorbs the GMRF prior's spatial
          correlation structure. Multi-component spatial parameters
          (``n_per_pixel > 1``, e.g. ``logsfr_ratios``) are supported —
          each component is whitened independently along the spatial
          axes, matching the per-component independent smoothing of
          :class:`GMRFPrior`. For unbounded (identity) bijections the
          decorrelation in z-space is exact; for bounded (sigmoid)
          bijections it is approximate (the change of variables is still
          exact and unbiased, but z-space geometry is less than perfectly
          isotropic) — a warning is emitted in that case.

        - ``mass_chol`` applies a per-pixel block-diagonal linear transform
          ``u = L^{-T} w`` to the spatial parameter axis. With ``L`` chosen
          as the Cholesky of an estimated per-pixel mass matrix, this makes
          NUTS effectively use a block-diagonal IMM while it still sees
          identity. Two block layouts are accepted and auto-detected from
          ``mass_chol.shape[1]``: the single-component block (one row per
          ``n_per_pixel == 1`` spatial param) or the **full** per-pixel block
          (``sum(n_per_pixel)`` rows, including multi-component params such as
          ``logsfr_ratios``), as produced by ``estimate_gn_block_diag_imm``.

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
          * The (constant) jacobian and spatial-prior values at ``u_ref``
            are subtracted, so the returned log-posterior is ~0 at the
            reference instead of O(1e4).

          The dropped constant is exposed as ``log_posterior_fn.lnp_offset``
          (raw lnp = returned lnp + offset).

        Parameters
        ----------
        observations : list of ImageObservation
        sps : JaxSpeculatorBasis
        spatial_priors : SpatialPriorSet, optional
            Spatial priors (GMRF, radial AGN, etc.)
        barrier_k : ignored, kept for backward compatibility
        whiten_gmrf : dict {param_name: lam}, optional
            Smoothing strengths for DCT-whitened spatial parameters.
        mass_chol : ndarray of shape ``(n_pix, n_block, n_block)``, optional
            Lower-triangular Cholesky factors of per-pixel mass matrix
            blocks. If supplied, the spatial axes of the sampling
            variable are interpreted in ``w`` coordinates and converted via
            ``u = L^{-T} w`` before the bijection.
        u_ref : ndarray of shape ``(ndim,)`` or ``"init"``, optional
            Reference point in **bare-bijection** unconstrained space (e.g.
            ``opt_result["u_map"]`` from :func:`run_jax_optimize`). The
            string ``"init"`` uses the model's current ``theta``. Enables
            the centering described above. Default None (no centering).

        Returns
        -------
        log_posterior_fn : callable
            ``f(u) -> float`` where ``u`` lives in (sampling) unconstrained
            space. When ``u_ref`` is set, carries an ``lnp_offset`` float
            attribute (the dropped constant).
        constrain_fn : callable
            ``f(u) -> theta`` maps unconstrained to physical parameters.
        unconstrain_fn : callable
            ``f(theta) -> u`` maps physical parameters to unconstrained.
        """
        self.prepare_obs(observations, sps)

        # Precompute observed data as JAX arrays
        obs_flux_list = []
        obs_unc_list = []
        obs_mask_list = []
        for obs in observations:
            obs_flux_list.append(jnp.array(obs.flux, dtype=_float_dtype()))
            obs_unc_list.append(jnp.array(obs.uncertainty, dtype=_float_dtype()))
            obs_mask_list.append(jnp.array(obs.mask, dtype=bool))

        # Precompute prior bounds as single vectors over all of theta.
        all_lo = np.full(self.ndim, -np.inf)
        all_hi = np.full(self.ndim, np.inf)
        for k, inds in self.theta_index.items():
            prior = self.config_dict[k]["prior"]
            try:
                lo, hi = prior.bounds()
                all_lo[inds] = np.atleast_1d(lo)
                all_hi[inds] = np.atleast_1d(hi)
            except (NotImplementedError, AttributeError):
                pass

        # ---- Build per-dimension transform type as an integer code ----
        # 0 = unbounded (identity), 1 = both bounds (sigmoid),
        # 2 = lower-only (exp shift), 3 = upper-only (neg-exp shift)
        fin_lo = np.isfinite(all_lo)
        fin_hi = np.isfinite(all_hi)
        ttype = np.zeros(self.ndim, dtype=np.int32)
        ttype[fin_lo & fin_hi] = 1
        ttype[fin_lo & ~fin_hi] = 2
        ttype[~fin_lo & fin_hi] = 3
        ttype_j = jnp.array(ttype)

        # Precompute widths for doubly-bounded dims (safe default 1 elsewhere)
        widths = np.where(ttype == 1, all_hi - all_lo, 1.0)
        lo_j = jnp.array(all_lo, dtype=_float_dtype())
        hi_j = jnp.array(all_hi, dtype=_float_dtype())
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
            theta = jnp.where(ttype_j == 1, lo_j + w_j * sig_u,
                    jnp.where(ttype_j == 2, lo_j + jnp.exp(u),
                    jnp.where(ttype_j == 3, hi_j - jnp.exp(-u),
                              u)))
            return theta

        def unconstrain(theta):
            """Map constrained theta -> unconstrained u (per-element)."""
            # Normalized position in [0,1] for doubly-bounded dims
            t = (theta - lo_j) / w_j
            t_safe = jnp.clip(t, 1e-6, 1.0 - 1e-6)
            u = jnp.where(ttype_j == 1, jnp.log(t_safe) - jnp.log(1.0 - t_safe),
                jnp.where(ttype_j == 2, jnp.log(jnp.maximum(theta - lo_j, 1e-30)),
                jnp.where(ttype_j == 3, -jnp.log(jnp.maximum(hi_j - theta, 1e-30)),
                          theta)))
            return u

        def log_det_jacobian(u):
            """Sum of log|d(theta_i)/d(u_i)| over all dimensions."""
            # type 1 (sigmoid): log(width) + log(sig(u)) + log(1-sig(u))
            #   = log(width) - softplus(-u) - softplus(u)
            # type 2 (exp): log(exp(u)) = u
            # type 3 (neg-exp): log(exp(-u)) = -u
            # type 0: log(1) = 0
            ldj = jnp.where(ttype_j == 1,
                            log_w_j - jax.nn.softplus(-u) - jax.nn.softplus(u),
                  jnp.where(ttype_j == 2, u,
                  jnp.where(ttype_j == 3, -u,
                            0.0)))
            return jnp.sum(ldj)

        # Capture references for the closure
        obs_data_list = self._obs_data_cache
        combined_filter_matrix = self._combined_filter_matrix
        shared_names = self._shared_param_names
        spatial_names = self._spatial_param_names
        spatial_npp = self._spatial_n_per_pixel
        theta_index = self.theta_index
        config_dict = self.config_dict
        n_pix = self._n_pix
        n_y = self.pixel_grid.n_y
        n_x = self.pixel_grid.n_x

        # ---- Whitening reparameterization for GMRF-coupled spatial params ----
        whiten_gmrf = whiten_gmrf or {}
        for name in whiten_gmrf:
            if name not in spatial_names:
                raise ValueError(
                    f"whiten_gmrf: '{name}' is not a spatial parameter")
            if ttype[theta_index[name]].max() != 0:
                warnings.warn(
                    f"whiten_gmrf: '{name}' uses a non-identity bijection "
                    "(bounded prior). The change of variables is still "
                    "exact and the inferred theta posterior is unbiased, "
                    "but the prior contribution in z-space won't be "
                    "perfectly isotropic — the sampler may be less "
                    "efficient than for an unbounded prior. Consider "
                    "switching to a Normal/StudentT (unbounded) prior if "
                    "you want the full benefit of whitening.",
                    stacklevel=2)

        # Items: (name, lam, n_per_pixel)
        whiten_items = [(name, float(lam), int(spatial_npp[name]))
                        for name, lam in whiten_gmrf.items()]
        mu_dct = gmrf_dct_eigenvalues(n_y, n_x) if whiten_items else None
        whiten_slices = {name: theta_index[name] for name, _, _ in whiten_items}

        # ---- Block-diagonal mass-matrix transform (per-pixel) ----
        # Two layouts supported, auto-detected from mass_chol.shape[1]:
        #   - "full":   all spatial params (the _build_pixel_block_indices
        #               layout, including multi-component params)
        #   - "single": only the n_per_pixel==1 columns of that layout
        if mass_chol is not None:
            mass_chol = jnp.asarray(mass_chol, dtype=_float_dtype())
            n_block_received = int(mass_chol.shape[1])
            indices_full, layout_full = _build_pixel_block_indices(
                spatial_names, spatial_npp, theta_index, n_pix)
            single_cols = [k for k, (name, _c) in enumerate(layout_full)
                           if spatial_npp[name] == 1]
            n_block_full = len(layout_full)
            n_block_single = len(single_cols)

            if n_block_received == n_block_full:
                pixel_block_indices = indices_full
                n_block = n_block_full
            elif n_block_received == n_block_single:
                if n_block_single == 0:
                    raise ValueError(
                        "mass_chol provided but no n_per_pixel==1 spatial "
                        "params exist; nothing to transform")
                pixel_block_indices = indices_full[:, single_cols]
                n_block = n_block_single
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
        else:
            pixel_block_indices_j = None
            n_block = 0

        def apply_whitening(u):
            """Replace whitened-z slices in u with their inverse-whitened values."""
            for name, lam, npp in whiten_items:
                idx = whiten_slices[name]
                z = u[idx]
                x = gmrf_whiten_inverse(z, lam, n_y, n_x,
                                        n_per_pixel=npp, mu=mu_dct)
                u = u.at[idx].set(x)
            return u

        def apply_mass_transform(u):
            """Apply per-pixel u_spatial = L^{-T} w_spatial (sampling -> existing u)."""
            if mass_chol is None:
                return u
            # Gather the block-eligible spatial entries into (n_pix, n_block).
            w_pix = u[pixel_block_indices_j]
            # u_pix = L^{-T} w_pix  per pixel; vmap over pixels.
            u_pix = jax.vmap(
                lambda L, w: jax.scipy.linalg.solve_triangular(
                    L, w, lower=True, trans="T"))(mass_chol, w_pix)
            return u.at[pixel_block_indices_j].set(u_pix)

        def apply_inverse_mass_transform(u):
            """Apply per-pixel w_spatial = L^T u_spatial (existing u -> sampling)."""
            if mass_chol is None:
                return u
            u_pix = u[pixel_block_indices_j]
            w_pix = jax.vmap(lambda L, x: L.T @ x)(mass_chol, u_pix)
            return u.at[pixel_block_indices_j].set(w_pix)

        def apply_inverse_whitening(u):
            """Map existing-u -> whitened-z for the configured params."""
            for name, lam, npp in whiten_items:
                idx = whiten_slices[name]
                x = u[idx]
                z = gmrf_whiten_forward(x, lam, n_y, n_x,
                                        n_per_pixel=npp, mu=mu_dct)
                u = u.at[idx].set(z)
            return u

        # ---- Per-obs noise weights, precomputed once: w = mask / sigma^2 ----
        obs_w_list = []
        for unc, mask in zip(obs_unc_list, obs_mask_list):
            safe_var = jnp.where(mask, unc**2, 1.0)
            obs_w_list.append(jnp.where(mask, 1.0 / safe_var, 0.0))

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
        u_ref_j = None
        preds_ref = None
        a_ref_list = None
        if centered:
            u_ref_j = jnp.asarray(u_ref, dtype=_float_dtype())
            theta_ref = constrain(u_ref_j)
            preds_ref = jax_predict(
                theta_ref, sps, obs_data_list,
                shared_names, spatial_names,
                theta_index, config_dict, n_y, n_x,
                combined_filter_matrix,
            )
            ldj_ref = float(log_det_jacobian(u_ref_j))
            if spatial_priors is not None:
                lnp_spatial_ref = float(spatial_priors.log_prior(
                    theta_ref, theta_index, spatial_names, spatial_npp,
                    n_y, n_x))
            # a_ref = w * (pred_ref - flux): linear coefficient of the
            # delta-chi2 expansion. chi2_ref is the dropped constant.
            a_ref_list = []
            for pred_r, flux, w in zip(preds_ref, obs_flux_list, obs_w_list):
                r = pred_r - flux
                a_ref_list.append(w * r)
                chi2_ref += float(jnp.sum(w * r * r))

        def log_posterior(u):
            # Sampling space -> existing unconstrained space.
            # Mass transform first (acts on parameter axis), then whitening
            # (acts on spatial axis); they commute for n_per_pixel=1 params.
            # The u_ref shift is outermost: the sampling variable is the
            # offset from the reference point (O(posterior width), which is
            # what keeps float32 leapfrog position updates from quantizing).
            u_eff = apply_mass_transform(u)
            u_eff = apply_whitening(u_eff)
            if centered:
                u_eff = u_ref_j + u_eff

            # --- Transform to constrained (physical) space ---
            theta = constrain(u_eff)
            lnp_jacobian = log_det_jacobian(u_eff) - ldj_ref

            # --- Forward model (operates on physical theta) ---
            predictions = jax_predict(
                theta, sps, obs_data_list,
                shared_names, spatial_names,
                theta_index, config_dict, n_y, n_x,
                combined_filter_matrix,
            )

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

            # --- Spatial priors (operate on physical theta) ---
            lnp_spatial = 0.0
            if spatial_priors is not None:
                lnp_spatial = spatial_priors.log_prior(theta, theta_index,
                                                       spatial_names,
                                                       spatial_npp,
                                                       n_y, n_x) - lnp_spatial_ref

            return lnp_jacobian + lnp_data + lnp_spatial

        # Constant dropped by the centering: raw lnp = returned lnp + offset.
        log_posterior.lnp_offset = ((-0.5 * chi2_ref + ldj_ref
                                     + lnp_spatial_ref) if centered else 0.0)
        log_posterior.chi2_ref = chi2_ref
        log_posterior.u_ref = (np.asarray(u_ref_j) if centered else None)

        # Wrap the elementwise bijection so callers convert in/out of the
        # sampling space (whitened-z + per-pixel-w + u_ref offset) rather
        # than the bare-bijection u.
        has_reparam = bool(whiten_items) or (mass_chol is not None) or centered

        if has_reparam:
            def constrain_with_reparam(u):
                u_eff = apply_mass_transform(u)
                u_eff = apply_whitening(u_eff)
                if centered:
                    u_eff = u_ref_j + u_eff
                return constrain(u_eff)

            def unconstrain_with_reparam(theta):
                u_eff = unconstrain(theta)
                if centered:
                    u_eff = u_eff - u_ref_j
                u_eff = apply_inverse_whitening(u_eff)
                u_eff = apply_inverse_mass_transform(u_eff)
                return u_eff

            def u_to_z(u):
                """Map bare-bijection u-space to sampler-space z (forward reparam).

                Use this to transform an unconstrained-space point (e.g. a u_map
                from MAP optimization run without reparam) into the coordinates
                that the reparam-enabled log_posterior actually consumes.
                """
                if centered:
                    u = u - u_ref_j
                z = apply_inverse_whitening(u)
                z = apply_inverse_mass_transform(z)
                return z

            def z_to_u(z):
                """Map sampler-space z to bare-bijection u-space (inverse reparam)."""
                u = apply_mass_transform(z)
                u = apply_whitening(u)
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

    def get_pixel_map(self, param_name):
        """Extract a 2D map of a spatial parameter's current values."""
        if param_name not in self._spatial_param_names:
            raise ValueError(f"{param_name} is not a spatial parameter")

        vals = self.params[param_name]
        n_per_pixel = self._spatial_n_per_pixel[param_name]

        if n_per_pixel == 1:
            return vals.reshape(self.pixel_grid.n_y, self.pixel_grid.n_x)
        else:
            return vals.reshape(self.pixel_grid.n_y, self.pixel_grid.n_x,
                                n_per_pixel)
