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


__all__ = ["JaxSceneModel"]


# --- Pure JAX functions for the forward model ---

def _rebin(model_image, output_shape):
    """Flux-conserving resampling to an arbitrary output shape.

    Uses ``jax.image.resize`` with bilinear interpolation, which supports
    non-integer scale factors. Total flux is conserved by multiplying by the
    ratio of input to output pixel counts.

    Parameters
    ----------
    model_image : jnp.ndarray of shape ``(ny, nx)``
    output_shape : tuple of (int, int)
        Target ``(ny_out, nx_out)`` shape.

    Returns
    -------
    rebinned : jnp.ndarray of shape ``(ny_out, nx_out)``
    """
    n_in = model_image.shape[0] * model_image.shape[1]
    n_out = output_shape[0] * output_shape[1]
    rebinned = jax.image.resize(model_image, output_shape, method="bilinear")
    return rebinned * (n_in / n_out)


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
    return spec_batch @ combined_filter_matrix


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

    sps.update(**pixel_params)
    theta_batch = sps._build_theta_batch()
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
                spatial_param_names, spatial_n_per_pixel, theta_index,
                config_dict, n_pix, n_y, n_x, pixel_scale,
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
    spatial_n_per_pixel : dict
    theta_index : dict of str -> slice
    config_dict : dict
    n_pix, n_y, n_x : int
    pixel_scale : float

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
        if (n_y, n_x) != obs_d["output_shape"]:
            model_image = _rebin(model_image, obs_d["output_shape"])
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
        # Use a reference wavelength grid for filter weight computation
        zred_init = float(np.atleast_1d(
            self.config_dict.get("zred", {}).get("init", 0.0))[0])
        ref_wave = jnp.array(sps.wavelengths, dtype=_float_dtype()) * (1 + zred_init)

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
            obs_data_list.append({
                "psf": jnp.array(obs.psf, dtype=_float_dtype()),
                "filter_weights": norm_weights,
                "output_shape": tuple(obs.flux.shape),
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
            self._spatial_n_per_pixel, self.theta_index,
            self.config_dict, self._n_pix,
            self.pixel_grid.n_y, self.pixel_grid.n_x,
            self.pixel_grid.pixel_scale,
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
                               mass_chol=None):
        """Build a pure JAX log-posterior function for HMC sampling.

        The returned log-posterior operates in **unconstrained space** via
        smooth bijections (sigmoid for doubly-bounded, exp/neg-exp for
        one-sided bounds). NUTS samples over all of R^n; the transform
        and its log-Jacobian are applied internally.

        Two optional reparameterizations can be layered on top of the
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
            blocks. The block axis ordering matches ``mass_chol_param_names``
            (next argument). If supplied, the spatial axes of the sampling
            variable are interpreted in ``w`` coordinates and converted via
            ``u = L^{-T} w`` before the bijection.

        Returns
        -------
        log_posterior_fn : callable
            ``f(u) -> float`` where ``u`` lives in unconstrained space.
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
        pix_scale = self.pixel_grid.pixel_scale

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
        #   - "single": only n_per_pixel==1 spatial params (original layout)
        #   - "full":   all spatial params, with each multi-component param
        #               contributing its components in order. The per-pixel
        #               block size is sum(n_per_pixel) over all spatial params.
        # The per-pixel-(name, c) slot maps to theta index:
        #   single-component (npp=1): theta_index[name].start + i
        #   multi-component (npp>1):  theta_index[name].start + i*npp + c
        if mass_chol is not None:
            mass_chol = jnp.asarray(mass_chol, dtype=_float_dtype())
            n_block_received = int(mass_chol.shape[1])
            n_block_single = sum(1 for n in spatial_names if spatial_npp[n] == 1)
            n_block_full = sum(spatial_npp[n] for n in spatial_names)

            def _idx_full():
                cols = []
                for name in spatial_names:
                    npp_n = spatial_npp[name]
                    start_n = int(theta_index[name].start)
                    if npp_n == 1:
                        cols.append(start_n + np.arange(n_pix, dtype=np.int32))
                    else:
                        for c in range(npp_n):
                            cols.append(start_n
                                        + np.arange(n_pix, dtype=np.int32) * npp_n
                                        + c)
                return np.stack(cols, axis=1)  # (n_pix, n_block_full)

            def _idx_single():
                cols = []
                for name in spatial_names:
                    if spatial_npp[name] == 1:
                        start_n = int(theta_index[name].start)
                        cols.append(start_n + np.arange(n_pix, dtype=np.int32))
                if not cols:
                    raise ValueError(
                        "mass_chol provided but no n_per_pixel==1 spatial "
                        "params exist; nothing to transform")
                return np.stack(cols, axis=1)  # (n_pix, n_block_single)

            if n_block_received == n_block_full:
                pixel_block_indices = _idx_full()
                n_block = n_block_full
            elif n_block_received == n_block_single:
                pixel_block_indices = _idx_single()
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

        def log_posterior(u):
            # Sampling space -> existing unconstrained space.
            # Mass transform first (acts on parameter axis), then whitening
            # (acts on spatial axis); they commute for n_per_pixel=1 params.
            u_eff = apply_mass_transform(u)
            u_eff = apply_whitening(u_eff)

            # --- Transform to constrained (physical) space ---
            theta = constrain(u_eff)
            lnp_jacobian = log_det_jacobian(u_eff)

            # --- Forward model (operates on physical theta) ---
            predictions = jax_predict(
                theta, sps, obs_data_list,
                shared_names, spatial_names, spatial_npp,
                theta_index, config_dict, n_pix, n_y, n_x, pix_scale,
                combined_filter_matrix,
            )

            # --- Chi-squared likelihood ---
            # The Gaussian normalization terms -- n_data*log(2*pi) and
            # sum(log(var)) -- are theta-INDEPENDENT constants in this 2D path
            # (the uncertainties are fixed; there is no jitter/outlier noise
            # parameter). They are intentionally omitted: dropping a constant
            # leaves the posterior shape, gradients, and samples unchanged, but
            # keeps |log p| small (~0.5*dof) instead of ~1e6 for maggie-scale
            # fluxes. That large constant offset is dominated by sum(log(var))
            # for tiny maggie uncertainties and, if retained, destroys float32
            # precision in the NUTS energy / accept-reject and U-turn checks
            # (the ULP near 1e6 is ~0.25, larger than the energy drift NUTS
            # must resolve). If a theta-DEPENDENT noise parameter is ever added,
            # the log(var) term becomes informative and must be restored here.
            lnp_data = 0.0
            for pred, flux, unc, mask in zip(predictions, obs_flux_list,
                                             obs_unc_list, obs_mask_list):
                residual = (pred - flux) * mask
                var = unc**2
                # Avoid division by zero in masked pixels
                safe_var = jnp.where(mask, var, 1.0)
                chi2 = jnp.sum(residual**2 / safe_var)
                lnp_data = lnp_data - 0.5 * chi2

            # --- Spatial priors (operate on physical theta) ---
            lnp_spatial = 0.0
            if spatial_priors is not None:
                lnp_spatial = spatial_priors.log_prior(theta, theta_index,
                                                       spatial_names,
                                                       spatial_npp,
                                                       n_y, n_x)

            return lnp_jacobian + lnp_data + lnp_spatial

        # Wrap the elementwise bijection so callers convert in/out of the
        # sampling space (whitened-z + per-pixel-w) rather than the
        # bare-bijection u.
        has_reparam = bool(whiten_items) or (mass_chol is not None)

        if has_reparam:
            def constrain_with_reparam(u):
                u_eff = apply_mass_transform(u)
                u_eff = apply_whitening(u_eff)
                return constrain(u_eff)

            def unconstrain_with_reparam(theta):
                u_eff = unconstrain(theta)
                u_eff = apply_inverse_whitening(u_eff)
                u_eff = apply_inverse_mass_transform(u_eff)
                return u_eff

            def u_to_z(u):
                """Map bare-bijection u-space to sampler-space z (forward reparam).

                Use this to transform an unconstrained-space point (e.g. a u_map
                from MAP optimization run without reparam) into the coordinates
                that the reparam-enabled log_posterior actually consumes.
                """
                z = apply_inverse_whitening(u)
                z = apply_inverse_mass_transform(z)
                return z

            def z_to_u(z):
                """Map sampler-space z to bare-bijection u-space (inverse reparam)."""
                u = apply_mass_transform(z)
                u = apply_whitening(u)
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
