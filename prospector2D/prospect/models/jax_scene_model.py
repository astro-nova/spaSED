import numpy as np
from copy import deepcopy
from functools import partial

import jax
import jax.numpy as jnp
from jax.scipy.signal import fftconvolve

from .parameters import ProspectorParams
from ..sources.constants import to_cgs_at_10pc as to_cgs
from ..sources.constants import lightspeed
from ..spectral import as_spectral_model
from ..spectral.cosmology import luminosity_distance_mpc


def _luminosity_distance_mpc(z):
    """JAX-compatible luminosity distance (flat LCDM, WMAP9), in Mpc.

    Delegates to :func:`prospect.spectral.cosmology.luminosity_distance_mpc`
    (Simpson's rule on an odd number of points; agrees with astropy WMAP9 to
    <4e-4 for z < 6).
    """
    return luminosity_distance_mpc(z, xp=jnp)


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
    """Precompute trapezoidal integration weights for a filter.

    Weights encode ``T(lambda) * lambda * dw`` for the trapezoidal rule,
    appropriate for integrating an Flambda spectrum through a filter
    in the photon-counting convention.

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
        Integration weights: T * lambda * dw.
    """
    trans = jnp.interp(obs_wave, jnp.array(filt_wavelength),
                       jnp.array(filt_transmission),
                       left=0.0, right=0.0)
    dw = jnp.zeros_like(obs_wave)
    dx = jnp.diff(obs_wave)
    dw = dw.at[:-1].add(dx / 2)
    dw = dw.at[1:].add(dx / 2)
    return trans * obs_wave * dw


def _filter_project_all(log_fnu, combined_filter_matrix):
    """Project all pixel spectra through ALL filters in one matmul.

    Works in log-space to avoid float32 overflow: exponentiates the
    log F_nu spectrum once, then dots with pre-normalized filter
    weights to get maggies.

    Parameters
    ----------
    log_fnu : jnp.ndarray of shape ``(n_pix, n_wave)``
        ln(F_nu) in erg/s/cm^2/Hz (natural log), observed frame.
    combined_filter_matrix : jnp.ndarray of shape ``(n_wave, n_filters)``
        Stacked F_nu filter weights (T * c * dw / (lambda * ab_zero_counts)),
        so the matmul gives maggies.

    Returns
    -------
    all_phot : jnp.ndarray of shape ``(n_pix, n_filters)``
        Photometric flux for every pixel in every filter, in maggies.
    """
    # Clip to float32-safe range; only affects out-of-band wavelengths
    # where combined_filter_matrix is zero.
    fnu_batch = jnp.exp(jnp.clip(log_fnu, -87.0, 87.0))
    return fnu_batch @ combined_filter_matrix


def _predict_image(fnu_batch, psf, filter_weights, output_shape, n_y, n_x):
    """Generate a model image for one observation.

    Parameters
    ----------
    fnu_batch : jnp.ndarray of shape ``(n_pix, n_wave)``
        Flux-density spectra in erg/s/cm^2/Hz.
    psf : jnp.ndarray of shape ``(ky, kx)``
    filter_weights : jnp.ndarray of shape ``(n_wave,)``
        F_nu integration weights: T * c * dw / (lambda * ab_zero_counts).
    output_shape : tuple of (int, int)
        Target observation shape ``(n_y_obs, n_x_obs)``.
    n_y, n_x : int
        Model grid dimensions.

    Returns
    -------
    model_image : jnp.ndarray
        Predicted image in maggies, resampled to observation pixel scale.
    """
    phot = fnu_batch @ filter_weights
    model_image = phot.reshape(n_y, n_x)
    model_image = fftconvolve(model_image, psf, mode='same')
    if (n_y, n_x) != output_shape:
        model_image = _rebin(model_image, output_shape)
    return model_image


def _line_filter_matrix(line_wave_obs, obs_data_list):
    """(n_lines, n_filters) weights: line flux [erg/s/cm^2] -> maggies."""
    cols = []
    for obs_d in obs_data_list:
        trans = jnp.interp(line_wave_obs, obs_d["filt_wave"], obs_d["filt_trans"],
                           left=0.0, right=0.0)
        cols.append(trans * line_wave_obs / obs_d["ab_zero_counts"])
    return jnp.stack(cols, axis=1)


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

    sps : SpectralModel or JaxSpeculatorBasis
        Per-pixel spectral model (legacy bases are wrapped).

    obs_data_list : list of dict
        Precomputed observation metadata (``prepare_obs``): ``psf``,
        ``output_shape``, and the filter curve (``filt_wave``,
        ``filt_trans``, ``ab_zero_counts``) used for emission lines.

    shared_param_names : list of str
    spatial_param_names : list of str
    spatial_n_per_pixel : dict
    theta_index : dict of str -> slice
    config_dict : dict
    n_pix, n_y, n_x : int
    pixel_scale : float
    combined_filter_matrix : jnp.ndarray (n_wave, n_filters)
        F_nu -> maggies weights at the reference redshift.

    Returns
    -------
    predictions : list of jnp.ndarray
        One predicted image per observation.
    """
    sm = as_spectral_model(sps, backend="jax")

    # Unpack theta into parameter dict
    params = {}
    for k, inds in theta_index.items():
        params[k] = theta[inds]

    # Propagate fixed (non-free) parameters
    for k, info in config_dict.items():
        if k not in theta_index:
            params[k] = jnp.atleast_1d(jnp.array(info["init"],
                                                   dtype=jnp.float32))

    # Rest-frame ln L_nu [Lsun/Hz] (mass applied) and lines [Lsun]
    out = sm.evaluate(params, n_pix=n_pix, xp=jnp)

    zred_val = params.get("zred", jnp.array([0.0]))
    zred = jnp.reshape(zred_val, (-1,))[0]

    lumdist = _luminosity_distance_mpc(zred)
    # Floor at 1e-5 Mpc (= 10 pc, matching to_cgs_at_10pc reference) to
    # avoid division by zero when zred is 0 or very small.
    lumdist = jnp.where(lumdist > 1e-5, lumdist, 1e-5)
    ln_dfactor = 2.0 * jnp.log(lumdist * 1e5)

    # F_nu = L_nu * Lsun (1+z) / (4 pi d_L^2)  [Prospector flux_norm convention]
    # Project the linear L_nu first and scale afterwards: the matmul stays in
    # float32-safe magnitudes and the channel sum never goes through a log.
    ln_cont_norm = jnp.log(to_cgs) + jnp.log1p(zred) - ln_dfactor
    all_phot = (out.lnu @ combined_filter_matrix) * jnp.exp(ln_cont_norm)

    # Emission lines: flux = L * Lsun / (4 pi d_L^2), delta functions in the filters
    if out.line_lum is not None:
        line_obs = jnp.asarray(out.line_wave) * (1 + zred)
        lmat = _line_filter_matrix(line_obs, obs_data_list)
        line_flux = out.line_lum * jnp.exp(jnp.log(to_cgs) - ln_dfactor)
        all_phot = all_phot + line_flux @ lmat

    # Per-observation PSF convolution and rebinning
    predictions = []
    for i, obs_d in enumerate(obs_data_list):
        model_image = all_phot[:, i].reshape(n_y, n_x)
        model_image = fftconvolve(model_image, obs_d["psf"], mode='same')
        if (n_y, n_x) != obs_d["output_shape"]:
            model_image = _rebin(model_image, obs_d["output_shape"])
        predictions.append(model_image)

    return predictions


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

        # The pure-JAX forward model sets fixed parameters from "init" and
        # never calls "depends_on", so such a tie would be silently ignored.
        dependent = [k for k, v in self.config_dict.items() if "depends_on" in v]
        if dependent:
            raise ValueError(
                f"JaxSceneModel does not support 'depends_on' (parameters "
                f"{dependent}). Tie them in the spectral model instead, e.g. "
                f"SpectralModel([...], param_ties={{'gas_logz': 'logzsol'}}), "
                f"and leave them out of the config.")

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

        The continuum filter matrix is computed at the initial ``zred``
        (fine when ``zred`` is fixed); line weights are recomputed in the
        forward model from the stored filter curves.

        Parameters
        ----------
        observations : list of ImageObservation
        sps : SpectralModel or JaxSpeculatorBasis
        """
        sm = as_spectral_model(sps, backend="jax")
        zred_init = float(np.atleast_1d(
            self.config_dict.get("zred", {}).get("init", 0.0))[0])
        ref_wave = np.asarray(sm.wave, dtype=np.float64) * (1 + zred_init)

        obs_data_list = []
        combined_cols = []
        for obs in observations:
            filt = obs._filter
            abc = float(filt.ab_zero_counts)
            # T * lambda * dw / abc applies to F_lambda; x c / lambda^2 for F_nu
            weights = np.asarray(_compute_filter_weights(
                filt.wavelength, filt.transmission, jnp.asarray(ref_wave)))
            weights = weights * lightspeed / ref_wave**2 / abc
            obs_data_list.append({
                "psf": jnp.array(obs.psf, dtype=jnp.float32),
                "filter_weights": jnp.asarray(weights, dtype=jnp.float32),
                "output_shape": tuple(obs.flux.shape),
                "filt_wave": jnp.asarray(filt.wavelength, dtype=jnp.float32),
                "filt_trans": jnp.asarray(filt.transmission, dtype=jnp.float32),
                "ab_zero_counts": abc,
            })
            combined_cols.append(weights)

        # (n_wave, n_filters) — one matmul replaces N per-filter projections
        self._combined_filter_matrix = jnp.asarray(
            np.stack(combined_cols, axis=1), dtype=jnp.float32)
        self._obs_data_cache = obs_data_list
        self._sps_ref = sps

    def predict(self, theta, observations, sps=None, **extras):
        """Generate 2D model image predictions using JAX.

        Parameters
        ----------
        theta : ndarray or jnp.ndarray of shape ``(ndim,)``
        observations : list of ImageObservation
        sps : SpectralModel or JaxSpeculatorBasis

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

        theta_jax = jnp.array(theta, dtype=jnp.float32)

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

    def build_log_posterior_fn(self, observations, sps, spatial_priors=None,
                               barrier_k=200.0):
        """Build a pure JAX log-posterior function for HMC sampling.

        Returns a function ``log_posterior(theta) -> scalar`` that is
        compatible with ``jax.jit`` and ``jax.grad``.

        Parameters
        ----------
        observations : list of ImageObservation
        sps : SpectralModel or JaxSpeculatorBasis
        spatial_priors : SpatialPriorSet, optional
            Spatial priors (GMRF, radial AGN, etc.)
        barrier_k : float, optional
            Steepness of the log-barrier soft bounds. Higher values
            enforce bounds more sharply but create steeper gradients
            near boundaries. Default: 200.0.

        Returns
        -------
        log_posterior_fn : callable
            ``f(theta) -> float``
        """
        self.prepare_obs(observations, sps)

        # Precompute observed data as JAX arrays
        obs_flux_list = []
        obs_unc_list = []
        obs_mask_list = []
        for obs in observations:
            obs_flux_list.append(jnp.array(obs.flux, dtype=jnp.float32))
            obs_unc_list.append(jnp.array(obs.uncertainty, dtype=jnp.float32))
            obs_mask_list.append(jnp.array(obs.mask, dtype=bool))

        # Precompute prior bounds as single vectors over all of theta.
        # Infinite entries mark dimensions with no bound on that side.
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
        # Pre-build boolean masks for which dimensions have finite bounds
        has_lo_mask = jnp.array(np.isfinite(all_lo))
        has_hi_mask = jnp.array(np.isfinite(all_hi))
        all_lo = jnp.array(all_lo, dtype=jnp.float32)
        all_hi = jnp.array(all_hi, dtype=jnp.float32)

        # Capture barrier_k as a JAX-traceable constant
        _barrier_k = float(barrier_k)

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

        def log_posterior(theta):
            # --- Prior: smooth log-barrier bounds (vectorized) ---
            # log(sigmoid(k*x)) = -softplus(-k*x), avoids exp overflow.
            # Evaluates to ~0 well inside bounds, ramps to large negative
            # values near boundaries, with finite gradients everywhere.
            lo_pen = jnp.where(has_lo_mask,
                               -jax.nn.softplus(-_barrier_k * (theta - all_lo)),
                               0.0)
            hi_pen = jnp.where(has_hi_mask,
                               -jax.nn.softplus(-_barrier_k * (all_hi - theta)),
                               0.0)
            lnp_prior = jnp.sum(lo_pen) + jnp.sum(hi_pen)

            # --- Forward model ---
            predictions = jax_predict(
                theta, sps, obs_data_list,
                shared_names, spatial_names, spatial_npp,
                theta_index, config_dict, n_pix, n_y, n_x, pix_scale,
                combined_filter_matrix,
            )

            # --- Chi-squared likelihood ---
            lnp_data = 0.0
            for pred, flux, unc, mask in zip(predictions, obs_flux_list,
                                             obs_unc_list, obs_mask_list):
                residual = (pred - flux) * mask
                var = unc**2
                # Avoid division by zero in masked pixels
                safe_var = jnp.where(mask, var, 1.0)
                chi2 = jnp.sum(residual**2 / safe_var)
                n_data = jnp.sum(mask)
                lnp_data = lnp_data - 0.5 * (chi2 + n_data * jnp.log(2 * jnp.pi)
                                              + jnp.sum(jnp.where(mask, jnp.log(safe_var), 0.0)))

            # --- Spatial priors ---
            lnp_spatial = 0.0
            if spatial_priors is not None:
                lnp_spatial = spatial_priors.log_prior(theta, theta_index,
                                                       spatial_names,
                                                       spatial_npp,
                                                       n_y, n_x)

            return lnp_prior + lnp_data + lnp_spatial

        return log_posterior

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
