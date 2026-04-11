import numpy as np
from copy import deepcopy
from functools import partial

import jax
import jax.numpy as jnp
from jax.scipy.signal import fftconvolve

from .parameters import ProspectorParams
from ..sources.constants import to_cgs_at_10pc as to_cgs
from ..sources.constants import lightspeed, jansky_cgs


# Precomputed log-constant: log(to_cgs * lightspeed).
# The 3631*jansky_cgs factor in unit_conversion and fnu_to_flambda cancels,
# leaving:  flambda = spec * mass * to_cgs * c * (1+z) / d^2 / wave^2
_LOG_TOCGS_C = float(np.log(to_cgs * lightspeed))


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
    z_grid = jnp.linspace(0.0, z, n_steps)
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
    """Precompute trapezoidal integration weights for a filter.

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
    """
    trans = jnp.interp(obs_wave, jnp.array(filt_wavelength),
                       jnp.array(filt_transmission),
                       left=0.0, right=0.0)
    dw = jnp.zeros_like(obs_wave)
    dx = jnp.diff(obs_wave)
    dw = dw.at[:-1].add(dx / 2)
    dw = dw.at[1:].add(dx / 2)
    return trans * obs_wave * dw


def _filter_project_batch(normed_spec, obs_wave, filter_weights,
                          ab_zero_counts):
    """Project all pixel spectra through a filter.

    Parameters
    ----------
    normed_spec : jnp.ndarray of shape ``(n_pix, n_wave)``
        Flux-normalized spectra in maggies (Fnu).
    obs_wave : jnp.ndarray of shape ``(n_wave,)``
    filter_weights : jnp.ndarray of shape ``(n_wave,)``
    ab_zero_counts : float
        AB zero-point normalization for the filter.

    Returns
    -------
    phot : jnp.ndarray of shape ``(n_pix,)``
    """
    fnu_to_flambda = lightspeed / obs_wave**2 * (3631 * jansky_cgs)
    flambda_batch = normed_spec * fnu_to_flambda[None, :]
    return flambda_batch @ filter_weights / ab_zero_counts


def _filter_project_all(log_normed_spec, obs_wave, combined_filter_matrix):
    """Project all pixel spectra through ALL filters in one matmul.

    Works in log-space to avoid float32 overflow of the intermediate
    spectrum.  The ``fnu_to_flambda`` conversion is absorbed into the
    log-domain before exponentiation, and a clip prevents overflow at
    out-of-band wavelengths (where filter weights are zero).

    Parameters
    ----------
    log_normed_spec : jnp.ndarray of shape ``(n_pix, n_wave)``
        **Log** flux-density spectra (log Fnu in maggies).
    obs_wave : jnp.ndarray of shape ``(n_wave,)``
        Observed-frame wavelengths in Angstroms.
    combined_filter_matrix : jnp.ndarray of shape ``(n_wave, n_filters)``
        Stacked filter weights with ``ab_zero_counts`` pre-divided out.

    Returns
    -------
    all_phot : jnp.ndarray of shape ``(n_pix, n_filters)``
        Photometric flux for every pixel in every filter.
    """
    log_fnu_to_flambda = (jnp.log(lightspeed)
                          - 2.0 * jnp.log(obs_wave)
                          + jnp.log(3631 * jansky_cgs))
    log_flambda = log_normed_spec + log_fnu_to_flambda[None, :]
    # Clip to float32-safe range; only affects out-of-band wavelengths
    # where combined_filter_matrix is zero.
    flambda_batch = jnp.exp(jnp.clip(log_flambda, -87.0, 87.0))
    return flambda_batch @ combined_filter_matrix


def _predict_image(normed_spec, obs_wave, psf, filter_weights,
                   ab_zero_counts, output_shape, n_y, n_x):
    """Generate a model image for one observation.

    Parameters
    ----------
    normed_spec : jnp.ndarray of shape ``(n_pix, n_wave)``
    obs_wave : jnp.ndarray of shape ``(n_wave,)``
    psf : jnp.ndarray of shape ``(ky, kx)``
    filter_weights : jnp.ndarray of shape ``(n_wave,)``
    ab_zero_counts : float
    output_shape : tuple of (int, int)
        Target observation shape ``(n_y_obs, n_x_obs)``.
    n_y, n_x : int
        Model grid dimensions.

    Returns
    -------
    model_image : jnp.ndarray
        Predicted image resampled to observation pixel scale.
    """
    phot = _filter_project_batch(normed_spec, obs_wave, filter_weights,
                                 ab_zero_counts)
    model_image = phot.reshape(n_y, n_x)
    # Convolve with PSF on the fine model grid before any resampling
    model_image = fftconvolve(model_image, psf, mode='same')
    if (n_y, n_x) != output_shape:
        model_image = _rebin(model_image, output_shape)
    return model_image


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
        ``psf``, ``filter_weights``, ``ab_zero_counts``, ``output_shape``.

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
    # Unpack theta into parameter dict
    params = {}
    for k, inds in theta_index.items():
        params[k] = theta[inds]

    # Propagate fixed (non-free) parameters
    for k, info in config_dict.items():
        if k not in theta_index:
            params[k] = jnp.atleast_1d(jnp.array(info["init"],
                                                   dtype=jnp.float32))

    # Build per-pixel parameter dict for speculator
    pixel_params = {}
    for name in shared_param_names:
        val = params[name]
        pixel_params[name] = val[0] if val.size == 1 else val
    for name in spatial_param_names:
        pixel_params[name] = params[name]

    sps.update(**pixel_params)
    theta_batch = sps._build_theta_batch()
    log_spec_batch = sps.log_spectrum_batch(theta_batch)

    # Flux normalization — all in log-space to avoid float32 overflow.
    # The 3631*jansky_cgs factor in unit_conversion cancels with the one
    # in fnu_to_flambda, so: norms = mass * to_cgs/(3631*j) * (1+z) / d^2
    zred_val = params.get("zred", jnp.array([0.0]))
    zred = jnp.where(zred_val.size > 0, zred_val[0], 0.0)

    lumdist = _luminosity_distance_mpc(zred)
    # Floor at 1e-5 Mpc (= 10 pc, matching to_cgs_at_10pc reference) to
    # avoid division by zero when zred is 0 or very small.
    lumdist = jnp.where(lumdist > 1e-5, lumdist, 1e-5)
    mass = params["mass"]
    log_norms = (jnp.log(mass)
                 + jnp.log(to_cgs / (3631 * jansky_cgs))
                 + jnp.log1p(zred)
                 - 2.0 * jnp.log(lumdist * 1e5))
    log_normed_spec = log_spec_batch + log_norms[:, None]

    # Observed-frame wavelengths
    obs_wave = jnp.array(sps.wavelengths) * (1 + zred)

    # Batched filter projection: one matmul for all filters
    all_phot = _filter_project_all(log_normed_spec, obs_wave,
                                   combined_filter_matrix)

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
        ref_wave = jnp.array(sps.wavelengths) * (1 + zred_init)

        obs_data_list = []
        combined_cols = []
        for obs in observations:
            filt = obs._filter
            weights = _compute_filter_weights(
                filt.wavelength, filt.transmission, ref_wave)
            abc = float(filt.ab_zero_counts)
            obs_data_list.append({
                "psf": jnp.array(obs.psf, dtype=jnp.float32),
                "filter_weights": weights,
                "ab_zero_counts": abc,
                "output_shape": tuple(obs.flux.shape),
                "filter_wavelength": jnp.array(filt.wavelength),
                "filter_transmission": jnp.array(filt.transmission),
            })
            # Pre-divide by ab_zero_counts so the batched matmul needs
            # no per-filter normalization at runtime.
            combined_cols.append(weights / abc)

        # (n_wave, n_filters) — one matmul replaces N per-filter projections
        self._combined_filter_matrix = jnp.stack(combined_cols, axis=1)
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

    def build_log_posterior_fn(self, observations, sps, spatial_priors=None):
        """Build a pure JAX log-posterior function for HMC sampling.

        Returns a function ``log_posterior(theta) -> scalar`` that is
        compatible with ``jax.jit`` and ``jax.grad``.

        Parameters
        ----------
        observations : list of ImageObservation
        sps : JaxSpeculatorBasis
        spatial_priors : SpatialPriorSet, optional
            Spatial priors (GMRF, radial AGN, etc.)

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

        # Precompute prior bounds for uniform priors
        bounds = []
        for k, inds in self.theta_index.items():
            prior = self.config_dict[k]["prior"]
            try:
                lo, hi = prior.bounds()
                lo = np.atleast_1d(lo)
                hi = np.atleast_1d(hi)
            except (NotImplementedError, AttributeError):
                n = inds.stop - inds.start
                lo = np.full(n, -np.inf)
                hi = np.full(n, np.inf)
            bounds.append((inds, jnp.array(lo), jnp.array(hi)))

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
            # --- Prior: bounds check ---
            lnp_prior = 0.0
            for inds, lo, hi in bounds:
                vals = theta[inds]
                in_bounds = jnp.all((vals >= lo) & (vals <= hi))
                lnp_prior = jnp.where(in_bounds, lnp_prior, -jnp.inf)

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
