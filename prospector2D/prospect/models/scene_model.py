import numpy as np
from copy import deepcopy
from scipy.signal import fftconvolve
from skimage.transform import resize

from .parameters import ProspectorParams
from ..sources.constants import to_cgs_at_10pc as to_cgs
from ..sources.constants import cosmo


__all__ = ["SceneModel"]


class SceneModel(ProspectorParams):
    """2D spatially-resolved SED model for image fitting.

    Each pixel in a model grid has its own set of SED parameters (spatial
    parameters), while some parameters are shared across all pixels (shared
    parameters). For each image observation, the model:

    1. Evaluates the SED source (e.g. speculator) for every pixel in batch
    2. Projects each spectrum through the filter to get a model flux image
    3. Convolves with the filter's PSF
    4. Rebins to the observation's pixel scale

    This class inherits from ``ProspectorParams`` so it is fully compatible
    with the existing fitting infrastructure (``lnprobfn``, dynesty, emcee).

    Parameters
    ----------
    shared_config : dict
        Parameter specifications for shared (global) parameters. Same format
        as standard prospector parameter dicts. These appear first in the
        theta vector.

    spatial_config : dict
        Parameter specifications for per-pixel parameters. Each spec should
        have ``N`` set to the per-pixel count (e.g., 1 for mass, 6 for
        logsfr_ratios). The constructor expands ``N`` to ``n_pix * N`` and
        replicates ``init`` and prior parameters accordingly.

    pixel_grid : PixelGrid
        The model pixel grid defining the spatial domain.
    """

    def __init__(self, shared_config, spatial_config, pixel_grid,
                 verbose=True, **kwargs):
        self.pixel_grid = pixel_grid
        self._shared_param_names = list(shared_config.keys())
        self._spatial_param_names = list(spatial_config.keys())
        self._n_pix = pixel_grid.n_pix

        # Track per-pixel component counts for multi-component spatial params
        # (e.g., logsfr_ratios has 6 components per pixel)
        self._spatial_n_per_pixel = {}
        for name, spec in spatial_config.items():
            self._spatial_n_per_pixel[name] = spec.get('N', 1)

        # Build combined config: shared first, then spatial (expanded)
        combined_config = {}
        for name, spec in shared_config.items():
            combined_config[name] = deepcopy(spec)

        for name, spec in spatial_config.items():
            expanded = deepcopy(spec)
            n_per_pixel = spec.get('N', 1)
            n_total = self._n_pix * n_per_pixel
            expanded['N'] = n_total

            # Expand init values
            init = np.atleast_1d(spec.get('init', 0.0))
            if init.size < n_total:
                expanded['init'] = np.tile(init, n_total // init.size)[:n_total]
            else:
                expanded['init'] = init[:n_total]

            # Expand prior parameters so len(prior) matches N
            prior = spec.get('prior', None)
            if prior is not None:
                expanded['prior'] = self._expand_prior(prior, n_total)

            # Expand init_disp if present
            if 'init_disp' in spec:
                d = np.atleast_1d(spec['init_disp'])
                if d.size < n_total:
                    expanded['init_disp'] = np.tile(d, n_total // max(d.size, 1))[:n_total]

            combined_config[name] = expanded

        # Ordering: shared first, then spatial
        param_order = self._shared_param_names + self._spatial_param_names

        super().__init__(combined_config, verbose=verbose,
                         param_order=param_order, **kwargs)

        # Cache for filter projection weights (populated on first predict)
        self._filter_cache = {}

    @staticmethod
    def _expand_prior(prior, n_total):
        """Expand a scalar prior to match a spatial parameter of length n_total.

        Creates a new prior instance with vector-valued parameters so that
        ``len(prior) == n_total`` and the prior evaluates element-wise.
        """
        new_prior = deepcopy(prior)
        for k in new_prior.prior_params:
            val = np.atleast_1d(new_prior.params.get(k, 0.0))
            if val.size < n_total:
                new_prior.params[k] = np.tile(val, n_total // max(val.size, 1))[:n_total]
        return new_prior

    def predict(self, theta, observations, sps=None, **extras):
        """Generate 2D model image predictions for all observations.

        Parameters
        ----------
        theta : ndarray of shape ``(ndim,)``
            Free parameter vector.

        observations : list of ImageObservation
            The image observations to predict.

        sps : SpeculatorBasis
            The spectral source with batched evaluation support.

        Returns
        -------
        predictions : list of ndarray
            One 2D array per observation, same shape as ``obs.flux``.

        mfrac : float
            Surviving stellar mass fraction (1.0 for speculator).
        """
        self.set_parameters(theta)

        # Build per-pixel parameter dict for the SPS source
        pixel_params = self._build_pixel_params()
        sps.update(**pixel_params)

        # Batched speculator evaluation: (n_pix, n_wave)
        # log_spectrum_batch returns ln(Lsun/AA/Msun)
        theta_batch = sps._build_theta_batch()
        spec_batch = np.exp(sps.log_spectrum_batch(theta_batch))

        # Per-pixel flux normalization: Lsun/AA/Msun -> Flambda [erg/s/cm^2/AA]
        norms = self._compute_flux_norms()
        flambda_batch = spec_batch * norms[:, None]

        # Observed-frame wavelength (shared redshift)
        zred = self._get_shared_param('zred', default=0.0)
        obs_wave = sps.wavelengths * (1 + zred)

        # Generate prediction for each image observation
        predictions = []
        for obs in observations:
            pred = self._predict_image(obs, flambda_batch, obs_wave)
            predictions.append(pred)

        return predictions, 1.0

    def _build_pixel_params(self):
        """Build parameter dict for the SPS source.

        Shared params are scalar, spatial params retain their (n_pix,) or
        (n_pix * N_sub,) shapes for batched speculator evaluation.
        """
        pixel_params = {}
        for name in self._shared_param_names:
            val = self.params[name]
            pixel_params[name] = val[0] if val.size == 1 else val

        for name in self._spatial_param_names:
            pixel_params[name] = self.params[name]

        return pixel_params

    def _get_shared_param(self, name, default=0.0):
        """Get a shared parameter value as a scalar."""
        val = self.params.get(name, np.atleast_1d(default))
        return float(np.atleast_1d(val)[0])

    def _compute_flux_norms(self):
        """Compute per-pixel flux normalization (Lsun/AA/Msun -> erg/s/cm^2/AA).

        Converts the speculator rest-frame luminosity density to observed-frame
        flux density at the observer:

            Flambda = Llambda * mass * (Lsun / 4pi d^2) / (1+z)

        The 1/(1+z) converts from per-rest-frame-Angstrom to
        per-observed-frame-Angstrom (the inverse of the F_nu convention).
        ``to_cgs = Lsun / (4pi (10pc)^2)`` is the reference normalization,
        and ``dfactor = (d_L / 10pc)^2`` rescales to the actual distance.

        If ``logmass`` is a model parameter, it is used directly (via
        ``10**logmass``) instead of ``mass``.  This avoids numerical issues
        when sampling in linear mass space.

        Returns
        -------
        norms : ndarray of shape ``(n_pix,)``
        """
        zred = self._get_shared_param('zred', 0.0)

        if (zred == 0) or ('lumdist' in self.params):
            lumdist = self._get_shared_param('lumdist', 1e-5)
        else:
            lumdist = cosmo.luminosity_distance(zred).to('Mpc').value

        dfactor = (lumdist * 1e5)**2

        # Prefer logmass (log10 Msun) if available; fall back to linear mass
        if 'logmass' in self.params:
            mass = 10.0 ** self.params['logmass']
        else:
            mass = self.params['mass']

        return mass * to_cgs / (dfactor * (1 + zred))

    def _predict_image(self, obs, flambda_batch, obs_wave):
        """Generate model image for one ImageObservation.

        Parameters
        ----------
        obs : ImageObservation
            The observation to predict.

        flambda_batch : ndarray of shape ``(n_pix, n_wave)``
            Flux-density spectra in erg/s/cm^2/AA for all model pixels.

        obs_wave : ndarray of shape ``(n_wave,)``
            Observed-frame wavelengths in Angstroms.

        Returns
        -------
        model_image : ndarray of shape ``(n_y_obs, n_x_obs)``
            Predicted image in maggies, same shape as ``obs.flux``.
        """
        # Project spectra through filter for all pixels
        phot = self._filter_project_batch(obs, flambda_batch, obs_wave)

        # Reshape to model image grid
        model_image = phot.reshape(self.pixel_grid.n_y, self.pixel_grid.n_x)

        # Convolve with PSF on the fine model grid
        model_image = fftconvolve(model_image, obs.psf, mode='same')

        # Resample to observation pixel grid
        model_image = self._rebin(model_image, obs.flux.shape)

        return model_image

    def _filter_project_batch(self, obs, flambda_batch, obs_wave):
        """Project all pixel Flambda spectra through a filter to get maggies.

        Computes:  maggies = sum(Flambda * T * lambda * dw) / ab_zero_counts

        where ab_zero_counts = sum(Flambda_AB * T * lambda * dw) for the
        AB reference spectrum. The weights are pre-divided by ab_zero_counts
        so a single dot product gives maggies directly.

        Parameters
        ----------
        obs : ImageObservation
        flambda_batch : ndarray of shape ``(n_pix, n_wave)``
            Spectra in erg/s/cm^2/AA.
        obs_wave : ndarray of shape ``(n_wave,)``
            Observed-frame wavelengths in Angstroms.

        Returns
        -------
        phot : ndarray of shape ``(n_pix,)``
            Per-pixel photometry in maggies.
        """
        filt = obs._filter

        # Check cache for precomputed weights
        cache_key = obs.filter_name
        if cache_key not in self._filter_cache:
            self._filter_cache[cache_key] = self._compute_filter_weights(
                filt, obs_wave)
        weights = self._filter_cache[cache_key]

        return flambda_batch @ weights

    @staticmethod
    def _compute_filter_weights(filt, obs_wave):
        """Precompute normalized filter integration weights.

        Returns weights = T(lambda) * lambda * dw / ab_zero_counts,
        so that ``Flambda @ weights`` gives maggies directly.

        Parameters
        ----------
        filt : sedpy.observate.Filter
        obs_wave : ndarray of shape ``(n_wave,)``

        Returns
        -------
        weights : ndarray of shape ``(n_wave,)``
        """
        # Interpolate filter transmission onto model wavelength grid
        trans = np.interp(obs_wave, filt.wavelength, filt.transmission,
                          left=0.0, right=0.0)

        # Trapezoidal rule weights: average of adjacent intervals
        dw = np.zeros_like(obs_wave)
        dx = np.diff(obs_wave)
        dw[:-1] += dx / 2
        dw[1:] += dx / 2

        # Integration weights: T * lambda * dw / ab_zero_counts -> maggies
        return trans * obs_wave * dw / filt.ab_zero_counts

    def _rebin(self, model_image, output_shape):
        """Resample model image to the observation pixel grid.

        Uses skimage's ``resize`` with bilinear interpolation, which supports
        non-integer scale factors. Total flux is conserved by multiplying by the
        ratio of input to output pixel counts.

        Parameters
        ----------
        model_image : ndarray of shape ``(n_y_model, n_x_model)``
        output_shape : tuple of (int, int)
            Target ``(n_y_obs, n_x_obs)`` shape from the observation.

        Returns
        -------
        rebinned : ndarray of shape ``(n_y_obs, n_x_obs)``
        """
        if model_image.shape == output_shape:
            return model_image

        n_in = model_image.shape[0] * model_image.shape[1]
        n_out = output_shape[0] * output_shape[1]

        # resize interpolates (conserves surface brightness), so scale by the
        # pixel-count ratio to conserve total flux
        rebinned = resize(model_image, output_shape, order=1,
                          anti_aliasing=True, preserve_range=True)
        return rebinned * (n_in / n_out)

    def get_pixel_map(self, param_name):
        """Extract a 2D map of a spatial parameter's current values.

        Parameters
        ----------
        param_name : str
            Name of a spatial parameter.

        Returns
        -------
        pmap : ndarray of shape ``(n_y, n_x)`` or ``(n_y, n_x, N_sub)``
            The parameter values reshaped to the model grid.
        """
        if param_name not in self._spatial_param_names:
            raise ValueError(f"{param_name} is not a spatial parameter")

        vals = self.params[param_name]
        n_per_pixel = self._spatial_n_per_pixel[param_name]

        if n_per_pixel == 1:
            return vals.reshape(self.pixel_grid.n_y, self.pixel_grid.n_x)
        else:
            return vals.reshape(self.pixel_grid.n_y, self.pixel_grid.n_x,
                                n_per_pixel)
