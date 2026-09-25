import numpy as np
from copy import deepcopy
from scipy.signal import fftconvolve
from skimage.transform import resize

from .parameters import ProspectorParams
from ..sources.constants import to_cgs_at_10pc as to_cgs
from ..sources.constants import cosmo, lightspeed


__all__ = ["SceneModel"]


class SceneModel(ProspectorParams):
    """2D spatially-resolved SED model for image fitting.

    Each pixel in a model grid has its own set of SED parameters (spatial
    parameters), while some parameters are shared across all pixels (shared
    parameters). For each image observation, the model:

    1. Evaluates the spectral model (``prospect.spectral.SpectralModel``,
       e.g. speculator + nebular lines + AGN + dust) for every pixel in batch
    2. Projects each continuum through the filter and adds the emission lines
       to get a model flux image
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

        sps : SpectralModel or SpeculatorBasis
            The per-pixel spectral model.  Legacy speculator bases are wrapped
            in a single-component :class:`prospect.spectral.SpectralModel`.

        Returns
        -------
        predictions : list of ndarray
            One 2D array per observation, same shape as ``obs.flux``.

        mfrac : float
            Surviving stellar mass fraction (1.0 for speculator).
        """
        self.set_parameters(theta)
        sm = self._spectral_model(sps)

        # Rest-frame ln L_nu (Lsun/Hz, absolute) and line luminosities (Lsun)
        out = sm.evaluate(self.params, n_pix=self._n_pix, xp=np)
        self._last_spectral_output = out

        zred = self._get_shared_param('zred', default=0.0)
        cont_norm, line_norm = self._compute_flux_norms()
        lnu_batch = out.lnu

        predictions = []
        for obs in observations:
            phot = cont_norm * (lnu_batch @ self._filter_weights(obs, sm.wave, zred))
            if out.line_lum is not None:
                phot = phot + line_norm * (
                    out.line_lum @ self._line_weights(obs, out.line_wave, zred))
            predictions.append(self._image_from_phot(obs, phot))

        return predictions, 1.0

    def _spectral_model(self, sps):
        """Cache the SpectralModel built from (or equal to) ``sps``."""
        from ..spectral import as_spectral_model
        cached = getattr(self, "_sm_cache", None)
        if cached is None or cached[0] is not sps:
            self._sm_cache = (sps, as_spectral_model(sps, backend="numpy"))
        return self._sm_cache[1]

    def _get_shared_param(self, name, default=0.0):
        """Get a shared parameter value as a scalar."""
        val = self.params.get(name, np.atleast_1d(default))
        return float(np.atleast_1d(val)[0])

    def _compute_flux_norms(self):
        """Distance normalisations for continuum and lines.

        Rest-frame L_nu [Lsun/Hz] -> observed F_nu [erg/s/cm^2/Hz]::

            F_nu = L_nu * Lsun * (1+z) / (4 pi d_L^2) = L_nu * to_cgs * (1+z) / dfactor

        (Prospector's ``flux_norm`` convention: per-Hz densities gain 1+z.)
        Line luminosity [Lsun] -> flux [erg/s/cm^2]: ``L * to_cgs / dfactor``.
        ``to_cgs = Lsun / (4 pi (10pc)^2)``, ``dfactor = (d_L / 10pc)^2``.
        Mass is applied by the spectral model (``logmass`` or ``mass``).

        Returns
        -------
        cont_norm, line_norm : float
        """
        zred = self._get_shared_param('zred', 0.0)

        if (zred == 0) or ('lumdist' in self.params):
            lumdist = self._get_shared_param('lumdist', 1e-5)
        else:
            lumdist = cosmo.luminosity_distance(zred).to('Mpc').value

        dfactor = (lumdist * 1e5)**2
        return to_cgs * (1 + zred) / dfactor, to_cgs / dfactor

    def _image_from_phot(self, obs, phot):
        """PSF-convolve and resample per-pixel photometry to the observation."""
        model_image = phot.reshape(self.pixel_grid.n_y, self.pixel_grid.n_x)
        model_image = fftconvolve(model_image, obs.psf, mode='same')
        return self._rebin(model_image, obs.flux.shape)

    def _filter_weights(self, obs, rest_wave, zred):
        """Cached F_nu -> maggies weights for one filter at redshift ``zred``."""
        key = (obs.filter_name, float(zred), len(rest_wave))
        if key not in self._filter_cache:
            if len(self._filter_cache) > 256:     # zred free: do not grow forever
                self._filter_cache.clear()
            self._filter_cache[key] = self._compute_filter_weights(
                obs._filter, rest_wave * (1 + zred))
        return self._filter_cache[key]

    @staticmethod
    def _compute_filter_weights(filt, obs_wave):
        """Integration weights such that ``F_nu @ weights`` gives maggies.

        sedpy's photon-counting convention for an F_lambda spectrum is
        ``maggies = sum(F_lambda T lambda dlambda) / ab_zero_counts``; with
        ``F_lambda = F_nu c / lambda^2`` the weights for F_nu are
        ``T c dlambda / (lambda ab_zero_counts)`` (trapezoidal dlambda).

        Parameters
        ----------
        filt : sedpy.observate.Filter
        obs_wave : ndarray of shape ``(n_wave,)``

        Returns
        -------
        weights : ndarray of shape ``(n_wave,)``
        """
        trans = np.interp(obs_wave, filt.wavelength, filt.transmission,
                          left=0.0, right=0.0)
        dw = np.zeros_like(obs_wave)
        dx = np.diff(obs_wave)
        dw[:-1] += dx / 2
        dw[1:] += dx / 2
        return trans * lightspeed * dw / obs_wave / filt.ab_zero_counts

    @staticmethod
    def _line_weights(obs, rest_line_wave, zred):
        """Weights such that ``line_flux @ weights`` gives maggies.

        A line of flux F (erg/s/cm^2) is a delta function in F_lambda, so
        ``maggies = F T(lambda_obs) lambda_obs / ab_zero_counts``
        (as ``SpecModel.nebline_photometry``).
        """
        filt = obs._filter
        lw = rest_line_wave * (1 + zred)
        trans = np.interp(lw, filt.wavelength, filt.transmission, left=0.0, right=0.0)
        return trans * lw / filt.ab_zero_counts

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
