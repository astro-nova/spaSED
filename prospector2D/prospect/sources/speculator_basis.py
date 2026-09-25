import os
import numpy as np

try:
    from speculator import Speculator, Photulator, PhotulatorModelStack
except ImportError:
    pass

from astropy.cosmology import WMAP9 as cosmo

from ..spectral.speculator import LN_MAGGIES_10PC_OFFSET


__all__ = ["SpeculatorBasis"]


# Default parameter mapping for the stock Prospector-alpha speculator models.
# Each entry: (prospector_param_name, theta_index_or_slice, transform_func)
# The transform converts from standard prospector conventions to speculator's
# native input space.  Conventions were verified against python-fsps (see
# MODULAR_SPECTRAL_MODEL.md): logzsol, logsfr_ratios and gas_logz enter in
# log10 (Prospector units, *not* ln), dust2 as sqrt(tau_V), fagn and agn_tau
# as natural logs.  The network output is ln(F_nu / maggies) for 1 Msun formed
# at 10 pc; subtract LN_MAGGIES_10PC_OFFSET to get ln(L_nu / (Lsun/Hz)).
_LN10 = np.log(10.0)

DEFAULT_PARAM_MAP = [
    ("logzsol",        0,           None),                        # log10, direct
    ("logsfr_ratios",  slice(1, 7), None),                        # log10, direct
    ("dust2",          7,           lambda x: np.sqrt(x)),        # tau -> sqrt(tau)
    ("dust_index",     8,           None),                        # direct
    ("dust1_fraction", 9,           None),                        # tau1/tau2 (Prospector dust_ratio)
    ("fagn",           10,          lambda x: np.log(np.maximum(x, 1e-5))),   # -> ln (floor at training min)
    ("agn_tau",        11,          lambda x: np.log(np.maximum(x, 5.0))),    # -> ln (floor at training min)
    ("gas_logz",       12,          None),                        # log10, direct
    ("zred",           13,          None),                        # direct
]


class SpeculatorBasis(object):
    """Wrapper around speculator neural emulators for fast SED prediction.

    This replaces FSPS as the spectral source in prospector. It loads
    pre-trained speculator models that emulate the Prospector-alpha SPS model
    (Alsing et al. 2019), producing rest-frame galaxy spectra including dust,
    AGN, and nebular emission effects.

    Optionally loads Photulator models for direct photometry prediction,
    bypassing spectral integration through filters entirely.

    Parameters
    ----------
    model_dir : str
        Path to directory containing trained Speculator models. Must contain
        subdirectories ``100_400/``, ``400_1100/``, ``1100_30000/`` each with
        a ``model.pkl`` file. These cover UV, optical-NIR, and IR wavelengths.

    photulator_dir : str, optional
        Path to directory containing trained Photulator models. If provided,
        enables direct photometry prediction via ``get_galaxy_photometry()``.
        The directory should contain per-filter model files loadable by
        ``PhotulatorModelStack``.

    photulator_filenames : list of str, optional
        List of model filenames (relative to ``photulator_dir``) for the
        Photulator stack. Required if ``photulator_dir`` is provided.

    photulator_filters : list of str, optional
        Ordered list of filter names corresponding to the Photulator models.
        Used to match Photulator output to requested filtersets.

    param_map : list of tuples, optional
        Custom parameter mapping from prospector parameter names to the
        speculator theta vector. Each entry is
        ``(param_name, theta_index_or_slice, transform_func_or_None)``.
        Defaults to the Prospector-alpha mapping.

    n_params : int, optional
        Length of the speculator theta vector. Default is 14 (Prospector-alpha).

    Notes
    -----
    The emulated spectrum includes dust attenuation, dust emission, the AGN
    torus and the nebular *continuum*, but not nebular emission lines; add
    those with :class:`prospect.spectral.NebularLines`.

    The ``mass`` parameter is not part of the speculator theta vector; it is
    handled by ``SpecModel.flux_norm()`` which scales the unit-mass spectrum
    to the desired stellar mass.
    """

    def __init__(self, model_dir=None, photulator_dir=None,
                 photulator_filenames=None, photulator_filters=None,
                 param_map=None, n_params=14, **kwargs):

        # Load the three Speculator models covering the full wavelength range
        if model_dir is None:
            raise ValueError("model_dir must be provided (path to speculator "
                             "trained_models/prospector_alpha/ or similar)")

        self._uv_model = Speculator(
            restore=True,
            restore_filename=os.path.join(model_dir, "100_400", "model"))
        self._opt_model = Speculator(
            restore=True,
            restore_filename=os.path.join(model_dir, "400_1100", "model"))
        self._ir_model = Speculator(
            restore=True,
            restore_filename=os.path.join(model_dir, "1100_30000", "model"))

        self._models = [self._uv_model, self._opt_model, self._ir_model]

        # Stitch wavelength grids (should be contiguous but handle overlaps)
        raw_wave = np.concatenate([m.wavelengths for m in self._models])
        self._wavelengths, self._wave_idx = np.unique(raw_wave,
                                                      return_index=True)

        # Build index slices mapping the unique wavelength grid back to each
        # sub-model so we can assemble the full spectrum efficiently.
        offsets = np.cumsum([0] + [len(m.wavelengths) for m in self._models[:-1]])
        self._model_slices = []
        for i, m in enumerate(self._models):
            mask = (self._wave_idx >= offsets[i])
            if i < len(self._models) - 1:
                mask &= (self._wave_idx < offsets[i + 1])
            self._model_slices.append(mask)

        # Photulator (optional)
        self._photulator_stack = None
        self._photulator_filters = None
        if photulator_dir is not None and photulator_filenames is not None:
            self._photulator_stack = PhotulatorModelStack(
                root_dir=photulator_dir, filenames=photulator_filenames)
            self._photulator_filters = photulator_filters or []

        # Parameter mapping
        self._param_map = param_map if param_map is not None else DEFAULT_PARAM_MAP
        self._n_params = n_params

        self.params = {}

    def update(self, **params):
        """Update the stored parameters.

        Parameters
        ----------
        params : dict
            Parameter dictionary from the model.
        """
        for k, v in params.items():
            try:
                if (len(v) == 1) and callable(v[0]):
                    self.params[k] = v[0]
                else:
                    self.params[k] = np.squeeze(v)
            except (TypeError, KeyError):
                self.params[k] = v

    def _build_theta(self):
        """Assemble the speculator theta vector from stored parameters.

        Returns
        -------
        theta : ndarray of shape ``(n_params,)``
        """
        theta = np.zeros(self._n_params)
        for name, idx, transform in self._param_map:
            val = self.params.get(name, 0.0)
            val = np.atleast_1d(val)
            if transform is not None:
                val = transform(val)
            theta[idx] = val
        return theta

    def get_galaxy_spectrum(self, **params):
        """Predict the galaxy spectrum using the speculator emulator.

        Parameters
        ----------
        params : dict
            Model parameter dictionary. Expected keys depend on the parameter
            mapping (see class docstring).

        Returns
        -------
        wave : ndarray of shape ``(nwave,)``
            Rest-frame wavelength in Angstroms.

        spectrum : ndarray of shape ``(nwave,)``
            L_nu in Lsun/Hz per solar mass formed.

        mass_fraction : float
            Fraction of formed stellar mass still surviving. Returns 1.0
            since speculator does not track mass loss.
        """
        self.update(**params)
        theta = self._build_theta()

        # Get log-spectrum from each sub-model and stitch
        log_specs = [m.log_spectrum_(theta) for m in self._models]
        log_spec_full = np.concatenate(log_specs)

        # Select unique wavelength entries (handles any overlap at boundaries)
        # Speculator outputs ln(maggies at 10 pc per Msun formed) -> Lsun/Hz
        spec = np.exp(log_spec_full[self._wave_idx] - LN_MAGGIES_10PC_OFFSET)

        return self._wavelengths.copy(), spec, 1.0

    def get_galaxy_elines(self):
        """Return emission line wavelengths and luminosities.

        Returns empty arrays: the emulator has no emission lines (use
        ``prospect.spectral.NebularLines``).

        Returns
        -------
        eline_wave : ndarray of shape ``(0,)``
            Empty array (no separate emission lines).

        eline_lum : ndarray of shape ``(0,)``
            Empty array.
        """
        return np.array([]), np.array([])

    def get_galaxy_photometry(self, filterset, **params):
        """Predict photometry directly using Photulator models.

        This bypasses the spectrum -> filter integration path entirely. Only
        available when Photulator models have been loaded.

        Parameters
        ----------
        filterset : ``sedpy.observate.FilterSet`` or list of Filter objects
            The filters for which to predict photometry.

        params : dict
            Model parameter dictionary (must include ``mass`` and ``zred``).

        Returns
        -------
        phot : ndarray of shape ``(nfilters,)`` or None
            Photometry in maggies (fully normalized including mass and
            distance). Returns ``None`` if Photulator models are not loaded
            or the requested filters don't match trained filters.
        """
        if self._photulator_stack is None:
            return None

        if self._photulator_filters is None or len(self._photulator_filters) == 0:
            return None

        # Check that requested filters match trained Photulator filters
        try:
            filter_names = [f.name for f in filterset]
        except (AttributeError, TypeError):
            return None

        # Build index mapping from Photulator output to requested filterset
        phot_filter_set = set(self._photulator_filters)
        if not all(fn in phot_filter_set for fn in filter_names):
            return None

        phot_idx = [self._photulator_filters.index(fn) for fn in filter_names]

        self.update(**params)
        theta = self._build_theta()

        # Compute normalization: N = -2.5 * log10(M) + dm(z)
        mass = np.sum(self.params.get("mass", 1.0))
        zred = self.params.get("zred", 0.0)

        if (zred == 0) | ("lumdist" in self.params):
            lumdist_mpc = self.params.get("lumdist", 1e-5)
        else:
            lumdist_mpc = cosmo.luminosity_distance(zred).to("Mpc").value

        dm = 5.0 * np.log10(lumdist_mpc * 1e6 / 10.0)  # distance modulus
        N = -2.5 * np.log10(mass) + dm

        # Get magnitudes via numpy path for each emulator
        all_mags = np.concatenate([
            em.magnitudes_(theta) for em in self._photulator_stack.emulators
        ])

        # Convert to maggies: 10^(-0.4 * (mag + N))
        phot = 10.0 ** (-0.4 * (all_mags + N))

        return phot[phot_idx]

    # --- Batched methods for 2D scene fitting ---

    def _build_theta_batch(self):
        """Assemble speculator theta vectors for multiple pixels at once.

        Spatial parameters (shape ``(n_pix,)`` or ``(n_pix * N_sub,)``) are
        expanded into per-pixel theta vectors. Shared parameters (scalar) are
        broadcast to all pixels.

        Returns
        -------
        theta_batch : ndarray of shape ``(n_pix, n_params)``
        """
        # Determine n_pix from the first non-scalar parameter
        n_pix = 1
        for name, idx, transform in self._param_map:
            val = np.atleast_1d(self.params.get(name, 0.0))
            if isinstance(idx, slice):
                n_sub = idx.stop - idx.start
                if val.size > n_sub:
                    n_pix = val.size // n_sub
                    break
            elif val.size > 1:
                n_pix = val.size
                break

        if n_pix == 1:
            return self._build_theta()[None, :]

        theta_batch = np.zeros((n_pix, self._n_params))
        for name, idx, transform in self._param_map:
            val = np.atleast_1d(self.params.get(name, 0.0))
            if transform is not None:
                val = transform(val)

            if isinstance(idx, slice):
                n_sub = idx.stop - idx.start
                if val.size == n_sub:
                    # Shared: broadcast to all pixels
                    theta_batch[:, idx] = val[None, :]
                else:
                    # Spatial: reshape (n_pix * n_sub,) -> (n_pix, n_sub)
                    theta_batch[:, idx] = val.reshape(n_pix, n_sub)
            else:
                # Single index
                if val.size == 1:
                    theta_batch[:, idx] = val
                else:
                    theta_batch[:, idx] = val

        return theta_batch

    def log_spectrum_batch(self, theta_batch):
        """Evaluate speculator for a batch of parameter vectors.

        Uses the numpy forward pass which naturally supports batched input
        via matrix multiplication broadcasting.

        Parameters
        ----------
        theta_batch : ndarray of shape ``(n_pix, n_params)``

        Returns
        -------
        log_spec : ndarray of shape ``(n_pix, n_wave)``
            ln(F_nu / maggies) of 1 Msun formed at 10 pc (stock models) at the
            stitched wavelength grid; subtract ``LN_MAGGIES_10PC_OFFSET`` for
            ln(L_nu / (Lsun/Hz)).
        """
        log_specs = [m.log_spectrum_(theta_batch) for m in self._models]
        log_spec_full = np.concatenate(log_specs, axis=-1)
        return log_spec_full[:, self._wave_idx]

    @property
    def wavelengths(self):
        """Rest-frame wavelength array in Angstroms."""
        return self._wavelengths.copy()

    @property
    def spectral_resolution(self):
        """Spectral resolution of the emulator (km/s).

        Returns 0.0 since the emulator resolution is not well-characterized.
        This means instrumental smoothing will be applied fully without
        subtracting library resolution in quadrature.
        """
        return 0.0
