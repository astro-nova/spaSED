import os
import pickle
import numpy as np

import jax
import jax.numpy as jnp
from functools import partial

from astropy.cosmology import WMAP9 as cosmo

from .constants import to_cgs_at_10pc, jansky_cgs

# ln(maggies of 1 Lsun/Hz at 10 pc); the same value as
# prospect.spectral.speculator.LN_MAGGIES_10PC_OFFSET, computed here because
# importing prospect.spectral from this package would be circular
# (spectral.speculator imports sources.constants).
LN_MAGGIES_10PC_OFFSET = float(np.log(to_cgs_at_10pc / (3631 * jansky_cgs)))


from ..utils.jax_dtype import float_dtype as _float_dtype

__all__ = ["JaxSpeculatorBasis"]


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
    ("logzsol",        0,           None),                        # log10, direct (verified vs FSPS)
    ("logsfr_ratios",  slice(1, 7), None),                        # log10 SFR ratios; unchanged
    ("dust2",          7,           lambda x: jnp.sqrt(jnp.maximum(x, 0.0))),  # tau -> sqrt(tau), clamp for NUTS safety
    ("dust_index",     8,           None),                        # direct
    ("dust1_fraction", 9,           None),                        # tau1/tau2 (Prospector dust_ratio)
    ("fagn",           10,          lambda x: jnp.log(jnp.maximum(x, 1e-5))),   # -> ln (floor at training min)
    ("agn_tau",        11,          lambda x: jnp.log(jnp.maximum(x, 5.0))),    # -> ln (floor at training min)
    ("gas_logz",       12,          None),                        # log10, direct
    ("zred",           13,          None),                        # direct
]


def _load_speculator_weights(filename):
    """Load trained speculator model weights from a pickle file.

    Parameters
    ----------
    filename : str
        Path to the pickle file (without .pkl suffix).

    Returns
    -------
    weights : dict
        Dictionary containing all model weights and metadata as JAX arrays.
    """
    from ..spectral.speculator import _TFStubUnpickler
    with open(filename + ".pkl", "rb") as f:
        (W_, b_, alphas_, betas_,
         parameters_shift_, parameters_scale_,
         pca_shift_, pca_scale_,
         log_spectrum_shift_, log_spectrum_scale_,
         pca_transform_matrix_,
         n_parameters, n_wavelengths, wavelengths,
         n_pcas, n_hidden, n_layers, architecture) = _TFStubUnpickler(f).load()

    return {
        "W": [jnp.array(w, dtype=jnp.float32) for w in W_],
        "b": [jnp.array(b, dtype=jnp.float32) for b in b_],
        "alphas": [jnp.array(a, dtype=jnp.float32) for a in alphas_],
        "betas": [jnp.array(bt, dtype=jnp.float32) for bt in betas_],
        "parameters_shift": jnp.array(parameters_shift_, dtype=jnp.float32),
        "parameters_scale": jnp.array(parameters_scale_, dtype=jnp.float32),
        "pca_shift": jnp.array(pca_shift_, dtype=jnp.float32),
        "pca_scale": jnp.array(pca_scale_, dtype=jnp.float32),
        "log_spectrum_shift": jnp.array(log_spectrum_shift_, dtype=jnp.float32),
        "log_spectrum_scale": jnp.array(log_spectrum_scale_, dtype=jnp.float32),
        "pca_transform_matrix": jnp.array(pca_transform_matrix_, dtype=jnp.float32),
        "n_parameters": n_parameters,
        "n_wavelengths": n_wavelengths,
        "wavelengths": np.array(wavelengths),  # keep as numpy for indexing
        "n_pcas": n_pcas,
        "n_hidden": n_hidden,
        "n_layers": n_layers,
        "architecture": architecture,
    }


@partial(jax.jit, static_argnums=())
def _nn_forward(parameters, W, b, alphas, betas,
                parameters_shift, parameters_scale,
                pca_shift, pca_scale,
                log_spectrum_shift, log_spectrum_scale,
                pca_transform_matrix):
    """Pure-JAX forward pass through a single speculator sub-model.

    Implements the speculator neural network: input normalization, hidden
    layers with sigmoid-gated linear activations, linear output layer, PCA
    reconstruction, and output denormalization.

    Supports both single (n_params,) and batched (n_pix, n_params) input.

    All matmuls run at ``Precision.HIGHEST``: on Ampere+ GPUs JAX otherwise
    dispatches float32 matmuls to TF32 tensor cores (10-bit mantissa,
    ~1e-3 relative error). That error propagates into the predicted fluxes
    and, for high-SNR pixels, turns into O(1)-sigma prediction noise that
    wrecks the NUTS energy. These matmuls are tiny, so true fp32 costs
    nothing measurable.

    Parameters
    ----------
    parameters : jnp.ndarray of shape ``(n_params,)`` or ``(n_pix, n_params)``
    W, b : lists of weight matrices and bias vectors
    alphas, betas : lists of activation parameters for hidden layers
    parameters_shift, parameters_scale : input normalization
    pca_shift, pca_scale : PCA coefficient normalization
    log_spectrum_shift, log_spectrum_scale : output normalization
    pca_transform_matrix : PCA basis vectors ``(n_pcas, n_wavelengths)``

    Returns
    -------
    log_spectrum : jnp.ndarray of shape ``(n_wavelengths,)`` or ``(n_pix, n_wavelengths)``
    """
    _hi = jax.lax.Precision.HIGHEST

    # Input normalization
    x = (parameters - parameters_shift) / parameters_scale

    # Hidden layers with sigmoid-gated linear activation
    n_layers = len(W)
    for i in range(n_layers - 1):
        z = jnp.matmul(x, W[i], precision=_hi) + b[i]
        gate = jax.nn.sigmoid(alphas[i] * z)
        x = (betas[i] + (1.0 - betas[i]) * gate) * z

    # Output layer (linear, no activation)
    x = jnp.matmul(x, W[-1], precision=_hi) + b[-1]

    # PCA denormalization and reconstruction
    pca_coeffs = x * pca_scale + pca_shift
    log_spec = (jnp.matmul(pca_coeffs, pca_transform_matrix, precision=_hi)
                * log_spectrum_scale + log_spectrum_shift)

    return log_spec


class JaxSpeculatorBasis:
    """JAX-based wrapper around speculator neural emulators for fast,
    differentiable SED prediction.

    This is the JAX equivalent of ``SpeculatorBasis``. It loads the same
    pre-trained speculator pickle files but reimplements the forward pass
    in JAX, enabling automatic differentiation for gradient-based sampling
    (e.g., HMC via BlackJAX).

    All three wavelength sub-models (UV, optical, IR) are loaded and
    stitched to cover the full 1000 Angstrom -- 30 micron range.

    Parameters
    ----------
    model_dir : str
        Path to directory containing trained Speculator models. Must contain
        subdirectories ``100_400/``, ``400_1100/``, ``1100_30000/`` each
        with a ``model.pkl`` file.

    param_map : list of tuples, optional
        Custom parameter mapping from prospector parameter names to the
        speculator theta vector. Defaults to the Prospector-alpha mapping.

    n_params : int, optional
        Length of the speculator theta vector. Default is 14.
    """

    def __init__(self, model_dir=None, param_map=None, n_params=14, **kwargs):
        if model_dir is None:
            raise ValueError("model_dir must be provided (path to speculator "
                             "trained_models/prospector_alpha/ or similar)")

        # Load the three sub-models covering UV, optical, IR
        self._uv_weights = _load_speculator_weights(
            os.path.join(model_dir, "100_400", "model"))
        self._opt_weights = _load_speculator_weights(
            os.path.join(model_dir, "400_1100", "model"))
        self._ir_weights = _load_speculator_weights(
            os.path.join(model_dir, "1100_30000", "model"))

        self._sub_models = [self._uv_weights, self._opt_weights, self._ir_weights]

        # Stitch wavelength grids (handle overlaps via np.unique)
        raw_wave = np.concatenate([m["wavelengths"] for m in self._sub_models])
        self._wavelengths, self._wave_idx = np.unique(raw_wave, return_index=True)

        # Build masks mapping the unique wavelength grid back to each sub-model
        offsets = np.cumsum(
            [0] + [m["n_wavelengths"] for m in self._sub_models[:-1]])
        self._model_slices = []
        for i, m in enumerate(self._sub_models):
            mask = self._wave_idx >= offsets[i]
            if i < len(self._sub_models) - 1:
                mask &= self._wave_idx < offsets[i + 1]
            self._model_slices.append(mask)

        # Pre-convert wave_idx to JAX for use in jitted functions
        self._wave_idx_jax = jnp.array(self._wave_idx)

        # Parameter mapping
        self._param_map = param_map if param_map is not None else DEFAULT_PARAM_MAP
        self._n_params = n_params

        self.params = {}

    def update(self, **params):
        """Update stored parameters."""
        for k, v in params.items():
            try:
                if (len(v) == 1) and callable(v[0]):
                    self.params[k] = v[0]
                else:
                    self.params[k] = jnp.squeeze(jnp.array(v))
            except (TypeError, KeyError):
                self.params[k] = jnp.array(v) if not callable(v) else v

    def _build_theta(self, params=None):
        """Assemble a single speculator theta vector.

        Parameters
        ----------
        params : dict, optional
            Parameter dictionary. Defaults to ``self.params`` (the stored
            state, for the 1D-compatible API).

        Returns
        -------
        theta : jnp.ndarray of shape ``(n_params,)``
        """
        if params is None:
            params = self.params
        theta = jnp.zeros(self._n_params, dtype=_float_dtype())
        for name, idx, transform in self._param_map:
            val = params.get(name, 0.0)
            val = jnp.array(val, dtype=_float_dtype())
            # For scalar indices, squeeze to scalar; for slices, ensure at least 1d
            if isinstance(idx, slice):
                val = jnp.atleast_1d(val)
            else:
                val = jnp.squeeze(val)
            if transform is not None:
                val = transform(val)
            theta = theta.at[idx].set(val)
        return theta

    def build_theta_batch(self, params):
        """Assemble per-pixel speculator theta vectors from a parameter dict.

        Pure function of its input: does **not** read or mutate
        ``self.params``, so it is safe to call inside ``jax.jit``-traced
        code without leaking tracers into the object's state. This is the
        entry point the 2D forward model uses.

        Parameters
        ----------
        params : dict
            Mapping of prospector parameter name -> value. Spatial
            parameters are flat ``(n_pix,)`` or ``(n_pix * n_sub,)`` arrays;
            shared parameters are scalars.

        Returns
        -------
        theta_batch : jnp.ndarray of shape ``(n_pix, n_params)``
        """
        # Determine n_pix from the first mapped per-pixel array. If every SED
        # input is shared, mass still carries the scene's pixel dimension.
        n_pix = 1
        for name, idx, transform in self._param_map:
            val = jnp.atleast_1d(jnp.array(params.get(name, 0.0)))
            if isinstance(idx, slice):
                n_sub = idx.stop - idx.start
                if val.size > n_sub:
                    n_pix = val.size // n_sub
                    break
            elif val.size > 1:
                n_pix = val.size
                break

        if n_pix == 1:
            for name in ("logmass", "mass"):
                if name in params:
                    size = jnp.atleast_1d(jnp.asarray(params[name])).size
                    if size > 1:
                        n_pix = size
                        break

        if n_pix == 1:
            return self._build_theta(params)[None, :]

        theta_batch = jnp.zeros((n_pix, self._n_params), dtype=_float_dtype())
        for name, idx, transform in self._param_map:
            val = jnp.array(params.get(name, 0.0), dtype=_float_dtype())
            if transform is not None:
                val = transform(val)

            if isinstance(idx, slice):
                # Spatial parameter: expand to (n_pix, n_sub)
                val = jnp.atleast_1d(val)
                n_sub = idx.stop - idx.start
                if val.size == 1:
                    theta_batch = theta_batch.at[:, idx].set(
                        jnp.broadcast_to(val, (n_pix, n_sub)))
                elif val.size == n_sub:
                    theta_batch = theta_batch.at[:, idx].set(val[None, :])
                else:
                    theta_batch = theta_batch.at[:, idx].set(
                        val.reshape(n_pix, n_sub))
            else:
                # Scalar parameter: broadcast to all n_pix; a spatial
                # parameter at a scalar index broadcasts the same way.
                val = jnp.asarray(val)
                theta_batch = theta_batch.at[:, idx].set(val)

        return theta_batch

    def _build_theta_batch(self):
        """Backward-compatible wrapper: build from stored ``self.params``."""
        return self.build_theta_batch(self.params)

    def _forward_sub_model(self, weights, parameters):
        """Run the forward pass for one sub-model."""
        return _nn_forward(
            parameters,
            weights["W"], weights["b"],
            weights["alphas"], weights["betas"],
            weights["parameters_shift"], weights["parameters_scale"],
            weights["pca_shift"], weights["pca_scale"],
            weights["log_spectrum_shift"], weights["log_spectrum_scale"],
            weights["pca_transform_matrix"],
        )

    def log_spectrum_batch(self, theta_batch):
        """Evaluate speculator for a batch of parameter vectors.

        Pure JAX computation — compatible with ``jax.jit`` and ``jax.grad``.

        Parameters
        ----------
        theta_batch : jnp.ndarray of shape ``(n_pix, n_params)``

        Returns
        -------
        log_spec : jnp.ndarray of shape ``(n_pix, n_wave)``
            ln(F_nu / maggies) of 1 Msun formed at 10 pc (stock models) at
            the stitched wavelength grid; subtract ``LN_MAGGIES_10PC_OFFSET``
            for ln(L_nu / (Lsun/Hz)).
        """
        log_specs = [self._forward_sub_model(w, theta_batch)
                     for w in self._sub_models]
        log_spec_full = jnp.concatenate(log_specs, axis=-1)
        return log_spec_full[:, self._wave_idx_jax]

    def prepare_wavelength_subset(self, indices):
        """Return a pure evaluator reconstructing only selected wavelengths.

        Unused wavelength submodels are skipped altogether. Slicing the PCA
        reconstruction columns is exact because hidden layers and PCA
        coefficients do not depend on which output wavelengths are requested.
        The full-spectrum evaluator and this object's weights stay unchanged.
        """
        indices = np.asarray(indices, dtype=int)
        if (indices.ndim != 1 or indices.size == 0
                or np.any(indices < 0) or np.any(indices >= self._wavelengths.size)):
            raise ValueError("indices must select at least one valid wavelength")
        raw_indices = self._wave_idx[indices]
        offset = 0
        selected = []
        positions = []
        for weights in self._sub_models:
            count = weights["n_wavelengths"]
            mask = (raw_indices >= offset) & (raw_indices < offset + count)
            if np.any(mask):
                local = raw_indices[mask] - offset
                subset = dict(weights)
                subset["pca_transform_matrix"] = weights["pca_transform_matrix"][:, local]
                for name in ("log_spectrum_shift", "log_spectrum_scale"):
                    subset[name] = jnp.broadcast_to(weights[name], (count,))[local]
                selected.append(subset)
                positions.extend(np.flatnonzero(mask))
            offset += count
        restore_order = jnp.asarray(np.argsort(positions))
        selected = tuple(selected)

        def evaluate(theta_batch):
            spectra = [self._forward_sub_model(w, theta_batch) for w in selected]
            return jnp.concatenate(spectra, axis=-1)[:, restore_order]

        return evaluate

    def get_galaxy_spectrum(self, **params):
        """Predict the galaxy spectrum using the JAX speculator emulator.

        Parameters
        ----------
        params : dict
            Model parameter dictionary.

        Returns
        -------
        wave : ndarray of shape ``(nwave,)``
            Rest-frame wavelength in Angstroms.

        spectrum : jnp.ndarray of shape ``(nwave,)``
            L_nu in Lsun/Hz per solar mass formed.

        mass_fraction : float
            Always 1.0 (speculator does not track mass loss).
        """
        self.update(**params)
        theta = self._build_theta()
        theta_batch = theta[None, :]  # (1, n_params)

        log_spec = self.log_spectrum_batch(theta_batch)[0]
        # Speculator outputs ln(maggies at 10 pc per Msun); convert to Lsun/Hz
        spec = jnp.exp(log_spec - LN_MAGGIES_10PC_OFFSET)

        return self._wavelengths.copy(), spec, 1.0

    def get_galaxy_elines(self):
        """Return empty arrays (emission lines included in continuum)."""
        return np.array([]), np.array([])

    @property
    def wavelengths(self):
        """Rest-frame wavelength array in Angstroms."""
        return self._wavelengths.copy()

    @property
    def spectral_resolution(self):
        """Spectral resolution (km/s). Returns 0.0 for the emulator."""
        return 0.0
