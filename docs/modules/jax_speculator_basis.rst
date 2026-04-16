``prospect.sources.jax_speculator_basis``
=========================================

JAX re-implementation of the speculator forward pass. Loads the same
trained pickle files as
:py:class:`~prospect.sources.speculator_basis.SpeculatorBasis`, but
reimplements the neural-network forward pass in pure JAX so that
``jit`` and ``grad`` work.

.. currentmodule:: prospect.sources.jax_speculator_basis

DEFAULT_PARAM_MAP
-----------------

.. autodata:: DEFAULT_PARAM_MAP
   :no-value:

Identical to the NumPy map, but with JAX-typed transforms (``jnp.sqrt``
with a ``maximum(x, 0.0)`` clamp, ``jnp.log`` with the same floors on
``fagn`` and ``agn_tau``). The clamps matter here: NUTS can and will
propose slightly-negative ``dust2`` during adaptation, and an
unclamped ``sqrt`` would produce ``NaN`` gradients that destabilise
the chain.

_load_speculator_weights
------------------------

.. autofunction:: _load_speculator_weights

Deserialises the speculator pickle file and converts every weight
array to float32 JAX arrays. Returns a dictionary with all weights,
activations, normalisation parameters, and the PCA basis, ready to
feed into :py:func:`_nn_forward`.

_nn_forward
-----------

.. autofunction:: _nn_forward

The actual neural-network forward pass, JIT-compiled. Implements:

1. Input normalisation: :math:`x = (\theta - s_\theta) / \sigma_\theta`.
2. :math:`n_{\text{layers}} - 1` hidden layers with the sigmoid-gated
   linear activation

   .. math::

       \text{GatedLinear}(z;\,\alpha, \beta) \;=\;
         \bigl(\beta + (1 - \beta)\,\sigma(\alpha z)\bigr)\, z

   which is speculator's own design. Both :math:`\alpha` and
   :math:`\beta` are trainable per hidden unit.

3. Linear output layer, producing PCA coefficients.
4. PCA denormalisation and inverse transform back to a log-spectrum
   on the sub-model's wavelength grid.
5. Denormalisation of the log-spectrum.

Supports both single-input ``(n_params,)`` and batched
``(n_pix, n_params)`` evaluation through standard matmul broadcasting.

JaxSpeculatorBasis
------------------

.. autoclass:: JaxSpeculatorBasis
   :no-members:

**Purpose.** The JAX counterpart of
:py:class:`~prospect.sources.speculator_basis.SpeculatorBasis`. Most of
the public interface is the same — ``update``, ``_build_theta_batch``,
``log_spectrum_batch``, ``get_galaxy_spectrum`` — but every arithmetic
operation happens in JAX.

It does **not** expose a photulator path: the 2-D pipeline does not
need one, and keeping the source pure-JAX keeps the entire gradient
tape traceable.

Methods
^^^^^^^

.. automethod:: JaxSpeculatorBasis.update

Stores parameters as JAX arrays. Coerces scalars and vectors; leaves
callables (``depends_on`` entries) alone.

.. automethod:: JaxSpeculatorBasis._build_theta

Single-SED theta-vector construction. Uses ``theta.at[idx].set(val)``
because JAX arrays are immutable, but otherwise mirrors the NumPy
``_build_theta``.

.. automethod:: JaxSpeculatorBasis._build_theta_batch

Same algorithm as in NumPy, using ``at[...].set`` for each parameter
slot. Returns a :math:`(n_{\text{pix}}, n_{\text{par}})` JAX array.

.. automethod:: JaxSpeculatorBasis.log_spectrum_batch

Calls :py:func:`_nn_forward` on each of the three sub-models and
concatenates along the wavelength axis, then selects ``_wave_idx_jax``
to produce the sorted unique grid. Output is
:math:`(n_{\text{pix}}, n_\lambda)` in natural log, in JAX.

This is the function that is eventually wrapped by ``jax.jit`` via
:py:meth:`~prospect.models.jax_scene_model.JaxSceneModel.build_log_posterior_fn`.

.. automethod:: JaxSpeculatorBasis.get_galaxy_spectrum

Single-SED convenience wrapper; exponentiates the log-spectrum before
returning.

.. automethod:: JaxSpeculatorBasis.get_galaxy_elines

Returns empty arrays (same reason as the NumPy case).

Properties
^^^^^^^^^^

.. autoattribute:: JaxSpeculatorBasis.wavelengths

Returns a NumPy copy of the stitched wavelength grid so callers can
index it without pulling it into JAX.

.. autoattribute:: JaxSpeculatorBasis.spectral_resolution

``0.0``. See the equivalent note on
:py:class:`~prospect.sources.speculator_basis.SpeculatorBasis`.
