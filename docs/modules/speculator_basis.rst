``prospect.sources.speculator_basis``
=====================================

NumPy wrapper around the `speculator
<https://github.com/justinalsing/speculator>`_ neural SED emulator,
with batched evaluation for multi-pixel scenes.

.. currentmodule:: prospect.sources.speculator_basis

DEFAULT_PARAM_MAP
-----------------

.. autodata:: DEFAULT_PARAM_MAP
   :no-value:

The default mapping from Prospector-α parameter names to indices in
the speculator theta vector. Each entry is a tuple
``(name, index_or_slice, transform_or_None)``. The transform converts
from Prospector's conventions to speculator's native input space (see
:doc:`../algorithm/sed_emulator`). Users can provide a custom map via
the ``param_map`` argument of
:py:class:`SpeculatorBasis`.

SpeculatorBasis
---------------

.. autoclass:: SpeculatorBasis
   :no-members:

**Purpose.** Loads the three pre-trained speculator sub-models (UV,
optical, IR), stitches their wavelength grids, and exposes an SED
evaluator:

* ``get_galaxy_spectrum(**params)`` — single SED, rest-frame.
* ``log_spectrum_batch(theta_batch)`` — batched log-spectra over many
  parameter vectors. This is the critical path for 2-D scene fitting.

Optionally also wraps a
`photulator <https://github.com/justinalsing/speculator>`_ network for
direct single-SED photometry, though this path is **not** used by the
2-D forward model (see :doc:`../algorithm/filter_projection`).

Construction
^^^^^^^^^^^^

.. code-block:: python

    sps = SpeculatorBasis(
        model_dir="trained_models/prospector_alpha",
        param_map=DEFAULT_PARAM_MAP,
        n_params=14,
    )

``model_dir`` must contain three sub-directories (``100_400/``,
``400_1100/``, ``1100_30000/``), each with a ``model.pkl`` file.
``n_params=14`` is the length of the speculator input vector for the
Prospector-α training set.

Methods
^^^^^^^

.. automethod:: SpeculatorBasis.update

Stores the current parameter dictionary. ``update`` is the point at
which the scene model hands the per-pixel parameter vectors to the
SPS source — it does no computation beyond shape/type coercion.

.. automethod:: SpeculatorBasis._build_theta

Assembles the speculator theta vector from stored parameters, using
``param_map``. Used by the single-SED path.

.. automethod:: SpeculatorBasis._build_theta_batch

**Key 2-D method.** Detects the per-pixel dimension :math:`n_{\text{pix}}`
by scanning ``param_map`` for the first spatial parameter, then
constructs a :math:`(n_{\text{pix}}, n_{\text{par}})` theta matrix:

* *Shared* scalars / length-``n_sub`` vectors are broadcast to every
  pixel row.
* *Spatial* vectors of length ``n_pix * n_sub`` are reshaped into
  ``(n_pix, n_sub)`` and slotted into the corresponding slice.

Transforms are applied element-wise before the reshape so that
``sqrt``, ``ln``, etc. act on physical values.

.. automethod:: SpeculatorBasis.log_spectrum_batch

Batched speculator forward pass. Calls ``log_spectrum_(theta_batch)``
on each of the three sub-models (which is a series of matmuls, fine
with a batch axis), concatenates along wavelength, and selects the
``_wave_idx`` entries so the output is on the unique sorted
wavelength grid.

Returns a :math:`(n_{\text{pix}}, n_\lambda)` array of
:math:`\ln(L_\odot \text{Å}^{-1} M_\odot^{-1})`.

.. automethod:: SpeculatorBasis.get_galaxy_spectrum

Single-SED convenience wrapper. Exponentiates the log-spectrum before
returning; primarily useful for one-off inspection, not for the 2-D
likelihood.

.. automethod:: SpeculatorBasis.get_galaxy_elines

Returns empty arrays. Nebular emission is already included in
speculator's continuum output, so there are no separate emission
lines to marginalise.

.. automethod:: SpeculatorBasis.get_galaxy_photometry

Photulator path for direct single-SED photometry. Not used by the 2-D
scene model. Kept for backward compatibility and for use with
``FitModel`` on single-galaxy photometry.

Properties
^^^^^^^^^^

.. autoattribute:: SpeculatorBasis.wavelengths

The stitched rest-frame wavelength grid (NumPy array, returned as a
copy so downstream mutation doesn't leak back into the source).

.. autoattribute:: SpeculatorBasis.spectral_resolution

Hard-coded at ``0.0``. Instrumental smoothing of emission lines by
Prospector's spectrum handler will therefore be applied in full
without subtracting a library resolution. This matters only if
spectrum fitting is combined with imaging; for pure 2-D imaging it is
irrelevant.
