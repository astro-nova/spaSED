``prospect.models.jax_scene_model``
===================================

The JAX forward model:
:py:class:`~prospect.models.jax_scene_model.JaxSceneModel`.
Same algorithm as
:py:class:`~prospect.models.scene_model.SceneModel`, reimplemented in
pure JAX so that ``jax.jit`` and ``jax.grad`` apply. Used with BlackJAX
NUTS.

.. currentmodule:: prospect.models.jax_scene_model

Pure-function forward model
---------------------------

Most of the work is done by three module-level functions. Keeping them
pure (no ``self``) is what makes ``jit`` straightforward — the scene
model class is just a convenience layer that precomputes data arrays
and wires them into these functions.

.. autofunction:: _luminosity_distance_mpc

WMAP9 flat-:math:`\Lambda`CDM luminosity distance, computed with a
Simpson's-rule integral on a 100-step grid. Pure JAX so that a
gradient with respect to redshift passes through cleanly. The
hardcoded cosmology matches the `astropy.cosmology.WMAP9` used in the
NumPy path for numerical consistency.

.. autofunction:: _rebin

Flux-conserving resampling using separable physical pixel-area overlap
matrices (Equation :eq:`rebin`).

.. autofunction:: _compute_filter_weights

Per-filter photon-counting weights on the shared observed-frame wavelength
grid. See :eq:`fweights`. ``prepare_obs`` normalizes each column by its
weight sum when assembling a fixed-redshift projection.

.. autofunction:: _filter_project_all

Projects all pixel log-spectra through all filters simultaneously,
by exponentiating (with a float32 safety clip) and a single matmul
against the pre-normalised filter matrix. Returns per-pixel photometry
in every filter, in maggies.

.. autofunction:: _predict_image

Per-observation tail: reshape photometry to ``(n_y, n_x)``, FFT
convolution with the PSF, flux-conserving rebin. Unused by
``jax_predict`` (which inlines the loop) but useful when computing a
single observation's prediction.

.. autofunction:: _compute_filter_fluxes

The **shared first half** of the forward model. Unpacks ``theta``,
fixes non-free parameters from ``config_dict``, pushes the per-pixel
parameter dict into ``sps``, calls the emulator, converts log-spectra
to log-:math:`F_\lambda` via the flux-normalisation formula (Equation
:eq:`fluxnorm`, in log-space to keep float32 in bounds), and finishes
with the batched filter projection. Returns per-pixel, per-filter
photometry.

.. autofunction:: jax_predict

End-to-end forward model for sampling: calls
``_compute_filter_fluxes`` and then iterates per observation, applying
PSF convolution and rebinning. Returns a list of images, one per
observation. This is the function that
:py:meth:`~prospect.models.jax_scene_model.JaxSceneModel.build_log_posterior_fn`
wraps into a log-posterior.

.. autofunction:: jax_predict_on_grid

Like ``jax_predict`` but **skips PSF convolution and rebinning**. For
each filter it returns the per-pixel maggies reshaped to the fine
model grid. Useful for post-inference visualisation: it gives the
"true" model flux images before being degraded by each observation's
PSF.

JaxSceneModel
-------------

.. autoclass:: JaxSceneModel
   :no-members:

**Purpose.** Holds the parameter configuration, the precomputed
per-observation JAX arrays, and the stacked filter-weight matrix,
and exposes three entry points:

* :py:meth:`predict` — NumPy-compatible interface, returns a list of
  JAX arrays.
* :py:meth:`predict_model_grid` — same but returns images on the fine
  model grid (no PSF, no rebin).
* :py:meth:`build_log_posterior_fn` — returns a pure JAX log-posterior
  function suitable for BlackJAX NUTS, together with the
  constrain/unconstrain bijections.

Construction mirrors
:py:class:`~prospect.models.scene_model.SceneModel`: two parameter
dictionaries and a :py:class:`~prospect.models.pixel_grid.PixelGrid`.

Methods
^^^^^^^

.. automethod:: JaxSceneModel.prepare_obs

Prepares PSFs, physical overlap matrices, filters, output shapes, and the
SPS wavelength projection. Fixed-redshift models cache a stacked filter
matrix and reconstruct only contributing wavelengths. Free-redshift models
retain filter data for differentiable weight computation. A cache signature
covers observation contents, geometry, the SPS wavelength grid, and redshift
mode, so later calls rebuild state when these inputs change.

.. automethod:: JaxSceneModel.predict

Runs ``jax_predict`` on the precomputed observation arrays. Input
``theta`` is converted to the configured JAX working precision. Returns a
Python list of JAX arrays plus a surviving-mass fraction of 1.0.

.. automethod:: JaxSceneModel.predict_model_grid

Same as :py:meth:`predict` but returns images on the fine model grid
(no PSF, no rebin), via
:py:func:`~prospect.models.jax_scene_model.jax_predict_on_grid`.
Diagnostic only.

.. automethod:: JaxSceneModel.build_log_posterior_fn

**This is the workhorse for NUTS.** Returns a tuple
``(log_posterior_fn, constrain_fn, unconstrain_fn)``:

* ``log_posterior_fn(u)`` — evaluates the log-posterior *in
  unconstrained space* :math:`u \in \mathbb{R}^n`. Internally applies
  the per-dimension bijection, declared parameter density, optional
  Jacobian correction, forward model, chi-squared likelihood, and any
  spatial priors. The Jacobian is included for sampling and excluded by
  the physical-space MAP optimizer.
* ``constrain_fn(u) -> theta`` — vectorised smooth bijection from
  unconstrained to physical parameter space.
* ``unconstrain_fn(theta) -> u`` — its inverse.

Four bijection types are used, encoded as an integer per dimension
(see :doc:`../algorithm/sampling`):

* ``0`` — identity (unbounded parameter).
* ``1`` — sigmoid on :math:`[\ell, h]`.
* ``2`` — exp from :math:`[\ell, \infty)`.
* ``3`` — neg-exp to :math:`(-\infty, h]`.

The bounds come from the prior's ``bounds()`` method. Supported densities
are ``Uniform``/``TopHat``, ``Normal``, ``StudentT``, ``ClippedNormal``,
``LogUniform``, ``LogNormal``, and ``Beta``. Unknown prior classes and
``depends_on`` configurations are rejected explicitly.

.. automethod:: JaxSceneModel.get_pixel_map

Same as
:py:meth:`~prospect.models.scene_model.SceneModel.get_pixel_map`: a
2-D reshape of a spatial parameter's flat vector, or a 3-D reshape
for multi-component parameters.
