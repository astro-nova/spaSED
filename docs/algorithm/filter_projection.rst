Filter Projection
=================

After per-pixel spectra are produced in observed-frame
:math:`F_\lambda`, the next step is to integrate them through each
filter's transmission curve to produce a photometric flux per pixel
per band, in **maggies**.

Photon-Counting Integral
------------------------

For a photon-counting detector, the AB-normalised flux in a filter is

.. math::
   :label: abmaggies

   m_b \;=\; \frac{\int T_b(\lambda) \, \lambda \, F_\lambda \,
     d\lambda}{\int T_b(\lambda) \, \lambda \, F_\lambda^{\mathrm{AB}} \,
     d\lambda} ,

where :math:`F_\lambda^{\mathrm{AB}} \propto \lambda^{-2}` is the AB
reference spectrum. The denominator is the *AB zero-point integral*,
:math:`\mathrm{ABzp}_b`, and is a property of the filter alone — not of
the galaxy. ``sedpy`` exposes it as ``filt.ab_zero_counts``.

The :math:`\lambda` factor inside the integral is the photon-counting
convention (number of photons ∝ :math:`\lambda F_\lambda`). Missing or
mis-placing it is another classical bug; the unit tests check the
photometry against ``sedpy``'s own ``Filter.ab_mag`` for a known SED.

Pre-Computed Integration Weights
--------------------------------

Both back-ends evaluate the filter integral as a single dot product
over wavelength. The integration weight on a discretised grid
:math:`\{\lambda_k\}` is

.. math::
   :label: fweights

   w_{b,k} \;=\; \frac{T_b(\lambda_k) \, \lambda_k \, \Delta\lambda_k}
                       {\mathrm{ABzp}_b} ,

so that

.. math::

   m_{b,i} \;=\; \sum_k F_{\lambda,i,k} \, w_{b,k}
   \;=\; \bigl(\mathbf{F}_\lambda \cdot \mathbf{w}_b\bigr)_i .

``Δλ_k`` is the trapezoidal-rule increment around :math:`\lambda_k`,
constructed by accumulating half of each adjacent interval:

.. code-block:: python

   dw = np.zeros_like(obs_wave)
   dx = np.diff(obs_wave)
   dw[:-1] += dx / 2
   dw[1:]  += dx / 2

The transmission is interpolated onto the galaxy wavelength grid
:math:`\{\lambda_k\}` with ``np.interp`` (or ``jnp.interp``), with
``left=0.0`` and ``right=0.0``, so contributions outside the filter
are zero.

The same grid
:math:`\{\lambda_k\} = (1+z)\, \boldsymbol{\lambda}_{\text{rf}}` is
used for every pixel. It is shared because the observed-frame
wavelength grid depends only on the shared redshift, so the weights
:math:`\mathbf{w}_b` are the same for every pixel.

Caching and Stacked Matmul
--------------------------

Because :math:`\mathbf{w}_b` only changes when the shared redshift
:math:`z` changes (and, in the current code, :math:`z` is held at the
value used in ``prepare_obs``), we can **pre-compute and cache** the
weights.

* **NumPy back-end**
  (:py:meth:`~prospect.models.scene_model.SceneModel._filter_project_batch`):
  a dictionary ``_filter_cache`` keyed by ``obs.filter_name`` holds the
  weight vector for each observation, built on first use. Per
  likelihood call, each filter is a single
  :math:`\mathbf{F}_\lambda \mathbf{w}_b` matmul.

* **JAX back-end**
  (:py:meth:`~prospect.models.jax_scene_model.JaxSceneModel.prepare_obs`
  and
  :py:func:`~prospect.models.jax_scene_model._filter_project_all`):
  *all* weight vectors are stacked into a single matrix
  :math:`W \in \mathbb{R}^{n_\lambda \times N_{\text{filt}}}`, and

  .. math::

      \mathbf{m} \;=\; \mathbf{F}_\lambda \, W

  gives the photometry for *every* filter in one matmul. Importantly,
  this collapses what would otherwise be ``N_filters`` Python-level
  matmul calls into a single fused kernel, which JAX can then
  JIT-compile and schedule on a GPU.

Log-Space Integration Trick
---------------------------

On the JAX path, the Flambda spectrum is held in log form
(``log_flambda``) until the filter projection, when it is
exponentiated once:

.. code-block:: python

   flambda_batch = jnp.exp(jnp.clip(log_flambda, -87.0, 87.0))
   all_phot = flambda_batch @ combined_filter_matrix

The clip only affects wavelengths outside every filter's passband
(where ``combined_filter_matrix`` is zero), so the result inside every
band is exact at float32 precision.

Zero-Point Convention
---------------------

Because the weights already include :math:`1 / \mathrm{ABzp}_b`, the
output of the matmul is dimensionally in **maggies** (the flux in units
of 3631 Jy). This matches the convention of
:py:class:`~prospect.observation.image_observation.ImageObservation`:
if the raw data came in counts, the
``zeropoint`` argument to ``ImageObservation`` converts it to maggies
so that the model and data live in the same units.

Why Not Photulator?
-------------------

Speculator ships with an optional
`photulator <https://github.com/justinalsing/speculator>`_ network that
predicts broadband photometry directly from SED parameters, bypassing
the :math:`F_\lambda \to m_b` integral. Prospector 2D does *not* use
photulator in the 2D pipeline for two reasons:

1. **Shared redshift / shared grid.** The filter integral is a
   one-matmul-per-scene operation, so the savings from photulator are
   small in the 2-D setting.
2. **Filter flexibility.** The filter-integral path lets a user bring
   arbitrary filters (e.g. a custom wing of an HST filter, a fiducial
   box-car) without retraining a network. Photulator is restricted to
   its trained filters.

The photulator wrapper is still exposed in
:py:class:`~prospect.sources.speculator_basis.SpeculatorBasis` for
single-SED use.
