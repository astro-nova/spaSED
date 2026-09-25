Filter Projection
=================

After per-pixel spectra are produced as monochromatic AB fluxes in maggies,
the next step averages them through each filter's transmission curve.

Photon-Counting Integral
------------------------

For a photon-counting detector, averaging an AB-flux spectrum
:math:`f_{\mathrm{maggies}}(\lambda)` gives

.. math::
   :label: abmaggies

   m_b \;=\; \frac{\int T_b(\lambda)
     f_{\mathrm{maggies}}(\lambda)\,d\lambda/\lambda}
     {\int T_b(\lambda)\,d\lambda/\lambda} .

The :math:`d\lambda/\lambda` measure is the photon-counting convention
after expressing the spectrum in AB flux units. The denominator normalizes
the transmission-weighted average.

Pre-Computed Integration Weights
--------------------------------

Both back-ends evaluate the filter integral as a single dot product
over wavelength. The integration weight on a discretised grid
:math:`\{\lambda_k\}` is

.. math::
   :label: fweights

   w_{b,k} \;=\; T_b(\lambda_k)\,\Delta\lambda_k/\lambda_k ,

so that

.. math::

   m_{b,i} \;=\; \frac{\sum_k f_{i,k} \, w_{b,k}}{\sum_k w_{b,k}} .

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

Caching and Redshift Modes
--------------------------

For fixed redshift, all weight vectors are precomputed and stacked into
a single matrix
  :math:`W \in \mathbb{R}^{n_\lambda \times N_{\text{filt}}}`, and

  .. math::

      \mathbf{m} \;=\; \mathbf{F}_\lambda \, W

  gives the photometry for every filter in one matmul. Wavelengths with
  zero support in every filter are excluded before emulator reconstruction,
  reducing fixed-redshift work for narrow filter sets.

When ``zred`` is free, the observed-frame grid and filter weights are
recomputed with JAX operations inside the forward model. Both the distance
normalization and movement of spectral features through filters therefore
respond to redshift. Prepared observation state is keyed by filter curves,
PSFs, geometry, the SPS wavelength grid, and redshift mode; changing one of
those inputs rebuilds the cache.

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

Because the input spectrum is in maggies and the weights form a normalized
average, the output is also in **maggies** (flux in units of 3631 Jy). This
matches the convention of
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
