``prospect.models.initialization``
==================================

Utilities for constructing good initial parameter states — principally
a spatially-varying ``logmass`` map from a reference-band image.

See :doc:`../algorithm/initialization` for the full discussion of the
recipe and why it's constructed this way.

.. currentmodule:: prospect.models.initialization

DEFAULT_ML_RATIOS
-----------------

.. autodata:: DEFAULT_ML_RATIOS
   :no-value:

Population-averaged rest-frame band-to-mass-to-light ratios for a
Chabrier IMF (Bell et al. 2003), appropriate for
intermediate-colour galaxies. Used as defaults when ``ml_ratio`` is
not supplied explicitly to
:py:func:`initialize_logmass_from_image`.

sersic_2d
---------

.. autofunction:: sersic_2d

Evaluates a 2-D Sersic profile:

.. math::

   I(r) \;=\; I_e \, \exp\!\Bigl[
     -b_n \, \bigl((r/r_e)^{1/n} - 1\bigr)\Bigr] ,
     \qquad b_n = 1.9992\,n - 0.3271 ,

on the rotated elliptical coordinate system:

.. math::

   r = \sqrt{x'^2 + (y'/q)^2} , \qquad q = 1 - e ,

with :math:`(x', y')` the coordinates rotated by the position angle
:math:`\theta`. The :math:`b_n` approximation (Ciotti & Bertin 1999)
is accurate for :math:`0.5 \lesssim n \lesssim 10`.

The implementation uses ``max(q, 0.05)`` and ``max(r_e, 0.1)`` as
numerical safety nets inside the least-squares residuals; those clamps
matter only in the pathological regime where the optimizer briefly
explores near-zero axis ratios.

fit_sersic_2d
-------------

.. autofunction:: fit_sersic_2d

Fits a 2-D Sersic profile to an image via bounded
``scipy.optimize.least_squares`` (Trust-Region Reflective).

* Initial centroid: the flux-weighted centroid of the positive part of
  ``image * mask``, with a fallback to mask-centroid if the image sum
  is zero.
* Initial :math:`r_e`: a quarter of the smaller image dimension.
* Initial :math:`I_e`: the median masked pixel value.
* Bounds: physical ranges for all seven parameters (see the code).
* Weights: ``sqrt(mask)``, so masked pixels contribute zero to the
  residual sum.

Returns the best-fit parameter dictionary and the model image on the
same grid as the input. The *shape* of this fit is what downstream
initialization uses; the intensity normalisation is then replaced from
the observation's total flux.

initialize_logmass_from_image
-----------------------------

.. autofunction:: initialize_logmass_from_image

Top-level utility: from a reference-band
:py:class:`~prospect.observation.image_observation.ImageObservation`,
produces a 2-D ``logmass`` map on the model grid.

Pipeline
^^^^^^^^

1. Look up (or take from the user) the mass-to-light ratio
   :math:`\Upsilon_\star` for the given rest-frame band.
2. Fit a Sersic profile to the observation's flux image
   (``fit_sersic_2d``).
3. Rescale the Sersic morphology parameters from observation pixels
   to model pixels; fix :math:`I_e = 1` (we only use the *shape*).
4. Sum observed flux over unmasked pixels, convert to an apparent AB
   magnitude, then to absolute magnitude using the distance modulus
   for ``zred``, then to luminosity using
   :math:`M_{\odot,\mathrm{AB}} = 4.83`.
5. Multiply by :math:`\Upsilon_\star` to get a total stellar mass.
6. Normalise the model-grid Sersic profile so that
   :math:`\sum_i S_i = 1` and distribute the total mass across pixels
   by :math:`M_{\star, i} = M^{\text{tot}}_\star \cdot S_i`.
7. Apply a log-mass floor (default 5.0, i.e. :math:`10^5 M_\odot`) to
   avoid ``-inf`` and take ``log10``.

Returns
^^^^^^^

* ``logmass_map`` — 2-D array of :math:`\log_{10}(M_\star/M_\odot)` on
  the model grid, shape ``(n_y_model, n_x_model)``.
* ``logmass_flat`` — the same values in row-major order, suitable for
  plugging into the ``init`` field of the ``logmass`` spatial
  parameter.
* ``sersic_params`` — the raw Sersic fit parameters (in observation
  pixels), for diagnostic plotting.

Usage example
^^^^^^^^^^^^^

.. code-block:: python

    from prospect.models.initialization import initialize_logmass_from_image

    logmass_map, logmass_flat, sersic_params = initialize_logmass_from_image(
        observation=obs_list[0],   # reference band (H, for instance)
        pixel_grid=grid,
        band="H",                  # picks default M/L = 0.6
        zred=0.5,
        logmass_floor=5.0,
    )

    # Inject into the spatial parameter spec:
    spatial["logmass"]["init"] = logmass_flat
    model = JaxSceneModel(shared, spatial, grid)

Print diagnostics
^^^^^^^^^^^^^^^^^

The function prints the Sersic fit parameters, the total flux and
derived luminosity and mass, and min/max/mean of both the normalised
Sersic profile and the final mass map. These are intentionally verbose
because the flux-to-mass conversion has several multiplicative
factors where an off-by-unit error is catastrophic, and the printouts
let a user eyeball the numbers against a known value (e.g., the
galaxy's published total stellar mass) before sampling.
