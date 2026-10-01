Smoothness: the GMRF prior
==========================

:py:class:`~spased.priors.GMRFPrior` penalises differences between
neighbouring pixels (above, below, left and right) of each parameter you
list, measured in units of the parameter's prior scale :math:`s`:

.. math::

   \ln p(\mathbf{x}) = -\frac{\lambda}{2} \sum_{i \sim j}
   \left(\frac{x_i - x_j}{s}\right)^2 .

:math:`s` is the half-width of the central 68% interval of the parameter's
prior (:py:func:`~spased.priors.gmrf_prior_scale`): :math:`\sigma` for a
``Normal`` prior, 0.34 times the width of a ``TopHat``. It is read from the
model, so every pixel of a smoothed parameter must have the same prior.

.. code-block:: python

   spatial_priors = [GMRFPrior(smoothing={"logmass": 750, "logzsol": 200, "logsfr_ratios": 600})]

Parameters that are not listed are not smoothed. A parameter with several
values per pixel, such as ``logsfr_ratios``, has each of its components
smoothed separately with the same :math:`\lambda` (and each component's own
:math:`s`).

Choosing the smoothing strength
-------------------------------

:math:`\lambda` is dimensionless: the same value means the same smoothness
relative to the prior for every parameter. The natural way to choose it is to
decide how large a step between neighbouring pixels is plausible,
:math:`\sigma_{\rm step}`, in the parameter's own units, and convert:

.. math::

   \lambda = \left(\frac{s}{\sigma_{\rm step}}\right)^2 ,

which :py:func:`~spased.priors.lambda_from_pixel_sigma` does:

.. code-block:: python

   from spased.priors import lambda_from_pixel_sigma

   lam_tage = lambda_from_pixel_sigma(0.3, TopHat(mini=0.1, maxi=5.2))   # 0.3 Gyr steps -> ~33

:math:`\lambda = 100` allows steps of up to about 0.1 prior widths, and
:math:`\lambda \approx 1` is essentially no smoothing. Some starting points:

.. list-table::
   :header-rows: 1
   :widths: 18 18 10 16 38

   * - Parameter
     - Prior
     - λ
     - Step between neighbours
     - Reasoning
   * - ``logmass``
     - ``TopHat(mini=4, maxi=12)``
     - ~750
     - 0.1 dex
     - Mass distributions are smooth, but structure such as spiral arms and
       clumps should survive.
   * - ``logzsol``
     - ``TopHat(mini=-1.98, maxi=0.19)``
     - ~200
     - 0.05 dex
     - Metallicity gradients are usually gentle, and broadband data constrain
       metallicity only weakly.
   * - ``logsfr_ratios``
     - ``TopHat(mini=-5, maxi=5)``
     - ~600
     - 0.14
     - Star formation histories are spatially coherent, but localised star
       formation is possible.
   * - ``tage``
     - ``TopHat(mini=0.1, maxi=5.2)`` (z = 0.5)
     - ~33
     - 0.3 Gyr
     - As used in the :doc:`/guide/quickstart` fit.
   * - ``tau``
     - ``TopHat(mini=0.1, maxi=10)``
     - ~46
     - 0.5 Gyr
     - As used in the :doc:`/guide/quickstart` fit.
   * - ``dust2``
     - ``TopHat(mini=0, maxi=4)``
     - 0–20
     -
     - Dust is patchy and irregular.

The right value depends on the model grid: a finer grid has more similar
neighbours, and a given physical gradient becomes a smaller step per pixel, so
finer grids call for larger :math:`\lambda`. Under the prior alone, the
typical step between interior neighbours is a little smaller than
:math:`\sigma_{\rm step}`, :math:`s/\sqrt{2\lambda}`, because each pixel is
tied to four neighbours.

What the prior does and does not do
-----------------------------------

The GMRF prior constrains only differences, not the overall level of a map:
adding a constant to every pixel leaves it unchanged. The level comes from the
data and from the parameter priors. A very large :math:`\lambda` flattens real
gradients, which is a modelling choice rather than something the sampler can
correct; posterior maps that are too smooth usually mean the prior is too
strong. A useful check after a fit is to compare maps made with
:math:`\lambda` a few times larger and smaller (:doc:`/guide/results/checks`).

.. note::

   Figure to add: maps drawn with λ = 10, 100 and 1000, and the four-neighbour
   stencil.
