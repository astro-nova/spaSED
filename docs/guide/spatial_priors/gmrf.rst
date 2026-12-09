Smoothness: the continuity prior
================================

:py:class:`~spased.priors.ContinuityPrior` penalises differences between
neighbouring pixels (above, below, left and right) of each parameter you
list, with a width :math:`\sigma` given directly in the parameter's own
physical units:

.. math::

   \ln p(\mathbf{x}) = -\frac{1}{2} \sum_{i \sim j}
   \left(\frac{x_i - x_j}{\sigma}\right)^2 .

.. code-block:: python

   spatial_priors = [ContinuityPrior(pixel_sigma={"logmass": 0.1,          # dex
                                                  "logzsol": 0.05,         # dex
                                                  "logsfr_ratios": 0.14})]

``0.1`` for ``logmass`` is 0.1 dex; ``0.2`` for a fitted linear ratio is 0.2
in that ratio's units. The width is not a fraction of the parameter's value
or of its prior: changing the scalar prior's bounds does not change the
penalty, and the scalar prior still sets the support. Parameters that are not
listed are not smoothed. A parameter with several values per pixel, such as
``logsfr_ratios``, takes one width or one per component. A parameter can have
at most one spatial prior (checked when the :py:class:`~spased.models.Model`
is built).

Choosing the widths
-------------------

Decide how large a step between neighbouring pixels is plausible, in the
parameter's own units. Some starting points:

.. list-table::
   :header-rows: 1
   :widths: 20 18 62

   * - Parameter
     - ``pixel_sigma``
     - Reasoning
   * - ``logmass``
     - 0.1 dex
     - Mass distributions are smooth, but structure such as spiral arms and
       clumps should survive.
   * - ``logzsol``
     - 0.05 dex
     - Metallicity gradients are usually gentle, and broadband data constrain
       metallicity only weakly.
   * - ``logsfr_ratios``
     - 0.14
     - Star formation histories are spatially coherent, but localised star
       formation is possible.
   * - ``tage``
     - 0.2–0.3 Gyr
     - Ages vary smoothly apart from star-forming clumps.
   * - ``tau``
     - 0.5 Gyr
     - As ``tage``; the two are degenerate within a pixel.
   * - ``dust2``
     - none, or ≳ 0.5
     - Dust is patchy and irregular.

The right width depends on the model grid: a finer grid has more similar
neighbours, and a given physical gradient becomes a smaller step per pixel,
so finer grids call for smaller widths. ``pixel_sigma`` is the width of each
penalty term, not the RMS difference of a fitted map: under the prior alone
the typical step between interior neighbours is about
:math:`\sigma/\sqrt{2}`, because each pixel is tied to four neighbours, and
the data add their own constraint.

A width from an older fit with a dimensionless :math:`\lambda` (measured in
units of the prior's 68% half-width :math:`s`, 0.3413 times the width of a
``TopHat``) converts as :math:`\sigma = s/\sqrt{\lambda}`.

What the prior does and does not do
-----------------------------------

The continuity prior constrains only differences, not the overall level of a
map: adding a constant to every pixel leaves it unchanged. The level comes
from the data and from the parameter priors. A very small width flattens real
gradients, which is a modelling choice rather than something the sampler can
correct; posterior maps that are too smooth usually mean the prior is too
strong. A useful check after a fit is to compare maps made with widths a few
times larger and smaller (:doc:`/guide/results/checks`).

The prior density, the exact prior draws of the sampler's reference and its
curvature estimates all use the same precision :math:`1/\sigma^2`
(:py:meth:`~spased.priors.ContinuityPrior.precision`).

.. note::

   Figure to add: maps drawn with three widths, and the four-neighbour
   stencil.
