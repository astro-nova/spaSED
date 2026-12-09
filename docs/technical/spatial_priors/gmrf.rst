The continuity prior
====================

:py:class:`~spased.priors.ContinuityPrior` is a first-order
Gaussian Markov random field (GMRF) on the 4-connected pixel grid. For a map
:math:`x` of one parameter,

.. math::
   :label: gmrf

   \ln p(x) = -\frac{1}{2}\sum_{i \sim j} \left(\frac{x_i - x_j}{\sigma}\right)^2
            = -\frac{1}{2 \sigma^2}\,x^{\mathsf T} L\,x ,

where the sum runs over horizontally and vertically adjacent pairs, each
counted once, :math:`L` is the graph Laplacian of the grid with free
(Neumann) boundaries, and :math:`\sigma` (``pixel_sigma``) is a width in the
parameter's own physical units, independent of its scalar prior. The
precision matrix is :math:`\sigma^{-2} L`; the density, the exact prior draws
of the replica-exchange reference (box-truncated, by rejection in the DCT
basis) and the curvature estimates of the preconditioners all use the same
:math:`1/\sigma^2` (:py:meth:`~spased.priors.ContinuityPrior.precision`). It is
an intrinsic (improper) prior: :math:`L` has a zero eigenvalue for the
constant map, so the overall level of the map is not constrained by the
prior, only by the data and the scalar priors. Parameters with several values
per pixel are smoothed component by component, with one width or one per
component. The log-density costs :math:`\mathcal{O}(n_{\rm pix})` and is
computed from the differences of shifted arrays.

Each penalty term has width :math:`\sigma`. The marginal step between
neighbours under the prior alone is smaller:
:math:`\mathrm{E}[(x_i - x_j)^2] = R_{ij}\, \sigma^2`, with :math:`R_{ij}`
the effective resistance between the two pixels of a grid of unit resistors,
which is 1/2 for interior neighbours of a large grid (and between 1/2 and 1
at the edges); in a fit the likelihood adds its own constraint, so
:math:`\sigma` is not the RMS step of a fitted map. Because the prior acts on
steps between model pixels, the same physical smoothness needs a smaller
:math:`\sigma` on a finer grid.

Until 2026-10-21 the strength was a dimensionless :math:`\lambda` measured
in units of the prior's 68% half-width :math:`s`,
:math:`\ln p = -\tfrac{\lambda}{2}\sum((x_i - x_j)/s)^2`; the two agree for
:math:`\sigma = s/\sqrt{\lambda}`. The physical width replaced it so that the
penalty no longer changes when the prior's bounds change.

A first-order GMRF was chosen over a Gaussian process with a dense covariance
because it is sparse and local, costs :math:`\mathcal{O}(n_{\rm pix})` to
evaluate rather than :math:`\mathcal{O}(n_{\rm pix}^3)`, and has a structure
(the Laplacian, diagonalised by the discrete cosine transform) that makes an
exact whitening transform available (:doc:`/technical/fitting/preconditioning`). The PSF already
couples neighbouring pixels in the likelihood, so the prior only needs to
express a gentle preference for smoothness.
