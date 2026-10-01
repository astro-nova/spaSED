The GMRF smoothness prior
=========================

:py:class:`~spased.priors.GMRFPrior` is a first-order
Gaussian Markov random field on the 4-connected pixel grid. For a map
:math:`x` of one parameter,

.. math::
   :label: gmrf

   \ln p(x) = -\frac{\lambda}{2}\sum_{i \sim j} \left(\frac{x_i - x_j}{s}\right)^2
            = -\frac{\lambda}{2 s^2}\,x^{\mathsf T} L\,x ,

where the sum runs over horizontally and vertically adjacent pairs, each
counted once, :math:`L` is the graph Laplacian of the grid with free
(Neumann) boundaries, and :math:`s` is the parameter's prior scale, the
half-width of the central 68% interval of its (per-pixel) prior,
:math:`s = [F^{-1}(0.841) - F^{-1}(0.159)]/2`. The precision matrix is
:math:`(\lambda/s^2) L`. It is an
intrinsic (improper) prior: :math:`L` has a zero eigenvalue for the constant
map, so the overall level of the map is not constrained by the prior, only
by the data and the parameter priors. Parameters with several values per pixel
are smoothed component by component, with the same :math:`\lambda` and each
component's own :math:`s`, and each parameter has its own :math:`\lambda`. The log-density costs
:math:`\mathcal{O}(n_{\rm pix})` and is computed from the differences of
shifted arrays.

Dividing by :math:`s` makes :math:`\lambda` dimensionless, so one value
means the same smoothness relative to the prior for parameters in dex, in
optical depth or in any other unit; :math:`s` is the Gaussian :math:`\sigma`
for a ``Normal`` prior and stays finite for heavy-tailed priors such as the
Prospector-α ``StudentT`` with two degrees of freedom, whose variance is
infinite. Each penalty term has width :math:`s\,\lambda^{-1/2}`. The marginal
step between neighbours under the prior alone is smaller:
:math:`\mathrm{E}[(x_i - x_j)^2] = R_{ij}\, s^2/\lambda`, with :math:`R_{ij}`
the effective resistance between the two pixels of a grid of unit resistors,
which is 1/2 for interior neighbours of a large grid (and between 1/2 and 1 at
the edges). The strength is therefore chosen from the step between neighbours
that is considered plausible, :math:`\lambda = (s/\sigma_{\rm step})^2`
(``lambda_from_pixel_sigma``), which is conservative by up to
:math:`\sqrt{2}`: :math:`\lambda = 100` allows steps of about 0.1 prior
widths, while :math:`\lambda \sim 1` hardly smooths at all. Because the prior acts on steps between model
pixels, the same physical smoothness needs a larger :math:`\lambda` on a finer
grid.

A first-order GMRF was chosen over a Gaussian process with a dense covariance
because it is sparse and local, costs :math:`\mathcal{O}(n_{\rm pix})` to
evaluate rather than :math:`\mathcal{O}(n_{\rm pix}^3)`, and has a structure
(the Laplacian, diagonalised by the discrete cosine transform) that makes an
exact whitening transform available (:doc:`/technical/fitting/preconditioning`). The PSF already
couples neighbouring pixels in the likelihood, so the prior only needs to
express a gentle preference for smoothness.
