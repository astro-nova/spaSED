Priors and unconstrained coordinates
====================================

This page describes the priors on individual parameters and the smooth
bijections that map bounded parameters to the unconstrained coordinates in
which the optimiser and the sampler work.

Priors on individual parameters
-------------------------------

Each free parameter has a prior in Prospector's form, expanded element-wise to
all pixels of a spatial parameter. The log-posterior evaluates the full,
normalised log-density of each (``spased.priors.parameter_prior``), for an
allow-list of classes with JAX implementations:

.. list-table::
   :header-rows: 1
   :widths: 22 48 30

   * - Class
     - Log-density
     - Support (bounds used for the bijection)
   * - ``Uniform``, ``TopHat``
     - :math:`-\ln(b-a)`
     - :math:`[a, b]`
   * - ``Normal``
     - Gaussian
     - unbounded
   * - ``StudentT``
     - Student's t with location, scale and degrees of freedom
     - unbounded
   * - ``ClippedNormal``
     - Gaussian truncated to :math:`[a, b]`, renormalised (computed with
       log-CDFs to stay accurate in the tails)
     - :math:`[a, b]`
   * - ``LogUniform``
     - :math:`-\ln x - \ln\ln(b/a)`
     - :math:`[a, b]`, :math:`a > 0`
   * - ``LogNormal``
     - log-normal with Prospector's parameterisation (as ``scipy.stats.lognorm``)
     - :math:`(0, \infty)`
   * - ``Beta``
     - Beta distribution on :math:`[a, b]`
     - :math:`[a, b]`

A prior class outside this list raises an error, because calling a
scipy-based prior while tracing JAX code is not possible, and treating an
unknown prior as flat would silently change the statistical model. Every free
parameter must have a prior. The parameters of the priors are copied into JAX
arrays when the log-posterior is built, so changing a prior object afterwards
does not affect a posterior that already exists.

Unconstrained coordinates
-------------------------

Hamiltonian Monte Carlo and the quasi-Newton optimiser both work best on an
unbounded space with a smooth density. Each parameter is therefore mapped by a
smooth bijection :math:`\theta_k = g_k(u_k)` from :math:`u_k \in \mathbb{R}`,
chosen from the bounds of its prior:

.. list-table::
   :header-rows: 1
   :widths: 24 36 40

   * - Bounds of :math:`\theta_k`
     - Bijection :math:`g_k(u)`
     - :math:`\ln |g_k'(u)|`
   * - none
     - :math:`u`
     - :math:`0`
   * - :math:`[a, b]`
     - :math:`a + (b-a)\,\sigma(u)`
     - :math:`\ln(b-a) - \mathrm{softplus}(-u) - \mathrm{softplus}(u)`
   * - :math:`[a, \infty)`
     - :math:`a + e^{u}`
     - :math:`u`
   * - :math:`(-\infty, b]`
     - :math:`b - e^{-u}`
     - :math:`-u`

where :math:`\sigma` is the logistic function. The Jacobian terms are written in
numerically stable forms. The transformation is element-wise, so its Jacobian
is diagonal and costs :math:`\mathcal{O}(n)`. The four cases are encoded as an
integer per dimension and evaluated together with ``where`` selections; the
inactive branches are kept finite (infinite bounds are replaced by zero in the
unused expressions), because JAX evaluates both sides of a ``where`` and a NaN
in an unused branch would still poison the gradient. The inverse map clips
:math:`(\theta-a)/(b-a)` to the open interval before the logit.

The density of :math:`u` includes the Jacobian,

.. math::

   \ln p_u(u) = \ln p_\theta\bigl(g(u)\bigr) + \sum_k \ln|g_k'(u_k)| ,

so that sampling :math:`u` and mapping back gives samples of the intended
density in :math:`\theta`. The Jacobian changes the location of the maximum,
however. The MAP optimiser therefore maximises the density *in physical
coordinates*, without the Jacobian (``include_transform_jacobian=False``),
while still moving in :math:`u`; the sampler includes it
(:doc:`/technical/fitting/optimization`).

A bounded parameter reaches its bounds only as :math:`u \to \pm\infty`, so a
starting value exactly on a bound is infinitely far away in :math:`u`, and the
sampler can never step outside the support. The price is that the sigmoid
changes the shape of the posterior near the bounds, which is one reason
parameters that pile up against a bound mix more slowly.
