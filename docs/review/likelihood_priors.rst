Likelihood and priors
=====================

This page describes the terms of the log-posterior: the likelihood of the
images, the priors on individual parameters, the transformation of bounded
parameters to an unconstrained space and its Jacobian, and the spatial priors
that link pixels. They are assembled by
:py:meth:`~spased.models.jax_scene_model.JaxSceneModel.build_log_posterior_fn`
into one pure JAX function, which the optimiser, the mass-matrix estimators and
the sampler all use. The reparameterisations and the re-centring that are
layered on top for sampling are described in :doc:`preconditioning` and
:doc:`precision`.

The likelihood
--------------

The pixels of each image are treated as independent Gaussian measurements:

.. math::
   :label: lnlike

   \ln p(d \mid \theta) = -\frac{1}{2}\sum_b \sum_{j \in \mathcal{M}_b}
   w_{bj}\,\bigl(\hat d_{bj}(\theta) - d_{bj}\bigr)^2 + \text{const},
   \qquad w_{bj} = \frac{1}{\sigma_{bj}^2},

where :math:`\mathcal{M}_b` is the set of unmasked pixels of band :math:`b`.
The weights are precomputed as :math:`w = \text{mask}/\sigma^2`, with masked
pixels given zero weight and a placeholder variance of one (so that no
division by zero occurs), and masked data values are replaced by zero before
any arithmetic, since in IEEE arithmetic :math:`0 \times \text{NaN}` is still
NaN. Pixels with a non-finite value or a non-positive uncertainty are masked
automatically.

The Gaussian normalisation, :math:`-\tfrac12\sum \ln(2\pi\sigma^2)`, is
omitted. The uncertainties are fixed, so it is a constant, and dropping it
keeps the log-posterior of order the number of pixels rather than of order
:math:`10^6` for fluxes in maggies. A noise parameter that depended on
:math:`\theta` would make this term informative again; none exists in the 2D
path. For the same reason, the scene likelihood has a single image noise
model, :py:class:`~spased.likelihood.IndependentGaussian`, which prepares the
masked flux and the weights :math:`1/\sigma^2` of each image; the chi-square
itself is formed in the log-posterior, where it can be reference-centred. A
plain Prospector ``NoiseModel`` without outliers or kernels (the old default)
is accepted as the same model; noise models with outlier fractions or
covariance kernels are refused rather than silently ignored.

Correlations between pixels
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Neighbouring pixels of a real image are correlated through the PSF, but that
correlation is in the model: the prediction is convolved with the PSF before
it is compared with the data, so the residuals of a good fit are, to a good
approximation, independent. Correlated *noise*, such as the correlation
introduced by drizzling, is not modelled; the usual remedy is to scale the
uncertainties by the appropriate correlation factor.

The error floor
~~~~~~~~~~~~~~~

An optional fractional error floor is added to the uncertainties when the
observation is built, :math:`\sigma^2 \to \sigma^2 + (f\,|d|)^2`. It
represents the systematic accuracy of the model itself: the emulator
reproduces FSPS to a few per cent, so without a floor pixels with a
signal-to-noise above 50–100 constrain the model more tightly than it deserves,
and the posterior is shaped by emulator errors. A floor of 1–2% also bounds the
signal-to-noise of every pixel, which is part of what keeps single-precision
sampling accurate (:doc:`precision`). The floor uses the observed flux, so it
does not depend on the parameters.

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
(:doc:`optimization`).

A bounded parameter reaches its bounds only as :math:`u \to \pm\infty`, so a
starting value exactly on a bound is infinitely far away in :math:`u`, and the
sampler can never step outside the support. The price is that the sigmoid
changes the shape of the posterior near the bounds, which is one reason
parameters that pile up against a bound mix more slowly.

Spatial priors
--------------

Each spatial prior is a subclass of :py:class:`~spased.priors.SpatialPrior`
in its own module of :py:mod:`spased.priors` (``gmrf_prior``,
``agn_prior``). Spatial priors are functions of the whole parameter vector, evaluated on the
physical :math:`\theta`, so that their scales have direct physical meaning.
Several can be combined in a
:py:class:`~spased.priors.SpatialPriorSet`, which adds their
log-densities; the loop over priors is unrolled when the function is traced,
so it adds no run-time overhead.

The GMRF smoothness prior
~~~~~~~~~~~~~~~~~~~~~~~~~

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
exact whitening transform available (:doc:`preconditioning`). The PSF already
couples neighbouring pixels in the likelihood, so the prior only needs to
express a gentle preference for smoothness.

The radial AGN prior
~~~~~~~~~~~~~~~~~~~~

:py:class:`~spased.priors.RadialAGNPrior` encodes the
expectation that AGN emission is nuclear. For each listed parameter,

.. math::

   \ln p(x) = -\frac{1}{2}\sum_i \frac{r_i^2}{r_{\rm scale}^2}\,(x_i - x_{\rm off})^2 ,

where :math:`r_i` is the distance of pixel :math:`i` from the AGN centre (the
middle of the model grid unless given), in model pixels, and
:math:`x_{\rm off}` is the "no AGN" value, by default the lower bound of the
parameter's prior. At radius :math:`r` this is a Gaussian of width
:math:`r_{\rm scale}/r` around :math:`x_{\rm off}`, which leaves the central
pixel free and pulls the amplitude to "off" with increasing distance.

The centre may be a pair of shared parameters and may be sampled. The
per-pixel normalisation :math:`Z_i = \int_{\rm lo}^{\rm hi}
\exp[-\tfrac12 (r_i/r_{\rm scale})^2 (x - x_{\rm off})^2]\,dx` then depends
on the centre and is included (:math:`-\sum_i \ln Z_i`, exact for uniform
priors on the amplitudes). Without it, the prior would favour centres where
the penalised volume is smallest, i.e. the middle of the grid. The centre is
constrained only through the amplitudes, since the likelihood does not
depend on it. Its natural scale is the PSF: an AGN is a point source, and the
model should be able to place its light within about a PSF half-width of the
centre.

A new spatial prior only needs a ``log_prior(params, layout)`` method, written
in JAX: ``params`` maps each parameter to its field-shaped value (the
``(n_y, n_x)`` or ``(n_y, n_x, N)`` maps), and ``layout`` gives the grid,
which parameters are free, and their priors.

The assembled log-posterior
---------------------------

In the unconstrained coordinates the function built by
:py:meth:`~spased.models.jax_scene_model.JaxSceneModel.build_log_posterior_fn`
evaluates

.. math::
   :label: logpost-u

   \ln p(u \mid d) = \underbrace{\ln p(d \mid g(u))}_{\text{likelihood}}
   + \underbrace{\sum_k \ln p_k\bigl(g_k(u_k)\bigr)}_{\text{parameter priors}}
   + \underbrace{\ln p_{\rm sp}\bigl(g(u)\bigr)}_{\text{spatial priors}}
   + \underbrace{\sum_k \ln|g_k'(u_k)|}_{\text{Jacobian}} + \text{const},

and returns it together with the bijection and its inverse. On top of this,
three optional changes of variables can be applied for sampling (GMRF
whitening, the per-pixel block stretch and the re-centring on a reference
point); all three are linear or affine with constant Jacobian, so they leave
equation :eq:`logpost-u` unchanged up to a constant (:doc:`preconditioning`).
