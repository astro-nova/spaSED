Posterior geometry and preconditioning
======================================

How quickly NUTS explores a posterior depends on the posterior's shape. This
page describes the shape of the spaSED posterior, the tools that reshape
it for the sampler (diagonal and block mass matrices, the per-pixel Cholesky
reparameterisation, and the whitening of the GMRF prior), how the mass
matrices are estimated, and the diagnostic that measures how well the result
is conditioned. None of these tools change the posterior; they change the
coordinates in which it is explored.

Why the geometry matters
------------------------

Hamiltonian Monte Carlo simulates a particle moving on the surface
:math:`-\ln p`, with a kinetic energy :math:`\tfrac12 v^{\mathsf T} M^{-1} v`
defined by a mass matrix :math:`M`, using leapfrog steps of size
:math:`\epsilon`. For a Gaussian posterior with Hessian :math:`H`, the
dynamics in the metric :math:`M` are governed by the eigenvalues of
:math:`M^{-1/2} H M^{-1/2}`. The step size must be small enough for the
stiffest direction, :math:`\epsilon \lesssim \lambda_{\max}^{-1/2}`, while a
useful trajectory has to travel across the widest direction, of length
:math:`\sim \lambda_{\min}^{-1/2}`. A trajectory therefore needs about

.. math::

   n_{\rm steps} \sim \frac{\pi}{2}\sqrt{\kappa}, \qquad
   \kappa = \frac{\lambda_{\max}}{\lambda_{\min}} ,

leapfrog steps, and NUTS's tree depth is about :math:`\log_2 n_{\rm steps}`.
With :math:`M = H` the preconditioned Hessian is the identity and one step size
suits every direction. A good mass matrix is therefore an approximation of the
posterior's Hessian (or its inverse covariance), and the quality of that
approximation sets the cost of every sample.

The posterior of a resolved SED fit is poorly conditioned without help, for
three reasons:

* **Scales differ by orders of magnitude.** The mass of a bright central pixel
  is constrained to a few hundredths of a dex, while the dust of a faint outer
  pixel ranges over its whole prior.
* **Parameters within a pixel are correlated.** The classic SED degeneracies
  (mass with age, age with dust and metallicity) make each pixel's posterior a
  set of long, slanted ridges.
* **Pixels are correlated with each other**, through the GMRF prior (which
  couples every pixel to its neighbours and, through them, to the whole map)
  and through the PSF (which mixes the fluxes of neighbouring model pixels in
  every observed pixel).

A diagonal mass matrix handles the first but none of the correlations. A dense
mass matrix would handle all three but has :math:`n_{\rm dim}^2` entries, which
at :math:`n_{\rm dim} \sim 7\times10^4` is 20 GB in single precision, and
cannot be estimated from a warmup of a few hundred samples. The approach taken
here is to capture each kind of structure with a transform that matches it: a
per-pixel block for the correlations within pixels, and the whitening of the
GMRF for the prior-induced correlations between pixels.

The structure of the Hessian
----------------------------

At the MAP, the Hessian of the negative log-posterior in the unconstrained
coordinates :math:`u` is a sum of four terms,

.. math::

   H = H_{\rm data} + H_{\rm param} + H_{\rm GMRF} + H_{\rm Jac} .

The parameter-prior and Jacobian terms are diagonal, since both are separable.
The GMRF term is :math:`\lambda L` (chain-ruled through the bijection), which
couples neighbouring pixels of the same parameter. The data term follows the
structure of the forward model (:doc:`/technical/observations/forward_model`): the predictions are
:math:`\hat d = \mathcal{A}\,m(u)`, where the photometry :math:`m` of each model
pixel depends only on that pixel's parameters and :math:`\mathcal{A}` (the PSF
convolution and resampling) is linear and fixed. Its Gauss–Newton
approximation is

.. math::

   H_{\rm data} \approx J^{\mathsf T}\Sigma^{-1}J
   = G^{\mathsf T}\,\bigl(\mathcal{A}^{\mathsf T}\Sigma^{-1}\mathcal{A}\bigr)\,G ,
   \qquad G = \frac{\partial m}{\partial u}\ \text{(block-diagonal)} ,

which drops the terms proportional to the residuals and the second derivatives
of the model; those are small near a good fit, and the approximation is
positive semi-definite by construction. Its diagonal blocks, one
:math:`k\times k` block per pixel for the :math:`k` spatial parameter values of
that pixel, contain the correlations within pixels. Its off-diagonal blocks,
between pixels closer than the PSF width, are non-zero because the PSF mixes
the fluxes of neighbouring model pixels. The per-pixel preconditioner below
keeps the diagonal blocks; the cross-pixel data coupling is left to the
sampler.

Storing the diagonal blocks takes :math:`n_{\rm pix}k^2` numbers, a few
megabytes even for :math:`10^4` pixels, compared with gigabytes for a dense
matrix.

Estimating a diagonal mass matrix
---------------------------------

:py:func:`~spased.fitting.jax_sampling.estimate_diag_inverse_mass_matrix`
estimates the diagonal of :math:`H` at the MAP with Hutchinson's estimator
(Hutchinson 1989): for random vectors :math:`v` with independent :math:`\pm1`
entries,

.. math::

   \mathbb{E}\bigl[v \odot Hv\bigr] = \operatorname{diag}(H) ,

and each :math:`Hv` is one Hessian–vector product, computed exactly by
forward-over-reverse differentiation at about twice the cost of a gradient.
The inverse mass matrix is :math:`1/\operatorname{diag}(H)`, with entries below
a floor (by default :math:`10^{-3}` of the median positive entry) raised to
the floor, which catches negative estimates from sampling noise and caps the
dynamic range. With whitening active, the estimate is made in the whitened
coordinates. The estimator's variance grows with the size of the off-diagonal
entries of each row, which are large exactly where parameters are correlated.
The result can be passed to the sampler as ``initial_inverse_mass_matrix``,
which then adapts only the step size.

Estimating per-pixel blocks
---------------------------

Three estimators return the per-pixel blocks, as Cholesky factors
:math:`L_p` with :math:`L_pL_p^{\mathsf T} = H_p` (``mass_chol``) and as the
inverse blocks :math:`H_p^{-1}`.

Hutchinson blocks
~~~~~~~~~~~~~~~~~

:py:func:`~spased.fitting.jax_sampling.estimate_block_diag_inverse_mass_matrix`
extends Hutchinson's identity to blocks. With a random :math:`\pm1` vector
:math:`v`, and :math:`v_p` its entries for pixel :math:`p`,

.. math::

   \mathbb{E}\bigl[(Hv)_p\,v_p^{\mathsf T}\bigr] = \sum_q H_{pq}\,\mathbb{E}[v_q v_p^{\mathsf T}] = H_{pp} ,

so every block is estimated from the same Hessian–vector products, which are
symmetrised and averaged. It works in the bare unconstrained coordinates,
includes only parameters with one value per pixel, and needs many samples for
a stable result: individual blocks can come out indefinite from noise alone,
and are then regularised with a relative jitter or replaced by their diagonal.
It is kept for comparison; the Gauss–Newton estimators below are exact and
cheaper.

Exact Gauss–Newton blocks
~~~~~~~~~~~~~~~~~~~~~~~~~

:py:func:`~spased.fitting.jax_sampling.estimate_gn_block_diag_imm` computes
the Gauss–Newton data blocks deterministically. For each pixel :math:`p` and
each of its :math:`k` parameter values, a Jacobian–vector product along the
corresponding unit vector gives a column of :math:`J_p = \partial(\hat d/\sigma)/
\partial u_p`, and the block is :math:`J_p^{\mathsf T}J_p`. All spatial
parameters are included, multi-component ones such as ``logsfr_ratios`` too,
so :math:`k` is the full number of spatial values per pixel (9 in the typical
set-up). The bijection is composed into the predictions, so the blocks are in
the sampler's unconstrained coordinates. The cost is :math:`n_{\rm pix}\,k`
full forward-mode passes; pixels are processed in parallel batches of
``batch_size``, and ``low_memory`` makes the :math:`k` passes of a pixel
sequential, so that ``batch_size`` directly sets the number of passes held in
memory. This estimator is the reference implementation.

Fast exact Gauss–Newton blocks
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:py:func:`~spased.fitting.jax_sampling.estimate_gn_block_diag_imm_fast`
computes the same blocks at a small fraction of the cost by using the two
structural properties of the forward model. Write :math:`\mathcal{A}_b` for the
linear map of band :math:`b` and :math:`g_{p,b} = \partial m_{pb}/\partial u_p`
for the gradient of pixel :math:`p`'s photometry in band :math:`b` with respect
to its own parameters. Then the diagonal block of the Gauss–Newton Hessian is

.. math::

   H_p = \sum_b \sum_{j} \frac{1}{\sigma_{bj}^2}
         \left(\frac{\partial \hat d_{bj}}{\partial u_p}\right)
         \left(\frac{\partial \hat d_{bj}}{\partial u_p}\right)^{\mathsf T}
       = \sum_b w_{p,b}\; g_{p,b}\,g_{p,b}^{\mathsf T},
   \qquad
   w_{p,b} = \sum_j \frac{\text{mask}_{bj}}{\sigma_{bj}^2}\,
             \bigl[\mathcal{A}_b\,e_p\bigr]_j^2 ,

because :math:`\partial\hat d_{bj}/\partial u_p = [\mathcal{A}_b]_{jp}\,g_{p,b}`.
The factorisation is exact. Its two ingredients are cheap:

* :math:`g_{p,b}` for all pixels comes from :math:`N_b` reverse-mode passes.
  Since pixel :math:`p`'s photometry depends only on :math:`u_p`, the gradient
  of the summed photometry :math:`\sum_p m_{pb}` with respect to :math:`u_p` is
  exactly :math:`g_{p,b}`, so one vector–Jacobian product per band gives the
  gradients of all pixels at once. The forward pass is shared and the
  :math:`N_b` products run sequentially, so the backward intermediates of only
  one band are in memory at a time.
* :math:`w_{p,b}`, the noise-weighted squared response of the observation to a
  unit of flux in model pixel :math:`p`, does not depend on the parameters. It
  is computed once by passing unit images through the convolution and
  resampling of each band, in chunks of ``w_chunk`` pixels.

The cost is therefore :math:`N_b` (about 10) backward passes instead of
:math:`n_{\rm pix}\,k` (tens of thousands) forward passes, a saving of two to
three orders of magnitude in time and memory. The output is a drop-in
replacement for the reference estimator, and the two can be compared on a
small grid (``np.allclose(chol_fast, chol_slow, rtol=1e-3)``).

Prior and Jacobian contributions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The Gauss–Newton blocks cover the data. The other terms of the Hessian are
added to their diagonals, each switchable:

* **Parameter priors** (with ``add_prior_diag``): the exact diagonal of the
  Hessian of :math:`-\ln p_k(g_k(u_k))`, including the chain rule through the
  bijection. Since every supported prior and bijection is separable, the
  Hessian is diagonal and one Hessian–vector product with a vector of ones
  gives all of it.
* **The GMRF** (``add_gmrf_diag``): the diagonal of :math:`\lambda L` is
  :math:`\lambda\,n_{\rm nb}(p)`, where :math:`n_{\rm nb}` is the number of
  neighbours of pixel :math:`p` (4 inside the grid, fewer at its edges), and in
  :math:`u` it becomes :math:`\lambda\,n_{\rm nb}(p)\,g'(u_p)^2`, in the same
  Gauss–Newton spirit. Several GMRF priors on the same parameter add.
* **The bijection's Jacobian** (``add_bijection_diag``): the second derivative
  of :math:`-\ln|g'(u)|`, which is :math:`2\sigma(u)(1-\sigma(u))` for the
  sigmoid and zero for the exponential and identity maps.

These terms matter most for faint pixels, whose data curvature is small: they
give the block a curvature floor from the prior, so that a parameter the data
cannot constrain does not produce a nearly singular block. When a parameter is
whitened, the GMRF is already absorbed by the whitening and its term must be
left out (``add_gmrf_diag=False``), or the prior would be counted twice; the
parameter-prior and Jacobian terms act outside the whitening and stay.

Factorisation
~~~~~~~~~~~~~

Each block is symmetrised and factorised by Cholesky, with a relative jitter
added to its diagonal (by default :math:`10^{-6}` of the largest diagonal
entry for the Gauss–Newton blocks). If the factorisation fails, the jitter is
increased tenfold, up to six times, and a block that still fails is replaced
by the square root of its diagonal. ``n_jittered`` counts the blocks that
needed more than the initial jitter, and should be close to zero; a large value
means many blocks are nearly singular, usually because some parameter is
constrained by neither the data nor the prior. The estimators build their
Hessian products in single precision by default (``estimation_dtype``), even
when sampling in double precision, since a preconditioner does not need more.

Using the blocks: the Cholesky reparameterisation
-------------------------------------------------

BlackJAX's NUTS accepts a diagonal or a dense inverse mass matrix, but not a
block-diagonal one. The per-pixel blocks are therefore applied as a change of
variables instead. For each pixel, the sampler's coordinates :math:`w_p` are
related to the unconstrained ones by

.. math::

   u_p = L_p^{-\mathsf T} w_p ,

which is a triangular solve per pixel, vectorised over pixels. At the Gaussian
approximation the Hessian with respect to :math:`w_p` is
:math:`L_p^{-1} H_p L_p^{-\mathsf T} = I`, so HMC in :math:`w` with an identity
mass matrix is equivalent to HMC in :math:`u` with the block mass matrix
:math:`M_p = H_p`. The transform is linear with constant Jacobian, so it adds
nothing to the log-density. Its cost is :math:`\mathcal{O}(n_{\rm pix}k^2)` per
evaluation.

When ``mass_chol`` is given, the sampler's own inverse mass matrix is the
identity and warmup adapts only the step size (:doc:`sampling`), unless
``adapt_imm_with_mass_chol=True`` asks it to learn a diagonal on top, in the
transformed coordinates. The layout of the blocks follows the order of the
spatial parameters, with multi-component parameters contributing their
components in order; a ``mass_chol`` with only the single-component parameters
(as produced by the Hutchinson block estimator) is also accepted, and the
layout is recognised from its size.

Whitening the GMRF prior
------------------------

The GMRF prior couples each parameter across the whole map, and the per-pixel
blocks cannot represent that. Its structure, however, is known exactly. The
Laplacian of the grid with free boundaries is diagonalised by the orthonormal
two-dimensional discrete cosine transform (DCT-II), :math:`L =
C^{\mathsf T}\operatorname{diag}(\mu)\,C`, with eigenvalues

.. math::

   \mu_{k_y k_x} = 4\sin^2\!\frac{\pi k_y}{2 n_y} + 4\sin^2\!\frac{\pi k_x}{2 n_x},
   \qquad k_y = 0..n_y-1,\; k_x = 0..n_x-1 .

The GMRF prior :math:`\ln p(x) = -\tfrac{\lambda}{2}x^{\mathsf T}Lx` is
therefore a product of independent Gaussians in the DCT coefficients, with
variances :math:`1/(\lambda\mu_k)`. Sampling a whitened variable :math:`z` and
setting

.. math::

   x = C^{\mathsf T}\bigl[\,s \odot C z\,\bigr],
   \qquad
   s_k = \begin{cases} (\lambda\mu_k)^{-1/2} & \mu_k > 0,\\ \sqrt{v_0} & \mu_k = 0,\end{cases}

turns the prior into :math:`-\tfrac12\|z\|^2` (apart from the zero mode): the
correlation the prior imposes is absorbed into the change of variables, and
only the data shape the posterior in :math:`z`. This is the non-centred
parameterisation of hierarchical models (Papaspiliopoulos, Roberts & Sköld
2007) applied to a GMRF (Rue & Held 2005). The constant map has
:math:`\mu = 0` and is not constrained by the improper prior; it is given a
finite variance :math:`v_0` (``zero_mode_var``, 1 by default) so that the
transform is invertible, and its actual constraint comes from the data and the
parameter priors. Both directions are two DCTs and an element-wise scaling,
:math:`\mathcal{O}(n_{\rm pix}\log n_{\rm pix})`, with no matrix stored.
Parameters with several values per pixel are whitened per component, the DCT
broadcasting over the component axis, which matches the GMRF's per-component
smoothing.

It was enabled per parameter with ``whiten_gmrf={name: λ}``; the option was
retired on 2026-10-16 (it made the geometry of the likelihood-dominated fits
worse; git history has it). Two points determined how well it worked:

* **The strength must match the prior.** The whitening :math:`\lambda` should
  equal the ``GMRFPrior`` strength of that parameter (the same dimensionless
  value; both are converted to :math:`\lambda/s^2` with the same prior scale
  :math:`s`); that is what makes the decorrelation exact. The prior is still evaluated on the un-whitened map, so
  a mismatch (or any choice of :math:`v_0`) affects only the efficiency, never
  the posterior.
* **Whitening acts on the unconstrained coordinate.** The whitened slice
  replaces the parameter's :math:`u`, and the GMRF acts on :math:`\theta =
  g(u)`. For an unbounded prior :math:`g` is the identity and the
  decorrelation is exact; for a bounded one, the sigmoid between :math:`u` and
  :math:`\theta` makes it approximate, and a warning is emitted. The change of
  variables is still exact and the posterior unbiased.

Whitening matches the geometry to the prior. Where the data dominate (bright
central pixels), the prior contributes little curvature and the whitened
coordinates fit the posterior less well; this is where the data-based blocks
help, and the two are complementary.

Composing the transforms
------------------------

With all options active, the sampler's coordinates :math:`s` are mapped to the
bare unconstrained coordinates by

.. math::

   u = u_{\rm ref} + \mathcal{W}\bigl(\mathcal{B}\,s\bigr),

where :math:`\mathcal{B}` is the per-pixel stretch :math:`L_p^{-\mathsf T}`, applied
first, :math:`\mathcal{W}` the whitening of the listed parameters, and
:math:`u_{\rm ref}` the re-centring on the MAP (:doc:`/technical/precision`), applied
outermost. Every step is linear or a translation, with a constant Jacobian,
so the log-density needs no correction. The functions returned alongside the
log-posterior map between physical parameters, bare coordinates and sampler
coordinates (``constrain``, ``unconstrain``, ``u_to_z`` and ``z_to_u``), which is
how a MAP found in bare coordinates becomes the sampler's starting point, and
how samples are returned in physical units.

The two stretches act along different axes of the spatial parameters, viewed
as an array of shape :math:`(n_{\rm pix}, k)`: the whitening along the pixel
axis within one parameter, the block stretch along the parameter axis within
one pixel. They commute only if the blocks are the same in every pixel, which
they are not; the code applies the block stretch first and then the
whitening, and the blocks are estimated in the bare coordinates. The
composition is thus an approximation of the ideal preconditioner rather than
an exact one, which affects only efficiency. What neither transform captures,
the cross-pixel coupling of the data through the PSF and the cross-pixel,
cross-parameter correlations, is left to the sampler (and, optionally, to a
diagonal adapted on top).

Measuring the conditioning
--------------------------

:py:func:`~spased.fitting.jax_sampling.assess_inverse_mass_matrix` measures
how well a choice of preconditioner works, before a long run. It builds the
log-posterior with the same reparameterisations as the sampler, maps the MAP
into those coordinates, and studies the preconditioned Hessian

.. math::

   A = M^{-1/2} H M^{-1/2} = \sqrt{m} \odot H \odot \sqrt{m},

where :math:`m` is the diagonal inverse mass matrix to be used (the identity
with ``mass_chol``), using exact Hessian–vector products:

* the diagonal of :math:`A` by Hutchinson's estimator, which should be close to
  one for a well-scaled diagonal;
* :math:`\lambda_{\max}(A)` by power iteration, and :math:`\lambda_{\min}(A)` by
  power iteration on the shifted operator :math:`1.05\,\lambda_{\max} I - A`;
* the condition number :math:`\kappa = \lambda_{\max}/\lambda_{\min}` and the
  implied tree depth :math:`\lceil \log_2(\tfrac{\pi}{2}\sqrt{\kappa}) \rceil`.

It prints an interpretation. A condition number below about 100 (an implied
depth of 5 or less) means NUTS should mix. A diagonal close to one with a large
condition number means the remaining ill-conditioning is off-diagonal: within
pixels without ``mass_chol``, or across pixels with it (where whitening
helps). A diagonal far below one with ``mass_chol`` and whitening usually means
the GMRF was counted twice. A negative :math:`\lambda_{\min}` means the point
is not a mode, and the MAP needs more optimisation. The gradient-ratio
"condition" printed by
:py:func:`~spased.fitting.diagnostics.diagnose_posterior` is only a
pre-preconditioning warning sign; this is the measurement of the geometry the
sampler actually sees.

Limitations
-----------

All of these tools approximate the posterior by a Gaussian at its mode. They
work well when the posterior is close to Gaussian over its bulk, and less well
for parameters that pile up against a bound, for strongly non-Gaussian
degeneracies, and in very high dimensions where the curvature in the typical
set differs from the curvature at the mode. The cross-pixel data coupling
through the PSF is not captured, which matters most when the PSF is broad
compared with the model pixels, as for the coarser bands of a
multi-resolution fit. ``adapt_imm_with_mass_chol`` and a longer warmup mop up
some of what remains.
