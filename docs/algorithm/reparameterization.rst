Reparameterization for HMC
==========================

This page explains *why* the JAX sampler offers two optional coordinate
transforms — **GMRF whitening** and a **per-pixel block-diagonal
mass-matrix stretch** — and how to think about what they do. The
explanations here are deliberately untechnical; precise statements live
in :doc:`sampling` and :doc:`priors`.

The Problem in Plain Language
-----------------------------

A typical Prospector 2D fit has ~6 stellar-population parameters per
pixel times ~10 000 pixels = **60 000 free parameters**. We hand this
to NUTS, a Hamiltonian Monte Carlo (HMC) sampler. It treats sampling
literally as a physics problem: roll a ball around the surface
:math:`-\ln p(\theta \mid d)` with random initial velocity, write down
where it ends up, repeat. The "balls" are the samples we want.

Two things make this hard:

1. **Different parameters live on wildly different scales.** Stellar
   mass varies over factors of millions; dust over factors of a few.
   Without telling the sampler this, it picks one step size that's too
   small for some directions and too large for others.

2. **Parameters are correlated.** Neighboring pixels are not
   independent — galaxies are smooth, so pixel (5, 5)'s
   ``logmass`` partly constrains pixel (5, 6)'s. Within a pixel,
   ``logmass`` and the dust / age / metallicity parameters are
   degenerate because a single SED can be reproduced by many parameter
   combinations. From the sampler's point of view, both kinds of
   correlation look like long, slanted ridges in the posterior
   landscape, which it has to follow carefully.

The Mass Matrix and Why It's Limited
------------------------------------

HMC has a knob for problem (1) called the **mass matrix**. Just as a
heavy bowling ball rolls more slowly than a light marble, the mass
matrix tells the sampler how heavy the rolling ball is in each
direction. Make it heavy in directions where the posterior is narrow,
light where it's wide, and the ball moves at a comfortable pace
everywhere.

* A **diagonal** mass matrix has one knob per parameter (cheap to store,
  cheap to use). NUTS adapts it during warmup.
* A **full** mass matrix can also handle slanted (correlated)
  directions, but for 60 000 parameters it's a 60 000 × 60 000 matrix —
  about **14 GB at single precision**, more than fits on most GPUs.

So the diagonal mass matrix handles per-parameter scaling, but it
cannot fix slanted ridges between *different* parameters. We need
another tool.

The Trick: Change Coordinates
-----------------------------

Suppose your posterior contours look like long, slanted ellipses. Two
options:

(A) Sample directly. NUTS spends much of its trajectory walking along
    the long axis of the ellipse, taking many small steps to get
    anywhere.

(B) **Stretch the axes** so the ellipses become circles, sample easily
    in those new coordinates, then stretch back when reporting results.

Option (B) is *reparameterization*. It is just a change of variables —
the answer (the posterior over physical parameters) is identical to
what you'd get from option (A). What changes is the path the sampler
takes through space.

Prospector 2D's JAX backend offers two stretches that combine to remove
the two dominant correlation patterns.

Stretch 1: GMRF Whitening (Across Pixels)
-----------------------------------------

The :py:class:`~prospect.models.spatial_priors.GMRFPrior` says "the
``logmass`` of neighbouring pixels should be similar". Mathematically
it puts a Gaussian penalty on the differences between adjacent pixels.
Because all pixels are coupled to all their neighbours, the prior
covariance is a giant slanted shape spanning thousands of dimensions
(one dimension per pixel). A diagonal mass matrix has no hope of
matching this shape.

But the prior has a **known mathematical form** (the Laplacian of the
4-connected pixel grid), and there is a classical trick for matrices
of this form: the **2-D Discrete Cosine Transform** (DCT) diagonalises
them. This is the same DCT that JPEG uses to compress images.

The procedure:

1. Take the spatial map of ``logmass``, apply a 2-D DCT — this rotates
   the parameter space into spatial-frequency coordinates. In these
   new coordinates the prior is a *product of independent Gaussians*,
   one per spatial frequency.
2. Rescale each frequency so the prior on each becomes a unit Gaussian
   :math:`\mathcal{N}(0, 1)`.
3. Inverse-DCT back. We now have a coordinate :math:`z` such that, when
   we substitute :math:`\theta(z)` into the GMRF prior, the prior
   contribution is just :math:`-\tfrac{1}{2}\,\|z\|^2`.

In other words, **the GMRF prior is no longer fighting the sampler** —
it's been absorbed into the change of variables. Only the data is left
to shape the posterior in :math:`z`-space. The whole transform costs
:math:`\mathcal{O}(n \log n)` per likelihood call (DCT is fast) and
needs no large matrix.

The constant offset (the spatial average of the field) is special: it
has eigenvalue zero in the Laplacian, meaning the GMRF prior doesn't
penalise it at all. We give it a finite-but-wide variance
``zero_mode_var`` to keep the transform well-defined; the actual
constraint on the average comes from the bijection's bounds (e.g.
``logmass ∈ [5, 12]``).

Stretch 2: Per-Pixel Block-Diagonal Mass Matrix (Within Pixels)
---------------------------------------------------------------

Within a single pixel, the SED likelihood couples the
~6 stellar-population parameters: mass and age are degenerate, dust and
metallicity correlate, etc. This shows up as a slanted 6-dimensional
shape *per pixel*.

The crucial observation: parameters at pixel A and pixel B are coupled
to each other only through the **prior** (the GMRF, mostly). Through
the **data**, they are independent — pixel A's image only sees pixel
A's parameters. So the data-driven part of the curvature is
**block-diagonal**: nonzero only inside each pixel's 6 × 6 block.

That makes the storage cost manageable. Per-pixel blocks of 6 × 6 for
:math:`n_{\text{pix}} \approx 10^4` is about :math:`10^4 \times 36
= 360{,}000` numbers — **~1 MB**, not 14 GB.

We estimate each pixel's 6 × 6 block from the Hessian of the
log-posterior at the maximum, using *Hutchinson's trick*: averaging
random ±1 vectors weighted by Hessian-vector products gives an
unbiased estimate of the diagonal blocks of the Hessian. Cholesky-
factor each block, and use the factor to stretch the per-pixel
parameter vector so the data curvature looks isotropic.

Shift 3: Reference Centering (Numerical, Not Geometric)
--------------------------------------------------------

The third transform is an affine shift, not a stretch: with
``u_ref`` (the MAP in bare unconstrained coordinates; enabled by
``center_at_init=True`` in ``run_jax_nuts``), the sampler's variable is
the *offset* from the reference,

.. math::

   u = u_{\rm ref} + W\,(L^{-T} s),

where :math:`W` is the whitening and :math:`L^{-T}` the block stretch.
A translation has unit Jacobian and changes no curvature, so it cannot
help or hurt the *geometry* — it exists purely for **float32**:

* leapfrog positions stay O(posterior width) instead of inheriting the
  magnitude of :math:`L^T u_{\rm map}` (often 1e3–1e4), where float32
  increments quantize away;
* the data term is computed as a delta-chi2 against the reference
  predictions, and the constant prior/Jacobian values at the reference
  are subtracted, so the log-posterior NUTS differences is O(1)–O(100)
  rather than O(1e4).

See :ref:`sampling-precision` for the full float32 error budget.

Why Both Stretches Work Together
--------------------------------

Picture the spatial parameters as a matrix of shape
``(n_pix, n_param)``:

* Whitening operates **column-wise** (within one parameter, across all
  pixels — the spatial axis).
* The per-pixel block IMM operates **row-wise** (within one pixel,
  across all parameters — the parameter axis).

These are *perpendicular* axes of the parameter array, so the two
stretches don't interfere. Combined, they remove the two dominant
correlation patterns. The third (cross-pixel cross-parameter
correlations, e.g. mass at pixel A coupled to dust at pixel B) is
genuinely small in our setting; we leave it to NUTS's residual diagonal
adaptation.

What This Does *Not* Do
-----------------------

Reparameterization is a coordinate change. **The posterior is
unchanged.** Whether you whiten or not, the marginal posterior on each
physical parameter — e.g. ``logmass`` at pixel (5, 5) — is identical.
The data still has the same likelihood, the prior has the same
penalty, and the change of variables has constant Jacobian
determinants that drop out of MCMC.

What changes is the path the sampler takes. So if it converges
(decent effective sample size, few divergences), the *answers* are
correct either way. Reparameterization is purely about how fast the
sampler gets there.

When It Can Hurt
----------------

* **Data-dominated pixels.** Whitening assumes the prior shapes the
  posterior. If a pixel's data is much more informative than its
  prior (high SNR, central pixels of a bright galaxy), the prior
  contributes very little and whitening misaligns the geometry there.
  The samples are still correct draws, but the sampler may be slower
  in those directions. The fit isn't biased, just less efficient.

* **Poorly-estimated MAP.** The per-pixel blocks are estimated at the
  MAP point. If MAP optimisation hasn't really converged, the blocks
  are noisy and the stretch is suboptimal. Run the optimiser long
  enough first.

* **Block estimator noise.** With 64 Hutchinson samples and 6 × 6
  blocks, individual blocks can come out non-positive-definite from
  noise alone. The estimator falls back to a jittered diagonal in
  those cases — safe but suboptimal.

* **Wrong λ.** Setting the GMRF strength too high (over-smoothing)
  is a *modelling* problem, independent of whitening. Whitening will
  faithfully implement whatever prior you specified — if that prior
  is too tight, your maps will be too smooth regardless of how the
  sampler explores them.

How to Use Them
---------------

Both transforms are opt-in keyword arguments to
:py:func:`~prospect.fitting.jax_sampling.run_jax_nuts`:

.. code-block:: python

   from prospect.fitting.jax_sampling import (
       run_jax_optimize, estimate_block_diag_inverse_mass_matrix,
       run_jax_nuts,
   )

   # 1. MAP first.
   map_result, _ = run_jax_optimize(observations, model, sps,
                                    spatial_priors=spatial_priors)
   model.theta = map_result["theta_map"]

   # 2. Estimate per-pixel block-diagonal mass-matrix Cholesky at MAP.
   mass_chol, inv_blocks, info = estimate_block_diag_inverse_mass_matrix(
       observations, model, sps,
       u_map=map_result["u_map"],
       spatial_priors=spatial_priors,
       n_samples=64,
   )

   # 3. NUTS with both reparameterizations on.
   #    whiten_gmrf must match the smoothing strengths used in your
   #    GMRFPrior, and is restricted to single-component spatial
   #    parameters with an unbounded (identity) bijection.
   result, t = run_jax_nuts(
       observations, model, sps,
       spatial_priors=spatial_priors,
       whiten_gmrf={"logmass": 100.0},
       mass_chol=mass_chol,
       num_warmup=300, num_samples=1000,
   )

The returned ``result["samples"]`` is in physical parameter space, just
as before — the wrapper composes the inverse transforms automatically.

Restrictions
^^^^^^^^^^^^

* ``whiten_gmrf`` supports **both single-component (`N == 1`) and
  multi-component spatial parameters** (e.g. ``logsfr_ratios`` with
  6 SFH bins per pixel). Multi-component parameters are whitened
  independently per component along the two spatial axes — matching
  :class:`GMRFPrior`'s per-component independent smoothing — so the
  same DCT machinery applies, broadcast over the component axis.

* ``whiten_gmrf`` works **best with an unbounded (identity) bijection**
  — typical for ``Normal`` or ``StudentT`` priors with no finite
  bounds. For these the GMRF prior contribution in z-space is exactly
  isotropic. With a sigmoid-bounded prior (e.g. a flat
  ``Uniform(lo, hi)``) the change of variables is still exact and the
  inferred posterior is unbiased, but the prior contribution in z-space
  is only *approximately* isotropic because of the nonlinear sigmoid
  between :math:`u` and :math:`\theta`. A warning is emitted in this
  case. The sampler is still better off than without whitening; it
  just doesn't get the full benefit. Switching to an unbounded
  ``Normal`` or ``StudentT`` prior recovers exact decorrelation if you
  want it.

* The block-IMM transform is also restricted to ``N == 1`` spatial
  parameters; multi-component spatial parameters are passed through
  unchanged.
