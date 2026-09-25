Reparameterizations and numerical precision
===========================================

*Where we are:* :doc:`NUTS <sampling>` works, but how quickly it works
depends on the shape of the posterior it is asked to explore. This
chapter covers the three optional coordinate transforms that reshape
that geometry — GMRF whitening, the per-pixel block stretch, and
reference centering — and the floating-point considerations that
centering addresses. None of them changes the posterior; all of them
change how efficiently, and at what numerical precision, it can be
explored.

The problem
-----------

A typical fit has ~9 stellar-population parameters per pixel times
thousands of pixels. Two features of this posterior make it awkward for
a sampler:

1. *Scales differ enormously.* A bright central pixel pins its
   ``logmass`` down to ~0.01 dex, while an outskirt pixel's ``dust2``
   is essentially unconstrained across its prior range. The
   :term:`mass matrix` (:doc:`sampling`) handles this per-direction
   scaling.

2. *Parameters are correlated*, in two distinct patterns:

   * across pixels, because the :doc:`GMRF prior <priors>` couples
     every pixel to its neighbours, making the prior covariance one
     large banded structure spanning thousands of dimensions;
   * within pixels, because the SED degeneracies
     (mass–age–dust–metallicity) couple each pixel's parameters to each
     other.

   Either pattern turns the posterior into long slanted ridges that a
   diagonal mass matrix cannot straighten, while a dense one is out of
   reach (an :math:`n \times n` matrix at :math:`n \sim 10^4` runs to
   gigabytes).

The remedy is *reparameterization*: change coordinates so that the
ridges become approximately round, sample there, and transform back
when reporting results. A change of variables with a constant Jacobian
leaves the posterior over the physical parameters exactly as it was —
only the sampler's path through the space changes. The returned
``result["samples"]`` are always in physical units; the transforms are
composed and inverted internally.

Whitening the GMRF (across pixels)
----------------------------------

The GMRF prior has a convenient structure: its precision matrix is
:math:`\lambda L`, where :math:`L` is the Laplacian of the 4-connected
pixel grid with free (Neumann) boundaries, and that operator is
diagonalized exactly by the 2D discrete cosine transform (the same
transform JPEG compression uses). So instead of sampling the map
:math:`x` directly, we can sample a variable :math:`z` chosen so that
the prior on :math:`z` is a unit isotropic Gaussian:

1. apply a 2D DCT to the map, moving to spatial-frequency coordinates,
   where the prior is a product of independent Gaussians (one per
   frequency);
2. rescale each frequency by its known prior standard deviation;
3. transform back with the inverse DCT.

After this change of variables the GMRF prior no longer shapes the
sampling geometry — its correlation structure has been absorbed into
the coordinates — and only the data shapes the posterior in :math:`z`.
The cost is two FFT-sized transforms per likelihood call, with no large
matrices anywhere. In the statistics literature this is a *non-centered
parameterization* (Papaspiliopoulos et al. 2007); here it is enabled
per parameter with ``whiten_gmrf={"logmass": 500.0, ...}``.

.. dropdown:: The math — DCT diagonalization of the GMRF

   The Neumann Laplacian on an :math:`n_y \times n_x` grid has
   eigenvalues

   .. math::

      \mu_{k_y, k_x} \;=\; 4\sin^2\!\frac{\pi k_y}{2 n_y}
      \;+\; 4\sin^2\!\frac{\pi k_x}{2 n_x},
      \qquad k_\bullet = 0, \dots, n_\bullet - 1,

   with the orthonormal 2D DCT-II basis :math:`C` as eigenvectors
   (:math:`L = C^{\mathsf T} \mathrm{diag}(\mu)\, C`). The whitening
   inverse map (sampler to physical, applied at every leapfrog step) is

   .. math::

      x \;=\; C^{\mathsf T}\!\left[ s \odot C z \right],
      \qquad
      s_{k} =
      \begin{cases}
        (\lambda \mu_k)^{-1/2} & \mu_k > 0 \\
        \sqrt{v_0}             & \mu_k = 0 ,
      \end{cases}

   i.e. :math:`x = (\lambda L)^{-1/2} z`, with the zero mode — the
   spatial mean, which the improper GMRF does not constrain — assigned
   a finite variance :math:`v_0` (``zero_mode_var``, default 1) so that
   the transform is invertible. The real constraint on the mean comes
   from the data and the parameter bounds. Multi-component parameters
   are whitened independently per component (the DCT broadcasts over
   the component axis). Both directions are linear with constant
   Jacobian, so no Jacobian term enters the posterior.

Two finer points:

* *Matching λ.* The whitening λ should equal the ``GMRFPrior``
  smoothing for that parameter — that is what makes the decorrelation
  exact. It is a statement about geometry rather than correctness,
  though: the actual prior is still evaluated on the physical map after
  un-whitening, so a mismatched λ (or any choice of ``zero_mode_var``)
  affects sampling efficiency but never the posterior itself.
* *Bounded parameters.* If the parameter has a bounded prior, a sigmoid
  :term:`bijection` sits between the sampling coordinate and the
  physical map, and the decorrelation is only approximate (a warning is
  emitted). The results are still unbiased; the geometric benefit is
  simply reduced. With unbounded priors the decorrelation is exact.

Per-pixel blocks (within pixels)
--------------------------------

The useful structural fact here: through the data, pixel A's parameters
and pixel B's parameters are independent — pixel A's flux depends only
on pixel A's SED. (The PSF mixes *fluxes*, not parameters: after
convolution, each observed pixel is a fixed linear combination of
model-pixel fluxes.) Cross-pixel coupling comes only from the prior,
which whitening already handles. The data curvature is therefore
block-diagonal, with one small :math:`k \times k` block per pixel
(:math:`k` being the number of spatial parameter components per pixel,
e.g. 9) — storable in megabytes rather than gigabytes.

Each block is estimated at the MAP (:doc:`sampling` describes the
estimators; in practice use
:py:func:`~prospect.fitting.jax_sampling.estimate_gn_block_diag_imm_fast`),
Cholesky-factored as :math:`H_p = L_p L_p^{\mathsf T}`, and applied as
a per-pixel linear stretch of the sampling coordinates,

.. math::

   u_p \;=\; L_p^{-\mathsf T} w_p ,

so that in :math:`w`-coordinates each pixel's data curvature is close
to the identity. This enters
:py:func:`~prospect.fitting.jax_sampling.run_jax_nuts` as
``mass_chol``. Note that it is a reparameterization, not an
``initial_inverse_mass_matrix`` (that argument accepts diagonals only).
When ``mass_chol`` is supplied on its own, the sampler's IMM defaults
to the identity with step-size-only adaptation; adding
``adapt_imm_with_mass_chol=True`` lets window adaptation learn a
residual diagonal on top.

The two stretches compose cleanly because of how they are oriented.
Picture the spatial parameters as an array of shape ``(n_pix, k)``:
whitening acts along the pixel axis (within one parameter, across the
map), while the block stretch acts along the parameter axis (within one
pixel). They operate on perpendicular axes and commute — exactly so for
single-component parameters. What neither captures, cross-pixel
cross-parameter correlations, is small in this setting and is left to
the sampler.

Reference centering
-------------------

The third transform is a translation: sample the offset from a
reference point :math:`u_{\rm ref}` (the MAP), composed outermost with
the two stretches,

.. math::

   u \;=\; u_{\rm ref} + W\!\left(L^{-\mathsf T} s\right).

A shift has unit Jacobian and changes no curvature, so it cannot help
or hurt the geometry. It exists for floating-point reasons, and it is
on by default (``center_at_init=True``; the reference is the model's
current ``theta``, which is why the MAP is placed there first — see
:doc:`workflow`).

Alongside the shift, the data term is evaluated in *delta-chi-squared*
form against the reference predictions:

.. math::

   \ln p_{\rm data} \;=\; -\tfrac12\left(\chi^2 - \chi^2_{\rm ref}\right)
   \;=\; -\sum_i \left(a^{\rm ref}_i + \tfrac12 w_i \delta_i\right)\delta_i ,

with :math:`\delta = \hat f - \hat f^{\rm ref}` and the precomputed
linear coefficient :math:`a^{\rm ref} = w\,(\hat f^{\rm ref} - f)`.
The identity is exact, but each summand is now of order one instead of
the raw :math:`\chi^2` total of :math:`10^4`–:math:`10^6`. The constant
pieces (the reference chi-squared, Jacobian, and spatial prior values)
are dropped from the returned log posterior and reported separately as
``result["lnp_offset"]``.

Why float32 needs this
~~~~~~~~~~~~~~~~~~~~~~

Float32 carries about seven significant digits. There are two places
where that budget used to be exceeded, and one irreducible floor:

1. *TF32 matmuls.* On Ampere and newer GPUs, JAX silently routes
   float32 matrix multiplications through TF32 tensor cores, which keep
   only a 10-bit mantissa (~:math:`10^{-3}` relative error). For a
   pixel at SNR of a few hundred, that is an
   :math:`\mathcal{O}(1)\sigma` error in the *prediction*: the
   likelihood becomes effectively stochastic, the NUTS energy check
   sees phantom errors, and the step size collapses — the historical
   "float32 never works" symptom. The emulator, the filter projection,
   and the rebinning matmuls therefore force full-precision float32
   (``Precision.HIGHEST``) explicitly; these matmuls are small, so the
   cost is negligible.

2. *Large numbers absorbing small increments.* Without centering, a
   leapfrog position component can sit at :math:`\mathcal{O}(10^3)`
   (think of :math:`L^{\mathsf T} u` for a mass-like parameter), where
   the float32 spacing between representable numbers is
   ~:math:`10^{-4}` — position updates quantize away. Similarly, a raw
   :math:`\chi^2 \sim 10^6` cannot resolve the order-one differences
   NUTS depends on. Centering addresses both at once: positions are of
   order the posterior width, and the data term is a sum of order-one
   pieces.

3. *The intrinsic floor.* What remains is the ~:math:`2 \times 10^{-6}`
   relative rounding of each predicted flux (from the ``exp`` of the
   log-spectrum), i.e. about :math:`2\times10^{-6} \times \mathrm{SNR}`
   per pixel in χ units. With per-pixel SNR capped at ~50–100 — which
   an ``error_floor`` of 0.01–0.02 does anyway, for physical reasons
   (see :doc:`forward_model`) — the accumulated energy noise stays well
   below one and float32 NUTS mixes fine. For genuine SNR in the
   thousands, float64 remains necessary.

To run in float64, enable x64 *before importing the model*:

.. code-block:: python

   import jax
   jax.config.update("jax_enable_x64", True)
   # ... then import prospect ...

Every dtype-sensitive array in the package goes through one shared
helper (``prospect.utils.jax_dtype.float_dtype``), which returns
float64 exactly when x64 is enabled. This explicit tagging is also what
prevents the opposite problem — a silently all-float64 graph doubling
GPU memory when you did not ask for it. The mass-matrix estimators
default to float32 internally even under x64
(``estimation_dtype="float32"``, via the ``use_float_dtype`` context
manager) to halve their memory footprint. Two deliberate float32 edges
remain even in x64 runs: the emulator's network weights are stored in
float32 (x64 buys float64 accumulation, not more accurate weights), and
the returned samples are converted to physical space at float32.

When reparameterizations can hurt
---------------------------------

* *Data-dominated maps.* Whitening matches the geometry to the prior,
  so where the data overwhelms the prior (bright central pixels) the
  whitened geometry is somewhat misaligned — the samples remain
  correct, exploration is just slower there. The block stretch, built
  from the data curvature, covers exactly that regime; the two are
  complementary, which is why the combination works well.
* *A poorly converged MAP.* Blocks estimated away from the mode are
  unreliable; a negative :math:`\lambda_{\min}` from
  :py:func:`~prospect.fitting.jax_sampling.assess_inverse_mass_matrix`
  is the telltale sign. Optimize longer before estimating.
* *Over-smoothing is a modelling issue, not a sampling one.* Whitening
  faithfully implements whatever λ you chose; if the prior is too
  tight, the maps come out too smooth no matter how well the sampler
  mixes. See the guidance on choosing λ in :doc:`priors`.

.. admonition:: For the paper
   :class: tip

   * A one-sentence summary: "We sample in a transformed space
     combining a non-centered (DCT-whitened) parameterization of the
     GMRF prior, an exact per-pixel Cholesky preconditioner from the
     Gauss–Newton data Hessian at the MAP, and an affine recentering on
     the MAP with the likelihood evaluated in delta-chi-squared form;
     the transforms have constant Jacobians and leave the posterior
     invariant."
   * References: Papaspiliopoulos, Roberts & Sköld (2007, Statist. Sci.
     22, 59) for non-centered parameterizations; Rue & Held (2005) for
     the GMRF/DCT structure; Hutchinson (1989, Commun. Stat. Simul. 18,
     1059) if the stochastic estimators are used.
   * The float32 discussion is worth a paragraph in the paper: state
     that full-precision float32 matmuls (TF32 disabled), MAP-centering
     with delta-chi² evaluation, and an SNR cap from the emulator error
     floor together keep the leapfrog energy error well below unity,
     enabling single-precision GPU sampling, with float64 as the
     fallback whenever tree-depth saturation persists.
   * The composition :math:`u = u_{\rm ref} + W(L^{-\mathsf T}s)` and
     the whitening eigenvalue formula are the equations to quote if
     detail is requested.
