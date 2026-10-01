Sampling with NUTS
==================

The posterior is sampled with the No-U-Turn Sampler (NUTS; Hoffman & Gelman
2014), as implemented in BlackJAX, by
:py:func:`~spased.fitting.jax_sampling.run_jax_nuts`. This page describes
the sampler's coordinates, the three ways warmup can adapt it, production
sampling, and the diagnostics it reports. The preconditioners it uses are in
:doc:`preconditioning`, and the numerical measures that make it work in single
precision in :doc:`/technical/precision`.

Why NUTS
--------

With :math:`10^4`–:math:`10^5` parameters, samplers that do not use gradients
are impractical: random-walk and ensemble methods need a number of
likelihood evaluations per independent sample that grows at least linearly
with the dimension, and nested sampling is designed for a few tens of
parameters. Hamiltonian Monte Carlo uses the gradient to make long, directed
moves, with a cost per independent sample that grows roughly as
:math:`n_{\rm dim}^{1/4}` for well-conditioned targets (Neal 2011; Beskos et al.
2013). NUTS removes HMC's trajectory-length parameter by extending each
trajectory, in a doubling scheme, until it starts to turn back on itself, up
to a maximum of :math:`2^{d}-1` leapfrog steps for a maximum tree depth
:math:`d`. The whole log-posterior is written in JAX, so its gradient is exact
and costs a small multiple of one evaluation. A single well-preconditioned
chain is the natural unit; several chains with different seeds are used to
check convergence.

The sampling coordinates
------------------------

NUTS runs on the log-posterior returned by
:py:meth:`~spased.models.jax_scene_model.JaxSceneModel.build_log_posterior_fn`
in the sampler's coordinates :math:`s`,

.. math::

   u = u_{\rm ref} + \mathcal{W}(\mathcal{B}\,s), \qquad \theta = g(u),

including the Jacobian of the bijection :math:`g` (:doc:`/technical/initialization/priors`)
and with the optional block stretch :math:`\mathcal{B}` and whitening
:math:`\mathcal{W}` (:doc:`preconditioning`). By default the coordinates are
centred on the model's current parameters, which should be the MAP
(``center_at_init=True``), so the chain starts at :math:`s = 0`. The reference
point and the constant dropped by the centring (``lnp_offset``) are stored in
the result.

Warmup
------

Warmup brings the chain from the MAP into the bulk of the posterior and tunes
the step size (and, in one mode, the mass matrix). Which adaptation runs
depends on the arguments.

**Window adaptation** (the default without a precomputed mass matrix). BlackJAX's
``window_adaptation`` follows Stan's scheme: a short initial phase that adapts
only the step size, a series of windows of doubling length in which the
(diagonal, or optionally dense) inverse mass matrix is re-estimated from the
sample variance of the window, and a final phase for the step size alone. The
step size is tuned by the dual-averaging scheme of Hoffman & Gelman (2014)
towards ``target_acceptance``. This needs a warmup long enough for the variance
estimates, and a dense mass matrix needs a warmup of several times the
dimension, which is impractical here.

**Step size only, with a fixed mass matrix.** When an inverse mass matrix is
supplied (``initial_inverse_mass_matrix``), or when ``mass_chol`` is given
without ``adapt_imm_with_mass_chol``, the mass matrix is held fixed (the
identity, in the ``mass_chol`` case) and only the step size is adapted. This
uses BlackJAX's dual-averaging adaptation, the same scheme window adaptation
uses internally: each warmup step runs at the current step size, and the
final step size is the averaged iterate. Because the preconditioner already
sets the scale, the initial step size can be as large as 0.1.

**Window adaptation on top of the block stretch**
(``adapt_imm_with_mass_chol=True``). The full window adaptation runs in the
coordinates of the ``mass_chol`` reparameterisation, learning a diagonal inverse
mass matrix there. This absorbs scaling the per-pixel blocks miss, such as
directions that are wider in the bulk of the posterior than their curvature at
the MAP suggests, at the price of a warmup long enough for the variance
estimates to settle.

The warmup reports its divergences and its mean acceptance over the last
steps, and returns its final state, step size, inverse mass matrix, random key
and, in the step-size-only mode, the per-step acceptance, divergence and
number of leapfrog steps.

Warmup and production in two calls
----------------------------------

With ``warmup_only=True`` the function returns after warmup, and a second call
with ``warmup_result=`` starts production from the stored state, step size,
mass matrix, random key and centring point. This separates the two phases so
that the adaptation can be inspected before the long run. The log-posterior
is rebuilt in the second call from the model, the observations and the
reparameterisation arguments, which must therefore be the same as in the
first; the stored centring point takes precedence over the model's current
parameters, so the two calls agree even if the model was changed in between.
The random key comes from the warmup result, so repeated production runs from
the same warmup are identical; independent chains need independent warmups
(or a new key). The warmup result also holds the warmup positions
(``trace``, mapped to physical units) and contains only NumPy arrays, so it
can be pickled: the NUTS state is rebuilt from the stored position when
production starts, at the cost of one gradient.

A production result carries ``continue_from``: the final position, the
advanced random key, the step size, the inverse mass matrix, the centring
point and the transforms. Passing it back (``continue_from=``) extends the
same chain with no new warmup, which is exact continuation of the Markov
chain; this is how long chains are run in chunks that are saved as they
finish.

Production
----------

Production runs the NUTS kernel with the adapted step size and mass matrix
for ``num_samples`` steps inside a single ``jax.lax.scan``, so the whole chain
is one compiled loop. At each step it records the position, the
log-density, the number of leapfrog steps, whether the trajectory diverged,
and the acceptance statistic. A progress bar is updated through
``jax.debug.callback``, which is asynchronous and does not break the
compilation of the loop.

The positions are then moved to the CPU and mapped back to physical
parameters by the composed inverse transforms, vectorised over samples, in
the sampler's working precision. Doing this on the CPU avoids allocating a
second :math:`(n_{\rm samples}, n_{\rm dim})` array on the GPU, and keeping the
precision avoids perturbing samples near tight bounds, where the sigmoid is
steep.

Collective slice moves
----------------------

By default (``slice_moves="auto"``, when the model has free spatial
parameters) each NUTS iteration is followed by a sweep of one-dimensional
slice updates (Neal 2003). A fixed set of directions :math:`b_k` in physical
parameter space is built once (:py:func:`~spased.fitting.jax_sampling.make_slice_patterns`):
for every free spatial parameter, a constant shift and radial hat functions
around the logmass-weighted centre, in units of the prior scale. Each sweep
draws ``slice_patterns_per_sweep`` of them without replacement and updates
:math:`\theta \to \theta + a\, b_k` by slice sampling of the physical
posterior along that line (randomized stepping-out of width ``slice_width``,
then shrinkage), restricted to the prior box shrunk by :math:`10^{-6}` of each
width. The feasible interval of :math:`a` is then the same from every point
on the line, so each update leaves the posterior invariant, and so does the
combined chain. The change is mapped back to the sampling coordinates as a
difference (unmoved coordinates stay exactly as they were) and the NUTS
state is rebuilt there. The sweep runs on the device inside the production
scan.

The directions are chosen because NUTS is slow along them: galaxy-wide
patterns of a prior-dominated parameter, such as the age of the faint
outskirts, which the per-pixel and coarse preconditioners leave soft. In
matched comparisons on a 69×69 fit (both chains stationary in the same
posterior region), they raised the effective samples per hour of the slowest
regional summaries about twofold, for 7–18% more time per iteration. They do
not move chains between well-separated posterior regions.

The result
----------

The returned dictionary holds:

``samples``
   :math:`(n_{\rm samples}, n_{\rm dim})`, in physical units.
``log_posterior``
   The log-density of each sample in the sampler's coordinates, including the
   bijection's Jacobian and relative to the centring point; the absolute value
   is ``log_posterior + lnp_offset``. Because of the Jacobian, this is not the
   physical-space density, and it should not be compared with the MAP's
   ``log_posterior``.
``acceptance_rate``, ``num_steps``, ``divergences``
   Per-sample NUTS statistics.
``tree_depth_saturation``
   The fraction of samples whose trajectory reached :math:`2^{d}-1` leapfrog
   steps.
``step_size``, ``inverse_mass_matrix``, ``u_ref``, ``lnp_offset``
   The adapted tuning and the centring.

Diagnostics
-----------

The sampler prints the mean acceptance, the number of divergences, the mean
number of leapfrog steps per sample, and the tree-depth saturation, and warns
when more than 20% of trajectories reach the maximum depth. Saturation is an
efficiency diagnostic: trajectories are stopped before NUTS finds a U-turn.
It does not by itself prove bias or failure to move. Check ESS per unit time
and convergence across chains before deciding whether deeper trees help.
Possible causes include a direction the preconditioner does not capture (a poorly converged
MAP, missing blocks or whitening; :doc:`preconditioning`), a parameter that
neither the data nor the prior constrains, and single-precision noise in the
energy for very high signal-to-noise data (:doc:`/technical/precision`). The implied tree
depth of :py:func:`~spased.fitting.jax_sampling.assess_inverse_mass_matrix`
estimates the local conditioning before sampling; posterior geometry away
from the MAP can differ.

Divergences signal a step size too large for part of the posterior, typically
a region of high curvature near a bound or a sharp degeneracy; raising
``target_acceptance`` reduces the step size. There are no built-in convergence
statistics; R-hat and the effective sample size are computed from several
chains with standard tools (:doc:`/guide/results/index`). Investigate even a
small number of production divergences; increasing draw count does not
correct biased exploration. See the
`HMC diagnostic reference <https://mc-stan.org/docs/cmdstan-guide/diagnose_utility.html>`_.

Other samplers
--------------

The ensemble and nested samplers of the original Prospector (emcee, dynesty)
remain available for 1D models but do not support the scene model.
