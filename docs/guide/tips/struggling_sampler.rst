When the sampler struggles
==========================

Start with ``adapted.report()`` (the adaptation) and ``posterior.report()``
(which quantities are resolved). A cold chain can move well within one
solution while no replica crosses the whole ladder: look at the round trips
and at how many rungs still descend from the start, and compare a second run
from another start (:doc:`/guide/fitting/nrpt`). If many *local* moves fail,
look at energy errors and collision-cap rejections by rung
(``spased.inference.nrpt.nrpt_report`` on the run's checkpoint).

Local NUTS chains
-----------------

Signs that a local NUTS chain is struggling include a very small adapted step
size, many leapfrog steps per iteration, and a high tree-depth saturation.
The usual remedies, roughly in order:

1. **Use the full set of coordinates**: ``mass_chol`` and
   ``coarse_correction`` from ``prepare_sampling``. The per-pixel corrections
   alone miss smooth patterns that span many pixels, and trajectories then run
   into the tree-depth limit.
2. **Make sure the reference is converged.** A negative smallest eigenvalue in
   the assessment means it is not; rerun ``prepare_sampling`` with a larger
   ``maxiter`` in ``reference_kwargs``.
3. **Check the geometry** with
   :py:func:`~spased.fitting.jax_sampling.assess_inverse_mass_matrix`, which
   lists the parameters and pixels of the stiffest and softest directions:
   within pixels (a per-pixel problem) or spread over many pixels (try a
   smaller ``patch``).
4. **Let the chain settle.** Prior-dominated parameters in faint regions can
   take several hundred iterations to move away from the reference; a drifting
   warm-up trace needs a longer warm-up, not a different sampler.
5. **Look for a parameter the data cannot constrain.** ``diagnose_posterior``
   shows which parameters have the largest gradients. A shared parameter that
   couples every pixel, or a parameter with a very wide prior and no data
   constraint, can be given a tighter prior.
6. **Check the error floor.** Pixels with a signal-to-noise in the thousands
   make the single-precision arithmetic visible to the sampler; an
   ``error_floor`` of 0.01–0.02 caps it (:doc:`precision`).

Chains that settle in clearly different places (``compare_chains`` reports
several groups) are not a mixing problem that a longer run fixes: the sampler
does not cross between well-separated posterior regions. Report the regions
separately.

Divergences are a different symptom: the step size is too large for part of
the posterior. Raising ``target_acceptance`` (to 0.9, say) makes the adapted
step smaller; if the divergences cluster in one region, such as a parameter
near a bound, a different prior for that parameter is the better fix.

Further options
---------------

One more change of coordinates is available, not part of the default
set-up (global GMRF whitening, ``whiten_gmrf``, was retired on 2026-10-16: it
made the likelihood-dominated geometry worse):

* ``adapt_imm_with_mass_chol=True`` learns a diagonal mass matrix during
  warm-up on top of ``mass_chol``, which needs a warm-up long enough for the
  variance estimates to settle.

It is described in :doc:`/technical/fitting/preconditioning`.
