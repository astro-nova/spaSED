diagnostics
===========

.. py:module:: prospect.fitting.diagnostics

Two pre-run diagnostic tools for the JAX path: a stage-by-stage timing
profile of the forward model, and a point-wise inspection of the
posterior and its gradient. Both are for debugging *before* (or instead
of) an expensive sampling run; the sampler's own health indicators
(acceptance, divergences, tree-depth saturation) come back in the
:py:func:`~prospect.fitting.jax_sampling.run_jax_nuts` result, and the
preconditioner check is
:py:func:`~prospect.fitting.jax_sampling.assess_inverse_mass_matrix`.
There are deliberately no built-in R-hat/ESS routines — see
:doc:`/algorithm/workflow` for using external tools on the returned
samples.

.. py:function:: profile_forward_model(model, observations, sps, theta=None, n_repeat=3)

   Times each stage of the forward model individually (emulator theta
   build, network forward pass, flux normalization, filter projection,
   and per-observation PSF convolution and rebinning), plus the full
   jitted forward model for comparison, and prints a table. Each stage
   is warmed up once (absorbing compilation) and averaged over
   ``n_repeat`` runs with proper blocking on JAX's async dispatch.
   Returns the ``{stage: seconds}`` dict. Note it mutates the
   emulator's stored parameter state (it uses the stateful 1D
   interface), so treat it as a standalone diagnostic, not something to
   call mid-fit.

.. py:function:: diagnose_posterior(model, observations, sps, spatial_priors=None, theta=None)

   Evaluates the log posterior and its gradient at one point (default:
   the model's current theta), in raw physical parameter space, and
   prints a report aimed at debugging warmup pathologies: which
   parameter groups sit outside their prior bounds (the cause of
   ``-inf`` posteriors), whether any gradient entries are non-finite,
   per-parameter-group gradient norms split into likelihood versus
   spatial-prior contributions, and per-observation chi-squared values
   with prediction/data ranges. Returns the numbers as a dict
   (``lnp_likelihood``, ``lnp_spatial``, ``grad_norm``,
   ``n_nonfinite_grad``, per-group details, …).

   Two interpretation notes: the reported ``lnp_prior`` is a bounds
   indicator only (0 inside, ``-inf`` outside — prior densities are not
   evaluated, consistent with how the sampler treats per-pixel priors;
   see :doc:`/algorithm/priors`), and the values are uncentered, so
   they differ from a centered sampler's ``log_posterior`` by
   ``lnp_offset``. The printed gradient "condition ratio" is a rough
   pre-preconditioning proxy —
   :py:func:`~prospect.fitting.jax_sampling.assess_inverse_mass_matrix`
   is the meaningful geometry check.

Legacy: convergence.py
----------------------

``prospect/fitting/convergence.py`` (KL-divergence chain convergence
tests) is emcee-era code used only by the 1D ensemble sampler; the 2D
JAX path never touches it.
