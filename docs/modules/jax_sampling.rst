``prospect.fitting.jax_sampling``
=================================

BlackJAX NUTS sampling of a
:py:class:`~prospect.models.jax_scene_model.JaxSceneModel`, with
window-adaptation warmup and optional two-stage workflow.

See :doc:`../algorithm/sampling` for the algorithmic discussion
(unconstrained reparametrization, mass-matrix adaptation,
divergence diagnostics).

.. currentmodule:: prospect.fitting.jax_sampling

run_jax_nuts
------------

.. autofunction:: run_jax_nuts

**Signature.**

.. code-block:: python

   result, duration = run_jax_nuts(
       observations, model, sps,
       spatial_priors=None,
       num_warmup=500, num_samples=1000,
       initial_step_size=0.01,
       max_tree_depth=10,
       target_acceptance=0.80,
       rng_seed=0,
       verbose=True,
       warmup_only=False,
       warmup_result=None,
   )

**What it does.** Three stages:

1. **Log-posterior construction.** Calls
   :py:meth:`~prospect.models.jax_scene_model.JaxSceneModel.build_log_posterior_fn`
   to get ``(log_posterior_fn, constrain_fn, unconstrain_fn)``. The
   posterior is defined in unconstrained space :math:`u`; the
   constrain/unconstrain functions are closures that embed the
   per-dimension bounds and bijection codes.

2. **Warmup.** Runs BlackJAX ``window_adaptation``, which combines
   dual-averaging step-size adaptation with windowed estimation of a
   diagonal inverse mass matrix. Initial position is the current
   ``model.theta`` mapped through ``unconstrain_fn``.

   If ``warmup_only=True``, returns the tuned state + parameters and
   exits.

   If ``warmup_result=<dict>``, reuses the state + parameters from a
   previous warmup-only run and skips the adaptation step.

3. **Production sampling.** A single ``jax.lax.scan`` drives the NUTS
   kernel for ``num_samples`` steps, recording position, log-density,
   integration step count, divergence flag, and acceptance rate at
   each step. If tqdm is available and ``verbose`` is True, a
   ``jax.debug.callback`` updates a progress bar asynchronously.

   The saved positions are mapped back to physical parameter space
   with ``jax.vmap(constrain_fn)``.

**Return value.** ``(result_dict, wall_time_seconds)`` where the dict
holds:

* ``samples`` — :math:`(N_{\text{samples}}, n_{\text{dim}})`, physical
  parameter values.
* ``log_posterior`` — :math:`(N_{\text{samples}},)`, values of the
  posterior *in u-space* (i.e. including the Jacobian correction).
* ``step_size`` — the adapted step size.
* ``inverse_mass_matrix`` — :math:`(n_{\text{dim}},)`, the diagonal
  mass matrix from adaptation.
* ``acceptance_rate`` — per-iteration acceptance.
* ``num_steps`` — per-iteration NUTS tree-building steps
  (:math:`2^{\text{tree depth}}` in the limit).
* ``divergences`` — boolean flags; non-zero entries indicate a
  Hamiltonian trajectory that blew up, usually because of a too-large
  step size or a pathological posterior region.

**Design rationale.**

* *Window adaptation* (as opposed to dual-averaging alone) gives a
  meaningful diagonal mass matrix, which is essential for the
  :math:`\mathcal{O}(10^3)` dimensions typical of 2-D problems. The
  per-parameter scales can span many orders of magnitude, and
  without the mass matrix NUTS would need tiny step sizes everywhere
  to accommodate the most sharply curved directions.

* *Two-stage workflow.* Warmup is often the single most expensive
  phase for large grids. Splitting it lets a user tune warmup once
  and then draw several production chains with different seeds — or
  extend an existing chain — without repeating the adaptation.

* *No emcee-style ensemble.* BlackJAX NUTS runs a *single* chain, not
  an ensemble. For high-dimensional problems this is the right
  trade-off: one well-tuned chain beats many poorly-adapted walkers.

Helper: ``_tqdm_progress_bar_scan``
-----------------------------------

.. autofunction:: _tqdm_progress_bar_scan

Wraps the scan function with a tqdm bar using
``jax.debug.callback``. The callback is host-side and side-effect-only,
so the scan can still be JIT-compiled. Only used when ``tqdm`` is
importable and ``verbose`` is True.
