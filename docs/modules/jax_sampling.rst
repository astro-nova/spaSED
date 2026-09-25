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
       is_mass_matrix_diagonal=True,
       initial_inverse_mass_matrix=None,
       whiten_gmrf=None,
       mass_chol=None,
       rng_seed=0,
       verbose=True,
       warmup_only=False,
       warmup_result=None,
   )

The ``whiten_gmrf`` and ``mass_chol`` keywords activate optional
reparameterizations that reshape the posterior geometry without
changing the posterior itself. See
:doc:`../algorithm/reparameterization` for the algorithmic background;
brief summaries:

* ``whiten_gmrf : dict {param_name: lambda, ...}`` applies a 2-D-DCT-
  based non-centred reparameterization on each named spatial parameter,
  absorbing the GMRF prior's spatial correlation structure. Supports
  both single-component (``N == 1``) and multi-component spatial
  parameters; multi-component fields are whitened per component along
  the spatial axes, matching :class:`GMRFPrior`. Decorrelation in
  z-space is exact for unbounded (identity) bijections and approximate
  for sigmoid-bounded bijections (a warning is issued in the latter
  case; the change of variables remains exact and the posterior is
  unbiased).
* ``mass_chol : ndarray (n_pix, n_block, n_block)`` applies a per-pixel
  block-diagonal stretch :math:`u = L^{-T} w` to the spatial parameter
  axis. Block ordering matches the order of single-component spatial
  parameters in ``model._spatial_param_names``. Typically obtained
  from :py:func:`estimate_block_diag_inverse_mass_matrix`. When
  ``mass_chol`` is supplied without an explicit
  ``initial_inverse_mass_matrix``, the sampler defaults to identity
  IMM with step-size-only adaptation, since the block structure is
  already absorbed into the reparameterization.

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

estimate_diag_inverse_mass_matrix
---------------------------------

.. autofunction:: estimate_diag_inverse_mass_matrix

Estimates the diagonal of the negative-log-posterior Hessian at the
MAP using Hutchinson's trace estimator, then inverts (with a floor
on tiny / negative entries) to produce a diagonal inverse-mass
matrix suitable for use as ``initial_inverse_mass_matrix``.

estimate_block_diag_inverse_mass_matrix
---------------------------------------

.. autofunction:: estimate_block_diag_inverse_mass_matrix

Estimates the per-pixel intra-block of the negative-log-posterior
Hessian at the MAP via Hutchinson's identity
:math:`\mathbb{E}[(Hv)_i\, v_i^\top] = H_{ii}` with structured
±1 vectors, factors each block by Cholesky, and returns both the
mass-matrix Cholesky and the inverse-mass blocks.

The Cholesky array (shape ``(n_pix, n_block, n_block)``) is
designed to be passed directly to
:py:meth:`~prospect.models.jax_scene_model.JaxSceneModel.build_log_posterior_fn`
(or :py:func:`run_jax_nuts`) as ``mass_chol``, which applies the
corresponding linear-transform reparameterization
:math:`u = L^{-T} w` on the spatial parameter axis.

Block ordering matches the model's ``_spatial_param_names`` filtered
to single-component (``N == 1``) parameters; the function will raise
if no such parameters exist.

Helper: ``_tqdm_progress_bar_scan``
-----------------------------------

.. autofunction:: _tqdm_progress_bar_scan

Wraps the scan function with a tqdm bar using
``jax.debug.callback``. The callback is host-side and side-effect-only,
so the scan can still be JIT-compiled. Only used when ``tqdm`` is
importable and ``verbose`` is True.
