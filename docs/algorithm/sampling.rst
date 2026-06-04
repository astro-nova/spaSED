Sampling
========

The 2-D scene model is fit with **BlackJAX NUTS** (gradient-based HMC),
the only sampler that scales to the :math:`\mathcal{O}(10^3)`
dimensions of a resolved fit, because it uses the gradient of
:math:`\ln p(\theta \mid d)` produced by JAX autodiff. (The old
numpy/emcee/dynesty back-end for the scene model has been removed;
those samplers remain available for upstream 1-D Prospector models.)

This page focuses on the NUTS path, which is where the interesting
algorithmic choices live.

.. _sampling-precision:

Numerical precision (enable float64)
------------------------------------

The JAX path runs in **float32 by default** — fast on GPU, but a common
cause of NUTS failing to converge on this problem. In float32 the
leapfrog integrator and the no-U-turn termination check accumulate
round-off; dual averaging then shrinks the step size to keep the
acceptance rate up, and trajectories grow until they hit
``max_tree_depth`` on essentially every iteration. The symptom is a
chain that *never U-turns*: point estimates look fine, but
:math:`\hat R` / ESS never converge no matter how long you warm up or
sample.

The fix is to run in double precision. Set this **before importing the
model** (it must be set before any array is created):

.. code-block:: python

   import jax
   jax.config.update("jax_enable_x64", True)

All dtype-sensitive arrays in the JAX path go through a ``_float_dtype()``
helper that returns float64 when x64 is enabled and float32 otherwise,
so a single config flag flips the whole forward model, prior, and
sampler. ``run_jax_nuts`` reports the **tree-depth saturation** — the
fraction of samples that hit ``max_tree_depth`` — and warns when it
exceeds 20%. If enabling x64 does not bring it down, the next suspects
are an un-decorrelated near-degenerate direction (whiten it + use a
block ``mass_chol``) rather than longer runs.

NUTS in Unconstrained Space
---------------------------

NUTS is a Hamiltonian Monte Carlo sampler. It assumes the posterior is
defined over :math:`\mathbb{R}^n`, with smooth gradients. Prospector
parameters, however, are bounded (e.g. ``logmass ∈ [5, 12]``,
``dust2 ≥ 0``). To reconcile the two,
:py:meth:`~prospect.models.jax_scene_model.JaxSceneModel.build_log_posterior_fn`
constructs a **smooth bijective reparametrization**
:math:`u \in \mathbb{R}^n \leftrightarrow \theta \in \Theta` and
returns a log-posterior *in* :math:`u`-space.

Per dimension, there are four cases:

.. list-table::
   :header-rows: 1
   :widths: 18 32 50

   * - Code
     - Constraint
     - Bijection
   * - 0
     - unbounded
     - :math:`\theta = u` (identity)
   * - 1
     - :math:`[\ell, h]`
     - :math:`\theta = \ell + (h-\ell)\,\sigma(u)`
   * - 2
     - :math:`[\ell, \infty)`
     - :math:`\theta = \ell + e^{u}`
   * - 3
     - :math:`(-\infty, h]`
     - :math:`\theta = h - e^{-u}`

where :math:`\sigma(u) = 1/(1+e^{-u})` is the logistic sigmoid.

Each dimension's case is encoded as an integer (``ttype``) based on
the finiteness of the lower and upper bounds returned by the prior's
``bounds()`` method, and the three bijections above are evaluated
vectorised via ``jnp.where``:

.. code-block:: python

   theta = jnp.where(ttype_j == 1, lo_j + w_j * sig_u,
           jnp.where(ttype_j == 2, lo_j + jnp.exp(u),
           jnp.where(ttype_j == 3, hi_j - jnp.exp(-u),
                     u)))

The log-Jacobian is added to the log-posterior so that the sampled
distribution over :math:`u` matches the target over :math:`\theta`:

.. math::

   \ln p_u(u) \;=\; \ln p_\theta(\theta(u))
     \;+\; \sum_k \ln \Bigl|\frac{d\theta_k}{du_k}\Bigr|.

Using stable forms:

* Sigmoid: :math:`\ln|d\theta/du| = \ln w - \mathrm{softplus}(-u) -
  \mathrm{softplus}(u)`.
* Exp-from-below: :math:`\ln|d\theta/du| = u`.
* Neg-exp-from-above: :math:`\ln|d\theta/du| = -u`.

Why this reparametrization?

* **Smooth.** The sigmoid and exponential are differentiable
  everywhere, so the gradient passes through cleanly — no hard walls
  at the parameter bounds.
* **Efficient.** Proposals live in an unbounded Euclidean space where
  NUTS's no-U-turn criterion and mass-matrix adaptation are
  well-defined.
* **Element-wise.** Priors in Prospector are per-parameter; the
  reparametrization is also per-parameter, so the Jacobian is diagonal
  and :math:`\mathcal{O}(n)` to evaluate.

Window Adaptation
-----------------

The step size and diagonal mass matrix are tuned by BlackJAX's
``window_adaptation`` during a warmup phase. This runs a dual-averaging
update on the step size to hit ``target_acceptance_rate`` (default
0.80) and estimates the mass matrix from windowed sample covariances.
Production sampling then uses these tuned parameters with a fixed step
size.

The :py:func:`~prospect.fitting.jax_sampling.run_jax_nuts` wrapper
supports a two-stage workflow:

1. ``warmup_only=True`` — run adaptation, return the tuned step size,
   mass matrix, and last state.
2. ``warmup_result=warmup`` — start production sampling from that state
   with those tuned parameters.

This split is useful when iterating: you can re-run production
sampling many times with different seeds or different ``num_samples``
without paying the warmup cost each time.

Parameter scaling and ``logmass``
---------------------------------

NUTS is extremely sensitive to the conditioning of the log-posterior
Hessian. A 3000-dimensional problem where some parameters have
gradients of order :math:`10^{-4}` and others :math:`10^{+4}` is
essentially unsampleable unless the mass matrix can rescale them.

Two design choices dramatically improve conditioning:

* **Sampling** ``logmass`` **instead of** ``mass``. Linear mass spans
  many decades; its log is an :math:`\mathcal{O}(1)` quantity with
  :math:`\mathcal{O}(1)` gradients.
* **Diagonal mass matrix adaptation.** The window-adapted diagonal
  mass matrix captures the remaining per-parameter variance, and is
  applied automatically.

Even so, strongly-curved posteriors (e.g. a steeply declining
:math:`\log p` in the tails of ``logzsol``) can require a longer warmup
than the default 500 steps. Two diagnostics to watch: the fraction of
divergent transitions (a run with ``divergences > 0.01 * num_samples``
wants a smaller ``initial_step_size`` or longer warmup), and the
tree-depth saturation (see :ref:`sampling-precision`) — if the latter is
high, the issue is conditioning/precision, not warmup length, and
running longer will not help.

Beyond the Diagonal Mass Matrix
-------------------------------

A diagonal mass matrix handles per-parameter scaling but cannot
represent slanted (correlated) directions in the posterior. For
problems with strong spatial priors (a stiff GMRF) or strong intra-
pixel parameter degeneracies (mass-age, dust-metallicity), the
optimal mass matrix is not diagonal and a full one is too large to
store at :math:`\mathcal{O}(10^4)` pixels.

Two optional **reparameterizations** are available to reshape the
posterior geometry instead:

* ``whiten_gmrf={param: lambda, ...}`` applies a 2-D-DCT-based
  non-centred reparameterization for spatial parameters with a GMRF
  prior, absorbing the prior's spatial correlation structure.

* ``mass_chol`` (from
  :py:func:`~prospect.fitting.jax_sampling.estimate_block_diag_inverse_mass_matrix`)
  applies a per-pixel block-diagonal stretch derived from the Hessian
  at the MAP, absorbing intra-pixel parameter correlations.

Both pass through ``run_jax_nuts`` as keyword arguments. They are
independent and may be combined; the two stretches act on perpendicular
axes of the parameter array and do not interfere. See
:doc:`reparameterization` for the algorithmic discussion and a
plain-language explanation of why these stretches help.

Progress Bars and Scans
-----------------------

Production sampling is done as a single ``jax.lax.scan`` that threads
the NUTS kernel through the entire chain in a compiled loop. A tqdm
progress bar is attached via ``jax.debug.callback`` — it does not
break the scan's compilation because the callback is asynchronous and
side-effect-only.

Output
------

:py:func:`~prospect.fitting.jax_sampling.run_jax_nuts` returns a dict
with

* ``samples`` — :math:`(N_{\text{samples}}, n_{\text{dim}})` in
  **physical (constrained)** space, after mapping back through
  ``constrain_fn``. When the optional reparameterizations from
  :doc:`reparameterization` are active, ``constrain_fn`` is the wrapped
  version that composes the inverse stretches; the output is still in
  physical units regardless.
* ``log_posterior`` — the posterior value at each sample, in
  the *sampling* (post-reparameterization) space; differs from the
  physical-space log-posterior by a constant Jacobian determinant when
  reparameterizations are active.
* ``acceptance_rate``, ``num_steps``, ``divergences`` — per-iteration
  NUTS diagnostics.
* ``tree_depth_saturation`` — fraction of samples that hit
  ``max_tree_depth`` (see :ref:`sampling-precision`). A high value means
  the chain is crawling, not mixing.
* ``step_size``, ``inverse_mass_matrix`` — the tuned warmup values.

The diagnostics are essential — any posterior analysis should first
check the divergence fraction, the mean acceptance rate, and the
tree-depth saturation before trusting the samples.
