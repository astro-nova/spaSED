Running the fit
===============

A fit has four stages, each a separate call so that its output can be
inspected before the next: find the maximum a posteriori (MAP) point from
several starts, build the sampler's coordinates at a reference point, warm up
one chain per start, and sample the regions the warmups found. Before the
first stage, two quick checks catch most set-up problems. This page goes
through all of it; the methods behind each stage are described in
:doc:`/review/optimization`, :doc:`/review/preconditioning` and
:doc:`/review/sampling`.

Everything below assumes the objects from the previous pages: ``obs_list``,
the spectral model ``sm``, the scene model ``model`` and the list
``spatial_priors``.

Checks before fitting
---------------------

Two functions are worth running whenever you set up a new fit.
:py:func:`~spased.fitting.diagnostics.profile_forward_model` times each
stage of one model evaluation:

.. code-block:: python

   timings = profile_forward_model(model, obs_list, sm)

.. code-block:: text

   === Forward Model Profile ===
     Grid: 40x40 = 1600 pixels, 5 observations
     Averaged over 3 calls (after 1 warmup call)

     spectral_model_evaluate (jit)       ...
     spectral_model_to_photometry (jit)  ...
     obs0_psf_convolve                   ...
     obs0_rebin                          ...
     ...
     full_forward_model                  ...

Each NUTS sample needs many gradient evaluations, so even small per-call costs
add up; the profile shows where the time goes (often the spectral model and
the PSF convolutions of the largest images). :doc:`tips` lists what to do
about it.

:py:func:`~spased.fitting.diagnostics.diagnose_posterior` evaluates the
log-posterior and its gradient at a point (by default the starting point) and
prints the prior, likelihood and spatial-prior terms, the gradient norm of
each parameter, and the :math:`\chi^2` of each image:

.. code-block:: python

   info = diagnose_posterior(model, obs_list, sm, spatial_priors=spatial_priors)

At the starting point the log-posterior should be finite, no gradients should
be non-finite, and the reduced :math:`\chi^2` of each image should be large
but not absurd. Common problems and their usual causes:

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * - Symptom
     - Diagnosis
     - Fix
   * - non-finite log-posterior
     - parameters outside their prior bounds, or bad data
     - move ``init`` values inside the bounds; check masks and uncertainties
   * - non-finite gradients
     - NaN or Inf in the model or data
     - check for zero uncertainties and extreme parameter values
   * - reduced :math:`\chi^2` of :math:`10^4` or more
     - a unit problem
     - check the zeropoints and flux units of each image
   * - one image with a much larger :math:`\chi^2` than the others
     - a problem with that band
     - check its zeropoint, PSF, filter and footprint
   * - one parameter dominates the gradient
     - that parameter will set the step size
     - check units, scaling, bounds and preconditioning before changing priors

The MAP
-------

:py:func:`~spased.fitting.jax_sampling.run_multistart_optimize` finds the MAP
with L-BFGS-B on exact JAX gradients, from several starts:

.. code-block:: python

   ms = run_multistart_optimize(obs_list, model, sm, spatial_priors=spatial_priors,
                                maxcor=100)

A single optimization from the starting values can stop in a local optimum far
below the best one (in one test fit, 1,760 lower in log-posterior). The starts
are the current parameters plus dispersed ones from
:py:func:`~spased.fitting.jax_sampling.make_map_starts` (prior quantiles for
every free parameter except ``logmass``: one value across the galaxy for a
spatial parameter, and shared parameters are spread too). Nothing is
specific to particular parameters, so whatever degeneracies the model has
(age and dust, or AGN luminosity and stellar mass) are covered by the
spread of the parameters involved. Each start is optimized in two
stages: first ``logmass`` alone, so the mass matches the starting stellar
populations, then everything. There are ten starts by default (``n_starts``).
The defaults are ``tol=1e-6``, ``maxiter=5000`` and no re-centering:
re-centering only polishes the last few units of lnP, which chain starts
don't need, and ``prepare_sampling`` refines the reference with its own
settings. Don't loosen ``tol`` much: L-BFGS-B stops when one iteration
improves the objective by less than ``tol`` times its size, and at
``tol=1e-3`` the runs stopped after a few dozen iterations, next to their
starting points, so that every start looks like a distinct optimum.

The optima are sorted and grouped. Two optima count as the same when every
free shared parameter and every regional mean (each spatial parameter over
core, middle and outer annuli)
agrees to within ``region_tol=0.2`` prior widths; this stays robust when
loosely converged runs end at slightly different points of one optimum
(``group_by="pixels"`` restores the stricter lnP and pixel-distance
criterion). Optima that still differ are then checked for a barrier: the
physical log-posterior is evaluated at ``n_path`` points on the straight line
between each pair, and optima whose path never dips more than
``barrier_tol=50`` below the lower endpoint are merged, since they lie in one
basin. This catches flat degeneracies along which runs stop at different
points, for example ``tage`` and ``tau`` of a delayed-τ history once ``tau``
is much longer than ``tage``, or AGN luminosity against stellar mass. A dip
on the straight line does not prove that no other path avoids it, so the
check errs on the side of keeping optima apart. The table of dips is
printed (``ms["barriers"]``). The printout ends with the number of distinct optima found and,
for each, its log-posterior, the number of starts that reached it and its
regional means. Each distinct optimum is a candidate posterior region.

Each optimization (:py:func:`~spased.fitting.jax_sampling.run_jax_optimize`)
can also re-centre the log-posterior on its current best point and restart
from there up to ``n_recenter`` times (default 0 in the multi-start, 2 for the
reference). This is what lets it converge tightly: L-BFGS-B's stopping rule is relative to the size of
the objective, and near the mode the re-centred objective is of order one, so
``tol`` becomes an effective absolute tolerance (:doc:`/review/optimization`
explains why).

The result is a dictionary with:

``results``
   One entry per start, best first: ``label``, ``log_posterior``,
   ``theta_map``, ``u_map``, ``optimum`` (the group it belongs to),
   ``distance_to_best``, ``success``, ``message``, ``projected_gradient_norm``,
   ``n_iter`` and the full ``result``.
``best``
   The best entry.
``distinct``, ``n_distinct``
   One entry per distinct optimum (with ``n_starts``, the number of starts
   that reached it).
``region_labels``
   The names of each entry's ``regional_means``.

In float32, L-BFGS often stops on a failed line search before its gradient
tolerance, so ``success`` can be False at a usable optimum. Look instead for
starts whose log-posterior is far below the best. The optima are used as
chain starts and to find the reference point, not as estimates.

The best optimum is a good place to look at the fit before spending time on
sampling. Run ``diagnose_posterior`` at ``theta=ms["best"]["theta_map"]``.
Per-band mean squared standardized residuals near one are a useful check,
not an exact degrees-of-freedom test for a regularized scene. Look at the
residual images (:doc:`results`) for structure, such as a PSF mismatch around
a bright nucleus or a misaligned band.

Preparing the sampler
---------------------

.. code-block:: python

   prep = prepare_sampling(obs_list, model, sm, ms, spatial_priors=spatial_priors)
   print("near-singular blocks:", prep["gn_info"]["n_jittered"])        # ~0
   print(f"condition number >= {prep['assessment']['cond']:.0f}")       # ~100 is good

:py:func:`~spased.fitting.jax_sampling.prepare_sampling` builds the
coordinates NUTS samples in. All of them are built at one reference point:

**The reference point.** Starting from the best optimum, it maximizes the
posterior density in the sampler's own unbounded coordinates
(``run_jax_optimize(..., jacobian=True)``, which adds the log-Jacobian of the
bijection). In the prior-dominated outskirts the MAP often puts parameters on
their bounds, where the posterior's curvature is badly behaved; the
reference is inside the bounds. ``model.theta`` is left at the reference,
and the sampler centres its coordinates on the model's current parameters.

**Per-pixel blocks.** Within one pixel, mass, age, dust and metallicity are
strongly correlated. :py:func:`~spased.fitting.jax_sampling.estimate_gn_block_diag_imm_fast`
computes, for every pixel, the Gauss–Newton curvature of the posterior with
respect to that pixel's parameters (exactly, for the data term), adds the
curvature of the parameter priors and the GMRF, and returns the Cholesky
factors of these blocks as ``mass_chol``, with shape ``(n_pix, k, k)``. It
needs one backward pass through the model per filter. ``gn_info["n_jittered"]``
counts blocks that were nearly singular; it should be close to zero. If its
one-time spatial-response step runs out of memory, lower ``w_chunk``
(``gn_kwargs={"w_chunk": 128}``).

**The coarse-grid correction.** The per-pixel blocks miss curvature that adds
up over many pixels: smooth patterns held by the GMRF in faint regions, and
patterns coupled by the PSF. :py:func:`~spased.fitting.jax_sampling.estimate_coarse_correction`
measures the curvature of patterns that are constant over ``patch`` ×
``patch`` cells (one Hessian-vector product per cell and parameter) and adds
a correction for them. Without it, NUTS trajectories in the test fit never
turned around before the tree-depth limit; with it, the condition number
dropped from about 4,800 to about 120.

**The check.** :py:func:`~spased.fitting.jax_sampling.assess_inverse_mass_matrix`
estimates both ends of the spectrum of the preconditioned curvature with
Lanczos iterations and reports the condition number, the parameters and
pixels of the extreme directions, and the trajectory length it implies.
About 100 is good; thousands mean long trajectories. Negative eigenvalues mean
the reference is not a proper mode.

``prep["chain_starts"]`` lists the chains to run, one from each distinct
optimum, as dictionaries of :py:func:`~spased.fitting.jax_sampling.run_jax_nuts`
arguments with a ``label``. The optima are what finds the posterior regions.
``n_reference_chains=1`` adds a chain from the reference with a random offset
of about one posterior width, which is worth it when there is only one
distinct optimum.

Warmup
------

.. code-block:: python

   import pickle

   warmups = {}
   for k, start in enumerate(prep["chain_starts"]):
       kw = {key: v for key, v in start.items() if key != "label"}
       warmups[start["label"]], t = run_jax_nuts(
           obs_list, model, sm, spatial_priors=spatial_priors,
           mass_chol=prep["mass_chol"], coarse_correction=prep["coarse_correction"],
           num_warmup=1000, warmup_only=True, **kw)
       with open(f"warmup_{k}.pkl", "wb") as f:
           pickle.dump(warmups[start["label"]], f)

   labels = list(warmups)
   cmp = compare_chains([w["trace"][-300:] for w in warmups.values()], model)

With ``mass_chol`` and the coarse correction, the sampler's own mass matrix
is the identity and warmup tunes only the step size (dual averaging). Warmup
is also the time a chain needs to settle from its start: prior-dominated
parameters in the outskirts can take several hundred iterations, hence the
default of 1000.

Collective slice moves are on by default (``slice_moves="auto"``). After every
iteration, a few patterns drawn from a fixed set (a constant shift and radial
ramps of each spatial parameter, see
:py:func:`~spased.fitting.jax_sampling.make_slice_patterns`) get one exact
one-dimensional slice update of the physical posterior. They move whole smooth
patterns, such as the age of the outskirts, which NUTS does slowly. In matched
comparisons on a 69×69 fit they roughly doubled the effective samples per hour
of the slowest regional summaries, for 7–18% more time per iteration.

``warmup["trace"]`` holds the warmup positions in physical units
(``trace_log_posterior`` and ``trace_iteration`` alongside; thin it with
``warmup_trace_every``). :py:func:`~spased.fitting.diagnostics.compare_chains`
reduces each chain to regional means of every parameter (core, middle and
outer annuli of equal pixel count) and reports:

* **Drift:** a chain whose regional means still move between consecutive
  windows has not settled. Warm it up longer, or extend it and discard the
  early part.
* **Groups:** chains that sit in clearly different places. Usually this means
  separate posterior regions, for example young and dusty versus old and
  dust-free. NUTS does not move between well-separated regions, and their
  relative weights cannot be computed cheaply (posterior density at a point
  says nothing about the mass of a region in thousands of dimensions). Each
  region is sampled by the chains that settled in it and reported on its own.

``full = compare_chains([w["trace"] for w in warmups.values()], model,
verbose=False)`` gives the full traces of the summaries
(``full["summaries"]["tage[outer]"]``, one row per chain) for plotting.

The warmup result holds only NumPy arrays and plain values, so it can be
pickled and sampled from in a later session.

Sampling
--------

.. code-block:: python

   keep = [labels[group[0]] for group in cmp["groups"]]               # one per region
   draws = {label: [] for label in keep}
   state = {label: {"warmup_result": warmups[label]} for label in keep}
   for chunk in range(6):                                  # 6 x 500 draws per chain
       for label in keep:
           res, _ = run_jax_nuts(obs_list, model, sm, spatial_priors=spatial_priors,
                                 num_samples=500, **state[label])
           draws[label].append(res["samples"])
           state[label] = {"continue_from": res["continue_from"]}
           with open(f"chain_{keep.index(label)}_{chunk}.pkl", "wb") as f:
               pickle.dump({"samples": res["samples"],
                            "continue_from": res["continue_from"]}, f)

   chains = [np.concatenate(draws[label]) for label in keep]

Production starts from a warmup (``warmup_result=``) and reuses its step size,
reference and transforms; leave the transform arguments as None (the stored
ones are used) or pass the same ones. ``result["continue_from"]`` extends the
chain with no new warmup and fresh random numbers (``continue_from=``), so
consecutive chunks form one chain, and each chunk can be saved as soon as it
finishes. One long chain per region is enough; the other chains in a region
have already shown where their optima lead. A second long chain in a region
adds a check that the first is not stuck, at the cost of its warmup.

On one GPU the chains run one after another: a single chain already keeps the
GPU busy, so batching chains gives no speed-up. Each NUTS iteration costs as
many gradients as its trajectory has steps (around 130 with the coarse
correction). In the 69×69 test fit (23,805 parameters) an iteration took
about 2.7 s, so a 10-hour budget is about 13,000 iterations, warmups
included. The slowest quantities, regional means of age, metallicity and
mass, had a few effective samples per 100 draws, so about 3,000 draws per
region give an effective sample size of about 100.

The most useful arguments are:

.. list-table::
   :header-rows: 1
   :widths: 28 14 58

   * - Argument
     - Default
     - Meaning
   * - ``num_warmup``, ``num_samples``
     - 1000, 1000
     - Lengths of warmup and production.
   * - ``mass_chol``, ``coarse_correction``
     - None
     - The preconditioner from ``prepare_sampling``. With either, the
       sampler's mass matrix is the identity.
   * - ``init_jitter``, ``init_theta``
     - 0, None
     - Start at the reference plus a random offset, or at other physical
       parameters (another optimum), keeping the reference and transforms.
   * - ``slice_moves``
     - ``"auto"``
     - Collective slice moves (on when the model has free spatial
       parameters); ``None`` turns them off.
   * - ``max_tree_depth``
     - 10
     - Each NUTS trajectory has at most :math:`2^{d}-1` leapfrog steps.
   * - ``target_acceptance``
     - 0.8
     - Target mean acceptance for step-size adaptation. Raise it if there are
       divergences.
   * - ``center_at_init``
     - True
     - Centre the sampling coordinates on the model's current parameters (the
       reference). Keep it on (:doc:`/review/precision`).
   * - ``rng_seed``
     - 0
     - Random seed.
   * - ``warmup_only``, ``warmup_result``
     - False, None
     - Split warmup and production into two calls.
   * - ``continue_from``
     - None
     - Extend a previous production run.

The result is a dictionary:

``samples``
   Shape ``(num_samples, ndim)``, in physical units.
``log_posterior``
   The log-posterior of each sample, in the sampler's coordinates and relative
   to the centring point; add ``result["lnp_offset"]`` for absolute values.
``acceptance_rate``, ``num_steps``, ``divergences``
   Per-sample NUTS diagnostics.
``tree_depth_saturation``
   The fraction of samples whose trajectory hit ``max_tree_depth``.
``step_size``, ``inverse_mass_matrix``
   The adapted values.
``continue_from``
   The state to extend this chain; ``continue_from["n_draws"]`` counts the
   draws made so far.
``slice_moves``, ``slice_pattern_index``, ``slice_pattern_labels``
   The slice displacements per iteration and the patterns they used.

What to check after sampling
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   final = compare_chains(chains, model, obs_list, sm, spatial_priors=spatial_priors)
   region_samples = [np.concatenate([chains[i] for i in group]) for group in final["groups"]]

* **Tree-depth saturation** should be near 0 and the mean number of steps per
  sample a few hundred at most. High saturation means the preconditioner
  misses a direction: rerun ``assess_inverse_mass_matrix``.
* **Divergences** warrant investigation, even if few. Try a higher
  ``target_acceptance`` (for example 0.9) with a new warmup, and check bounds
  and parameterization. More production draws do not fix biased exploration.
* **R-hat and ESS** within each region (``final["group_rhat"]``,
  ``final["group_ess"]``: rank-normalized split R-hat and bulk effective
  sample size per regional summary, one value per group). With one chain per
  region, split R-hat compares the chain's two halves. R-hat should be close
  to 1 (below about 1.01–1.05), no chain should drift, and the lowest ESS
  should be enough for what you report (about 100 for medians and 68%
  intervals).
* **Groups:** with more than one, report each region separately
  (``region_samples``). Pooling them would weight the regions by the number
  of chains that happened to land in each.

These distinctions follow the general
`HMC diagnostic guidance <https://mc-stan.org/docs/cmdstan-guide/diagnose_utility.html>`_.

Whitening the GMRF
------------------

Not part of the default set-up: the coarse-grid correction covers the smooth
directions, and in the fit that motivated it, whitening all parameters made
the geometry worse (it over-stretches the data-dominated patterns). With strong
smoothing, the GMRF prior couples each parameter across the whole
grid, and the per-pixel blocks cannot capture that coupling.
``whiten_gmrf={name: λ}`` samples those parameters in a transformed basis (a
2D discrete cosine transform) in which the GMRF prior is diagonal. The
:math:`\lambda` values must match the ``GMRFPrior``. It combines with
``mass_chol``, and the mass matrix is then estimated without the GMRF term,
since the whitening already accounts for it:

.. code-block:: python

   smoothing = {"logmass": 750, "logzsol": 200, "logsfr_ratios": 600}
   spatial_priors = [GMRFPrior(smoothing=smoothing)]

   mass_chol, _, _ = estimate_gn_block_diag_imm_fast(
       obs_list, model, sm, u_map=prep["reference"]["u_map"], spatial_priors=spatial_priors,
       add_gmrf_diag=False)                          # keep parameter-prior and bijection terms
   result, _ = run_jax_nuts(obs_list, model, sm, spatial_priors=spatial_priors,
                            mass_chol=mass_chol, whiten_gmrf=smoothing,
                            num_warmup=500, num_samples=2000, max_tree_depth=8)

Whitening works best for parameters with unbounded priors (``Normal`` or
``StudentT``). With a bounded prior, a sigmoid sits between the whitened
coordinates and the physical map, the decorrelation is only approximate, and a
warning says so; the posterior is still sampled correctly. Whether whitening
helps is easy to check with ``assess_inverse_mass_matrix`` (pass the same
``whiten_gmrf``).

These transforms are changes of coordinates only. They affect how efficiently
the sampler explores, never the posterior itself.

Learning a diagonal on top of the blocks
----------------------------------------

With ``adapt_imm_with_mass_chol=True``, warmup runs the full window adaptation
on top of the ``mass_chol`` reparameterisation, learning a diagonal mass
matrix in the transformed coordinates. This absorbs scaling the per-pixel
blocks miss, for example directions that are much wider than their curvature
at the MAP suggests. It needs a warmup long enough for the variance estimates
to settle.

Precision
---------

The fit runs in single precision (float32) by default, which is what fits in
GPU memory for realistic grids. Three measures keep float32 accurate enough
for NUTS, and all are on by default: the matrix products in the model use full
float32 precision rather than the reduced-precision mode of recent GPUs, the
log-posterior is evaluated relative to the reference point (``center_at_init``), and the
``error_floor`` of the images caps the signal-to-noise of each pixel.
:doc:`/review/precision` explains each of these. Double precision is available
by enabling it at the top of your script, before importing the model, at
about twice the memory:

.. code-block:: python

   import jax
   jax.config.update("jax_enable_x64", True)
   # ... then import spased

Several chains and reusing warmup
---------------------------------

A production call takes its random key from ``warmup_result``, so two
production runs from the same warmup give identical chains; independent
chains need their own warmups (different ``rng_seed`` or start). Keep the
model, observations and spatial priors unchanged between a warmup and its
production run: the log-posterior is rebuilt from them. The centring point
and the transforms are stored in the warmup and reused automatically
(supplied transforms must match them), so ``model.theta`` may change in
between without effect.

To extend a chain, use ``continue_from=result["continue_from"]``: it carries
the final position, the advanced random key, the step size and the
transforms. Do not rerun production from the same ``warmup_result`` to get
more draws; that repeats the same chain.

Warmup samples are not included in ``result["samples"]``; they are in the
warmup result's ``trace``.

Saving the results
------------------

The result dictionaries hold numpy arrays. A simple way to keep a fit is to
save the samples, diagnostics and MAP together with the parameter layout:

.. code-block:: python

   np.savez("fit.npz", samples=result["samples"], log_posterior=result["log_posterior"],
            lnp_offset=result["lnp_offset"], divergences=result["divergences"],
            acceptance_rate=result["acceptance_rate"], num_steps=result["num_steps"],
            theta_map=ms["best"]["theta_map"], theta_ref=prep["reference"]["theta_map"],
            mass_chol=prep["mass_chol"], S_coarse=prep["coarse_correction"]["S"])

Rebuilding the same ``model`` (from the same script) then recovers
``theta_index`` for reading the samples back.
Keep the configuration script, package revision, emulator/table versions,
filter definitions, masks, PSFs, priors, seeds and sampling settings with the
arrays. This archive is an analysis product; to resume sampling, keep the
pickled ``continue_from`` of each chain as well.

Other samplers
--------------

:py:func:`~spased.fitting.fitting.fit_model` with ``jax_hmc=True`` forwards
to ``run_jax_nuts``, for compatibility with Prospector scripts; calling the
functions above directly is clearer. The ensemble and nested samplers of
Prospector (emcee, dynesty) do not work with the scene model, and scale poorly
to its dimensions anyway.

The next page describes what to do with the samples (:doc:`results`).
