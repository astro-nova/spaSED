Warming up a local NUTS chain
=============================

What this step does
-------------------

Each chain is first run for a while without keeping its draws. During this
time:

* the sampler chooses its step size, as large as possible while keeping most
  proposed steps accepted;
* the chain moves from its starting point (a best-fit solution) to the
  parameter values typical of the posterior. For bright pixels this is quick;
  for faint outer pixels, whose parameters are set mostly by the priors, it can
  take several hundred iterations, hence the default of 1000.

Then ``compare_chains`` checks the chains against each other.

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

Each warm-up shows a progress bar and ends with a short summary: the step size,
and over the last 100 iterations the acceptance rate, the average number of
leapfrog steps and the divergences. A warning is printed if many trajectories
reach ``max_tree_depth``.

A warm-up result holds only NumPy arrays and plain values, so it can be
pickled and sampled from in a later session.

What to look at
---------------

``compare_chains`` summarises each chain by the average of every parameter in
three regions of the galaxy (core, middle and outskirts, with equal numbers of
pixels) and reports:

* **Drift**: a chain whose regional averages still change between
  consecutive stretches of its trace has not settled. Warm it up longer, or
  extend it and discard the early part.
* **Groups**: chains that settled in clearly different places. Usually this
  means separate posterior regions, for example young and dusty versus old and
  dust-free outskirts. The sampler does not move between such regions, and
  their relative probabilities cannot be computed cheaply, so each region is
  sampled and reported on its own.

``full = compare_chains([w["trace"] for w in warmups.values()], model,
verbose=False)`` gives the full traces of the summaries
(``full["summaries"]["tage[outer]"]``, one row per chain) for plotting.

Slice moves
-----------

After every iteration, a few smooth patterns (a constant shift of one
parameter over the whole grid, or over one ring of the galaxy) get one extra
update that moves the whole pattern at once. NUTS moves such patterns slowly;
in a 69 × 69 test fit these updates doubled the number of independent samples
per hour of the slowest regional averages, for 7–18% more time per iteration.
They are on by default (``slice_moves="auto"``); ``slice_moves=None`` turns
them off.

How warm-up and the slice moves work: :doc:`/technical/fitting/sampling`.
