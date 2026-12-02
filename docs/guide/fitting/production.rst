Sampling with local NUTS
========================

What this step does
-------------------

The production run draws the posterior samples. It starts from a warm-up and
reuses its step size, reference and coordinates. One long chain per posterior
region is enough: the other chains in a region have already shown where their
starting points lead. It runs in chunks, each continuing the previous one
exactly, so that each chunk can be saved as soon as it finishes and the chain
can be extended later.

.. code-block:: python

   keep = [labels[group[0]] for group in cmp["groups"]]       # one chain per region
   draws = {label: [] for label in keep}
   state = {label: {"warmup_result": warmups[label]} for label in keep}
   for chunk in range(6):                                     # 6 x 500 draws per chain
       for label in keep:
           res, _ = run_jax_nuts(obs_list, model, sm, spatial_priors=spatial_priors,
                                 num_samples=500, **state[label])
           draws[label].append(res["samples"])
           state[label] = {"continue_from": res["continue_from"]}
           with open(f"chain_{keep.index(label)}_{chunk}.pkl", "wb") as f:
               pickle.dump({"samples": res["samples"],
                            "continue_from": res["continue_from"]}, f)

   chains = [np.concatenate(draws[label]) for label in keep]

``continue_from`` carries the final position, the advanced random state, the
step size and the coordinates. Do not rerun production from the same
``warmup_result`` to get more draws: that repeats the same chain. A second
long chain in a region, from its own warm-up, adds a check that the first is
not stuck.

How long to run
---------------

On one GPU the chains run one after another: a single chain already keeps the
GPU busy. Each iteration costs as many gradients as its trajectory has steps,
around 130 with good coordinates. In a 69 × 69 test fit (23 805 parameters) an
iteration took about 2.7 s, and the slowest quantities (regional averages of
age, metallicity and mass) had a few independent samples per 100 draws, so
about 3000 draws per region gave about 100 independent samples, enough for
medians and 68% intervals.

What to check
-------------

.. code-block:: python

   final = compare_chains(chains, model, obs_list, sm, spatial_priors=spatial_priors)

* **Tree-depth saturation** should be near 0, and the mean number of steps per
  iteration a few hundred at most. High saturation means the coordinates miss
  a direction (:doc:`/guide/tips/struggling_sampler`).
* **Divergences** warrant investigation, even if few. Try a higher
  ``target_acceptance`` (0.9) with a new warm-up, and check bounds. More
  draws do not fix them.
* **R-hat and effective sample size** of the regional averages
  (``final["group_rhat"]``, ``final["group_ess"]``). With one chain per
  region, R-hat compares the chain's two halves; it should be close to 1
  (below about 1.01–1.05), and the lowest ESS should be enough for what you
  report.
* **Regions**: with more than one, report each region separately. Pooling
  them would weight the regions by the number of chains that happened to land
  in each, which says nothing about their probabilities.

Options
-------

.. list-table::
   :header-rows: 1
   :widths: 28 14 58

   * - Argument
     - Default
     - Meaning
   * - ``num_warmup``, ``num_samples``
     - 1000, 1000
     - lengths of warm-up and production
   * - ``mass_chol``, ``coarse_correction``
     - None
     - the coordinates from ``prepare_sampling``
   * - ``warmup_only``, ``warmup_result``
     - False, None
     - split warm-up and production into two calls
   * - ``continue_from``
     - None
     - extend a previous production run
   * - ``init_jitter``, ``init_theta``
     - 0, None
     - start at the reference plus a random offset, or at another point
   * - ``slice_moves``
     - ``"auto"``
     - collective slice moves; ``None`` turns them off
   * - ``max_tree_depth``
     - 10
     - each iteration has at most :math:`2^{d}-1` steps
   * - ``target_acceptance``
     - 0.8
     - target acceptance for step-size tuning; raise it if there are
       divergences
   * - ``rng_seed``
     - 0
     - random seed

The result is a dictionary with ``samples`` (shape ``(num_samples, ndim)``, in
physical units), ``log_posterior`` (relative to the reference; add
``lnp_offset`` for absolute values), the per-iteration diagnostics
``acceptance_rate``, ``num_steps`` and ``divergences``,
``tree_depth_saturation``, the adapted ``step_size``, and ``continue_from``.
Warm-up draws are not in ``samples``; they are in the warm-up's ``trace``.

Keep the model, observations and spatial priors unchanged between a warm-up
and its production run: the log-posterior is rebuilt from them.
