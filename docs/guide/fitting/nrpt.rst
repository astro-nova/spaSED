Fitting with physical-coordinate NRPT
=====================================

Suppose two combinations of stellar age and dust give nearly the same
colours. A chain can give very precise ages while staying in just one of
those solutions. Non-reversible parallel tempering (NRPT) runs copies of
the scene at a series of temperatures. Hotter copies can move between
solutions more easily. Exchanges with their neighbours can bring those
solutions to the cold end, where the images have their full weight.

The physical-coordinate sampler in ``spased.dev.nrpt_physical`` is a
development workflow. Start with the same prepared images and spatial
initialisation as the :doc:`six-stage fit <index>`. From there, this driver
runs its own warmup and production. Use it when you want to inspect the
cold chain and see how solutions travel along the ladder. For a fit with
frozen regions and an estimate of their relative probabilities, continue
with ``warmup(initial)``, ``explore(adapted)`` and ``sample(discovery)``.

From a starting map to a run
----------------------------

Here ``prepared`` and ``initial`` are your results from stages 1 and 3. The
stage-3 reference gives the cold end a scene that already fits the overall
brightness of the images. The hot end gets a fresh draw from the reference
distribution every sweep. By default that distribution is the joint prior and
must support exact draws for your scene. See :doc:`/technical/fitting/replica_exchange`
if drawing a bounded continuity map is slow.

.. code-block:: python

   from pathlib import Path
   from spased.dev import nrpt_physical as nr
   from spased.dev.smc_mutation import scene_target

   model = prepared.model
   start = initial.starts[-1]
   model.set_parameters(start)
   target = scene_target(prepared.observations, model, model.components,
                         model.spatial_priors, preconditioners="identity")
   path = Path(prepared.workdir) / "nrpt_physical.pkl"
   settings = nr.NRPTSettings()
   state = nr.run_nrpt(target, settings, init_theta=start,
                       checkpoint_path=str(path), time_budget=3600)

``preconditioners="identity"`` skips building the coordinate transforms
used by the six-stage sampler. NRPT builds its own metric for each
temperature. The time budget is in seconds for this call. If
``state["status"] == "stopped"``, repeat the call with the same scene,
reference, settings and path to continue. You can change ``keep_every``
and ``snapshot_every`` on resume to change how often states are saved.

Reading the ladder
------------------

.. figure:: /_static/figures/nrpt_swaps.svg
   :alt: Five rungs from reference to posterior. On even sweeps pairs zero–one and two–three attempt swaps. On odd sweeps pairs one–two and three–four attempt swaps.
   :width: 100%

   Five rungs for illustration. Arrows show attempted swaps. A replica that
   moves one rung on an even sweep can move on to the next on the odd sweep.

A *rung* has a fixed temperature during production. A *replica* moves
between rungs as exchanges succeed. After production, start with the report::

   if state["status"] == "done":
       report = nr.nrpt_report(state, target)

* **Can a solution travel along the whole ladder?** Look at round trips and
  rejection between neighbouring rungs. ``nr.origin_profile(state)`` shows
  how often each rung holds descendants of the starting scene, the initial
  reference draws and the continuing hot-end refreshes. A cold end populated
  only by descendants of the start deserves a second run from a different
  solution, even if its local acceptance looks good.
* **How precise is the quantity you care about?** Look at the cold-rung
  effective sample size (ESS) for that quantity. The batch-means estimate
  accounts for correlation between successive sweeps. Compare, for example,
  mean age and mean dust across independent starts as well as within each
  run. Within-chain ESS measures precision in the part of the posterior
  the chain visited.
* **Which states make a map?** After production,
  ``state["prod"]["cold"]`` contains the saved physical parameter vectors
  at :math:`\beta=1`, with equal weights. The default is one vector per ten
  sweeps. ``state["prod"]["cold_sweep"]`` gives their sweep numbers.
  Warmer rungs and warmup snapshots help explain how the sampler got there.
  The notebook cell ``scripts/cells/nrpt_result_plots_cell.py`` makes maps,
  SEDs and image comparisons from the checkpoint.

See :doc:`/technical/fitting/replica_exchange` for the metric choices, the
step and collision limits, and how to place a broad continuity prior on the
temperature ladder.
