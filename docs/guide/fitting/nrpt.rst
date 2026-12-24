The sampler: non-reversible parallel tempering
==============================================

Suppose two combinations of stellar age and dust give nearly the same
colours. A chain can give very precise ages while staying in just one of
those solutions. Non-reversible parallel tempering (NRPT) runs copies of
the scene at a series of temperatures. Hotter copies can move between
solutions more easily. Exchanges with their neighbours can bring those
solutions to the cold end, where the images have their full weight.

``warmup`` and ``fit`` run :py:mod:`spased.inference.nrpt` (the sampler
chosen by ``sampler.method`` in the inference configuration). Each temperature
moves by reflective HMC in physical coordinates with its own scalable metric;
the hottest rung draws a fresh state from the reference distribution every
sweep. That distribution is the joint prior and must support exact draws for
your scene: ``prepared.report()`` says whether it does (see
:doc:`/technical/fitting/replica_exchange` if drawing a bounded continuity map
is slow, and ``sampler.nrpt.tempered_continuity`` in the configuration).

Warmup and production
---------------------

Warmup runs rounds of doubling length, none shorter than
``sampler.nrpt.min_round_sweeps`` (32). After each round the ladder is
respaced to equal swap rejection between neighbours, the number of rungs
follows the measured communication barrier, and each rung's metric is
rebuilt from the states it held. In the first half of every round each rung
tries random step sizes and trajectory lengths; their scores set the
distribution it uses afterwards. After the last round's first half the
ladder, the metrics and the step distributions are frozen together:
``warmup`` stops there, so you can read ``adapted.report()`` first.

Parameters whose component asks for it (``tage`` and ``tau`` of
``DelayedTauSFH``) are sampled in their logarithm. The priors do not change; see
:ref:`sampling-coordinate`. ``sampler.nrpt.coordinates: physical`` turns this off.

Production runs with everything frozen, in two parts. First the ladder
*explores* for ``sampler.nrpt.n_explore`` sweeps (by default as many as the last
warmup round, 1,024). Then ``n_chains`` chains (by default 16) *sample*: they
start from states the ladder's cold end held, evenly spaced over the
exploration, and move at full likelihood with the cold end's frozen kernel, without
swaps. The posterior is these chains. The ladder spends most of its work at
temperatures that are not the posterior; the chains spend all of it there.

The chains share the ladder's knowledge and its gaps. They sample well around
the solutions the ladder found, but cannot add one it missed. If chains sit in
separate solutions and never cross, the share of chains in each comes from only
16 starts: the affected quantities are then reported as unresolved. With
``sampler.nrpt.production: ladder`` the ladder itself is the production, and the
posterior is its cold end.

The random numbers depend only on the seed and the sweep, so stopping and
resuming, or asking a finished fit for more sweeps, continues the same chains
exactly.

Reading the ladder
------------------

.. figure:: /_static/figures/nrpt_swaps.svg
   :alt: Five rungs from reference to posterior. On even sweeps pairs zero–one and two–three attempt swaps. On odd sweeps pairs one–two and three–four attempt swaps.
   :width: 100%

   Five rungs for illustration. Arrows show attempted swaps. A replica that
   moves one rung on an even sweep can move on to the next on the odd sweep.

A *rung* has a fixed temperature during production. A *replica* moves
between rungs as exchanges succeed. The fit's report lists the round trips,
the barrier, the acceptance and the numerical rejections, and how many rungs
still descend from the starting scene at the end:

* **Can a solution travel along the whole ladder?** Few round trips, or a
  cold end still held only by descendants of the start, deserve a second
  run from a different solution (``warmup(initial, start=k,
  run="second")``), compared with :py:func:`~spased.fitting.compare_runs`.
* **How precise is the quantity you care about?** Read its row of the
  quantity table: the ESS counts all chains and comes from the largest of
  several autocorrelation estimates, one of them the spread between whole
  chains. "Unresolved" means the correlation outlasts what the estimators
  can measure within one chain.
* **Which states make a map?** ``posterior.samples()`` holds the stored
  :math:`\beta=1` states (one per chain every ``ExecutionConfig.keep_every``
  sweeps, equal weights) and the per-sweep traces of the named quantities;
  ``by_chain`` splits either into chains.

For the sampler's own records (every rung, every sweep, snapshots of the
whole ladder), load its checkpoint::

   from spased.inference import nrpt
   state = nrpt.load_checkpoint("my_fit/runs/main/nrpt.pkl")
   nrpt.nrpt_report(state)
   split = nrpt.ladder_split(state["prod"]["rep"], state["prod"]["swap"])   # fronts along the ladder
   chains = nrpt.load_chains("my_fit/runs/main/chains.pkl")                 # the chains that sample

``spased.dev.nrpt_physical`` is the development copy of the same sampler,
where changes are tried first; its checkpoints can be read with
``nrpt.load_checkpoint`` and continued with the development driver.

See :doc:`/technical/fitting/replica_exchange` for the metric choices and the
step and collision limits.
