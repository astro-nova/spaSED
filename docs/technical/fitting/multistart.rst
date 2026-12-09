The multi-start MAP
===================

.. note::

   Draft, written from the implementation
   (:py:func:`~spased.fitting.jax_sampling.run_multistart_optimize`) and the
   investigation that set its defaults.

A single L-BFGS-B optimisation from the user's starting values can stop in a
local optimum far below the best one. In the fit that motivated the
multi-start search, the optimisation from the pipeline's initialization
stopped about 1750 in log-posterior below the optimum reached from every
other start. Separate optima are also real features of these posteriors: in
the faint outskirts, broadband colours can be explained by young, dusty
populations or by old, dust-free ones, and the spatial priors hold each pixel
close to its neighbours, so a whole region switches between the two
explanations together. The multi-start search finds these optima, so that
each can be sampled, and finds the best of them, where the sampler's
coordinates are built.

The starts
----------

:py:func:`~spased.fitting.jax_sampling.make_map_starts` returns the current
parameters and ``n_starts - 1`` dispersed starts (ten in total by default).
In each dispersed start, every free parameter except those in ``keep``
(default ``logmass``) is set to a quantile of its prior. The quantiles are
stratified across starts (a Latin hypercube over the central
:math:`1 - 2\times` ``margin`` of each prior, ``margin=0.05``):

* a spatial parameter gets one value across the whole grid;
* a shared parameter gets its own quantile (``shared=True``);
* a parameter with several components per pixel gets the same quantile for
  every component (put it in ``keep`` to leave it at its starting values).

Nothing in this design refers to particular parameters. Whatever
degeneracies the model has (age and dust, ``tage`` and ``tau``, AGN
luminosity and stellar mass) are covered by the spread of the parameters
involved. ``logmass`` is kept because the first optimisation stage refits it.

The staged optimisation
-----------------------

Each start is optimised in two stages. The first frees only
``stage1_free`` (default ``logmass``): a dispersed start changes the
stellar populations, and with them the mass-to-light ratio, by up to orders of
magnitude, so the model images are far off in normalisation. Fitting the
normalisation first brings every start to a comparable point before all
parameters move. The second stage frees everything.

Both stages use :py:func:`~spased.fitting.jax_sampling.run_jax_optimize`
(:doc:`optimization`) with ``tol=1e-4``, ``maxiter=5000`` and one
re-centring round. L-BFGS-B stops when one iteration improves the objective
by less than ``tol`` relative to its size; the re-centring round restarts
the optimiser on an objective of order one, so a run that stopped on a slow
slope continues. In the fit that set these defaults:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Settings
     - Outcome
   * - ``tol=1e-3``
     - Runs stopped after 30–100 iterations next to their starting points;
       every start looked like a distinct optimum.
   * - ``tol=1e-4``, no re-centring
     - Stopped about 350 in lnP short of the optimum.
   * - ``tol=1e-4``, one round
     - Reached the best optimum to within 2 in lnP of ``tol=1e-6``, in about
       half the time.

In float32, L-BFGS-B often ends on a failed line search before its gradient
tolerance, so ``success`` can be False at a usable optimum. The optima are
used as chain starts and to build the reference, not as estimates; the
termination messages and projected-gradient norms are reported so that a run
that stopped early is visible.

Grouping the optima
-------------------

The optima are sorted by log-posterior and grouped. With
``group_by="regions"`` (default), each optimum is summarised by its
*regional means*: the mean of every free spatial parameter (and component)
over three annuli of equal pixel count around the ``logmass``-weighted centre
(core, middle, outer), plus every free shared parameter. Two optima are the
same when all of these agree within ``region_tol=0.2`` prior scales
(:math:`s`, the half-width of the central 68% of the prior). Regional means
are robust to loose convergence, which leaves endpoints of one optimum with
different pixel-level details and log-posteriors. In the motivating fit, the
two posterior regions differed by 1–2 prior scales in the outer-annulus age
and dust.

``group_by="pixels"`` uses the older criterion: log-posteriors within
``lnp_tol=10`` and an RMS difference over all parameters below
``theta_tol=0.1`` prior scales. It suits tightly converged optimisations.

Merging optima on one ridge
---------------------------

Grouping by regional means still separates optima that lie on one flat
degeneracy, where runs stop at different points: the ``tage``–``tau`` ridge
of a delayed-τ history once ``tau`` is much longer than ``tage``, or the
trade-off between AGN luminosity and stellar mass. With
``merge_connected=True``, the physical log-posterior is evaluated at
``n_path=11`` points on the straight line between each pair of grouped
optima (in physical parameters, so the path stays inside the prior box). Two
optima whose path never dips more than ``barrier_tol=50`` below the lower
endpoint are merged. In the motivating fit, points on one ``tage``–``tau``
ridge differed by tens in lnP, while separate posterior regions differed by
hundreds to thousands.

A dip on the straight line shows only that this path crosses a barrier, not
that every path does, so the check errs on the side of keeping optima apart.
The largest dip between each pair is returned in ``barriers``.

What it cannot detect
---------------------

The search finds the optima that its starts lead to. A posterior region with
a small basin of attraction, or one reached only by changing a parameter in
``keep``, can be missed. Separate chains from the distinct optima, compared
by :py:func:`~spased.fitting.diagnostics.compare_chains` after warm-up,
are the check that the regions found are the ones the sampler settles in
(:doc:`sampling`). The relative weights of distinct regions are not computed
(:doc:`sampling`).
