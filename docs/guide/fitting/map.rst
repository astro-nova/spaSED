Finding a local MAP
===================

What this step does
-------------------

The fit first finds the most probable set of parameters, the *maximum a
posteriori* (MAP) point. This gives you a best-fit model to look at before
spending hours on sampling, and it gives the sampler its starting points.

A single optimisation can stop at a solution that is the best among nearby
parameter values but much worse than the best overall. In galaxy fits this
happens in particular in the faint outskirts, where the same colours can be
fitted by young, dusty populations or by old, dust-free ones, and the spatial
priors make a whole region switch together. Which solution an optimisation
reaches depends on where it starts. So the search starts from several points:

* your starting values, and
* nine more, in which every free parameter except ``logmass`` is set to a
  different value across its prior range (one value for the whole galaxy).

Each start is optimised in two stages: first ``logmass`` alone, so that the
model has the right brightness for the stellar populations it starts with,
then all parameters. The end points are then compared. Runs that end with the
same average parameters in the core, the middle and the outskirts of the
galaxy are counted as one solution. Solutions that can be joined by a straight
line along which the posterior does not drop are merged: the runs stopped at
different points of one set of equally good fits (for example, along the
degeneracy between ``tage`` and ``tau`` of a delayed-τ history). What remains are the *distinct solutions*; each is treated
separately from here on.

.. code-block:: python

   ms = run_multistart_optimize(obs_list, model, sm, spatial_priors=spatial_priors,
                                maxcor=100)

What to look at
---------------

A progress bar counts the starts. The printout then gives the number of
distinct solutions and, for each, its log-posterior relative to the best one,
the number of starts that reached it, and the regional averages (core, middle,
outskirts) that differ most between the solutions. ``verbose=2`` adds one line
per start (with the optimiser's termination message) and all regional
averages; all of them are also in ``ms["distinct"][k]["regional_means"]``. A solution reached by
several starts and clearly better than the others is the common case. Two or
more solutions with similar log-posteriors mean the data allow two
interpretations of part of the galaxy; both will be sampled.

The best solution is a good place to look at the fit before sampling:

.. code-block:: python

   info = diagnose_posterior(model, obs_list, sm, spatial_priors=spatial_priors,
                             theta=ms["best"]["theta_map"])

Per-band mean squared residuals (in units of the uncertainty) near one are a
useful check. Look at the residual images (:doc:`/guide/results/images`) for
structure, such as a PSF mismatch around a bright nucleus or a misaligned
band.

``success=False`` is common and harmless: in single precision, the optimiser
often stops on a failed line search at a usable optimum. Look instead for
starts whose log-posterior is far below the best.

The result
----------

A dictionary with:

``results``
   One entry per start, best first: ``label``, ``log_posterior``,
   ``theta_map``, ``u_map``, ``optimum`` (the solution it belongs to),
   ``distance_to_best``, ``success``, ``message``, ``n_iter``, and the full
   optimiser ``result``.
``best``
   The best entry. ``model.theta`` is left there.
``distinct``, ``n_distinct``
   One entry per distinct solution, with ``n_starts``, the number of starts
   that reached it.
``barriers``
   The largest drop of the log-posterior on the straight line between each
   pair of solutions.

Options
-------

.. list-table::
   :header-rows: 1
   :widths: 22 14 64

   * - Argument
     - Default
     - Meaning
   * - ``n_starts``
     - 10
     - number of starts, including your starting values
   * - ``tol``, ``maxiter``
     - 1e-4, 5000
     - when each optimisation stops. Do not loosen ``tol``: at 1e-3 the runs
       stop next to their starting points, and every start looks like a
       distinct solution
   * - ``n_recenter``
     - 1
     - restarts of each optimisation from its end point, which lets a run that
       stopped on a slow slope continue
   * - ``region_tol``
     - 0.2
     - how close (in prior widths) the regional averages of two runs must be
       to count as one solution
   * - ``barrier_tol``
     - 50
     - how far the log-posterior may drop between two solutions for them to be
       merged
   * - ``maxcor``
     - 10 (scipy's)
     - number of past gradients the optimiser remembers; 100 converges faster
       on large grids

How the starts, the grouping and the merging work, and the tests that set
these defaults: :doc:`/technical/fitting/multistart`.
