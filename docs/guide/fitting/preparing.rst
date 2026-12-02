Preparing a local NUTS chain
============================

What this step does
-------------------

The sampler (the No-U-Turn Sampler, NUTS) changes all parameters together at
every step, using the gradient of the posterior. It takes steps of one size in
every direction, so it is efficient only if the posterior is about equally
wide in every direction. In a galaxy fit it is not:

* within one pixel, mass, age, dust and metallicity are strongly correlated:
  increasing the age can be compensated by decreasing the dust;
* bright pixels are measured far more precisely than faint ones;
* smooth changes spread over many faint pixels, such as making the whole
  outskirts slightly older, are much less constrained than a change in one
  bright pixel.

``prepare_sampling`` measures these widths at the best fit and builds a
change of coordinates in which they are similar. It has three parts:

1. **A reference point.** The best fit often puts parameters of faint pixels
   exactly on a bound of their prior (``dust2 = 0``, say), where the widths
   cannot be measured. The reference is moved slightly away from the bounds,
   to the most probable point in the sampler's own coordinates.
2. **One correction per pixel**, for the correlations between that pixel's
   parameters.
3. **One correction for smooth patterns** over groups of pixels
   (``patch`` × ``patch`` cells), for the widths that the per-pixel corrections
   miss.

.. code-block:: python

   prep = prepare_sampling(obs_list, model, sm, ms, spatial_priors=spatial_priors)

It prints one line per part: the log-posterior of the reference point, a
warning if the corrections show a problem, and the condition number with the
expected number of sampler steps per iteration and the ``max_tree_depth`` it
needs. ``verbose=2`` prints the full output of each part.

These are changes of coordinates only: they affect how fast the sampler
moves, never the posterior itself.

What to look at
---------------

* **The condition number**, the ratio of the widest to the narrowest direction
  of the posterior after the corrections. About 100 is good; thousands mean
  long, slow sampler steps. With ``verbose=2`` the printout names the
  parameters and pixels of the widest and narrowest directions.
* **A negative smallest eigenvalue** means the reference is not a proper
  maximum; rerun with a larger ``maxiter`` in ``reference_kwargs``.
* **Near-singular blocks** (``n_jittered``) should be close to zero.

The result
----------

``mass_chol``, ``coarse_correction``
   The two corrections, passed to ``run_jax_nuts``.
``reference``
   The reference point; ``model.theta`` is left there.
``assessment``
   The condition number and the extreme directions.
``chain_starts``
   The chains to run: one from each distinct solution of the MAP search, as
   dictionaries of ``run_jax_nuts`` arguments with a ``label``.
   ``n_reference_chains=1`` adds a chain from the reference with a random
   offset, which is worth it when there is only one distinct solution.

Options
-------

.. list-table::
   :header-rows: 1
   :widths: 24 12 64

   * - Argument
     - Default
     - Meaning
   * - ``patch``
     - 5
     - size of the cells of the smooth-pattern correction, in model pixels
   * - ``n_reference_chains``
     - 0
     - extra chains started from the reference
   * - ``reference_kwargs``
     - None
     - options of the reference optimisation (e.g. ``maxiter``)
   * - ``gn_kwargs``
     - None
     - options of the per-pixel estimate; ``{"w_chunk": 128}`` if it runs out
       of GPU memory

How the corrections are estimated and why they work:
:doc:`/technical/fitting/preconditioning`.
