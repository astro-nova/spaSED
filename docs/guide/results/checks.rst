Checking the maps
=================

Convergence
-----------

``compare_chains`` reports R-hat and effective sample sizes of the regional
averages (:doc:`/guide/fitting/production`). For individual parameters,
standard tools work on the returned arrays, for example
`arviz <https://python.arviz.org>`_:

.. code-block:: python

   import arviz as az

   chains = np.stack([c[:n] for c in region_chains])          # (n_chains, n_samples, ndim)
   idata = az.from_dict(posterior={"logmass": chains[:, :, idx["logmass"]]})
   rhat = az.rhat(idata, method="rank")
   bulk_ess = az.ess(idata, method="bulk")
   tail_ess = az.ess(idata, method="tail")

At tens of thousands of dimensions, look at the distributions of R-hat and ESS
over pixels, and at a few trace plots (a bright central pixel, a faint outer
one, and the shared parameters), rather than at every parameter. Tail ESS
matters for interval endpoints; thinning does not repair poor mixing.

The maps themselves
-------------------

* **Uncertainty maps** should grow towards the faint outskirts. Where they
  stop growing, the spatial prior has taken over from the data.
* **Maps against the prior strength.** Refitting with the GMRF :math:`\lambda`
  a few times larger and smaller shows how much of the structure comes from
  the data (:doc:`/guide/spatial_priors/gmrf`).
* **Parameters near their prior bounds**, especially the emulator's training
  limits and the table grid edges, deserve a look: the posterior there may be
  shaped by the bound rather than by the data.
* **Residual images** without coherent structure in every band
  (:doc:`images`).
