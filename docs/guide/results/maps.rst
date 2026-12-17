Parameter maps
==============

Spatial parameters are stored pixel by pixel in row-major order, so each one
reshapes directly into a stack of maps:

.. code-block:: python

   samples = posterior.export()["theta"]            # equally weighted posterior states (stage 5)
   idx = model.theta_index
   ny, nx = grid.n_y, grid.n_x

   logmass = samples[:, idx["logmass"]].reshape(-1, ny, nx)
   tage = samples[:, idx["tage"]].reshape(-1, ny, nx)
   sfr_ratios = samples[:, idx["logsfr_ratios"]].reshape(-1, ny, nx, 6)   # continuity SFH

   logmass_med = np.median(logmass, axis=0)
   lo, hi = np.percentile(logmass, [16, 84], axis=0)
   logmass_err = 0.5 * (hi - lo)

   dust_index = np.median(samples[:, idx["dust_index"]])     # a shared parameter

Fixed parameters are not in the samples; their values are in
``model.params``. To look at a single point, such as the MAP, set it on the
model and read the maps back:

.. code-block:: python

   model.set_parameters(ms["best"]["theta_map"])
   logzsol_map = model.get_pixel_map("logzsol")          # (ny, nx)

The median of each parameter separately is not, in general, a point of the
posterior; for derived quantities, compute the quantity for every sample and
summarise afterwards (:doc:`derived`).

Integrated quantities are sums over pixels, done per sample:

.. code-block:: python

   total_logmass = np.log10((10**logmass).sum(axis=(1, 2)))     # one value per sample
   print(np.percentile(total_logmass, [16, 50, 84]))

``logmass`` is the mass *formed* in each pixel. The mass in living stars and
remnants today is lower, by the mass returned to the interstellar medium by
evolved stars (roughly 40% for an old population with a Chabrier IMF);
``SSPStars`` provides it as the quantity ``mass_surviving`` (:doc:`derived`).

Parameter maps belong to the model grid. A fine grid does not mean each
displayed pixel is independently resolved: neighbouring pixels share
information through the PSF and the spatial priors.

.. note::

   Figure to add: posterior median and uncertainty maps from the
   :doc:`/guide/quickstart` fit, next to the TNG truth.
