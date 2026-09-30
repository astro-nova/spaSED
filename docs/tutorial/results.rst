Exploring the results
=====================

The sampler returns ``result["samples"]``, an array of shape
``(n_samples, ndim)`` in physical units, with the parameter layout of
``model.theta_index``. This page shows how to turn it into parameter maps,
derived quantities such as star formation rates, model images and residuals,
and convergence checks. Spectra and photometry of individual pixels and
apertures are on the next page (:doc:`seds`).

Parameter maps
--------------

Spatial parameters are stored pixel by pixel in row-major order, so each one
reshapes directly into a stack of maps:

.. code-block:: python

   samples = result["samples"]
   idx = model.theta_index
   ny, nx = grid.n_y, grid.n_x

   logmass = samples[:, idx["logmass"]].reshape(-1, ny, nx)
   dust2 = samples[:, idx["dust2"]].reshape(-1, ny, nx)
   sfr_ratios = samples[:, idx["logsfr_ratios"]].reshape(-1, ny, nx, 6)

   logmass_med = np.median(logmass, axis=0)
   lo, hi = np.percentile(logmass, [16, 84], axis=0)
   logmass_err = 0.5 * (hi - lo)

   dust_index = np.median(samples[:, idx["dust_index"]])     # a shared parameter

Fixed parameters are not in the samples; their values are in
``model.params``. To look at a single point, such as the MAP or the posterior
median, set it on the model and read the maps back:

.. code-block:: python

   model.set_parameters(np.median(samples, axis=0))
   logzsol_map = model.get_pixel_map("logzsol")          # (ny, nx)
   sfh_cube = model.get_pixel_map("logsfr_ratios")       # (ny, nx, 6)

Keep in mind that the median of each parameter separately is not a point of
the posterior in general, and for derived quantities it is better to compute
the quantity for every sample and summarise afterwards, as below.

``logmass`` is the mass *formed* in each pixel. The mass in living stars and
remnants today is lower, by the mass returned to the interstellar medium by
evolved stars (roughly 40% for an old population with a Chabrier IMF).

Maps of the total and integrated quantities are simple sums over pixels, done
per sample:

.. code-block:: python

   total_logmass = np.log10((10**logmass).sum(axis=(1, 2)))     # one value per sample
   print(np.percentile(total_logmass, [16, 50, 84]))

Star formation rates and ages
-----------------------------

The SFR in each age bin follows from ``logmass`` and ``logsfr_ratios``
through the continuity star formation history. The same functions the model
uses give it for every sample and pixel at once:

.. code-block:: python

   from prospect.spectral import zred_to_agebins, continuity_ln_sfrs

   agebins = zred_to_agebins(zred, 7)                        # (7, 2), log10(yr); bin 0 is 0-30 Myr
   ln_sfr = continuity_ln_sfrs(logmass.reshape(-1), sfr_ratios.reshape(-1, 6), agebins)
   sfr = np.exp(ln_sfr).reshape(-1, ny, nx, 7)               # Msun/yr per pixel, per bin

   sfr_30 = np.median(sfr[..., 0], axis=0)                   # SFR over the last 30 Myr

For the SFR averaged over the last 100 Myr, weight the first two bins (0–30
and 30–100 Myr) by their durations:

.. code-block:: python

   dt = 10**agebins[:2, 1] - 10**agebins[:2, 0]              # years
   sfr_100 = (sfr[..., :2] * dt).sum(-1) / dt.sum()          # (n_samples, ny, nx)
   log_ssfr_100 = np.log10(sfr_100) - logmass                # specific SFR per pixel
   sfr_100_med = np.median(sfr_100, axis=0)

The first bin's lower edge is stored as 0 in log10(yr), that is 1 yr, which
makes no practical difference to ``dt``.

For other averaging times and for mass-weighted ages,
``prospect.plotting.sfh`` has vectorised helpers that work on the flattened
samples (the SFR period is in Gyr and the ages are returned in Gyr):

.. code-block:: python

   from prospect.plotting.sfh import nonpar_recent_sfr, nonpar_mwa

   lm, rat = logmass.reshape(-1), sfr_ratios.reshape(-1, 6)
   sfr_1gyr = nonpar_recent_sfr(lm, rat, agebins, sfr_period=1.0).reshape(-1, ny, nx)
   mwa = nonpar_mwa(lm, rat, agebins, chunksize=100_000).reshape(-1, ny, nx)

With many samples and pixels these arrays get large; ``chunksize`` bounds the
memory, or you can thin the samples first.

Model images and residuals
--------------------------

:py:meth:`~prospect.models.jax_scene_model.JaxSceneModel.predict` returns the
model image of every band for a parameter vector, on each image's own pixel
grid, after the PSF convolution and pixel integration:

.. code-block:: python

   theta_med = np.median(samples, axis=0)
   model_images, _ = model.predict(theta_med, obs_list, sm)
   for obs, im in zip(obs_list, model_images):
       chi = np.where(obs.mask, (obs.flux - np.asarray(im)) / obs.uncertainty, np.nan)
       print(f"{obs.filter_name:20s} rms chi = {np.sqrt(np.nanmean(chi**2)):.2f}")

The :math:`\chi` maps are the most direct check of a fit. Coherent structure
in them usually means something specific: a ring or a dipole around a bright
nucleus points to a PSF that is too narrow, too wide or off-centre; a gradient
across the image to a background or alignment problem; and a residual that is
the same shape as the galaxy in one band only, to a zeropoint or filter
issue.

:py:meth:`~prospect.models.jax_scene_model.JaxSceneModel.predict_model_grid`
returns the images on the fine model grid, before the PSF and pixel
integration. These are the model's view of what is physically there in each
band, at the resolution of the model grid:

.. code-block:: python

   fine_images, _ = model.predict_model_grid(theta_med, obs_list, sm)   # one (ny, nx) per band

For a data/model/residual display, share the flux scale of the first two
panels and use a symmetric residual scale. For example, after ``predict``
has prepared the internal good-pixel masks:

.. code-block:: python

   import matplotlib.pyplot as plt

   b = 0
   obs, prediction = obs_list[b], np.asarray(model_images[b])
   good = obs.mask
   vmin, vmax = np.percentile(obs.flux[good], [1, 99])
   chi = np.where(good, (obs.flux - prediction) / obs.uncertainty, np.nan)
   fig, axes = plt.subplots(1, 3, figsize=(10, 3), layout="constrained")
   for ax, arr, title in zip(axes[:2], [obs.flux, prediction], ["Data", "Model"]):
       im = ax.imshow(np.where(good, arr, np.nan), origin="lower",
                      vmin=vmin, vmax=vmax)
       ax.set_title(title)
   fig.colorbar(im, ax=list(axes[:2]), label="maggies / observed pixel")
   residual = axes[2].imshow(chi, origin="lower", cmap="RdBu_r", vmin=-5, vmax=5)
   axes[2].set_title("(Data - model) / uncertainty")
   fig.colorbar(residual, ax=axes[2], label="standardized residual")
   fig.savefig("image_residuals.pdf", bbox_inches="tight")

These axes are observed pixel indices, not sky coordinates. A display limit
clips colors only, not data used in the fit. Use common angular extents when
comparing bands with different pixel scales. Parameter maps belong to the
model grid and should be labeled separately; a fine grid does not imply that
each displayed pixel is independently resolved (:doc:`observations`).

To see how well the posterior as a whole reproduces the data, compute the
images for a few dozen random samples and look at the spread; both methods
accept any parameter vector.

Spectra and physical quantities of the pixels
---------------------------------------------

After setting the model's parameters, the spectral model can be evaluated on
its own for every pixel. This gives the rest-frame spectrum of each pixel and
the physical quantities that the components pass to each other, such as the
recent SFR, the bolometric luminosity or the dust mass:

.. code-block:: python

   model.set_parameters(theta_med)
   out = sm.evaluate(model.params, n_pix=grid.n_pix)
   lnu = out.lnu.reshape(ny, nx, -1)                     # rest-frame L_nu [Lsun/Hz], lines not included
   sfr_young = out.quantities["stellar.sfr_young"]       # (n_pix, 2): mean SFR in 0-10 and 10-20 Myr
   # with DustEmission in the model:
   # log_mdust = out.quantities["dust_emission.log_dust_mass"].reshape(ny, nx)

``sm.describe()`` lists the quantities each component provides; they appear in
``out.quantities`` as ``"<component>.<quantity>"``. For maps of such a quantity
with uncertainties, evaluate it for a set of posterior samples in the same way.

Convergence
-----------

There are no built-in R-hat or effective-sample-size routines; standard tools
work on the returned arrays. Run a few chains with different seeds (each with
its own warmup, see :doc:`fitting`), stack their samples to
``(n_chains, n_samples, ndim)``, and compute the statistics for the parameters
you care about, for example with `arviz <https://python.arviz.org>`_:

.. code-block:: python

   import arviz as az

   chains = np.stack([r["samples"] for r in results])          # (n_chains, n_samples, ndim)
   sel = idx["logmass"]
   rhat = az.rhat(az.convert_to_dataset(chains[:, :, sel]))
   ess = az.ess(az.convert_to_dataset(chains[:, :, sel]))

For named variables and distinct bulk/tail diagnostics, an explicit
`ArviZ InferenceData <https://python.arviz.org/en/v0.22.0/api/generated/arviz.from_dict.html>`_
keeps the chain and draw axes clear:

.. code-block:: python

   idata = az.from_dict(posterior={"logmass": chains[:, :, idx["logmass"]]})
   rhat = az.rhat(idata, method="rank")
   bulk_ess = az.ess(idata, method="bulk")
   tail_ess = az.ess(idata, method="tail")

Rank-normalized split R-hat near one (commonly below 1.01) is a useful
screen, not proof of convergence. Assess ESS and Monte Carlo error for the
quantities you will report, including integrated mass and SFR and faint
pixels. Tail ESS matters for interval endpoints. Compare traces across
chains and check for stuck or separated solutions; thinning does not repair
poor mixing. See the
`diagnostic discussion <https://mc-stan.org/learn-stan/diagnostics-warnings.html>`_.

At tens of thousands of dimensions it is practical to look at the
distributions of R-hat and ESS over pixels, and at a few trace plots of
individual pixels (a bright central pixel, a faint outer one, and the
shared parameters), rather than at every parameter.

A few things worth checking in the maps themselves:

* **Uncertainty maps** should grow towards the faint outskirts. Where they
  stop growing, the spatial prior has taken over from the data.
* **Maps against the prior strength.** Refitting with the GMRF :math:`\lambda`
  a few times larger and smaller shows how much of the structure comes from
  the data.
* **Parameters near their prior bounds**, especially the emulator's training
  limits, deserve a look: the posterior there may be shaped by the bound
  rather than by the data.
