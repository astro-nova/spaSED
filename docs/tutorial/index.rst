User's tutorial
===============

This tutorial walks through a complete spaSED fit, from a set of image
cutouts to posterior maps and fitted spectra. Each page covers one step and
can be read on its own, but they are written in the order in which you would
normally do things.

.. toctree::
   :maxdepth: 2

   installation
   observations
   spectral_models
   parameters
   parameter_reference
   spatial_priors
   fitting
   results
   seds
   tips

The shape of a fit
------------------

Every fit has the same ingredients, and each has its own page:

1. **A model grid and a list of observations** (:doc:`observations`). A
   :py:class:`~spased.models.pixel_grid.PixelGrid` defines the fine grid on
   which the galaxy is modelled, and one
   :py:class:`~spased.observation.image_observation.ImageObservation` per band
   holds the image, its uncertainty, mask, filter and PSF.
2. **A spectral model** (:doc:`spectral_models`). A
   :py:class:`~spased.spectral.SpectralModel` built from components (the
   stars, from the speculator emulator or from exact FSPS tables with a star
   formation history of your choice; nebular emission; dust; AGN) produces the
   spectrum of each model pixel. Named set-ups such as Prospector-α are
   available as presets.
3. **A parameter configuration** (:doc:`parameters`). Each parameter is either
   *spatial* (one value per model pixel) or *shared* (one value for the whole
   galaxy), and either *free* (with a prior) or *fixed*. These choices, together
   with the grid, define a
   :py:class:`~spased.models.jax_scene_model.JaxSceneModel`.
4. **Spatial priors** (:doc:`spatial_priors`), which link neighbouring pixels
   so that the maps are regularised. They live, with the per-parameter
   priors, in :py:mod:`spased.priors`.
5. **The fit itself** (:doc:`fitting`): a maximum a posteriori (MAP)
   optimisation from several starts, sampler coordinates built at a reference
   point (per-pixel blocks plus a coarse-grid correction), a warmup of one
   chain per start, and long runs of the No-U-Turn Sampler (NUTS) in each
   posterior region the warmups found.
6. **The results** (:doc:`results` and :doc:`seds`): maps of each parameter
   and their uncertainties, derived quantities such as star formation rates,
   model images and residuals, and the spectra and photometry of individual
   pixels or apertures.

In code, the whole sequence is short. Here is a fit of optical to near-IR
images, which later pages take apart step by step:

.. code-block:: python

   import numpy as np
   from spased import priors
   from spased.models import JaxSceneModel, PixelGrid, initialize_logmass_from_image
   from spased.priors import GMRFPrior
   from spased.observation import ImageObservation
   from spased.spectral import SpectralModel, SpeculatorContinuum, NebularLines, DustAttenuation
   from spased.fitting import (run_multistart_optimize, prepare_sampling, run_jax_nuts,
                               compare_chains)

   MODEL_DIR = "/path/to/speculator/trained_models/prospector_alpha"   # in your speculator clone
   T = lambda lo, hi: priors.TopHat(mini=lo, maxi=hi)

   # 1. The model grid, and one observation per band covering the same field
   grid = PixelGrid(n_x=40, n_y=40, pixel_scale=0.05)
   obs_list = [
       ImageObservation(flux=f160w_sci, uncertainty=f160w_err, mask=f160w_bad,
                        filter_name="wfc3_ir_f160w", psf=f160w_psf,
                        pixel_scale=0.1, model_pixel_scale=grid.pixel_scale,
                        zeropoint=25.95, error_floor=0.02),
       # ... one per band
   ]

   # 2. The per-pixel spectral model (the emulator; SSPStars(basis="bins", zred=1.2)
   #    would give exact FSPS stars instead, see "Choosing a spectral model")
   sm = SpectralModel(
       [SpeculatorContinuum(MODEL_DIR, intrinsic=True, max_resolution=500),
        NebularLines(),
        DustAttenuation("kc13")],
       param_ties={"gas_logz": "logzsol"})

   # 3. Parameters: which vary per pixel, which are fitted, and their starting values
   zred = 1.2
   _, logmass_init, _ = initialize_logmass_from_image(obs_list[0], grid, band="i", zred=zred)
   shared, spatial = sm.scene_configs(
       spatial=["logmass", "logzsol", "logsfr_ratios", "dust2"],
       free={"logmass": T(4, 12), "logzsol": T(-1.98, 0.19),
             "logsfr_ratios": T(-5, 5), "dust2": T(0, 4)},
       init={"logmass": logmass_init, "zred": zred, "logzsol": -0.5, "dust2": 0.3})
   model = JaxSceneModel(shared, spatial, grid)

   # 4. Spatial priors
   spatial_priors = [GMRFPrior(smoothing={"logmass": 750, "logzsol": 200, "logsfr_ratios": 600})]

   # 5. MAP from several starts (inspect ms), then the sampler coordinates
   ms = run_multistart_optimize(obs_list, model, sm, spatial_priors=spatial_priors,
                                maxiter=10000, tol=1e-6, maxcor=100)
   prep = prepare_sampling(obs_list, model, sm, ms, spatial_priors=spatial_priors)

   # 6. Warm up one chain per start, look at the traces, then sample
   warmups = [run_jax_nuts(obs_list, model, sm, spatial_priors=spatial_priors,
                           mass_chol=prep["mass_chol"],
                           coarse_correction=prep["coarse_correction"], warmup_only=True,
                           **{k: v for k, v in start.items() if k != "label"})[0]
              for start in prep["chain_starts"]]
   cmp = compare_chains([w["trace"][-300:] for w in warmups], model)
   result, _ = run_jax_nuts(obs_list, model, sm, spatial_priors=spatial_priors,
                            warmup_result=warmups[cmp["groups"][0][0]], num_samples=2000)

   # 7. Posterior maps (of the first region found)
   idx = model.theta_index
   logmass = result["samples"][:, idx["logmass"]].reshape(-1, grid.n_y, grid.n_x)
   logmass_median = np.median(logmass, axis=0)

Conventions used throughout
---------------------------

A few conventions hold everywhere in the library, and it helps to know them
from the start:

* **Fluxes are in maggies** (1 maggie = 3631 Jy, so that
  :math:`m_{\rm AB} = -2.5 \log_{10} f`). Images in counts are converted with
  a ``zeropoint``.
* **Masks use** ``True`` **for bad pixels** when you pass them in. Internally
  the mask is inverted, so ``obs.mask`` is ``True`` for good pixels.
* **Pixel scales and offsets are in arcseconds**, and positions are ``(y, x)``
  pairs.
* **Logarithmic parameters are base 10** unless their name says otherwise:
  ``logmass``, ``logzsol``, ``gas_logz``, ``logsfr_ratios``.
* **Parameter maps are stored pixel by pixel in row-major order**, so a
  spatial parameter's slice of the parameter vector reshapes directly to
  ``(n_y, n_x)``, or ``(n_y, n_x, N)`` for a parameter with ``N`` values per
  pixel.
* **Precomputed tables live in** ``$SPASED_DATA`` (``~/.spased`` by default)
  and are found by the parameters they were built with; see
  :doc:`spectral_models`.

The examples on the following pages assume these imports and helpers:

.. code-block:: python

   import numpy as np
   from spased import priors
   from spased.priors import GMRFPrior, RadialAGNPrior
   from spased.models import JaxSceneModel, PixelGrid, initialize_logmass_from_image
   from spased.observation import ImageObservation
   from spased.spectral import (SpectralModel, SpeculatorContinuum, SSPStars, presets,
                                NebularLines, NebularContinuum, DustAttenuation,
                                DustEmission, AGNTorus, AGNDisk, AGNLines, AGNBroadLines)
   from spased.fitting import (run_multistart_optimize, prepare_sampling, run_jax_nuts,
                               compare_chains, profile_forward_model, diagnose_posterior)

   MODEL_DIR = "/path/to/speculator/trained_models/prospector_alpha"   # in your speculator clone
   T = lambda lo, hi: priors.TopHat(mini=lo, maxi=hi)

``T`` is only a short name for a top-hat prior, which suits the many
parameters that have physical or training limits.
