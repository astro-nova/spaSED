Usage
=====

This page shows the end-to-end workflow. For the algorithmic rationale
behind each step, see :doc:`algorithm/index`.

NumPy + emcee (small grids)
---------------------------

.. code-block:: python

   import numpy as np
   from prospect.models import SceneModel, PixelGrid
   from prospect.models import priors
   from prospect.observation import ImageObservation
   from prospect.sources import SpeculatorBasis
   from prospect.fitting import fit_model

   # 1. Define the model pixel grid
   grid = PixelGrid(n_x=20, n_y=20, pixel_scale=0.05)   # 0.05"/pix

   # 2. Configure parameters
   shared = {
       "zred": {"N": 1, "isfree": True, "init": 0.5,
                "prior": priors.Uniform(mini=0.0, maxi=2.0)},
   }
   spatial = {
       "logmass": {"N": 1, "isfree": True, "init": 8.0,
                   "prior": priors.Uniform(mini=5.0, maxi=12.0)},
       "logzsol": {"N": 1, "isfree": True, "init": -0.5,
                   "prior": priors.Uniform(mini=-2.0, maxi=0.2)},
       "logsfr_ratios": {"N": 6, "isfree": True, "init": 0.0,
                         "prior": priors.Normal(mean=0.0, sigma=0.3)},
       "dust2": {"N": 1, "isfree": True, "init": 0.3,
                 "prior": priors.Uniform(mini=0.0, maxi=4.0)},
   }

   # 3. Build the forward model
   model = SceneModel(shared, spatial, grid)

   # 4. Load observations (one ImageObservation per filter)
   obs_list = [
       ImageObservation(
           flux=hst_f160w_image,  uncertainty=hst_f160w_unc,
           mask=hst_f160w_mask,   filter_name="wfc3_ir_f160w",
           psf=hst_psf,           pixel_scale=0.13,
           model_pixel_scale=0.05, zeropoint=25.0,
       ),
       ImageObservation(
           flux=irac_ch1_image, uncertainty=irac_ch1_unc,
           mask=irac_ch1_mask,  filter_name="spitzer_irac_ch1",
           psf=irac_psf,        pixel_scale=0.6,
           model_pixel_scale=0.05,
       ),
   ]
   [obs.rectify() for obs in obs_list]

   # 5. Neural SED emulator
   sps = SpeculatorBasis(model_dir="trained_models/prospector_alpha")

   # 6. Fit
   output = fit_model(obs_list, model, sps,
                      optimize=True, emcee=True,
                      nwalkers=256, niter=500)

JAX + NUTS (large grids)
------------------------

.. code-block:: python

   from prospect.models import JaxSceneModel, PixelGrid, priors
   from prospect.models.spatial_priors import (
       GMRFPrior, RadialAGNPrior, SpatialPriorSet)
   from prospect.models.initialization import initialize_logmass_from_image
   from prospect.observation import ImageObservation
   from prospect.sources import JaxSpeculatorBasis
   from prospect.fitting import run_jax_nuts

   grid = PixelGrid(n_x=20, n_y=20, pixel_scale=0.05)
   # (shared / spatial config as above)

   model = JaxSceneModel(shared, spatial, grid)
   sps = JaxSpeculatorBasis(model_dir="trained_models/prospector_alpha")

   # Spatial priors — smoothing on mass, metallicity, SFH; none on dust
   gmrf = GMRFPrior(smoothing={"logmass": 1.0, "logzsol": 2.0,
                                "logsfr_ratios": 0.5})
   agn  = RadialAGNPrior(r_scale=2.0)
   spatial_priors = SpatialPriorSet([gmrf, agn])

   # Optional: initialize logmass map from a reference band Sersic fit
   logmass_map, logmass_flat, sersic = initialize_logmass_from_image(
       observation=obs_list[0], pixel_grid=grid,
       band="H", zred=0.5, ml_ratio=0.6)
   model.params["logmass"] = logmass_flat
   model._theta = model.theta_from_params()

   # Stage 1: warmup with window adaptation
   warmup, t_warm = run_jax_nuts(
       obs_list, model, sps,
       spatial_priors=spatial_priors,
       num_warmup=500, warmup_only=True,
       target_acceptance=0.80,
   )

   # Stage 2: production sampling, reusing tuned mass matrix + step size
   result, t_prod = run_jax_nuts(
       obs_list, model, sps,
       spatial_priors=spatial_priors,
       num_samples=2000,
       warmup_result=warmup,
   )
   samples = result["samples"]  # (2000, ndim)

Inspecting Results
------------------

After sampling, the scene model can turn the posterior mean (or any
sample) into 2-D maps:

.. code-block:: python

   theta_mean = result["samples"].mean(axis=0)
   model.set_parameters(theta_mean)

   logmass_map = model.get_pixel_map("logmass")       # (n_y, n_x)
   sfh_cube    = model.get_pixel_map("logsfr_ratios") # (n_y, n_x, 6)

   predictions, _ = model.predict(theta_mean, obs_list, sps)
   # predictions[b] is the model image in filter b at the observation's
   # pixel scale.

With :py:class:`~prospect.models.jax_scene_model.JaxSceneModel` you can
additionally recover per-band flux images on the *fine* model grid
(i.e., before PSF + rebinning):

.. code-block:: python

   fine_predictions, _ = model.predict_model_grid(theta_mean, obs_list, sps)
