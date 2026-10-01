Initializing the model
======================

With the observations, the spectral model and the spatial priors chosen, the
last step before fitting is the *scene model*,
:py:class:`~spased.models.jax_scene_model.JaxSceneModel`. It needs three
decisions for every parameter of the spectral model: whether it varies from
pixel to pixel, whether it is fitted (and with which prior), and where it
starts. The starting values matter because the search for the best fit
starts from them.

.. code-block:: python

   zred = 0.5
   t_univ = age_of_universe_yr(zred) / 1e9
   logmass_map, _, _ = initialize_logmass_from_image(obs_f158w, grid, band="J", zred=zred)

   shared, spatial = sm.scene_configs({
       "zred":    {"init": zred},                                       # shared, fixed
       "logmass": {"spatial": True, "prior": TopHat(mini=4, maxi=11), "init": logmass_map},
       "logzsol": {"spatial": True, "prior": TopHat(mini=-1.98, maxi=0.19), "init": -0.3},
       "tage":    {"spatial": True, "prior": TopHat(mini=0.1, maxi=t_univ), "init": 0.5 * t_univ},
       "tau":     {"spatial": True, "prior": TopHat(mini=0.1, maxi=10), "init": 1.0},
       "dust2":   {"spatial": True, "prior": TopHat(mini=0, maxi=4), "init": 0.1},
   })
   model = JaxSceneModel(shared, spatial, grid)
   print(model.ndim)          # 5 per pixel x 69 x 69 pixels = 23805

.. toctree::
   :maxdepth: 1

   parameters
   starting_values
   mass_map
