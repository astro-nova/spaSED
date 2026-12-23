Star formation rates, ages and other derived quantities
========================================================

From the spectral model
-----------------------

The spectral model can be evaluated on its own for every pixel. It gives the
rest-frame spectrum of each pixel and the physical quantities the components
pass to each other, such as the recent SFR, the surviving mass, the
bolometric luminosity or the dust mass. This works for every star formation
history:

.. code-block:: python

   model.set_parameters(theta)
   out = sm.evaluate(model.params, n_pix=grid.n_pix)
   sfr_young = out.quantities["stellar.sfr_young"]          # (n_pix, 2): mean SFR in 0-10 and 10-20 Myr
   m_surv = out.quantities["stellar.mass_surviving"]        # SSPStars
   # with DustEmission in the model:
   # log_mdust = out.quantities["dust_emission.log_dust_mass"].reshape(ny, nx)

``sm.describe()`` lists the quantities each component provides; they appear in
``out.quantities`` as ``"<component>.<quantity>"``. For maps with
uncertainties, evaluate them for a set of posterior samples (a few hundred is
usually enough) and summarise.

Continuity histories
--------------------

For the continuity SFH, the SFR in each age bin follows from ``logmass`` and
``logsfr_ratios``; the same functions the model uses give it for every sample
and pixel at once:

.. code-block:: python

   from spased.spectral import zred_to_agebins, continuity_ln_sfrs

   agebins = zred_to_agebins(zred, 7)                        # (7, 2), log10(yr); bin 0 is 0-30 Myr
   ln_sfr = continuity_ln_sfrs(logmass.reshape(-1), sfr_ratios.reshape(-1, 6), agebins)
   sfr = np.exp(ln_sfr).reshape(-1, ny, nx, 7)               # Msun/yr per pixel, per bin

For the SFR averaged over the last 100 Myr, weight the first two bins (0–30
and 30–100 Myr) by their durations:

.. code-block:: python

   dt = 10**agebins[:2, 1] - 10**agebins[:2, 0]              # years
   sfr_100 = (sfr[..., :2] * dt).sum(-1) / dt.sum()          # (n_samples, ny, nx)
   log_ssfr_100 = np.log10(sfr_100) - logmass                # specific SFR per pixel

For another time window, weight each bin's SFR by the number of years it
overlaps the window. For example, with the same ``agebins`` and ``sfr``
as above, the recent SFR over 1 Gyr is::

   edges_yr = 10**agebins
   overlap = np.maximum(0, np.minimum(edges_yr[:, 1], 1e9) - edges_yr[:, 0])
   sfr_1gyr = (sfr * overlap).sum(axis=-1) / 1e9

Ages and SFRs for any history
-----------------------------

For the whole galaxy, export them with each draw. These work for every star
formation history, one you wrote included::

   from spased.fitting import recent_sfr, mass_weighted_age, light_weighted_age

   draws = posterior.export(quantities=[recent_sfr(100), mass_weighted_age(),
                                        light_weighted_age("sdss_r0")])
   log_sfr = draws["quantities"]["log_sfr_100myr"]            # log10 Msun/yr over the last 100 Myr
   age_mass = draws["quantities"]["mw_age"]                   # Gyr
   age_light = draws["quantities"]["lw_age_sdss_r0"]          # Gyr
   weights = draws["weight"]

The mass-weighted age counts each star by the mass formed, not the mass that
survives. The light-weighted age counts it by the light it emits now, so it
depends on the wavelength and you have to choose one: a filter, a number in
Angstrom or an astropy length. It refers to the galaxy's rest frame;
``rest_frame=False`` takes a filter as observed. The light is that of the stars
before dust, without nebular emission. Pixels are combined in the same way, by
mass or by light.

For maps, ask the stellar component for one value per pixel::

   stars = sm.components[0]                                    # the SSPStars of the model
   p = model.layout.unpack(theta)                              # one state
   age_map = stars.light_weighted_age(p, 5500, n_pix=grid.n_pix).reshape(ny, nx)
   sfh = stars.star_formation_history(p, [(0, 0.1), (0.1, 1), (1, 5)], n_pix=grid.n_pix)    # Msun/yr, windows in Gyr

``mass_weighted_age`` takes the same parameters. None of this is part of the
model or the emulator. With ``basis="bins"``, the first light-weighted age
looks for the SSP grid of the same FSPS setup and builds it if it is missing,
which needs python-fsps.

``report_quantities`` accepts all of them. A light-weighted age, and the ages
and SFRs of a history without a closed formula, are computed from the saved
samples after the run instead of at every sweep.
