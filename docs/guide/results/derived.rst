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

Delayed-tau histories
---------------------

For a resolved stage-6 fit with a delayed-tau SFH, you can export a recent
SFR and a mass-weighted age for the whole galaxy along with each draw::

   from spased.fitting import delayed_tau_sfr, delayed_tau_mass_weighted_age

   recent = posterior.export(quantities=[delayed_tau_sfr(100), delayed_tau_mass_weighted_age()])
   log_sfr = recent["quantities"]["log_sfr_100myr"]
   age_gyr = recent["quantities"]["mw_age"]
   weights = recent["weight"]

The SFR is the log10 of the total mass formed in the last 100 Myr divided by
100 million years, in solar masses per year. The calculation integrates the
delayed-tau history in log space, so it can represent very low recent SFRs
in old populations. The age weights stars by their formed mass and then
combines the pixels by formed mass, giving one age per draw in Gyr.
