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

For other averaging times and for mass-weighted ages, ``spased.plotting.sfh``
has vectorised helpers (the SFR period is in Gyr, and the ages are returned in
Gyr):

.. code-block:: python

   from spased.plotting.sfh import nonpar_recent_sfr, nonpar_mwa

   lm, rat = logmass.reshape(-1), sfr_ratios.reshape(-1, 6)
   sfr_1gyr = nonpar_recent_sfr(lm, rat, agebins, sfr_period=1.0).reshape(-1, ny, nx)
   mwa = nonpar_mwa(lm, rat, agebins, chunksize=100_000).reshape(-1, ny, nx)

With many samples and pixels these arrays get large; ``chunksize`` bounds the
memory, or thin the samples first.

Parametric histories
--------------------

For the parametric histories (:doc:`/guide/spectral/ssp/index`), the SFR of
the last 10 and 20 Myr is ``sfr_young`` above. For other quantities (the SFR
over 100 Myr, the mass-weighted age), evaluate the history's formula on a time
grid per sample and pixel.

.. note::

   To add: a helper for SFR(t), recent SFR and mass-weighted age of the
   parametric histories, and its example here.
