Emulating an existing SED-fitting model
=======================================

.. note::

   Not yet implemented: a ``mode="prospector"`` / ``mode="bagpipes"`` entry
   point that sets up the model of another code from its own configuration.
   What exists now is below.

Prospector-α
------------

:py:func:`~spased.spectral.presets.prospector_alpha` returns the spectral
model and the scene configuration of the Prospector-α model (`Leja et al. 2017 <Leja et al. (2017)_>`_, 2019): a seven-bin continuity SFH with bounded ``logsfr_ratios``,
Chabrier IMF, Kriek & Conroy dust with a birth-cloud screen, Draine & Li dust
emission, FSPS nebular emission with ``gas_logz`` tied to ``logzsol``, and the
Nenkova torus (``agn=False`` leaves it out). It works on either stellar
source:

.. code-block:: python

   from spased.spectral import presets

   sm, shared, spatial = presets.prospector_alpha(zred=1.2)                      # FSPS tables
   sm, shared, spatial = presets.prospector_alpha(zred=1.2, backend="speculator",
                                                  speculator_dir=MODEL_DIR)
   model = Model.from_configs(shared, spatial, grid, components=sm,
                              spatial_priors=spatial_priors)

With ``backend="fsps_bins"`` (default), the stars are FSPS's own spectra of
the Prospector-α bins at ``zred``, which reproduce Prospector's
``FastStepBasis`` exactly. ``logmass``, ``logzsol``, ``logsfr_ratios``,
``dust2`` and ``dust_ratio`` are spatial by default (``spatial=``), with the
Prospector-α priors except that ``logsfr_ratios`` is bounded (``free=``
replaces them); ``init=`` sets starting values.

Bagpipes
--------

There is no Bagpipes preset yet. Much of a Bagpipes model can be built by
hand: its parametric star formation histories on
:doc:`ssp/index` (:doc:`ssp/delayed_tau`, :doc:`ssp/exponential`,
:doc:`ssp/double_power_law`, :doc:`ssp/lognormal`, :doc:`ssp/burst`,
:doc:`ssp/constant`), its dust parameters with
:doc:`dust_attenuation/other_conventions`, and the Calzetti or
:doc:`Salim <dust_attenuation/salim18>` curves. Not matched: the BC03 stellar
library of Bagpipes' default set-up, its `Inoue et al. (2014)`_ IGM, and its own
nebular grid.
