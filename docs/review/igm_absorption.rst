Intergalactic absorption: IGMAbsorption
=======================================

:py:class:`~prospect.spectral.IGMAbsorption` applies the mean Madau (1995)
intergalactic transmission, with the first 17 Lyman-series transitions and
photoelectric absorption below the Lyman limit. It multiplies continua and
line luminosities by :math:`\exp[-f_{\rm IGM}\tau(\lambda,z)]`.
:doc:`emission` gives the optical-depth prescription.

This is a mean sightline approximation, not a model of individual absorbers,
Lyα radiative transfer or ionizing-photon escape from the galaxy. It does not
re-emit the absorbed energy as host dust light.

Why distant galaxies lose their blue light
------------------------------------------

A photon redshifts while traveling through the expanding Universe. Along
the way it can enter a Lyman resonance in the rest frame of an intervening
neutral-hydrogen cloud. Many such clouds suppress a broad region blueward
of the source's Lyα wavelength. Photons energetic enough to ionize hydrogen
also encounter continuum absorption below the Lyman limit. Averaging over
absorbers produces the transmission prescription of [Madau1995]_.

The observed location of a rest-frame feature is
:math:`\lambda_{\rm obs}=(1+z)\lambda_{\rm rest}`. Thus the Lyα break moves
through different observed filters with redshift, creating the basis of
dropout selection. ``igm_factor`` changes the depth of this prescription;
``zred`` changes both its strength and observed location.

.. figure:: /_static/figures/igm_transmission.svg
   :alt: Mean Madau transmission decreases blueward of Ly alpha, with stronger suppression and redder observed breaks at increasing redshift.
   :width: 100%

   Actual ``madau95_tau`` predictions with igm_factor = 1, shown in rest
   and observed coordinates. The z = 4 example illustrates the IGM stage
   alone; it lies outside the stock stellar emulator's training domain.

Constructor settings
--------------------

.. code-block:: python

   IGMAbsorption(channels=None, name="igm")

``channels``
   ``None`` selects every channel whose emitter marks it intrinsic. Supply
   an explicit list to override that selection, or an empty list to absorb
   none. Channel flags describe the emitter output, not whether a host dust
   stage has already acted. Thus intrinsic stellar light can receive both
   host dust and IGM absorption.
``name``
   Component identifier, default ``"igm"``.

Parameters and use
------------------

``zred`` is shared across all pixels and defaults to 0. It is the source
redshift, also used for the observed/rest wavelength conversion. Set it to
the measured redshift or fit a shared value within the full model's valid
domain. Adding IGM absorption does not extend the stock emulator's redshift
training coverage (0.5–2.5).

``igm_factor`` defaults to 1 and multiplies optical depth, not transmitted
flux. Zero disables absorption; larger positive values strengthen it. Keep
it non-negative and normally fixed at 1. No table or code upper bound is
imposed; any fitted interval must reflect an explicit uncertainty model for
the sightline. The default is appropriate for using this mean prescription,
not a statement that sightline variance vanishes.

Add this stage when filter throughput reaches below rest-frame Lyα:

.. code-block:: python

   from prospect.spectral import IGMAbsorption

   sm = SpectralModel(
       [SpeculatorContinuum(MODEL_DIR, intrinsic=True, max_resolution=500),
        NebularLines(), DustAttenuation(), IGMAbsorption()],
       param_ties={"gas_logz": "logzsol"})

The as-trained stellar channel is flagged pre-attenuated and skipped by
default. The stock networks' IGM treatment below 1216 Å has not been
verified, so do not force absorption onto that channel without checking its
training convention. Absorption of Lyα is separate from whether the nebular
model emits the line at its Case B strength (:doc:`nebular_lines`).
