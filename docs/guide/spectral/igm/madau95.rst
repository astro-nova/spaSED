Madau (1995)
============

The mean intergalactic transmission of Madau (1995), with the first 17
Lyman-series lines and photoelectric absorption below the Lyman limit, as in
FSPS.

Create
------

.. code-block:: python

   from spased.spectral import IGMAbsorption

   sm = SpectralModel([..., DustAttenuation("calzetti"), IGMAbsorption()], ...)

   IGMAbsorption(channels=None, name="igm")

``channels=None`` absorbs every channel its emitter marks as intrinsic (so
the emulator as trained, already attenuated, is skipped); pass a list to
choose, or an empty list for none.

Parameters
----------

.. list-table::
   :header-rows: 1
   :widths: 15 25 10 20 15 15

   * - Parameter
     - Meaning
     - Default
     - Suggested prior
     - Suggested start
     - Usually
   * - ``igm_factor``
     - multiplies the IGM optical depth
     - 1
     - —
     - 1
     - fixed

``zred`` sets both the strength and the observed position of the absorption.

Physics
-------

A photon redshifts on its way to us and can enter a Lyman resonance in the
rest frame of an intervening hydrogen cloud. Many such clouds suppress a broad
region blueward of the source's Lyα, and photons above 13.6 eV are absorbed
below the Lyman limit. The transmission is
:math:`\exp[-f_{\rm IGM}\,\tau(\lambda, z)]`, averaged over sightlines. It is a
mean, not a model of a particular sightline, of Lyα radiative transfer, or of
ionising-photon escape from the galaxy, and the absorbed energy does not heat
the galaxy's dust.

Adding IGM absorption does not extend the emulator's redshift range
(0.5–2.5). Whether the nebular model emits Lyα at all is a separate choice
(:doc:`/guide/spectral/nebular/lines`).

Reference: Madau (1995, ApJ 441, 18).

.. figure:: /_static/figures/igm_transmission.svg
   :alt: Mean Madau transmission decreases blueward of Ly alpha, with stronger suppression and redder observed breaks at increasing redshift.
   :width: 100%

   Mean transmission with ``igm_factor`` = 1, in rest and observed
   wavelength.
