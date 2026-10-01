Intrinsic stars (recommended)
=============================

The emulator evaluated with no dust and the AGN torus switched off, which
leaves the stars and their nebular continuum. Dust, dust emission and the AGN
then come from their own components, with their own parameters.

Create
------

.. code-block:: python

   sm = SpectralModel(
       [SpeculatorContinuum(MODEL_DIR, intrinsic=True, max_resolution=500),
        NebularLines(),
        DustAttenuation("kc13")],
       param_ties={"gas_logz": "logzsol"})

The common options are on :doc:`index`.

Parameters
----------

The common stellar parameters of :doc:`index`, and:

.. list-table::
   :header-rows: 1
   :widths: 15 25 10 20 15 15

   * - Parameter
     - Meaning
     - Default
     - Suggested prior
     - Suggested start
     - Usually
   * - ``gas_logu``
     - ionisation parameter, log10 U, used by the young/old split
     - −2
     - ``T(-4, -1)`` (table grid)
     - −2
     - fixed

The network's dust and torus inputs are pinned (``dust2 = 0``,
``dust_index = 0``, ``dust_ratio = 0``, ``fagn`` at its floor of
:math:`10^{-5}`, ``agn_tau = 20``) and are not parameters of this component.
``dust2`` and the other dust parameters belong to
:doc:`/guide/spectral/dust_attenuation/index`.

Physics
-------

With no dust nothing is absorbed, so the network's own dust emission vanishes
as well, and what remains is the stars and their nebular continuum. The
network is as accurate at ``dust2 = 0`` as anywhere else in its training set.

FSPS applies its birth-cloud dust only to stars younger than 10 Myr. The
network returns only the total spectrum, so with ``young_split=True`` (the
default) it is split: the young part, :math:`\mathrm{SFR}_{0-10\,{\rm Myr}}`
times exact FSPS tables of young stars (:doc:`young_stars`) and their nebular
continuum, and the old part, the network total minus the young part. The two
channels, ``stellar_young`` and ``stellar_old``, are then attenuated
separately. The split matters: for a galaxy with a rising SFH and
``dust2 = 1``, the unsplit model is too bright by about a factor of 3 in the
UV compared with FSPS, because the young stars miss their birth-cloud dust;
with the split, the modular chain matches FSPS as well as the network itself
does.

This mode follows FSPS as closely as the network allows in the UV to near-IR,
and much more closely in the mid-IR, where the network's own dust emission
disagrees with FSPS (:doc:`/technical/design/validation`). The emulator also
provides ``L_bol_star``, so a torus can be normalised to the stars
(:doc:`/guide/spectral/agn/torus_nenkova`).

Do not add ``YoungStars`` or ``NebularContinuum`` to this component: both
are already included.

References: Alsing et al. (2020, ApJS 249, 5); Leja et al. (2019, ApJ 876, 3);
Conroy et al. (2009, ApJ 699, 486).

.. note::

   Figure to add: which physics comes from the network and which from the
   modules, in intrinsic and as-trained modes.
