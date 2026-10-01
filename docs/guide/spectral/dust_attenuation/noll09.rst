Noll et al. (2009)
==================

As :doc:`salim18`, with the centre and width of the 2175 Å bump free as
well.

Create
------

.. code-block:: python

   DustAttenuation("noll09")

Parameters
----------

The curve's own parameters come first, then the parameters of the birth-cloud and
AGN screens, which every ``DustAttenuation`` has (:doc:`index`). The last
column gives the values that reproduce the set-up the curve was designed for
(below).

.. list-table::
   :header-rows: 1
   :widths: 12 22 7 19 9 14 17

   * - Parameter
     - Meaning
     - Default
     - Suggested prior
     - Suggested start
     - Usually
     - CIGALE
   * - ``dust2``
     - :math:`\tau_V` of the diffuse screen
     - 0
     - ``TopHat(mini=0, maxi=4)``
     - 0.3
     - spatial
     - free
   * - ``dust_index``
     - power-law tilt :math:`\delta`
     - 0
     - ``TopHat(mini=-1, maxi=0.4)``
     - −0.3
     - shared
     - free
   * - ``dust_bump``
     - bump amplitude :math:`B`
     - 0
     - illustrative ``TopHat(mini=0, maxi=4)``
     - 1
     - shared, or fixed
     - free
   * - ``dust_lam0``
     - bump centre, Å
     - 2175
     - illustrative ``TopHat(mini=2100, maxi=2250)``
     - 2175
     - fixed
     - 2175, or free
   * - ``dust_fwhm``
     - bump width (FWHM), Å
     - 350
     - illustrative ``TopHat(mini=200, maxi=600)``
     - 350
     - fixed
     - 350, or free
   * - ``dust_ratio``
     - birth-cloud :math:`\tau_V` / ``dust2`` (:doc:`birth_cloud`)
     - 1
     - ``ClippedNormal(mean=1, sigma=0.3, mini=0, maxi=2)`` (Prospector-α)
     - 1
     - fixed, or shared
     - 0 (one screen), or free with the same-curve birth screen below
   * - ``dust1_index``
     - power-law index of the birth-cloud screen
     - −1
     - —
     - −1
     - fixed
     - — (birth screen replaced)
   * - ``dust4``
     - :math:`\tau_V` of the AGN screen (:doc:`agn_screen`); acts only on AGN components
     - 0
     - illustrative ``TopHat(mini=0, maxi=4)``
     - 0.5
     - fixed at 0 without an AGN
     - 0
   * - ``dust4_index``
     - power-law index of the AGN screen
     - −0.8
     - —
     - −0.8
     - fixed
     - —

Physics
-------

The same form as :doc:`salim18`, with the bump a Drude profile of free centre
:math:`\lambda_0` and width. `Noll et al. (2009)`_ introduced this
parameterisation in the CIGALE code. Broadband photometry rarely constrains
the bump's centre and width; leave them fixed unless medium-band data sample
the bump.

Original set-up and screens
---------------------------

Noll et al. introduced the curve in CIGALE, which allows the old stellar
population to be less attenuated than the young one, *with the same curve*
for both. The default spaSED birth-cloud screen is a power law, so for this
set-up give the birth-cloud screen the same curve:

.. code-block:: python

   from spased.spectral import Screen, Parameter

   same_curve = Screen(lambda p, xp: p["dust_ratio"] * p["dust2"], "noll09",
                       "dust_index", shape={"bump": "dust_bump", "lam0": "dust_lam0",
                                            "fwhm": "dust_fwhm"},
                       params=(Parameter("dust_ratio", 1.0),))
   DustAttenuation("noll09", screens={"birth": same_curve})

Young stars then see :math:`(1 + {\tt dust\_ratio})` times the optical depth
of old ones; for a single screen in front of all the stars, fix
``dust_ratio`` at 0 instead.

Reference: `Noll et al. (2009)`_.
