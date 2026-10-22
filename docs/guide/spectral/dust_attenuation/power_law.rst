Power law
=========

:math:`k(\lambda) = (\lambda/5500\,\text{Å})^{\delta}` (FSPS ``dust_type=0``).

Create
------

.. code-block:: python

   DustAttenuation("power_law")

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
     - Charlot & Fall (2000)
   * - ``dust2``
     - :math:`\tau_V` of the diffuse screen
     - 0
     - ``TopHat(mini=0, maxi=4)``
     - 0.3
     - spatial
     - free
   * - ``dust_index``
     - power-law index :math:`\delta`
     - 0 (grey)
     - illustrative ``TopHat(mini=-1.5, maxi=0)``
     - −0.7
     - shared or fixed
     - −0.7
   * - ``dust_ratio``
     - birth-cloud :math:`\tau_V` / ``dust2`` (:doc:`birth_cloud`)
     - 1
     - ``ClippedNormal(mean=1, sigma=0.3, mini=0, maxi=2)`` (Prospector-α)
     - 1
     - fixed, or shared
     - :math:`(1-\mu)/\mu`, ≈ 2.3 for :math:`\mu = 0.3`; or use ``cf00_dust_derived``
   * - ``dust1_index``
     - power-law index of the birth-cloud screen
     - −1
     - —
     - −1
     - fixed
     - −0.7 (MAGPHYS: −1.3)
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

The simplest curve: the optical depth scales as a power of wavelength.
:math:`\delta = 0` is grey attenuation (no reddening), and is *not* the same as
the Kriek & Conroy curve at zero tilt. The `Charlot & Fall (2000)`_ model uses
:math:`\delta = -0.7`, a useful starting value. The birth-cloud screen is a
power law of its own index, ``dust1_index`` (:doc:`birth_cloud`).

Original set-up and screens
---------------------------

This is the curve of the two-screen model of `Charlot & Fall (2000)`_: a
birth-cloud screen in front of stars younger than 10 Myr and a diffuse
screen in front of all the stars, both power laws, with index −0.7 in the
original paper. MAGPHYS (`da Cunha et al. 2008 <da Cunha et al. (2008)_>`_)
uses −0.7 for the diffuse screen and −1.3 for the birth clouds. FSPS
``dust_type=0`` is this model with the birth-cloud index −1 by default.

Note that ``dust_index`` defaults to 0, which is grey: set it. The Charlot &
Fall parameterisation, a total optical depth and the fraction :math:`\mu` of
it in the diffuse medium, is available through ``cf00_dust_derived``
(:doc:`other_conventions`):

.. code-block:: python

   sm = ModelComponents([..., DustAttenuation("power_law", birth="dust1"),
                       cf00_dust_derived()])
   # in scene_configs: "dust_index": {"init": -0.7}, "dust1_index": {"init": -0.7}
   #                   (MAGPHYS: "dust1_index": {"init": -1.3})

Reference: `Charlot & Fall (2000)`_.
