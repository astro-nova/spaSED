The emulator as trained
=======================

The full spectrum the network was trained on: stars, nebular continuum, dust
attenuation, dust emission and the AGN torus, all from the network's own
inputs. This mode reproduces fits made before the modular spectral model
existed.

Create
------

.. code-block:: python

   sm = ModelComponents([SpeculatorContinuum(MODEL_DIR, max_resolution=500),
                       NebularLines(),
                       DustAttenuation("kc13")],
                      param_ties={"gas_logz": "logzsol"})

The ``DustAttenuation`` stage then attenuates only the emission lines, with
the same parameter values as the network. Do not add ``DustEmission`` or
``AGNTorus``: the network already includes them.

Parameters
----------

The common stellar parameters of :doc:`index`, and the network's dust and
torus inputs:

.. list-table::
   :header-rows: 1
   :widths: 15 25 10 20 15 15

   * - Parameter
     - Meaning
     - Default
     - Suggested prior
     - Suggested start
     - Usually
   * - ``dust2``
     - :math:`\tau_V` of the diffuse dust
     - required
     - ``TopHat(mini=0, maxi=4)`` (training)
     - 0.3
     - spatial
   * - ``dust_index``
     - slope of the Kriek & Conroy curve
     - 0
     - ``TopHat(mini=-1, maxi=0.4)`` (training)
     - −0.3
     - shared
   * - ``dust_ratio``
     - birth-cloud / diffuse optical depth
     - 1
     - ``ClippedNormal(mean=1, sigma=0.3, mini=0, maxi=2)``
     - 1
     - fixed or shared
   * - ``fagn``
     - torus / stellar bolometric luminosity
     - :math:`10^{-5}`
     - ``TopHat(mini=1e-5, maxi=3)`` (training)
     - :math:`10^{-3}`
     - fixed, or spatial with the radial prior
   * - ``agn_tau``
     - torus optical depth
     - 20
     - ``TopHat(mini=5, maxi=150)`` (training)
     - 20
     - fixed

``dust2`` has no default here, because the network needs it. Starting values
must lie inside the training ranges (for example ``fagn`` at :math:`10^{-3}`,
not 0).

Physics
-------

As in Prospector-α (`Leja et al. 2019 <Leja et al. (2019)_>`_): `Kriek & Conroy (2013)`_ dust with a
birth-cloud screen, `Draine & Li (2007)`_ dust emission, and the Nenkova et al.
(2008) torus normalised to the stellar luminosity. Their descriptions are on
the pages of the matching components: :doc:`/guide/spectral/dust_attenuation/kc13`,
:doc:`/guide/spectral/dust_emission/dl07` and
:doc:`/guide/spectral/agn/torus_nenkova`. The network's mid-infrared dust
emission is less accurate than its stellar light; prefer :doc:`intrinsic` with
the modules when rest-frame mid-IR bands are fitted.

A legacy ``JaxSpeculatorBasis`` can still be passed wherever a spectral model
is expected; it behaves like this mode without ``NebularLines`` (no emission
lines).
