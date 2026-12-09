A starting mass map
===================

:py:func:`~spased.models.initialization.initialize_logmass_from_image`
builds a starting ``logmass`` map from one image:

.. code-block:: python

   logmass_map, logmass_flat, sersic = initialize_logmass_from_image(
       obs_f158w, grid, band="J", zred=0.5)      # F158W at z = 0.5: rest-frame ~1.05 um

   params["logmass"] = {"spatial": True, "prior": TopHat(mini=4, maxi=11), "init": logmass_map}

It fits a Sérsic profile to the image, converts the image's total flux into a
total luminosity and then a total mass with a mass-to-light ratio, and spreads
that mass over the model grid following the Sérsic profile. It returns the
map, the same values flattened, and the Sérsic parameters.

Choosing the image and the band
-------------------------------

Use the image that best traces stellar mass: a red band with a good PSF.
``band`` names the *rest-frame* band that the image traces, which selects a
default mass-to-light ratio (Chabrier IMF, `Bell et al. 2003 <Bell et al. (2003)_>`_). For example, at
:math:`z = 0.5` the Roman F158W image traces rest-frame 1.58/1.5 ≈ 1.05 µm,
the J band.

.. list-table::
   :header-rows: 1
   :widths: 20 20

   * - Rest-frame band
     - M/L (M☉/L☉)
   * - ``u``
     - 2.0
   * - ``g``
     - 1.8
   * - ``r``
     - 1.5
   * - ``i``
     - 1.2
   * - ``z``
     - 1.0
   * - ``J``
     - 0.8
   * - ``H``
     - 0.6
   * - ``K``
     - 0.5

Pass ``ml_ratio=`` directly for other bands or if you have a better estimate.

What to check
-------------

The image must be in maggies (give the observation a ``zeropoint`` if it is in
counts). The function prints the Sérsic parameters, the apparent magnitude,
the total mass (worth comparing with any published mass of the galaxy) and the
range of the per-pixel ``logmass``. ``verbose=2`` adds the flux, distance
modulus, luminosity and profile statistics.

Pixels far from the galaxy get a floor of :math:`10^5` M☉ per pixel
(``logmass_floor=5``). The floor, and every value of the map, must lie inside
the ``logmass`` prior; raise ``logmass_floor`` or clip the map if the prior
starts higher.

It is a rough starting point, not a measurement: there is no K-correction and
the solar absolute magnitude is taken as 4.83 in every band. The multi-start
search refits ``logmass`` first from every start
(:doc:`/guide/fitting/map`), so a factor of a few in the overall level does
no harm. The recipe is described in :doc:`/technical/initialization/mass_map`.

.. note::

   Figure to add: the image, the Sérsic model, and the starting ``logmass``
   map (from the :doc:`/guide/quickstart` fit).
