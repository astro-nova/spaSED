Torus: Nenkova et al. (2008)
============================

Infrared emission from the dusty clumpy torus, with the templates used by
FSPS and Prospector.

Create
------

.. code-block:: python

   AGNTorus("fagn")       # L_torus = fagn x L_bol of the stars (FSPS, Prospector)
   AGNTorus("absolute")   # L_torus = 10**log_ltorus Lsun
   AGNTorus("disk")       # L_torus = agn_cf x L_disk

.. list-table::
   :header-rows: 1
   :widths: 20 20 60

   * - Argument
     - Default
     - Meaning
   * - ``normalization``
     - ``"absolute"``
     - ``"fagn"`` needs ``L_bol_star`` from an intrinsic stellar component;
       ``"disk"`` needs ``agn_lbol_disk`` from :doc:`disk_temple21`
   * - ``table``
     - the shipped Nenkova table
     - a replacement table (``wave``, ``tau``, normalised ``fnu``)
   * - ``channel``, ``name``
     - ``"agn_torus"``
     - the channel receives the diffuse dust screen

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
   * - ``fagn``
     - :math:`L_{\rm torus}/L_{\rm bol,*}` (``"fagn"``)
     - :math:`10^{-5}`
     - ``TopHat(mini=0, maxi=3)``
     - 0.01
     - spatial, with the radial prior; or fixed at :math:`10^{-5}` for no AGN
   * - ``log_ltorus``
     - log10 :math:`L_{\rm torus}`/L☉ per pixel (``"absolute"``)
     - 0
     - bounded, from the expected luminosity and pixel size
     - —
     - spatial, with the radial prior
   * - ``agn_cf``
     - covering factor, :math:`L_{\rm torus}/L_{\rm disk}` (``"disk"``)
     - 0.5
     - ``TopHat(mini=0, maxi=1)``
     - 0.5
     - shared
   * - ``agn_tau``
     - optical depth of the clouds
     - 20
     - ``TopHat(mini=5, maxi=150)`` (table grid)
     - 20
     - fixed; shared with mid-IR data

Physics
-------

Dust near the nucleus absorbs part of the accretion-powered UV and optical
light and re-emits it thermally. The closest grains are hottest, and a cloud's
illuminated and shaded sides differ in temperature, so the torus does not emit
as a single blackbody; the mixture gives a broad infrared continuum with
silicate features near 10 and 18 µm (`Nenkova et al. 2008a <Nenkova et al. (2008a)_>`_, b). ``agn_tau``
selects the template; it is not the host's ``dust2``.

.. math::

   L_\nu^{\rm torus} = L_{\rm torus}\,f_\nu(\lambda;\tau),
   \qquad \int f_\nu\,d\nu = 1 .

Use rest-frame infrared coverage to distinguish torus light from host dust
emission; in an optical-only fit the torus is unconstrained. The stellar
emulator's grid ends at 30 µm, and adding a torus does not extend it. Do not
add this component to the emulator as trained, which includes the torus
already. By default, torus light absorbed by the host's diffuse dust counts in
``L_absorbed``.

References: `Nenkova et al. (2008a)`_; `Nenkova et al. (2008b)`_;
`Leja et al. (2018)`_ for its use in Prospector.

.. figure:: /_static/figures/agn_torus_shapes.svg
   :alt: Three shipped torus spectra with optical depths 5, 20 and 100, normalized to equal bolometric luminosity, show different infrared shapes.
   :width: 100%

   Torus templates at equal bolometric luminosity for ``agn_tau`` = 5, 20 and
   100.
