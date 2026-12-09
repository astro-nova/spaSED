Accretion disk: Temple et al. (2021) template
=============================================

The empirical quasar continuum used by Prospector's AGN model, with a fixed
shape. It is the continuum only (a three-piece power law adapted from Temple
et al. 2021, no line features or hot dust); the full QSOGen SED is
:doc:`qsogen`.

Create
------

.. code-block:: python

   AGNDisk()                                             # absolute: log_lagn_5500
   AGNDisk(normalization="galaxy_5500")                  # fagn_bbb
   AGNDisk(normalization="galaxy_5500", amplitude="log") # log_fagn_bbb

.. list-table::
   :header-rows: 1
   :widths: 20 20 60

   * - Argument
     - Default
     - Meaning
   * - ``normalization``
     - ``"absolute"``
     - ``"absolute"``: a luminosity per pixel; ``"galaxy_5500"``: relative to
       the stellar continuum of the same pixel at 5500 Å
   * - ``amplitude``
     - ``"linear"``
     - for ``"galaxy_5500"``: ``fagn_bbb`` (linear) or ``log_fagn_bbb``
   * - ``template``
     - ``"temple21"``
     - this page; ``"powerlaw"`` (:doc:`disk_powerlaw`) or
       ``"broken_powerlaw"`` (:doc:`disk_broken_powerlaw`)
   * - ``channel``, ``name``
     - ``"agn"``, ``"agn_disk"``
     - the channel receives the diffuse and AGN dust screens

It provides ``agn_log_l5500`` (the disk's :math:`\lambda L_\lambda` at
5500 Å before dust), used by the disk-normalised lines and torus, and
``agn_lbol_disk``.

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
   * - ``log_lagn_5500``
     - log10 :math:`\lambda L_\lambda(5500\,\text{Å})` / L☉, per model pixel
       (``"absolute"``)
     - −10 (off)
     - bounded, from the expected nuclear luminosity and the pixel size, e.g.
       ``TopHat(mini=3, maxi=12)``
     - a point at the nucleus (:doc:`/guide/initialization/starting_values`)
     - spatial, with the radial prior
   * - ``fagn_bbb``
     - :math:`L_{\nu,\rm AGN}/L_{\nu,\rm gal}` at 5500 Å (``"galaxy_5500"``)
     - 0
     - ``TopHat(mini=0, maxi=3)``; AGN-dominated sources may need more
     - 0.01
     - spatial, with the radial prior
   * - ``log_fagn_bbb``
     - log10 of the above (``amplitude="log"``)
     - −5
     - ``TopHat(mini=-5, maxi=1)``
     - −2
     - spatial, with the radial prior

Physics
-------

Gas spiralling towards a black hole releases gravitational energy; in a thin
disk, different radii radiate at different temperatures
(:math:`T \propto R^{-3/4}`), and their sum makes a broad continuum. The
template replaces that calculation with an empirical quasar continuum
(`Temple et al. 2021 <Temple et al. (2021)_>`_, as used in Prospector; `Wang et al. 2025 <Wang et al. (2025)_>`_), normalised by
its mean over 5480–5520 Å. It has a fixed shape and does not infer black-hole
mass, accretion rate, inclination or spin.

In ``"galaxy_5500"`` mode the reference is the stellar provider's dust-free
continuum at 5500 Å in the same pixel, so ``fagn_bbb = 1`` means equal disk
and stellar luminosity densities there; it is not limited to [0, 1].

References: `Shakura & Sunyaev (1973)`_; `Temple et al. (2021)`_; `Wang et al. (2025)`_.

.. figure:: /_static/figures/agn_disk_shapes.svg
   :alt: The shipped Temple continuum and two power laws cross at their 5500 Angstrom normalization; a more positive frequency slope increases the relative UV light.
   :width: 100%

   ``AGNDisk`` spectra before attenuation. Amplitude moves a curve
   vertically; slope changes its colour.
