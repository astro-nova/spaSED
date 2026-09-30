AGN accretion disk: AGNDisk
===========================

:py:class:`~prospect.spectral.AGNDisk` supplies a phenomenological AGN
continuum. It describes a spectral shape and its luminosity; it does not
solve an accretion-disk structure or infer black-hole mass, accretion rate,
inclination or spin. It adds neither a torus nor emission lines.
Use :doc:`agn_torus` for infrared torus emission and :doc:`agn_lines` for
the narrow lines and for the broad lines, Balmer continuum and Fe II of the
broad-line region.

Why an accretion disk emits a continuum
----------------------------------------

Gas spiraling toward a black hole releases gravitational binding energy.
In the ideal optically thick, geometrically thin disk, different radii
radiate at different temperatures. Far from the inner edge,

.. math::

   \sigma_{\rm SB} T_{\rm eff}^4(R) \simeq
       \frac{3GM_{\rm BH}\dot M}{8\pi R^3},
   \qquad T_{\rm eff}\propto R^{-3/4}.

Here :math:`\dot M` is accretion rate and :math:`\sigma_{\rm SB}` the
Stefan–Boltzmann constant. Adding annuli produces a broad continuum: hotter
inner regions contribute shorter-wavelength light. In a suitable frequency
interval an ideal thin disk approaches :math:`L_\nu\propto\nu^{1/3}`;
that asymptotic slope is not universal across the whole spectrum
[ShakuraSunyaev1973]_.

``AGNDisk`` uses an empirical template or a fitted power law instead of
this temperature calculation. Real quasar colors, reddening and a limited
observed wavelength interval motivate that simpler representation
[Temple2021]_ [Wang2025]_. Thus ``agn_alpha_nu=-0.44`` is an empirical
continuum slope, not a measurement of :math:`T(R)` or accretion rate.

.. figure:: /_static/figures/agn_regions.svg
   :alt: Disk radiation can escape directly, heat dusty clouds that emit infrared light, or ionize gas that emits narrow lines.
   :width: 100%

   Physical relationships, not a spatial scale drawing. The library treats
   the AGN components separately; luminosity ties between them are optional
   choices of normalization (see below).

Model and normalization
------------------------

``template="temple21"`` uses the shipped ``temple.txt`` continuum template
used by Prospector's AGN implementation [Temple2021]_ [Wang2025]_. It is
interpolated linearly in wavelength and normalized by its mean
over 5480–5520 Å. Outside the template's wavelength support its contribution
is reduced to the numerical luminosity floor. It has a fixed shape.

``template="powerlaw"`` instead evaluates

.. math::

   L_\nu(\lambda) = L_\nu(5500\,\mathrm{Å})
       \left(\frac{\lambda}{5500\,\mathrm{Å}}\right)^{-\alpha_\nu}.

The minus sign matters: ``agn_alpha_nu`` is the slope in frequency, not in
wavelength. This power law extends across the supplied model grid without a
physical UV or IR cutoff. Its bolometric integral, and any absorbed energy
assigned to dust emission, depend on that grid.

``template="broken_powerlaw"`` uses two slopes in *wavelength*,
:math:`L_\lambda \propto \lambda^{\alpha_{\rm blue}}` blueward of
``break_wave`` (5000 Å by default) and
:math:`L_\lambda \propto \lambda^{\alpha_{\rm red}}` redward of it, joined
continuously and normalized at 5500 Å like the others. Note the change of
convention from ``agn_alpha_nu``: these are ``agn_alpha_lam_blue`` and
``agn_alpha_lam_red``, both −1.5 by default.

.. figure:: /_static/figures/agn_disk_shapes.svg
   :alt: The shipped Temple continuum and two power laws cross at their 5500 Angstrom normalization; a more positive frequency slope increases the relative UV light.
   :width: 100%

   Actual ``AGNDisk`` predictions before attenuation. Changing amplitude
   moves a curve vertically; changing slope changes its color. The y-axis is
   luminosity per unit frequency, even though wavelength is on the x-axis.

``normalization="absolute"`` sets
``log_lagn_5500 = log10(lambda L_lambda(5500 Å) / Lsun)``. Since
:math:`\lambda L_\lambda = \nu L_\nu`, the corresponding luminosity density is
:math:`L_\nu(5500)=10^{\mathrm{log\_lagn\_5500}}\,5500/c`, with
:math:`c` in Å/s. This is a monochromatic luminosity, not a bolometric one.

``normalization="galaxy_5500"`` sets the ratio
:math:`f_{\rm BBB}=L_{\nu,\rm AGN}/L_{\nu,\rm gal}` using the stellar
provider's ``ln_L5500_intrinsic``. In intrinsic emulator mode the reference is
the dust-free stellar plus nebular continuum before the young/old split.
In as-trained mode only the diffuse ``dust2`` screen is undone: birth-cloud
attenuation is not removed. This ratio is local to each model pixel, not a
fraction of the galaxy's integrated observed light. A ratio of 1 means equal
AGN and reference luminosities at 5500 Å; it is not restricted to [0, 1].

Constructor settings
--------------------

.. code-block:: python

   AGNDisk(normalization="absolute", template="temple21",
           amplitude="linear", break_wave=5000.0, channel="agn",
           name="agn_disk")

``normalization``
   ``"absolute"`` (default) or ``"galaxy_5500"``. Only the latter requires a
   provider of ``ln_L5500_intrinsic``.
``template``, ``break_wave``
   ``"temple21"`` (default), ``"powerlaw"`` or ``"broken_powerlaw"``;
   ``break_wave`` (Å) is used only by the last.
``amplitude``
   ``"linear"`` (default) exposes ``fagn_bbb``; ``"log"`` exposes
   ``log_fagn_bbb``. Applies only to ``galaxy_5500``. Absolute normalization
   always uses ``log_lagn_5500``.
``channel``, ``name``
   Defaults ``"agn"`` and ``"agn_disk"``. The default intrinsic channel
   receives both diffuse and extra AGN dust from :doc:`dust_attenuation`.

Parameters and starting choices
--------------------------------

.. list-table::
   :header-rows: 1
   :widths: 24 16 60

   * - Parameter
     - Default
     - Meaning and range
   * - ``log_lagn_5500``
     - −10
     - Absolute mode only; log10 monochromatic luminosity in Lsun per pixel.
       No tabulated bounds. The default is effectively off. Choose the prior
       from the expected nuclear luminosity and grid, not from this default.
   * - ``fagn_bbb``
     - 0
     - Linear galaxy-relative amplitude; physically non-negative, no upper
       code bound. An illustrative host-dominated fit could start at 0.01
       with a 0–3 prior; AGN-dominated sources may require much larger ratios.
   * - ``log_fagn_bbb``
     - −5
     - Log10 of that ratio, in log-amplitude mode. For example −2 means 1%.
       An illustrative −5 to 1 prior spans ratios 1e-5 to 10, giving a very
       different prior on luminosity from a uniform linear amplitude.
   * - ``agn_alpha_nu``
     - −0.44
     - Power-law mode only. No imposed bounds. Start fixed at −0.44; an
       exploratory −1.5 to 0.5 interval permits a range of continuum colors
       but is not a calibrated population prior.
   * - ``agn_alpha_lam_blue``, ``agn_alpha_lam_red``
     - −1.5, −1.5
     - Broken-power-law mode only; :math:`L_\lambda` slopes on either side
       of ``break_wave``. Equal slopes give a single power law. Start fixed,
       and free them as shared parameters only with rest-frame UV and
       optical coverage of the nucleus.

The disk has no emulator training bounds. Negative linear amplitudes are
not meaningful; the implementation floors them to 1e-30 before taking a
logarithm. Omit the component to remove it completely.

Connections and fitting
------------------------

The emitted ``agn_log_l5500`` quantity is the disk luminosity before the dust
stage. ``AGNLines(normalization="disk")`` consumes it, as do the broad-line
region components of :doc:`agn_lines`. The disk also provides
``agn_lbol_disk``, its luminosity integrated over the model grid, which
``AGNTorus("disk")`` uses to set the torus luminosity through a covering
factor (:doc:`agn_torus`). Without that choice no disk–torus relation is
imposed: ``fagn`` and ``fagn_bbb`` are different parameters with different
denominators.

.. code-block:: python

   disk = AGNDisk(normalization="galaxy_5500", amplitude="linear")
   sm = SpectralModel(
       [SpeculatorContinuum(MODEL_DIR, intrinsic=True, max_resolution=500),
        disk, DustAttenuation("kc13")])
   shared, spatial = sm.scene_configs(
       spatial=["logmass", "fagn_bbb"],
       free={"logmass": T(4, 12), "fagn_bbb": T(0, 3)},
       init={"logmass": 7.0, "logzsol": -0.3, "zred": 1.0,
             "fagn_bbb": 0.01, "dust2": 0.3})

This follows the imports in :doc:`/tutorial/index`; adapt the mass bounds to
your pixels. A disk emitter is not automatically a point source: its
amplitude follows the scene parameter map and is convolved with the same
band PSFs as the stars. A :doc:`/tutorial/spatial_priors` radial prior can
concentrate the amplitude near the nucleus. It pulls each parameter to its
"no AGN" value, by default the lower bound of its prior: 0 for ``fagn_bbb``,
the lowest allowed value for ``log_fagn_bbb``. Give that parameter a bounded
prior, or set ``off_values`` explicitly; for ``log_lagn_5500`` choose a
luminosity negligible in your images.

Disk amplitude, host age, ``agn_alpha_nu`` and ``dust4`` can trade off in
broadband colors. Begin with a fixed shape and extra extinction, then free
them only with wavelength coverage that distinguishes their effects. Inspect
nuclear residual images as well as the :doc:`/tutorial/seds` aperture SED;
a PSF mismatch can otherwise be absorbed into an AGN map.
