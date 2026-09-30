Nebular emission lines: NebularLines
====================================

:py:class:`~prospect.spectral.NebularLines` models H II-region emission with
FSPS/Cloudy tables (Byler et al. 2017), using the shipped MIST/Chabrier stellar
population. It scales tabulated line luminosities by the mean star formation
rate in two windows: 0–10 Myr and 10–20 Myr. Only the first receives
birth-cloud dust. The windows describe the age of the ionizing stars, not
the lifetime of the gas.

For each window, line strength depends on stellar metallicity (ionizing
photon production), gas metallicity and ionization parameter. There is no
independent line amplitude unless you replace the ``sfr_young`` quantity
provider. :doc:`emission` gives the integration and interpolation equations.

From young stars to line photons
--------------------------------

Hot massive stars emit photons above hydrogen's 13.6 eV ionization
threshold (wavelengths below 912 Å). After an electron recombines, its
cascade through bound levels can release discrete photons, including
Hα and Hβ. Photoelectrons also heat the gas; collisions excite metal ions,
which radiate cooling lines. Consequently, a hydrogen recombination line
mostly counts absorbed ionizing photons, while a metal-line ratio also
depends on temperature, abundances and ionization state.

.. figure:: /_static/figures/nebular_processes.svg
   :alt: Ionizing photons from hot stars produce ions and free electrons; bound transitions make lines, while free-bound, free-free and two-photon processes make continuum.
   :width: 100%

   The same ionized gas produces both line and continuum light; including
   one does not automatically include the other in a custom spectral model.

The ionization parameter is the dimensionless ratio of ionizing-photon
number density to hydrogen density. For a simple central source,
:math:`U=Q_{\rm H}/(4\pi r^2 n_{\rm H}c)`. Increasing ``gas_logu`` means
more ionizing photons per hydrogen atom, often favoring higher ionization
states. Increasing metallicity adds coolants but also changes temperature,
so not every metal line grows monotonically with ``gas_logz``. The
photoionization grid handles these competing effects [Byler2017]_.

Constructor settings
--------------------

.. code-block:: python

   NebularLines(table=None, lines=None, exclude=None,
                gas_logz="gas_logz", gas_logu="gas_logu",
                gas_logu_default=-2.0,
                channels=("neb_young", "neb_old"), name="nebular_lines")

``table``
   ``None`` loads ``nebular_lines_fsps_mist.npz``; a path or ``NebularTable``
   supplies an alternative. It must retain the two canonical age windows.
   With ``SSPStars``, use the table built for the same FSPS set-up,
   ``resolve_nebular()["lines"]`` from ``prospect.spectral.builders.fsps``
   (:doc:`/tutorial/spectral_models`).
``lines``, ``exclude``
   Keep a list of exact FSPS line names, then remove names in ``exclude``.
   Both default to ``None`` (all 166 lines). For example
   ``lines=["Ba-alpha 6563", "Ba-beta 4861"]`` keeps Hα and Hβ.
   Unknown names in ``lines`` raise an error; unmatched exclusions do not.
   Inspect ``NebularLines().line_names`` before selecting lines.
``gas_logz``, ``gas_logu``
   Parameter names, not numerical values. Rename them to decouple this
   emitter from other components using the same parameters.
``gas_logu_default``
   Numerical default for the ionization parameter; −2.
``channels``, ``name``
   Two channel names, young then old, and the component identifier. If
   renamed, explicitly preserve diffuse + birth screens for the first and
   diffuse only for the second (:doc:`dust_attenuation`).

Parameters and required quantities
-----------------------------------

.. list-table::
   :header-rows: 1
   :widths: 22 13 23 42

   * - Input
     - Default
     - Shipped support
     - Meaning and initial choice
   * - ``gas_logz``
     - 0
     - −1.98 to 0.2
     - Log10 gas metallicity relative to solar. Tie to stellar ``logzsol``
       for broadband fits; otherwise initialize near the stellar value.
   * - ``gas_logu``
     - −2
     - −4 to −1
     - Log10 dimensionless ionization parameter U. Start fixed at −2;
       fit within the table when line-sensitive bands constrain it.
   * - ``logzsol`` quantity
     - provider
     - −2 to 0.5
     - Log10 stellar metallicity; supplied by the stellar emitter. The
       emulator's narrower domain takes precedence when using both.
   * - ``sfr_young`` quantity
     - provider
     - non-negative
     - Msun/yr in each window, shape ``(n_pix, 2)``. A scalar per pixel is
       used for both windows. Zero SFR gives zero lines.

Interpolation is trilinear in log luminosity and clamps at all table edges.
Use priors inside those ranges, rather than expecting extrapolation.

.. code-block:: python

   sm = SpectralModel(
       [SpeculatorContinuum(MODEL_DIR, intrinsic=True, max_resolution=500),
        NebularLines(exclude=["Ly-alpha 1215"]), DustAttenuation()],
       param_ties={"gas_logz": "logzsol"})

The default Lyα strength assumes Case B without an escape fraction; exclude
it if this is unsuitable. IGM absorption is a separate stage
(:doc:`igm_absorption`). The model does not fit gas density, ionizing-photon
escape, shocks or AGN excitation. Use :doc:`agn_lines` for the latter.

The stock emulator already includes nebular continuum, but not these lines.
Its continuity SFH has a first bin spanning about 30 Myr, so the two young
windows normally have the same SFR. Independent 0–10 and 10–20 Myr line
channels therefore do not imply that the fitted SFH resolves those times.
See :doc:`/tutorial/spectral_models` for an explicit SFR quantity override.
