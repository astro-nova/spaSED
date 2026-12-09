Nebular emission lines
======================

166 emission lines of H II regions from the FSPS Cloudy grids (`Byler et al. 2017 <Byler et al. (2017)_>`_), scaled by the star formation rate of the last 20 Myr.

Create
------

.. code-block:: python

   NebularLines()                                          # all 166 lines
   NebularLines(exclude=["Ly-alpha 1215"])                 # drop Lyα
   NebularLines(lines=["Ba-alpha 6563", "Ba-beta 4861"])   # Hα and Hβ only

.. list-table::
   :header-rows: 1
   :widths: 20 22 58

   * - Argument
     - Default
     - Meaning
   * - ``table``
     - the shipped MIST/Chabrier table
     - a nebular table, e.g. ``resolve_nebular()["lines"]`` for ``SSPStars``
   * - ``lines``
     - all
     - keep only these FSPS line names (``NebularLines().line_names`` lists
       them); unknown names raise an error
   * - ``exclude``
     - none
     - drop these line names
   * - ``gas_logz``, ``gas_logu``
     - ``"gas_logz"``, ``"gas_logu"``
     - names of the parameters to read; rename them to decouple this component
       from others using the same parameters
   * - ``gas_logu_default``
     - −2
     - default of the ionisation parameter
   * - ``channels``
     - ``("neb_young", "neb_old")``
     - the 0–10 and 10–20 Myr line channels

It uses two quantities from the stellar component: ``sfr_young`` (M☉/yr in the
two windows) and ``logzsol``.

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
   * - ``gas_logz``
     - gas-phase metallicity, log10 Z/Z☉
     - 0
     - tie to ``logzsol``; table grid −1.98 to 0.2
     - —
     - tied
   * - ``gas_logu``
     - ionisation parameter, log10 U
     - −2
     - ``TopHat(mini=-4, maxi=-1)`` (table grid)
     - −2
     - fixed; free and shared only with line-sensitive bands

Interpolation is trilinear in log luminosity and clamped at the table edges,
so keep priors inside the grid.

Physics
-------

Hot massive stars emit photons above hydrogen's 13.6 eV ionisation threshold.
After an electron recombines, its cascade through bound levels releases
discrete photons, including Hα and Hβ; photoelectrons also heat the gas, and
collisions excite metal ions, which radiate cooling lines such as [O III]. A
hydrogen recombination line therefore mostly counts absorbed ionising photons,
while a metal-line ratio also depends on temperature, abundances and
ionisation state. The ionisation parameter
:math:`U = Q_{\rm H}/(4\pi r^2 n_{\rm H} c)` is the ratio of the
ionising-photon density to the hydrogen density.

The luminosity of each line is

.. math::

   L_\ell = \sum_{w} \mathrm{SFR}_w\,\Lambda_{\ell,w}(Z_*, Z_{\rm gas}, U) ,

summed over the windows :math:`w` = 0–10 and 10–20 Myr, with
:math:`\Lambda` the line luminosity per unit SFR from the Cloudy grid. Only
the first window receives birth-cloud dust. The lines enter the photometry as
delta functions at their redshifted wavelengths.

Lyα has its Case B strength with no escape fraction, as in FSPS and
Prospector; exclude it if that is not wanted. The model does not fit gas
density, ionising-photon escape, shocks or AGN excitation (see
:doc:`/guide/spectral/agn/narrow_lines` for the latter).

With the Prospector-α bins, the first SFH bin spans 0–30 Myr, so the two
windows have the same SFR; two line channels do not mean that the fitted
history resolves those times.

References: `Byler et al. (2017)`_; `Ferland et al. (2013)`_ for Cloudy.
