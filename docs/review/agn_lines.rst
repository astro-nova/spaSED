AGN lines: AGNLines and the broad-line region
=============================================

:py:class:`~prospect.spectral.AGNLines` adds 23 narrow lines with fixed
luminosity ratios to Hβ from Richardson et al. (2014), model ``a42``, as in
Prospector's ``AGNSpecModel``. Each line has
:math:`L_\ell=r_\ell L_{\rm H\beta}`. There are no fitted widths, velocities,
gas metallicity or ionization parameter. The line ratios are a model
assumption, not diagnostic quantities inferred from the data. The broad
lines and continua of a type-1 nucleus are separate components, described
in `The broad-line region`_ below.

What makes the lines different from H II-region lines
------------------------------------------------------

An AGN supplies an ionizing spectrum that can maintain highly ionized gas
and extended partially ionized zones. Recombination gives hydrogen lines;
electron collisions excite ions such as O++, which can then radiate
forbidden lines such as [O III]. The square brackets denote transitions
with low radiative probabilities, not absorption features. In sufficiently
low-density gas an excited ion can radiate before a collision removes its
excitation. The same basic gas processes occur in :doc:`nebular_lines`, but
the ionizing source and cloud conditions change their ratios.

The locally optimally emitting cloud models of [Richardson2014]_ combine
cloud conditions to explain AGN narrow-line spectra. This implementation
selects one ratio set, rather than fitting that cloud distribution. For
example, increasing the amplitude brightens Hβ and [O III] together; it
cannot change their ratio to accommodate a different ionization state.
The diagram in :doc:`agn_disk` shows the disk, dust and narrow-line gas as
distinct physical contributors.

Constructor settings
--------------------

.. code-block:: python

   AGNLines(normalization="absolute", lines=None,
            channel="agn_lines", name="agn_lines")

``normalization``
   ``"absolute"`` (default), ``"mass"`` or ``"disk"``; the parameter table
   below gives their definitions and required quantities.
``lines``
   ``None`` selects ``RICHARDSON14_LINES``. Otherwise supply a sequence of
   ``(name, vacuum_wavelength_Angstrom, ratio_to_Hbeta)`` triples. For example
   ``[("Hbeta", 4862.763, 1.0), ("[O III]", 5008.314, 8.53)]`` keeps two
   lines. Ratios are integrated luminosity ratios, not peak-height ratios;
   use non-negative values. This setting replaces the default list.
``channel``, ``name``
   Both default to ``"agn_lines"``. The default dust mapping leaves these
   lines unattenuated, although the emitter marks them intrinsic. To add
   host extinction use
   ``DustAttenuation(channel_screens={"agn_lines": ("diffuse",)})``.

Parameters
----------

Only the amplitude for the selected normalization is exposed.

.. list-table::
   :header-rows: 1
   :widths: 27 13 60

   * - Parameter
     - Default
     - Definition and starting choice
   * - ``log_lhbeta_agn``
     - 0
     - Absolute mode: log10 Hβ luminosity in Lsun per pixel. No finite
       training or table limits. Initialize from an expected line flux and
       distance; 0 means one Lsun, not zero.
   * - ``agn_elum``
     - 0
     - Mass mode: Hβ luminosity in Lsun per Msun formed; requires
       ``mass_formed``. Use a non-negative prior. For example 0.01 produces
       1e6 Lsun of Hβ in a pixel containing 1e8 Msun formed.
   * - ``log_hbeta_to_l5500``
     - −2.5
     - Disk mode: log10 ratio of Hβ to the intrinsic disk's
       ``lambda L_lambda(5500 Å)``; requires ``agn_log_l5500``. Default ratio
       is about 0.00316. Start fixed; an exploratory −4 to −1 interval
       spans 0.0001–0.1, not an enforced or calibrated range.

Connections and interpretation
-------------------------------

``AGNLines(normalization="disk")`` follows :doc:`agn_disk` before disk
extinction, so reddening the disk does not automatically redden its lines.
``normalization="mass"`` follows formed stellar mass, not surviving mass or
SFR. Neither mode follows the torus luminosity.

AGN lines and :doc:`nebular_lines` may be used together. Contributions at
the same wavelength add in the union line list. Broadband images often do
not distinguish their origins: fix the AGN ratios and tie or fix the
amplitude unless the data support the extra freedom. The photometric forward
model projects the integrated narrow-line luminosities through the filters
as delta functions; apparent line widths in a plotted SED are rendering
choices (:doc:`/tutorial/seds`).

The broad-line region
---------------------

Gas much closer to the black hole moves at thousands of km/s, so its lines
are broad, and it also emits a Balmer continuum and a blend of many Fe II
lines. Three emitters describe it, each normalized to the disk's
``agn_log_l5500`` by default:

``AGNBroadLines(normalization="disk", lines=None, baldwin=False, baldwin_pivot=10.0, width="agn_blr_fwhm")``
   16 broad lines from Lyα to Hα with the ratios of the Vanden Berk et al.
   (2001) quasar composite. ``log_lhbeta_broad_to_l5500`` (default −2.0)
   sets broad Hβ relative to :math:`\lambda L_\lambda(5500)`, which is an
   equivalent width; ``normalization="absolute"`` uses ``log_lhbeta_broad``
   instead. ``baldwin=True`` lets that equivalent width fall with disk
   luminosity with slope ``agn_baldwin_beta``.
``AGNBalmerContinuum(T_e=15000.0, tau_be=1.0)``
   A partially optically thick Balmer continuum blueward of 3646 Å, with
   ``log_balmer_to_l5500`` (default −0.5) its :math:`L_\nu` at the edge over
   the disk's :math:`L_\nu(5500)`.
``AGNFeII(table, width="agn_blr_fwhm")``
   An Fe II template, broadened to the broad-line width, with
   ``log_lfeii_to_l5500`` (default −1.0). The template is built from a file
   you download (``build_spased_data.py feii``); use one instance per
   template, with ``rename_params``, for separate UV and optical amplitudes.

Unlike the narrow lines, the broad lines have a width: the FWHM
``agn_blr_fwhm`` (km/s, default 4000), one shared value for the galaxy and
common to the broad lines and Fe II. The filter projection integrates each
broadened line over the filter curve, so the width matters only where a line
falls near a filter edge or in a medium band. Their channels receive the
disk's screens by default, so an obscured nucleus loses the broad lines,
Balmer continuum and Fe II together while the narrow lines remain.

The broad and narrow Hβ normalizations are independent, so their ratio is
free. ``bl_nl_param()`` adds a derived component that replaces
``log_lhbeta_broad_to_l5500`` by ``log_bl_nl``, the log ratio of broad to
narrow Hβ, when a prior on that ratio is easier to state. The parameter
defaults are listed in :doc:`/tutorial/parameter_reference`, and a full
type-1 set-up in :doc:`/tutorial/spectral_models`.
