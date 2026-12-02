Emission and absorption mechanisms
==================================

This page describes the physics modules that complete the stellar spectrum of
:doc:`stellar_emulator`: young stars, nebular lines and continuum, dust
attenuation, dust emission, the AGN torus, disk and narrow lines, and
absorption by the intergalactic medium. Each module reproduces the
corresponding part of FSPS or Prospector, and most are driven by small tables
computed once from FSPS, which ship with the package. The comparison of the
modules with FSPS is summarised in :doc:`/technical/design/validation`.

For settings and fitting choices, use the individual references:
:doc:`/guide/spectral/emulator/young_stars`, :doc:`/guide/spectral/nebular/lines`, :doc:`/guide/spectral/nebular/continuum`,
:doc:`/guide/spectral/dust_attenuation/index`, :doc:`/guide/spectral/dust_emission/index`, :doc:`/guide/spectral/agn/torus_nenkova`,
:doc:`/guide/spectral/agn/disk_temple21`, :doc:`/guide/spectral/agn/narrow_lines` and :doc:`/guide/spectral/igm/madau95`.

All modules follow the conventions of :doc:`spectral_model`: continuum
channels are rest-frame :math:`L_\nu` in L☉/Hz, lines are luminosities in L☉,
and interpolation in every table is clamped at the grid edges, as in FSPS, so
the model stops changing (and its gradient vanishes) outside a table.

Young stars
-----------

:py:class:`~spased.spectral.YoungStars` provides the light of stars younger
than 10 Myr,

.. math::

   L_\nu^{\rm young}(\lambda) = \mathrm{SFR}_{[0,10)}\,Y(\lambda;\,Z_*),
   \qquad
   Y(\lambda; Z_*) = \int_0^{10\,{\rm Myr}} L_\nu^{\rm SSP}(\lambda;\,t, Z_*)\,dt ,

per unit SFR. Within the first SFH bin the SFR is constant, so this depends
only on the stellar metallicity. The table (``young_stars_fsps_mist.npz``) holds
:math:`Y` for 11 metallicities from −2 to 0.5, on the FSPS wavelength grid from
100 Å, computed from FSPS SSPs (MIST, C3K, Chabrier). It is interpolated onto
the model grid in :math:`\ln\lambda` and linearly in :math:`L_\nu` between
metallicity nodes, like FSPS's continuous-metallicity interpolation. The
bolometric luminosity per unit SFR, and the part of it blueward of the model
grid, are tabulated at the same time; the latter completes the stellar
bolometric luminosity used by the torus (:doc:`stellar_emulator`).

The same table is used in two ways: inside the emulator's young/old split, and
as a stand-alone emitter next to a network trained on old stars only.

Nebular emission lines
----------------------

:py:class:`~spased.spectral.NebularLines` follows FSPS's nebular model
(Byler et al. 2017), in which Cloudy line luminosities per ionising photon are
attached to the ionising output of young stellar populations. For each of
the two young windows :math:`w`, :math:`[0,10)` and :math:`[10,20)` Myr, the
table holds the line luminosity per unit SFR,

.. math::

   \Lambda_{w,\ell}(Z_*, Z_{\rm gas}, U) = \int_{w} Q(t;\,Z_*)\;
   l_\ell(t;\,Z_{\rm gas}, U)\;dt ,

where :math:`Q(t; Z_*)` is the hydrogen-ionising photon rate of an FSPS SSP of
age :math:`t` per solar mass formed, and :math:`l_\ell(t; Z_{\rm gas}, U)` is
the Cloudy luminosity of line :math:`\ell` per ionising photon, from the FSPS
grid for the MIST isochrones. :math:`Q` is interpolated in :math:`\log t` and
:math:`l_\ell` linearly in :math:`\log t` (FSPS's own scheme), and the time
integral uses a fine logarithmic grid with trapezoidal weights. The table has
11 stellar metallicities (−2 to 0.5), 11 gas metallicities (−1.98 to 0.2),
7 ionisation parameters (log U from −4 to −1), 166 lines and the two windows.

At run time,

.. math::

   L_{i\ell}^{(w)} = \mathrm{SFR}_{i,w}\;
   \exp\!\Bigl[\,\text{trilinear interpolation of } \ln\Lambda_{w,\ell}
   \text{ at } (Z_{*,i}, Z_{{\rm gas},i}, U_i)\Bigr],

with :math:`\mathrm{SFR}_{i,w}` the ``sfr_young`` quantity of the stellar
emitter and :math:`Z_*` its ``logzsol``. The two windows are separate channels,
``neb_young`` and ``neb_old``, because only the first receives birth-cloud
dust. The lines therefore add no free parameters beyond ``gas_logz`` and
``gas_logu``: their strength follows the star formation of the last 20 Myr that
the stellar population implies, and their ratios follow the metallicities and
the ionisation parameter. For three test settings the line luminosities agree
with FSPS to within 3%.

Two properties of the FSPS nebular model carry over. Lyα is included with
its Case B strength, with no escape fraction and no IGM absorption, as in FSPS
and Prospector; ``exclude=["Ly-alpha 1215"]`` removes it. And the ionising
output of MIST (with rotation) and C3K gives about
:math:`3.1\times10^{41}` erg/s of Hα per M☉/yr, 1.7 times the Starburst99-based
calibration of Kennicutt (1998); this is a property of the stellar models, not
of the module.

Nebular continuum
-----------------

:py:class:`~spased.spectral.NebularContinuum` computes the free–free,
free–bound and two-photon continuum in the same way, from the FSPS Cloudy
continuum grid, as :math:`L_\nu` per unit SFR for each window. The raw table
would be large (1342 wavelengths from 900 Å to 100 µm at every node of the
grid), so it is stored as a truncated SVD of :math:`\ln L_\nu` with 16
components per window; the reconstruction error is at most 0.005 in
:math:`\ln L_\nu`. At run time the SVD coefficients are interpolated
trilinearly and multiplied into the basis, which has been put on the model
grid when the model was built. The stock emulator already includes the
nebular continuum, so this module is only needed next to emitters that do
not; the young-window table is, however, used by the emulator's young/old
split.

Dust attenuation
----------------

:py:class:`~spased.spectral.DustAttenuation` is a stage that attenuates
every channel not already flagged as attenuated, with FSPS's two-component
model (Charlot & Fall 2000). A *screen* has an optical depth
:math:`\tau(\lambda) = \tau_V\,k(\lambda)`, and a channel seen through several
screens is multiplied by :math:`\exp(-\sum \tau)`.

Screens can also cover only part of the light (``f_unobscured``, Lower et
al. 2022), with transmission :math:`f + (1-f)e^{-\tau}`. The absorbed
luminosity is split into ``L_absorbed_birth``, ``L_absorbed_agn`` and
``L_absorbed_diffuse`` by following the light through the screens in that
order (birth cloud first): for a young channel the birth cloud absorbs
:math:`L(1 - T_b)` and the diffuse ISM :math:`L\,T_b(1 - T_d)`, so the parts
sum to ``L_absorbed`` exactly. Dust emission models can re-emit any of the
parts (``TwoComponentDust`` re-emits the birth-cloud part as warm dust and the
diffuse part as cold dust).

The FSPS curves are ports of FSPS's ``dust_type`` options, as in Prospector's
``fake_fsps`` (and tested against it to machine precision). ``salim18`` and
``noll09`` free the bump of the KC13 form, ``ccm89`` is FSPS's
``dust_type=1``, and ``f99``, ``g03_smc`` and ``g03_lmc`` follow Fitzpatrick
(1999) and Gordon et al. (2003). The original four are:

``power_law`` (FSPS ``dust_type=0``)
   :math:`k(\lambda) = (\lambda/5500\,\text{Å})^{\delta}`.
``calzetti`` (``dust_type=2``)
   The Calzetti et al. (2000) curve as coded in FSPS, normalised at V and
   clipped at zero in the far infrared.
``kc13`` (``dust_type=4``, Prospector-α)
   The Kriek & Conroy (2013) curve, a Calzetti curve with a UV bump whose
   strength is tied to the slope, multiplied by a power law:

   .. math::

      k(\lambda;\delta) = \Bigl[k_{\rm Cal}(\lambda) + \frac{E_b(\delta)\,D(\lambda)}{4.05}\Bigr]
      \left(\frac{\lambda}{5500\,\text{Å}}\right)^{\delta},
      \qquad E_b = 0.85 - 1.9\,\delta ,

   with the Drude profile :math:`D(\lambda) = (\lambda\,\Delta\lambda)^2 /
   [(\lambda^2 - \lambda_0^2)^2 + (\lambda\,\Delta\lambda)^2]`,
   :math:`\lambda_0 = 2175` Å and :math:`\Delta\lambda = 350` Å.
``reddy`` (``dust_type=6``)
   The Reddy et al. (2015) curve.

Three screens are defined by default:

* ``diffuse``: :math:`\tau_V` = ``dust2``, the chosen :doc:`diffuse curve </guide/spectral/dust_attenuation/curves>`
  and its shape parameters;
* ``birth``: :math:`\tau_V` = ``dust_ratio`` × ``dust2`` (or a free ``dust1``),
  a power law with slope ``dust1_index`` (default −1, as FSPS);
* ``agn``: :math:`\tau_V` = ``dust4``, a power law with slope ``dust4_index``,
  Prospector's extra reddening of the AGN disk.

Each channel is mapped to a set of screens:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Channels
     - Screens
   * - ``stellar_young``, ``neb_young``, ``nebc_young``
     - diffuse + birth
   * - ``stellar_old``, ``neb_old``, ``nebc_old``, ``stellar_nosplit``
     - diffuse
   * - ``agn`` (disk or QSOGen), ``agn_broad`, ``agn_balmer`, ``agn_feii``
     - diffuse + agn
   * - ``agn_torus``
     - diffuse (as FSPS)
   * - ``agn_lines``, ``agn_scattered``
     - none

An intrinsic channel without a mapping gets the diffuse screen and a warning.
Both the mapping and the screens can be replaced, for example to give the AGN
its own diffuse screen.

The stage also provides the two quantities that dust emission needs. The
absorbed luminosity,

.. math::

   L_{\rm abs} = \sum_{c} \int \bigl(L_\nu^{c,\rm int} - L_\nu^{c,\rm att}\bigr)\,d\nu
   + \sum_{c,\ell} L_{c\ell}\,\bigl(1 - e^{-\tau(\lambda_\ell)}\bigr),

counts every attenuated channel, lines included (or the subset given by
``energy_balance=``), with trapezoidal weights in frequency. It is computed
only when a component consumes it. The diffuse optical depth is provided as a
function :math:`\lambda \mapsto \tau_{\rm diffuse}(\lambda)`, so that the dust
emission can evaluate it on its own template grid.

Dust emission
-------------

:py:class:`~spased.spectral.DustEmission` re-emits the absorbed luminosity
with the Draine & Li (2007) templates, as FSPS does. The template spectrum is a
mixture of dust heated by a single radiation field :math:`U_{\rm min}` and dust
heated by a power-law distribution of fields from :math:`U_{\rm min}` to
:math:`10^6`,

.. math::

   S(\lambda) = (1-\gamma)\,S_\delta(\lambda;\,q_{\rm PAH}, U_{\rm min})
              + \gamma\,S_{\rm pl}(\lambda;\,q_{\rm PAH}, U_{\rm min}),

interpolated bilinearly in :math:`(q_{\rm PAH}, U_{\rm min})` on a grid of 7 PAH
fractions (0.47–4.58%) and 22 values of :math:`U_{\rm min}` (0.1–25), with
:math:`\gamma` clipped to [0, 1]. The parameters are ``duste_qpah``,
``duste_umin`` and ``duste_gamma``.

FSPS lets the dust emission be absorbed again by the diffuse dust, and
iterates: the re-absorbed luminosity is re-emitted, part of it absorbed again,
and so on until convergence. This iteration has a closed form. Let
:math:`\hat S = S/\int S\,d\nu` be the normalised template and
:math:`T = e^{-\tau_{\rm diffuse}}`. A first emission of amplitude
:math:`L_{\rm abs}` escapes with fraction :math:`f = \int \hat S\,T\,d\nu`, and
the remaining :math:`(1-f)` is re-emitted with the same shape. Summing the
geometric series of re-emissions, the total emitted amplitude is
:math:`L_{\rm abs}/f`, and the escaping spectrum is

.. math::

   L_\nu^{\rm dust}(\lambda) = \frac{S(\lambda)\,T(\lambda)}{\int S\,T\,d\nu}\;L_{\rm abs} ,

which carries exactly :math:`L_{\rm abs}` in total, as energy balance requires.
The module computes this closed form, which is exact and differentiable. The
normalising integral is computed on the templates' own wavelength grid, and
the spectrum is only evaluated where the templates are non-zero (redward of
1 µm), which saves most of the cost of the channel. The dust mass is provided
in FSPS's convention, :math:`M_{\rm dust} = 3.21\times10^{-3}/(4\pi)\,
L_{\rm abs}/\int S\,d\nu` with the templates in their native units.

With FSPS's own young and old stars as input, attenuation, dust emission,
torus and lines together reproduce FSPS to 0.6% or better from 1200 Å to
300 µm, and the bolometric luminosity is conserved to 0.5% when dust emission
is included.

AGN torus
---------

:py:class:`~spased.spectral.AGNTorus` implements FSPS's ``agn_dust``: the
Nenkova et al. (2008) clumpy torus templates, tabulated at 9 optical depths
from 5 to 150 and normalised so that :math:`\int f_\nu\,d\nu = 1`. They are
interpolated onto the model grid in :math:`\log\lambda` and
:math:`\log f_\nu`, and linearly in ``agn_tau`` (clamped to 5–150), as in FSPS.
The luminosity is either FSPS's, :math:`L_{\rm torus} = f_{\rm agn}\,
L_{\rm bol,*}` with the stellar bolometric luminosity of
:doc:`stellar_emulator` (``normalization="fagn"``), or absolute,
``log_ltorus`` (``"absolute"``). The torus is seen through the diffuse dust,
as in FSPS. It should not be combined with the emulator in its as-trained
mode, whose output already contains a torus.

AGN accretion disk
------------------

:py:class:`~spased.spectral.AGNDisk` adds the continuum of an accretion
disk, either with the template of Temple et al. (2021) used for Prospector's
AGN continuum (`Wang et al. (2025)`_, first released as a 2024 preprint), normalised
by its mean over 5480–5520 Å, or
with a power law :math:`L_\nu \propto \nu^{\alpha}`. It is normalised either
absolutely, by ``log_lagn_5500`` :math:`= \log_{10}(\lambda L_\lambda(5500\,
\text{Å})/L_\odot)`, or relative to the galaxy (``"galaxy_5500"``, as in
`Wang et al. (2025)`_), by ``fagn_bbb`` :math:`= L_{\nu,\rm AGN}/L_{\nu,\rm gal}` at 5500 Å,
where the galaxy is de-reddened by ``dust2`` only, which is Prospector's
treatment. The disk is attenuated by the diffuse screen and by the extra
``dust4`` screen (Prospector's ``dust4_type=1``), and provides its 5500 Å
luminosity for the narrow lines.

AGN narrow lines
----------------

:py:class:`~spased.spectral.AGNLines` adds 23 narrow lines with the ratios
to Hβ of Richardson et al. (2014, their model "a42"), as in Prospector's
``AGNSpecModel``. The Hβ luminosity is set absolutely (``log_lhbeta_agn``), per
solar mass formed (``agn_elum``, Prospector's normalisation), or relative to
the disk (``log_hbeta_to_l5500``). The lines are left unattenuated, as in
Prospector, and they merge with the nebular lines of the same wavelength in
the model's union line list.

IGM absorption
--------------

:py:class:`~spased.spectral.IGMAbsorption` applies the mean
intergalactic absorption of Madau (1995), as in FSPS and Prospector's
``fake_fsps.add_igm``: line blanketing by the first 17 Lyman-series lines,

.. math::

   \tau_{\rm lines}(\lambda_{\rm obs}) = \sum_j A_j\left(\frac{\lambda_{\rm obs}}{\lambda_j}\right)^{3.46}
   \quad\text{for } \lambda_j < \lambda_{\rm obs} < \lambda_j(1+z),

plus Madau's approximation to photoelectric absorption blueward of the Lyman
limit. ``igm_factor`` scales the optical depth. By default every channel that
is not flagged as pre-attenuated is absorbed, which includes the emulator's
channels in intrinsic mode but not its single channel in the as-trained mode;
``channels=[...]`` chooses explicitly. Whether the stock emulator's training
spectra include IGM absorption blueward of 1216 Å has not been checked.

The data tables
---------------

All tables are built from ``$SPS_HOME`` with python-fsps by
``scripts/build_spectral_tables.py``, with MIST isochrones, a Chabrier IMF and
FSPS's own physical constants, and ship with the package in
``spased/spectral/data``:

.. list-table::
   :header-rows: 1
   :widths: 34 50 16

   * - File
     - Content
     - Size
   * - ``nebular_lines_fsps_mist.npz``
     - Cloudy lines × :math:`Q(t, Z_*)` integrated per unit SFR: 2 windows × 11
       :math:`Z_*` × 11 :math:`Z_{\rm gas}` × 7 :math:`U` × 166 lines
     - 0.8 MB
   * - ``nebular_cont_fsps_mist_svd.npz``
     - nebular continuum on the same axes, SVD with 16 components,
       900 Å–100 µm
     - 0.3 MB
   * - ``young_stars_fsps_mist.npz``
     - :math:`\int_0^{10\,\rm Myr} L_\nu^{\rm SSP}\,dt` per unit SFR, 11
       :math:`Z_*`
     - 0.1 MB
   * - ``dust_emission_dl07.npz``
     - DL07 (MW3.1), 7 :math:`q_{\rm PAH}` × 22 :math:`U_{\rm min}` × (δ,
       power law)
     - 1.1 MB
   * - ``agn_torus_nenkova08.npz``
     - Nenkova et al. (2008), 9 values of :math:`\tau`
     - 9 kB

A different IMF or isochrone set therefore means one rebuild of the tables
(``--imf-type``, ``--isochrone``), with the emulator retrained to match.
