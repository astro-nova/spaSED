The stellar population and the emulator
=======================================

The stellar spectrum of each pixel comes from the speculator neural emulator
(Alsing et al. 2020) of the Prospector-α model, wrapped as the emitter
:py:class:`~spased.spectral.SpeculatorContinuum`. This page describes the
underlying physical model, the network and its verified conventions, the star
formation history and the quantities derived from it, the intrinsic mode that
restricts the network to the dust-free stars, the split into young and old
stars, and the binning of the output.

The emulator is one of two interchangeable stellar sources. The other,
:py:class:`~spased.spectral.SSPStars`, sums precomputed FSPS spectra
directly: the per-bin FSPS spectra of the Prospector-α bins (which reproduce
Prospector's ``FastStepBasis`` exactly, including FSPS's metallicity
interpolation) or every FSPS single stellar population with any star
formation history. It has no emulator error, no training range, and none of
the restrictions below on redshift, but needs the tables built once from
python-fsps (:doc:`/guide/spectral/index`).

For an assembly recipe see :doc:`/guide/spectral/index`; the companion
components are described in :doc:`/guide/spectral/index`.

How a population of stars makes a spectrum
------------------------------------------

A simple stellar population (SSP) represents stars born together with one
metallicity and an initial mass function (IMF). The IMF sets how many stars
form at each mass; evolutionary tracks determine which stages those stars
occupy at a given age; stellar spectral libraries supply their light.
Integrating SSPs over the star formation history gives

.. math::

   L_\nu^*(\lambda) = \int_0^{t_{\rm age}}
       \mathrm{SFR}(t)\,\ell_\nu^{\rm SSP}(\lambda,t,Z_*)\,dt,

where :math:`t` is lookback time and :math:`\ell_\nu^{\rm SSP}` is luminosity
per unit mass formed. FSPS carries out this population synthesis
`Conroy et al. (2009)`_ `Conroy & Gunn (2010)`_. Hot, short-lived stars strongly affect UV light;
longer-lived populations contribute more of the accumulated mass and red
light. Metallicity affects stellar temperatures and spectral absorption,
so mass, age and metallicity cannot be read from a single color.

The neural network is a fast approximation to that synthesis calculation,
not a different physical source of light `Alsing et al. (2020)`_. The IMF, stellar
tracks and training-time emission prescriptions remain assumptions even
when evaluation is fast. Changing those assumptions generally requires
new training spectra and compatible tables, not merely a different prior.

.. figure:: /_static/figures/stellar_sfh.svg
   :alt: Two seven-bin histories with the same formed mass but different recent SFR, plus the separate age windows used for birth-cloud dust and nebular emission.
   :width: 100%

   Stellar mass weights all ages, but different wavelengths weight them
   differently. The age windows at right explain why splitting young light
   for attenuation does not introduce finer fitted SFH time resolution.

Constructor reference
---------------------

.. code-block:: python

   SpeculatorContinuum(
       model_dir=None, inputs=None, n_inputs=14,
       output_units="ln_maggies_10pc",
       submodels=("100_400", "400_1100", "1100_30000"),
       wave_range=None, mass_param="auto", sfh="continuity_zred",
       baked_dust_curve="kc13", attenuated=True, channel="stellar",
       forward=None, wave=None, intrinsic=False, young_split=True,
       young_table=None, nebular_continuum_table=None,
       fixed_inputs=None, max_resolution=None, name="stellar")

``model_dir``, ``submodels``
   Directory and ordered subdirectories containing the trained ``model.pkl``
   files. ``model_dir`` is required unless an external ``forward`` is given.
   The three default submodels cover 1000 Å–30 µm.
``intrinsic``, ``young_split``
   ``intrinsic=False`` is the constructor default (the network as trained).
   The user guide recommends ``True`` for separate dust and torus
   models. With intrinsic mode, ``young_split=True`` uses young-star and
   nebular-continuum tables to split out the light receiving birth-cloud
   dust. With it off, the single intrinsic channel receives diffuse dust
   only. Young stars remain in the total spectrum.
``young_table``, ``nebular_continuum_table``
   Alternative tables for that split, defaulting to the shipped ones.
   They have no effect when the split is disabled. See :doc:`/guide/spectral/emulator/young_stars`
   and :doc:`/guide/spectral/nebular/continuum` for their assumptions.
``max_resolution``, ``wave_range``
   ``None`` preserves full sampling and coverage. A positive resolution
   such as 500 bins output for broadband fitting. ``wave_range=(lo, hi)``
   selects rest-frame Å, while retaining the 5480–5520 Å normalization
   window. Do not trim wavelengths required by the filters or dust-energy
   integral. Resolution binning requires loaded networks, not ``forward``.
``mass_param``
   ``"auto"`` accepts ``logmass`` or ``mass``; ``"logmass"`` and ``"mass"``
   declare the chosen scale explicitly. Supply one mass convention:
   log10 Msun formed or linear Msun formed. If both reach evaluation,
   ``logmass`` takes precedence. The scene helper normally uses ``logmass``.
``sfh``
   ``"continuity_zred"`` computes young-window SFRs from the stock ratios
   and redshift. A callable ``f(p, xp)`` must return ``(n_pix, 2)`` in
   Msun/yr. ``None`` disables the SFR quantity and is incompatible with the
   young/old split. An alternative provider must match the population the
   network actually predicts; changing ``sfh`` does not retrain it.
``inputs``, ``n_inputs``
   ``None`` selects ``PROSPECTOR_ALPHA_INPUTS``. A custom list contains
   ``EmulatorInput(name, index, transform, default, units, doc)`` entries.
   ``n_inputs`` is the number of scalar network inputs, including every
   entry of a vector slice; it is not necessarily ``len(inputs)``.
``output_units``
   ``"ln_maggies_10pc"`` (stock), ``"ln_Lnu"`` or ``"ln_Llambda"``, all
   per Msun formed. The latter two use Lsun/Hz and Lsun/Å respectively.
   These options interpret the network output, not its plotted units.
``fixed_inputs``
   Dictionary of network input constants, removed from its exposed
   parameters. Intrinsic mode fills in dust-free defaults and a torus floor,
   but user entries take precedence. Overriding them with nonzero dust can
   invalidate the intrinsic-light and energy-balance assumptions.
``attenuated``, ``baked_dust_curve``
   ``attenuated=True`` marks as-trained output as already dust-attenuated.
   ``baked_dust_curve="kc13"`` specifies the diffuse law undone for the
   5500 Å galaxy reference used by :doc:`/guide/spectral/agn/disk_temple21`. It does not change the
   network's spectrum. Intrinsic mode forces ``attenuated=False``.
``forward``, ``wave``
   Advanced alternative to network files: a callable
   ``forward(theta, xp)`` and its rest-frame Å array. Supply compatible
   ``inputs``, ``n_inputs`` and ``output_units``. File-loading wavelength
   trimming is not applied to this external forward function.
``channel``, ``name``
   Both default to ``"stellar"``. Intrinsic mode without splitting changes
   the default channel to ``"stellar_nosplit"``; with splitting the channels
   are always ``"stellar_young"`` and ``"stellar_old"``. ``name`` selects
   the prefix for provided quantities, not parameter names.

The parameter defaults, units and suggested spatial/shared choices are in
:doc:`/guide/spectral/index`. In particular, provide mass and
``logzsol`` explicitly; ``logsfr_ratios`` defaults to six zeros, ``gas_logz``
to 0, and ``zred`` to 0 (outside the stock training domain). Intrinsic
splitting also declares ``gas_logu=-2``. As-trained mode requires ``dust2``
and defaults to ``dust_index=0``, ``dust_ratio=1``, ``fagn=1e-5`` and
``agn_tau=20``. A practical initial population is ``logzsol=-0.3`` and zero
SFR ratios at the measured redshift, with mass initialized from the images.
Bounds and training-density caveats are discussed below. They must be
encoded in the fit configuration; the network does not enforce them.

The Prospector-α model
----------------------

The networks emulate FSPS (Conroy et al. 2009; Conroy & Gunn 2010) in the
Prospector-α configuration (Leja et al. 2017, 2019): MIST isochrones with the
C3K spectral library, a Chabrier (2003) IMF, a non-parametric continuity star
formation history in seven bins, the Kriek & Conroy (2013) dust curve with a
birth-cloud component, Draine & Li (2007) dust emission, the Nenkova et al.
(2008) AGN torus, and the nebular continuum. The nebular emission *lines* were
not included in the training spectra.

The networks
------------

The stock model consists of three networks for three wavelength ranges,
``100_400``, ``400_1100`` and ``1100_30000`` (in nm), which together cover
1000 Å to 30 µm in the rest frame. Their wavelength grids are concatenated,
with duplicate wavelengths at the joins removed, into one sorted grid of 5232
points; the optical network samples at 0.9 Å (a resolving power of about 6000).

Each network maps 14 inputs to a log-spectrum through a standardisation, a
multilayer perceptron and a PCA basis:

.. math::

   x^{(0)} = \frac{\vartheta - \mu_\vartheta}{s_\vartheta},\qquad
   z^{(l)} = W^{(l)} x^{(l-1)} + b^{(l)},\qquad
   x^{(l)} = \Bigl[\beta^{(l)} + (1-\beta^{(l)})\,\sigma\bigl(\alpha^{(l)} z^{(l)}\bigr)\Bigr]\,z^{(l)},

with the sigmoid-gated linear activation of speculator (trainable
:math:`\alpha, \beta` per unit), a linear output layer giving PCA coefficients
:math:`c`, and

.. math::

   \ln S(\lambda) = \bigl[(c\,s_c + \mu_c)\,\Phi\bigr](\lambda)\,s_S(\lambda) + \mu_S(\lambda) ,

where :math:`\Phi` is the PCA basis and the :math:`s, \mu` are the stored
normalisations. The activation is smooth and bounded in slope, so the network
has well-behaved gradients everywhere. The weights are read from the
speculator pickle files with a small stub in place of TensorFlow's
``ListWrapper``, so neither TensorFlow nor the speculator package is needed,
and the network is evaluated with ``xp`` operations in numpy or JAX. All
pixels go through the network in one batched pass. The matrix products run at
full float32 precision (:doc:`/technical/precision`); the weights are stored in float32.

Conventions, as verified against FSPS
-------------------------------------

The units of the network output and the transformations of the inputs are not
documented with the networks, and the speculator demonstration labels some of
them incorrectly. They were therefore established by running the networks
against python-fsps in the Prospector-α set-up (``FastStepBasis``, MIST + C3K,
the seven-bin continuity SFH with Prospector's ``zred_to_agebins``,
``dust_type=4``, ``imf_type=1``, nebular continuum on and lines off, DL07 dust
emission and the Nenkova torus) and comparing the residuals under each
candidate convention, over 1300 Å–5 µm:

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Quantity
     - Convention
     - Evidence
   * - network output
     - :math:`\ln(F_\nu/\text{maggies})` of 1 M☉ formed at 10 pc, rest frame,
       i.e. :math:`\ln L_\nu[{\rm L_\odot/Hz}] + 29.8117`
     - as :math:`\ln L_\nu`: offset 29.86 with scatter 0.13; as
       :math:`\ln L_\lambda` or :math:`\log_{10} L_\lambda`: scatter 0.6–0.9
       with a :math:`\lambda^2` tilt
   * - input 0, ``logzsol``
     - log10 Z/Z☉ (not ln)
     - at ``logzsol`` = −1: scatter 0.061 as log10, 0.206 as ln
   * - inputs 1–6, ``logsfr_ratios``
     - log10, youngest first
     - 0.123, against 0.235 and an offset of 0.5 if multiplied by ln 10
   * - input 7
     - :math:`\sqrt{\texttt{dust2}}`, with ``dust2`` = :math:`\tau_V`
     - 0.14, against 0.31 if linear
   * - inputs 8, 9
     - ``dust_index`` (KC13); :math:`\tau_1/\tau_2` (= ``dust_ratio``)
     - training mean of input 9 is 1.0 ± 0.33, the Prospector-α prior
   * - inputs 10, 11
     - :math:`\ln f_{\rm agn}`, :math:`\ln \tau_{\rm agn}`
     - training means −5.2 and 3.31 (= ln 27)
   * - input 12, ``gas_logz``
     - log10 (not ln)
     - 0.12, against 2.3 if multiplied by ln 10
   * - input 13, ``zred``
     - sets the SFH age bins through the age of the universe
     - residuals unchanged at z = 0.05 and 2
   * - nebular lines
     - not included
     - residuals at the line wavelengths
   * - at ``dust2`` = 0
     - UV–NIR as accurate as at any other ``dust2``
     - ln residuals: UV ±0.05, optical −0.07, NIR −0.13 to +0.07

The ``fagn`` and ``agn_tau`` inputs are floored at the training minima
(:math:`10^{-5}` and 5) before the logarithm, and ``dust2`` at zero before the
square root, which keeps the network inside its training envelope and the
gradient finite even when a trial point strays outside.

The conversion of the output to :math:`L_\nu` subtracts the constant
:math:`\ln\bigl(L_\odot / (4\pi (10\,{\rm pc})^2\,3631\,{\rm Jy})\bigr) =
29.8117`. The pixel's mass is then applied, :math:`\ln L_\nu \mathrel{+}=
\ln 10 \cdot \texttt{logmass}`, with a floor at :math:`\ln L_\nu = -80`.
Working with ``logmass`` rather than ``mass`` avoids an exponential followed by
a logarithm and gives the mass a gradient of the same scale as the other
parameters.

.. note::

   Earlier versions of the code assumed the output was :math:`\ln L_\lambda`
   and multiplied ``logzsol`` and ``gas_logz`` by :math:`\ln 10` before the
   network. The first error made photometry too bright by
   :math:`\lambda^2/c \times e^{29.81}` (about 90× at 5500 Å and 1200× at
   2 µm), so masses came out about 2 dex low and colours were tilted to the
   red; the second fed the network metallicities 2.3 times more extreme than
   the parameters said. Both are fixed, in the modular emitter and in the
   legacy :py:class:`~spased.sources.jax_speculator_basis.JaxSpeculatorBasis`,
   and fits made before the fixes are not directly comparable with new ones.

The star formation history
--------------------------

The SFH is the non-parametric continuity model of Leja et al. (2019). Lookback
time is divided into seven bins: 0–30 Myr, 30–100 Myr, four bins spaced
evenly in :math:`\log t` from 100 Myr to :math:`0.85\,t_{\rm univ}(z)`, and a
last bin from there to :math:`t_{\rm univ}(z)`, where :math:`t_{\rm univ}` is
the age of the universe at the galaxy's redshift. The six parameters
``logsfr_ratios`` are :math:`r_j = \log_{10}(\mathrm{SFR}_j/\mathrm{SFR}_{j+1})`,
youngest first. With :math:`c_i = \sum_{j<i} r_j` (so :math:`c_0 = 0`) and bin
durations :math:`\Delta t_i`, the SFR in bin :math:`i` of a pixel with total
formed mass :math:`M` is

.. math::

   \mathrm{SFR}_i = \frac{M\,10^{-c_i}}{\sum_k \Delta t_k\,10^{-c_k}} ,

which is evaluated in logarithmic form with a log-sum-exp, vectorised over
pixels, and with the ratios clipped to ±10 (``continuity_ln_sfrs``). The age
of the universe comes from the closed form for flat ΛCDM without radiation,

.. math::

   t_{\rm univ}(z) = \frac{2}{3\sqrt{\Omega_\Lambda}\,H_0}\,
   \operatorname{arsinh}\!\left(\sqrt{\frac{\Omega_\Lambda}{\Omega_m}}\,(1+z)^{-3/2}\right),

with the WMAP9 parameters; it is written in ``xp`` so that a free redshift
moves the bins differentiably. In the emulator the redshift enters *only*
through these bins.

The quantity passed to the nebular modules is ``sfr_young``, the mean SFR in
the two windows :math:`[0, 10)` and :math:`[10, 20)` Myr, obtained from the
piecewise-constant bin SFRs by their overlap with each window. The windows
follow FSPS, which attaches nebular emission to populations younger than
20 Myr and applies birth-cloud dust to those younger than 10 Myr
(``dust_tesc`` = 7 in log years). Any other SFH parameterisation can drive the
nebular modules as long as it provides this quantity.

Quantities provided by the emulator
-----------------------------------

Besides the continuum, the emitter provides:

* ``mass_formed``, :math:`10^{\texttt{logmass}}`;
* ``sfr_young``, as above;
* ``logzsol``, passed through for the nebular modules and the young stars;
* ``ln_L5500`` and ``ln_L5500_intrinsic``, the continuum at 5500 Å, the latter
  de-reddened with the network's own KC13 curve when the network includes dust
  (for normalising the AGN disk relative to the galaxy);
* ``L_bol_star`` in intrinsic mode, the bolometric luminosity of the dust-free
  stars (below).

The intrinsic mode
------------------

With ``intrinsic=True`` the dust and torus inputs of the network are pinned:
``dust2 = 0``, ``dust_index = 0``, ``dust_ratio = 0``, ``fagn`` at its floor of
:math:`10^{-5}` and ``agn_tau = 20``. With no dust, nothing is absorbed, so the
network's dust emission also vanishes, and what remains is the stars and their
nebular continuum. The last row of the table above is what makes this
possible: at ``dust2 = 0`` the network is as accurate in the UV to near-IR as
anywhere else in its training set. Dust, dust emission and the torus then come
from :py:class:`~spased.spectral.DustAttenuation`,
:py:class:`~spased.spectral.DustEmission` and
:py:class:`~spased.spectral.AGNTorus`, with their own parameters
(:doc:`emission`), and the emitter keeps only ``logmass``, ``logzsol``,
``logsfr_ratios``, ``gas_logz`` and ``zred`` (plus ``gas_logu`` for the split
below).

The split into young and old stars
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

FSPS applies the birth-cloud screen only to stars younger than 10 Myr and their
nebular emission. The network returns only the total, so the intrinsic
spectrum has to be split. Per unit SFR, the spectrum of stars younger than
10 Myr depends only on metallicity (the SFR is constant within the first
bin), and so does their nebular continuum, given the gas metallicity and
ionisation parameter. Both are tabulated exactly from FSPS (:doc:`emission`),
and the split is

.. math::

   L_\nu^{\rm young} = \mathrm{SFR}_{[0,10)}\,\Bigl[Y(\lambda;\,Z_*) +
   C_0(\lambda;\,Z_*, Z_{\rm gas}, U)\Bigr],
   \qquad
   L_\nu^{\rm old} = \max\!\bigl(L_\nu^{\rm total} - L_\nu^{\rm young},\;
   10^{-4} L_\nu^{\rm total}\bigr),

where :math:`Y` is the young-star table, :math:`C_0` the nebular continuum
table for the first window, and :math:`\mathrm{SFR}_{[0,10)}` the emulator's
own ``sfr_young``. The old part is the network total minus the exact young
part, so the network's errors land in the old part and are not amplified by
the split; the floor protects against a young part that exceeds the network
total by more than its own error. The two channels, ``stellar_young`` and
``stellar_old``, are stored as linear :math:`L_\nu`.

The split matters. For a galaxy with a rising SFH and ``dust2`` = 1, the
intrinsic network *without* the split (all stars behind the diffuse screen
only) is too bright by :math:`\Delta\ln F = 1.22 \pm 0.14` in the UV and
:math:`0.45 \pm 0.19` in the optical compared with FSPS, because the young
stars miss their birth-cloud dust; with the split, the modular chain matches
FSPS as well as the network itself does (:doc:`/technical/design/validation`).

The bolometric luminosity of the stars
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The torus in FSPS is normalised to the bolometric luminosity of the stars,
:math:`L_{\rm torus} = f_{\rm agn}\,L_{\rm bol,*}`. The emitter provides

.. math::

   L_{\rm bol,*} = \int L_\nu^{\rm total}\,d\nu +
   \mathrm{SFR}_{[0,10)}\,L_{\rm blue}(Z_*) ,

the integral over the model grid plus the luminosity of the young stars
blueward of the grid (below 1000 Å), which is where almost all of the ionising
output comes from, tabulated with the young stars. It includes the nebular
continuum, a difference of a few per cent from FSPS's stellar ``lbol``.

Binning the output
------------------

Broadband photometry does not need the optical network's 0.9 Å sampling, and
every continuum channel in the forward and backward pass scales with the
number of wavelengths. ``max_resolution=R`` bins the output into bins no
narrower than :math:`\lambda/R`, with a :math:`\Delta\lambda`-weighted mean of
:math:`\ln L_\nu`. Because the network's log-spectrum is linear in the PCA
coefficients, the binning matrix :math:`B` (fine to coarse, columns summing to
one) can be folded into the network itself:

.. math::

   \ln S_{\rm coarse} = \ln S\,B = \bigl[(c\,s_c + \mu_c)\,(\Phi\,{\rm diag}(s_S)\,B)\bigr] + \mu_S B ,

so the network outputs the coarse grid directly, at no run-time cost, and
every downstream module works on fewer points. At :math:`R = 500` the grid has
1354 points instead of 5232. Over FUV to W3 filters and random Prospector-α
parameters, the 99th-percentile change in photometry is below 0.003 mag at
:math:`R = 1000` and below 0.005 mag at :math:`R = 500`, well below the
emulator's accuracy of a few per cent. The binned spectrum is a mean of the
log-spectrum, so it is meant for photometry and not for spectroscopy.

``wave_range=(lo, hi)`` instead trims the grid by slicing the PCA basis (a
window around 5500 Å is always kept for the quantities above). It should not
be combined with dust emission, whose energy balance integrates over the grid.

Training ranges
---------------

The networks' input standardisation (midpoint ± 3σ of each input) gives their
training ranges, which match the Prospector-α priors: ``logsfr_ratios`` −5 to
5, ``dust2`` 0 to 4, ``dust_index`` −1 to 0.4, ``dust_ratio`` 0 to 2,
``fagn`` :math:`10^{-5}` to 3, ``agn_tau`` 5 to 150, ``gas_logz`` −2 to 0.5,
and ``zred`` 0.5 to 2.5. ``logzsol`` was drawn from a mass–metallicity
relation (its standardisation is centred at −0.37 with :math:`s = 0.36`) within
the Prospector-α bound of −1.98 to 0.19, so its extremes are sparsely sampled.
Priors should stay within these ranges. The redshift range deserves a
specific note: since redshift sets the SFH bins, a galaxy at :math:`z < 0.5`
has an oldest bin older than any in the training set. An early comparison
with FSPS at :math:`z = 0.05` was fine, but low-redshift fits are worth
checking against the exact-FSPS preset ``prospector_alpha(zred, backend="fsps_bins")``
at the same parameters (:py:meth:`~spased.models.Model.predict_scene`).

Other networks
--------------

:py:class:`~spased.spectral.SpeculatorContinuum` is not tied to the stock
networks. ``inputs`` maps parameters to network inputs with arbitrary
transforms (``EmulatorInput`` entries), ``output_units`` accepts
``"ln_maggies_10pc"``, ``"ln_Lnu"`` or ``"ln_Llambda"`` per solar mass, ``sfh``
supplies ``sfr_young`` from any parameterisation, ``fixed_inputs`` pins inputs
to constants, and ``attenuated`` says whether the network includes dust. The
cleanest end point of the modular design is a network trained on dust-free
stars older than 10 Myr only, without nebular emission, dust emission or a
torus, whose inputs would be the metallicity, the SFH and the redshift. Young
stars would then come from :py:class:`~spased.spectral.YoungStars`, and
everything else from exact tables and modules:

.. code-block:: python

   sm = ModelComponents([
       SpeculatorContinuum(old_star_dir, inputs=MY_INPUTS, n_inputs=N_NETWORK_INPUTS,
                           output_units="ln_Lnu", attenuated=False, channel="stellar_old"),
       YoungStars(), NebularContinuum(), NebularLines(),
       DustAttenuation("kc13"), DustEmission(), AGNTorus("absolute"),
   ])

A legacy :py:class:`~spased.sources.jax_speculator_basis.JaxSpeculatorBasis`
passed to the scene model as ``sps`` is evaluated through the original
emulator-only path (no emission lines, and only the wavelengths inside the
filters at a fixed redshift). It can also be wrapped into a spectral model,
with its own forward pass and parameter map, by
``SpeculatorContinuum.from_basis`` or
:py:func:`~spased.spectral.as_spectral_model`; the tests use this to check
that the two paths agree.
