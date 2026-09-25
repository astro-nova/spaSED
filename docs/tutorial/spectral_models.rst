Choosing a spectral model
=========================

The spectrum of each model pixel comes from a
:py:class:`~prospect.spectral.SpectralModel`, which is built from a list of
components. Each component describes one piece of physics: the stellar
population, nebular emission, dust attenuation, dust emission, an AGN, or
absorption by the intergalactic medium. This page describes the available
components and the set-ups that suit common kinds of data. How the components
work internally is described in :doc:`/review/spectral_model`,
:doc:`/review/stellar_emulator` and :doc:`/review/emission`.

A first spectral model
----------------------

For optical to near-IR imaging of a galaxy without an AGN, the recommended
model has three components:

.. code-block:: python

   sm = SpectralModel(
       [SpeculatorContinuum(MODEL_DIR, intrinsic=True, max_resolution=500),
        NebularLines(),
        DustAttenuation("kc13")],
       param_ties={"gas_logz": "logzsol"})
   print(sm.describe())

* :py:class:`~prospect.spectral.SpeculatorContinuum` is the stellar emulator.
  With ``intrinsic=True`` it provides only the dust-free light of the stars
  (and their nebular continuum), split into stars younger and older than
  10 Myr so that birth-cloud dust can be applied to the young ones.
* :py:class:`~prospect.spectral.NebularLines` adds the nebular emission lines,
  whose luminosities follow the star formation rate of the last 20 Myr implied
  by the stellar population.
* :py:class:`~prospect.spectral.DustAttenuation` applies dust: a diffuse
  screen (the Kriek & Conroy 2013 curve here) to everything, and an extra
  birth-cloud screen to the young stars and their lines.
* ``param_ties`` makes the gas-phase metallicity equal to the stellar
  metallicity in every pixel, since broadband images constrain it very weakly
  on its own.
* ``max_resolution=500`` bins the emulator output to a resolving power of at
  most 500. Broadband photometry changes by less than 0.005 mag, and the model
  becomes several times cheaper. Leave it out if you want the full-resolution
  spectrum (for plotting spectra, not for fitting photometry).

:py:meth:`~prospect.spectral.SpectralModel.describe` prints how the
components are linked and lists every parameter with its default. It is worth
reading once for every new set-up. For the model above it looks like this
(abridged):

.. code-block:: text

   Evaluation order:
     [emitter] stellar
         channel stellar_young: continuum, intrinsic
         channel stellar_old: continuum, intrinsic
         provides mass_formed
         ...
         provides logzsol
         provides sfr_young
         fixed inputs: dust2=0, dust_index=0, dust_ratio=0, fagn=1e-05, agn_tau=20
         young/old split at 10 Myr (FSPS young-star + nebular-continuum tables)
     [emitter] nebular_lines
         channel neb_young: lines, intrinsic
         channel neb_old: lines, intrinsic
         requires sfr_young <- stellar
         requires logzsol <- stellar
     [stage] dust
         provides L_absorbed
         provides tau_diffuse
         attenuates stellar_young: diffuse + birth; stellar_old: diffuse; neb_young: diffuse + birth; neb_old: diffuse

   Parameters (name [n] default units : used by):
     logzsol          [1] default=required log10 Z/Zsun : stellar
     logsfr_ratios    [6] default=0.0 log10 : stellar
     zred             [1] shared default=0.0  : stellar
     ...
     dust2            [1] default=0.0  : dust
     dust_index       [1] default=0.0  : dust
     dust_ratio       [1] default=1.0  : dust
     ...

   Tied parameters (param_ties):
     gas_logz         <- logzsol : stellar, nebular_lines

The components
--------------

.. list-table::
   :header-rows: 1
   :widths: 24 12 64

   * - Component
     - Kind
     - What it adds
   * - :py:class:`~prospect.spectral.SpeculatorContinuum`
     - emitter
     - The stellar continuum from the speculator emulator of the Prospector-α
       model (Alsing et al. 2020), 1000 Å – 30 µm. Either the dust-free stars
       (``intrinsic=True``) or the full spectrum as the network was trained,
       with dust, dust emission and the AGN torus built in.
   * - :py:class:`~prospect.spectral.NebularLines`
     - emitter
     - 166 nebular emission lines from the FSPS Cloudy grids, scaled by the
       recent star formation rate.
   * - :py:class:`~prospect.spectral.NebularContinuum`
     - emitter
     - The nebular continuum, for stellar emitters that do not already include
       it (the stock emulator does).
   * - :py:class:`~prospect.spectral.YoungStars`
     - emitter
     - Stars younger than 10 Myr from exact FSPS tables. Used internally by
       the emulator's young/old split, and on its own next to an emulator of
       old stars only.
   * - :py:class:`~prospect.spectral.DustAttenuation`
     - stage
     - Diffuse and birth-cloud dust screens with a choice of curve
       (``kc13``, ``calzetti``, ``power_law``, ``reddy``); computes the
       absorbed luminosity for energy balance.
   * - :py:class:`~prospect.spectral.DustEmission`
     - emitter
     - Draine & Li (2007) dust emission, normalised by energy balance to the
       luminosity the dust absorbs.
   * - :py:class:`~prospect.spectral.AGNTorus`
     - emitter
     - The Nenkova et al. (2008) clumpy torus, as in FSPS.
   * - :py:class:`~prospect.spectral.AGNDisk`
     - emitter
     - An accretion-disk continuum (the Temple et al. 2021 template used by
       Prospector, or a power law).
   * - :py:class:`~prospect.spectral.AGNLines`
     - emitter
     - AGN narrow emission lines with the Richardson et al. (2014) ratios.
   * - :py:class:`~prospect.spectral.IGMAbsorption`
     - stage
     - Madau (1995) absorption by the intergalactic medium.
   * - :py:func:`~prospect.spectral.param_quantity`,
       :py:class:`~prospect.spectral.Derived`,
       :py:class:`~prospect.spectral.ContinuitySFH`
     - derived
     - Small helpers that turn parameters into the physical quantities other
       components use, for example to make the nebular SFR a free parameter.

*Emitters* produce light, *stages* change it (dust and the IGM), and *derived*
components compute quantities from parameters. Components pass physical
quantities to each other, such as the recent SFR, the stellar metallicity or
the luminosity absorbed by dust, and the model connects them automatically
(see `Linking components`_ below). The order in which you list the components
does not matter: the model works out the evaluation order from these links,
and the wavelength grid comes from the stellar emulator wherever it is in the
list.

The stellar emulator in its two modes
-------------------------------------

The stock emulator networks were trained on FSPS spectra of the Prospector-α
model that include dust attenuation, dust emission, the AGN torus and the
nebular continuum, but not the nebular emission lines. The emulator can be
used in two ways.

**Intrinsic mode** (``intrinsic=True``, recommended). The network is
evaluated with no dust and the torus switched off, which leaves the stars and
their nebular continuum. Dust, dust emission and the AGN then come from the
separate modules, with their own parameters. The output is split at 10 Myr
into ``stellar_young`` and ``stellar_old`` channels, using exact FSPS tables
for the young stars, so that birth-cloud dust reaches only the young stars as
in FSPS. This mode follows FSPS as closely as the network itself allows in the
UV to near-IR, and much more closely in the mid-IR, where the network's own
dust emission disagrees with FSPS (see :doc:`/review/validation`).

**As trained** (``intrinsic`` left out). The network produces the full
attenuated spectrum, including dust emission and the torus, from its own
``dust2``, ``dust_index``, ``dust_ratio``, ``fagn`` and ``agn_tau`` inputs. A
``DustAttenuation`` stage in the same model then attenuates only the emission
lines, with the same parameter values. This mode reproduces fits made before
the modular model existed.

A few options of :py:class:`~prospect.spectral.SpeculatorContinuum` are worth
knowing:

``max_resolution``
   Bins the output to bins no narrower than :math:`\lambda/R`. The binning is
   folded into the network's PCA basis, so it costs nothing at run time and
   every other module works on fewer wavelengths. ``500`` is a good choice for
   photometry.

``wave_range=(lo, hi)``
   Keeps only rest-frame wavelengths in this range. It makes the network
   cheaper, but it should not be used together with
   :py:class:`~prospect.spectral.DustEmission`, because the absorbed
   luminosity is integrated over the grid and trimming the UV would lose most
   of it.

``young_split``
   On by default in intrinsic mode. Turning it off gives a single
   ``stellar_nosplit`` channel that receives only the diffuse dust screen, so
   young stars miss their birth-cloud dust; this is mainly useful for
   comparisons.

A note on redshift: in these networks, redshift only sets the ages of the star
formation history bins (through the age of the universe), and the training set
covers :math:`0.5 < z < 2.5`. Below :math:`z = 0.5` the oldest bin reaches
ages the network never saw, so low-redshift fits deserve a check, for example
with :py:meth:`~prospect.models.jax_scene_model.JaxSceneModel.component_sed`
and its comparison against FSPS.

Common set-ups
--------------

Optical to near-IR imaging
~~~~~~~~~~~~~~~~~~~~~~~~~~

The model at the top of this page. Without bands in the rest-frame mid-IR
there is no need for dust emission: no band sees it.

Adding mid-IR bands
~~~~~~~~~~~~~~~~~~~

With bands in the rest-frame mid-IR, such as WISE W3 and W4 or Spitzer MIPS
24 µm, the dust emission becomes visible and
:py:class:`~prospect.spectral.DustEmission` should be added. It re-emits the
luminosity absorbed by the dust stage with Draine & Li (2007) templates, so
the total infrared luminosity is set by energy balance and adds no free
parameters; only the shape of the infrared spectrum depends on the
``duste_*`` parameters.

.. code-block:: python

   sm = SpectralModel(
       [SpeculatorContinuum(MODEL_DIR, intrinsic=True, max_resolution=500),
        NebularLines(),
        DustAttenuation("kc13"),
        DustEmission()],
       param_ties={"gas_logz": "logzsol"})

The emulator's grid ends at 30 µm in the rest frame, so a band redward of
:math:`30\,\mu{\rm m} \times (1+z)` sees no model flux at all. Leave such bands
out.

A galaxy with an AGN
~~~~~~~~~~~~~~~~~~~~

The torus adds mid-IR emission and the accretion disk a blue, point-like
component. Normalising both relative to the galaxy keeps their parameters
easy to interpret:

.. code-block:: python

   sm = SpectralModel(
       [SpeculatorContinuum(MODEL_DIR, intrinsic=True, max_resolution=500),
        NebularLines(),
        AGNTorus("fagn"),                      # L_torus = fagn x L_bol of the stars (FSPS)
        AGNDisk(normalization="galaxy_5500"),  # fagn_bbb = L_nu,AGN / L_nu,galaxy at 5500 A
        AGNLines(normalization="disk"),        # narrow lines tied to the disk luminosity
        DustAttenuation("kc13"),
        DustEmission()],
       param_ties={"gas_logz": "logzsol"})

The AGN parameters are usually made spatial and kept near the nucleus with a
radial prior (:doc:`spatial_priors`). For a galaxy without an AGN, leave the
AGN modules out altogether: every continuum channel costs time in each
gradient.

Reproducing a fit with the emulator's own dust
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   sm = SpectralModel([SpeculatorContinuum(MODEL_DIR, max_resolution=500),
                       NebularLines(),
                       DustAttenuation("kc13")],
                      param_ties={"gas_logz": "logzsol"})

Here ``dust2`` has no default (the network needs it, so give it an ``init`` or
a prior), and ``dust2``, ``dust_index``, ``dust_ratio``, ``fagn`` and
``agn_tau`` go into the network. Their training ranges are then hard limits:
``dust2`` 0–4, ``dust_index`` −1–0.4, ``dust_ratio`` 0–2, ``fagn`` 1e-5–3 and
``agn_tau`` 5–150, and starting values have to lie inside them (for example
``fagn`` at 1e-3 with a prior of ``T(1e-5, 3)``).

The legacy emulator basis
~~~~~~~~~~~~~~~~~~~~~~~~~

A :py:class:`~prospect.sources.jax_speculator_basis.JaxSpeculatorBasis` can
still be passed wherever a spectral model is expected. It behaves like the
previous set-up without ``NebularLines``: the network as trained, with no
emission lines. Fits made with versions of this basis before the unit fixes
are not directly comparable with new ones (see
:doc:`/review/stellar_emulator`).

Blue bands at high redshift
~~~~~~~~~~~~~~~~~~~~~~~~~~~

When a band reaches below rest-frame Lyα, add
:py:class:`~prospect.spectral.IGMAbsorption`. The nebular line list includes
Lyα with Case B strength and no escape fraction, as in FSPS and Prospector;
drop it with ``NebularLines(exclude=["Ly-alpha 1215"])`` if that is not
wanted.

Dust attenuation options
------------------------

:py:class:`~prospect.spectral.DustAttenuation` follows the two-component
model of FSPS and Prospector. Each channel is seen through a set of *screens*:

``diffuse``
   Optical depth ``dust2`` (:math:`\tau_V`) with the chosen curve. The KC13
   curve (``"kc13"``) has a free slope ``dust_index`` and a UV bump whose
   strength follows the slope; ``"calzetti"`` and ``"reddy"`` have fixed
   shapes; ``"power_law"`` is :math:`(\lambda/5500\,\text{Å})^{\rm index}`.
``birth``
   An extra power-law screen for stars younger than 10 Myr and their nebular
   emission, with optical depth ``dust1 = dust_ratio * dust2``
   (``birth="ratio"``, the default and the Prospector-α choice) or a free
   ``dust1`` (``birth="dust1"``), and slope ``dust1_index`` (−1).
``agn``
   Extra reddening of the AGN disk, ``dust4`` with slope ``dust4_index``.

By default the young stellar and nebular channels get ``diffuse + birth``,
the older ones and the torus get ``diffuse``, the disk gets ``diffuse + agn``,
and the AGN lines are left unattenuated, as in Prospector. The mapping can be
changed per channel, and new screens can be defined, for example a separate
diffuse screen for the AGN:

.. code-block:: python

   from prospect.spectral import Screen

   dust = DustAttenuation(
       "kc13",
       screens={"agn_diffuse": Screen("dust2_agn", "kc13", "dust_index")},
       channel_screens={"agn": ("agn_diffuse",)})

This declares a new parameter ``dust2_agn`` that behaves like any other.

Linking components
------------------

Components are linked by named *quantities*. The emulator, for example,
provides ``sfr_young`` (the mean SFR in the last 0–10 and 10–20 Myr) and
``logzsol``, which the nebular lines require; the dust stage provides
``L_absorbed``, which the dust emission requires. The model resolves every
link when it is built and raises an error naming the component and the
missing quantity if something cannot be found. :doc:`/review/spectral_model`
lists all the quantities.

Two kinds of ties change these links.

Tying one parameter to another
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``param_ties`` makes a parameter follow another one instead of being set:

.. code-block:: python

   sm = SpectralModel([...], param_ties={"gas_logz": "logzsol"})                        # equal, per pixel
   sm = SpectralModel([...], param_ties={"gas_logz": lambda p, xp: p["logzsol"] - 0.2})  # any function

A tied parameter stops being a parameter of the model. It disappears from the
parameter configuration, ``describe()`` lists it under "Tied parameters",
every component that reads it sees the tied value, and trying to set it raises
an error. A function tie receives the per-pixel parameters in ``p`` and must
use ``xp`` (numpy or jax.numpy) for any array operation, so that it works in
both. Prospector's own ``depends_on`` mechanism is not supported by the scene
model, which refuses it, because its compiled forward model would ignore it.

Untying a quantity
~~~~~~~~~~~~~~~~~~

The nebular emission normally follows the emulator's SFH. To fit the nebular
SFR separately, for example with narrow-band Hα imaging, make it a parameter
of its own:

.. code-block:: python

   from prospect.spectral import param_quantity

   sm = SpectralModel([SpeculatorContinuum(MODEL_DIR, intrinsic=True, max_resolution=500),
                       NebularLines(), DustAttenuation("kc13"),
                       param_quantity("sfr_young", "log_sfr_young", log=True)],
                      ties={"sfr_young": "from:log_sfr_young"},
                      param_ties={"gas_logz": "logzsol"})

``log_sfr_young`` (log10 M☉/yr) is then an ordinary parameter that can be
spatial and free. A tie can also be scoped to one consumer, for example
``ties={"nebular_lines.logzsol": "param:logzsol_neb"}`` gives the nebular lines
their own stellar-metallicity parameter while the emulator keeps ``logzsol``.
Note that in intrinsic mode the emulator's young/old split uses its own
``sfr_young``, so untying the nebular SFR affects the lines only.

Looking at a spectral model on its own
--------------------------------------

A spectral model can be evaluated without a scene, which is useful for getting
a feeling for its parameters. Parameters are given as a dictionary; scalars
are broadcast to every pixel:

.. code-block:: python

   params = {"logmass": 9.0, "logzsol": -0.3, "logsfr_ratios": np.zeros(6),
             "zred": 1.2, "dust2": 0.3}
   out = sm.evaluate(params, n_pix=1)
   wave, lnu = sm.spectrum(params, n_pix=1)    # continuum + lines drawn as Gaussians
   print(out.quantities["stellar.sfr_young"])  # mean SFR in 0-10 and 10-20 Myr

``out.lnu`` is the rest-frame continuum :math:`L_\nu` in L☉/Hz with the mass
applied, ``out.line_lum`` the line luminosities in L☉, and ``out.quantities``
every quantity the components provided, keyed ``"<component>.<quantity>"``.

Writing a new component
-----------------------

A new emission mechanism is a small class: it declares its parameters, the
channels it produces and the quantities it requires or provides, and computes
its output with array operations from ``xp``. The component then works in the
scene model and is differentiable.

.. code-block:: python

   from prospect.spectral import Emitter, Parameter, ChannelInfo, Output, LN10

   class PowerLawXRB(Emitter):
       channels = {"xrb": ChannelInfo("continuum", attenuated=False)}

       def __init__(self):
           super().__init__(name="xrb")
           self.parameters = [Parameter("log_lxrb", -10.0, "log10 Lsun/Hz", "at 1 um")]
           self.requires = ["sfr_young"]    # arrives in q["sfr_young"]

       def setup(self, model):
           self._ln_shape = -0.5 * np.log(model.wave / 1e4)

       def __call__(self, p, q, ctx, xp):
           ln = p["log_lxrb"][:, None] * LN10 + self.const("_ln_shape", xp)[None, :]
           return Output(continuum={"xrb": ln})       # ln L_nu, (n_pix, n_wave)

Map the new channel to dust screens with
``DustAttenuation(channel_screens={"xrb": ("diffuse",)})``; an intrinsic
channel without a mapping receives the diffuse screen, with a warning.
:doc:`/review/spectral_model` describes the component interface in full.

The next step is to decide which parameters vary from pixel to pixel and
which are fitted (:doc:`parameters`).
