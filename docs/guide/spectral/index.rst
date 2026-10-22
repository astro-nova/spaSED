The spectral model
==================

The spectrum of every model pixel comes from a
:py:class:`~spased.spectral.ModelComponents`, built from a list of
*components*. Each component describes one piece of physics: the stellar
population, nebular emission, dust attenuation, dust emission, an AGN, or
absorption by the intergalactic medium. *Emitters* produce light, *stages*
change it (dust, the IGM), and *derived* components compute quantities from
parameters. The order of the list does not matter: the model works out the
evaluation order from the quantities the components pass to each other.

.. code-block:: python

   from spased.spectral.builders.fsps import resolve_nebular

   neb = resolve_nebular()
   sm = ModelComponents(
       [SSPStars(basis="ssp", sfh=DelayedTauSFH(), max_resolution=500),
        NebularLines(table=neb["lines"]), NebularContinuum(table=neb["cont"]),
        DustAttenuation("calzetti"),
        DustEmission()],
       param_ties={"gas_logz": "logzsol"})
   print(sm.describe())

* :doc:`SSPStars <ssp/index>` computes the stars from exact FSPS spectra,
  here with a :doc:`delayed-τ <ssp/delayed_tau>` star formation history.
* :doc:`NebularLines <nebular/lines>` and :doc:`NebularContinuum
  <nebular/continuum>` add the emission of the gas ionised by young stars, from
  tables built for the same FSPS set-up.
* :doc:`DustAttenuation <dust_attenuation/index>` applies dust, here with the
  :doc:`Calzetti curve <dust_attenuation/calzetti>`, and computes how much
  light the dust absorbs.
* :doc:`DustEmission <dust_emission/dl07>` re-emits that light in the
  infrared.
* ``param_ties`` makes the gas-phase metallicity equal to the stellar
  metallicity in every pixel (:doc:`linking`).
* ``max_resolution=500`` bins the spectra to a resolving power of at most 500:
  broadband photometry changes by less than 0.005 mag and the model becomes
  several times cheaper.

.. figure:: /_static/figures/spectral_energy_flow.svg
   :alt: Stars emit continuum and ionize gas; dust attenuates stellar and gas light and reradiates absorbed energy in the infrared; escaping light passes through the IGM and the telescope response.
   :width: 100%

   A guide to the physics, not the software evaluation order. The dust
   energy balance is local to each model pixel; IGM absorption is external
   to the galaxy and does not heat its dust.

Available components
--------------------

Use the :doc:`builder` to select components interactively and export a Python
constructor with parameter settings.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Section
     - What it adds
   * - :doc:`ssp/index`
     - stars from exact FSPS spectra, with a choice of nine star formation
       histories
   * - :doc:`emulator/index`
     - stars from the speculator neural-network emulator, with a continuity
       star formation history
   * - :doc:`nebular/index`
     - emission lines and continuum of gas ionised by young stars
   * - :doc:`dust_attenuation/index`
     - the attenuation curve and the dust screens in front of each part of the
       spectrum, and the luminosity the dust absorbs
   * - :doc:`dust_emission/index`
     - infrared emission of the dust that re-radiates that luminosity
   * - :doc:`agn/index`
     - accretion disk, torus, narrow and broad lines, Balmer continuum, Fe II
   * - :doc:`igm/index`
     - absorption by intergalactic hydrogen below rest-frame Lyα
   * - :doc:`linking`
     - tying parameters of different components to each other
   * - :doc:`new_modules`
     - writing your own component
   * - :doc:`presets`
     - ready-made set-ups that match other SED-fitting codes

Every model has its own page with the same parts: how to create it, a table
of its parameters, the physics with references, and a figure.

.. note::

   **The parameter tables.** *Default* is the value a parameter takes when it
   is neither fitted nor set; it is a starting point of the computation, not a
   prior. *Suggested prior* stays inside the range where the model is defined
   (the emulator's training range, or the grid of a data table, outside which
   the model stops changing and its gradient is zero); where neither applies
   it is marked *illustrative*, to be adapted to your data. Absolute
   luminosities are per model pixel and depend on the grid. *Usually* is the
   common choice: *spatial* (one value per pixel), *shared* (one value for the
   galaxy), *fixed*, or *tied* to another parameter.

.. toctree::
   :hidden:

   ssp/index
   emulator/index
   nebular/index
   dust_attenuation/index
   dust_emission/index
   agn/index
   igm/index
   linking
   new_modules
   presets

Reading ``describe()``
----------------------

:py:meth:`~spased.spectral.ModelComponents.describe` prints how the components
are linked and lists every parameter with its default. It is worth reading
once for every new set-up. For a model with the emulator it looks like this
(abridged):

.. code-block:: text

   Evaluation order:
     [emitter] stellar
         channel stellar_young: continuum, intrinsic
         channel stellar_old: continuum, intrinsic
         provides mass_formed
         ...
         provides sfr_young
     [emitter] nebular_lines
         channel neb_young: lines, intrinsic
         channel neb_old: lines, intrinsic
         requires sfr_young <- stellar
         requires logzsol <- stellar
     [stage] dust
         provides L_absorbed
         attenuates stellar_young: diffuse + birth; stellar_old: diffuse; ...

   Parameters (name [n] default units : used by):
     logzsol          [1] default=required log10 Z/Zsun : stellar
     zred             [1] shared default=0.0  : stellar
     dust2            [1] default=0.0  : dust
     ...

   Tied parameters (param_ties):
     gas_logz         <- logzsol : stellar, nebular_lines

*Channels* are the named pieces of the spectrum each emitter produces; dust
screens are assigned per channel. Adding a component does not make its
parameters free: which parameters are fitted is decided when the scene model
is set up (:doc:`/guide/initialization/parameters`), and everything else stays
at the defaults listed here.

Choosing components
-------------------

Choose components from the *rest-frame* coverage of your bands and the
emission you need to explain:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Your data
     - Components
   * - Rest-frame UV to near-IR
     - stars (:doc:`ssp/index` or :doc:`emulator/index`), :doc:`nebular/index`,
       :doc:`dust_attenuation/index`
   * - Bands in the rest-frame mid- or far-IR (WISE W3/W4, MIPS 24 µm, ...)
     - add :doc:`dust_emission/index`
   * - A nucleus that may host an AGN
     - add :doc:`agn/index`, with the radial prior of
       :doc:`/guide/spatial_priors/radial_agn`
   * - Bands below rest-frame Lyα
     - add :doc:`igm/index`

A useful sequence is to fit stars, nebular emission and dust first, look at
the residual images and aperture SEDs, and then add the infrared or nuclear
components the data can constrain. Every continuum channel costs time in each
gradient, so leave out components no band can see.

Avoid counting the same emission twice:

* The emulator includes the nebular continuum; do not add
  ``NebularContinuum`` to it (``SSPStars`` needs it).
* The emulator as trained also includes dust emission and the torus; do not
  add ``DustEmission`` or ``AGNTorus`` to it.
* Nebular lines and the AGN disk, lines and broad-line-region continua are
  separate from every stellar component.

Looking at a spectral model on its own
--------------------------------------

A spectral model can be evaluated without a scene, which is a good way to get
a feeling for its parameters. Parameters are given as a dictionary; scalars
are broadcast to every pixel:

.. code-block:: python

   params = {"logmass": 9.0, "logzsol": -0.3, "tage": 3.0, "tau": 1.0,
             "zred": 0.5, "dust2": 0.3}
   out = sm.evaluate(params, n_pix=1)
   wave, lnu = sm.spectrum(params, n_pix=1)    # continuum + lines drawn as Gaussians
   print(out.quantities["stellar.sfr_young"])  # mean SFR in 0-10 and 10-20 Myr

``out.lnu`` is the rest-frame continuum :math:`L_\nu` in L☉/Hz with the mass
applied, ``out.line_lum`` the line luminosities in L☉, and ``out.quantities``
every quantity the components provided, keyed ``"<component>.<quantity>"``.

How the components are connected and evaluated is described in
:doc:`/technical/model/spectral_model`, the equations and data tables in
:doc:`/technical/model/emission`, and the original papers, with reading notes,
in :doc:`/technical/design/references`.
