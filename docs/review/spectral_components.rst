Spectral component reference
============================

Use :doc:`/tutorial/spectral_models` to assemble a model, then the pages here
to choose its settings and priors. :doc:`spectral_model` explains how
components are connected; :doc:`emission` collects the emission and absorption
equations and the provenance of the shipped tables.

Start with the physical explanations and figures on each page, then use the
constructor and parameter sections when building a fit. The annotated
:doc:`references` links the original papers and suggests what to read for
each mechanism. Figures marked *schematic* show physical relationships;
the parameter-comparison curves are calculated from the actual implementation.

.. toctree::
   :maxdepth: 1

   agn_disk
   agn_torus
   agn_lines
   nebular_lines
   nebular_continuum
   young_stars
   dust_attenuation
   dust_emission
   igm_absorption
   continuity_sfh

The stellar emulator has its own reference, :doc:`stellar_emulator`, including
all ``SpeculatorContinuum`` constructor options and its training domain. The
table-based stellar source, ``SSPStars``, and its star formation histories
are described in :doc:`/tutorial/spectral_models`. Some pages cover a family
of components: :doc:`agn_lines` includes the broad-line region
(``AGNBroadLines``, ``AGNBalmerContinuum``, ``AGNFeII``), :doc:`agn_torus`
includes ``AGNTorusTable``, and :doc:`dust_emission` includes the modified
blackbody, Casey (2012), two-component and template dust models.

Settings, parameters and limits
-------------------------------

A **constructor setting** selects a model family, table or normalization when
you build the component. A **parameter** is a numerical input that can be
fixed or fitted, spatial or shared, through ``sm.scene_configs``
(:doc:`/tutorial/parameters`). Adding a component does not automatically make
its parameters free. Defaults are computational starting values, not priors
or evidence that the component is present.

The pages distinguish three kinds of range:

* **Table support:** interpolation clamps to the nearest edge outside this
  interval, creating flat directions. Keep fitted values within the table.
* **Emulator training domain:** the network can extrapolate outside it, but
  its accuracy there is not established. These are not automatically enforced
  prior bounds.
* **Illustrative prior:** a starting choice to adapt to the source, bands and
  spatial resolution. It is neither a code limit nor a universal physical
  range. Absolute luminosities are per model pixel and therefore depend on
  the chosen grid.

Use ``sm.describe()`` after assembling the model: shared parameter names are
merged, ties remove parameters, and the actual parameter list depends on the
selected options. Set positive amplitudes and bounded parameters strictly
inside their prior bounds when initializing a fit. Keep an unconstrained
component fixed or omit it when the data cannot measure it.

``name`` identifies a component in quantity keys, for example
``agn_disk.agn_log_l5500``. ``channel`` (or ``channels``) identifies its emitted
light for attenuation and absorption. Renaming a component does not rename
its parameters; ``component.rename_params({"old": "new"})`` does, for
example to give two copies of one component separate parameters
(:doc:`/tutorial/spectral_models`). Renaming a channel may require an explicit dust-screen
mapping; see :doc:`dust_attenuation`. A component without a stellar emitter
needs an explicit rest-frame Angstrom grid, for example
``SpectralModel([AGNDisk()], wave=np.geomspace(1000, 3e5, 2000))``.
