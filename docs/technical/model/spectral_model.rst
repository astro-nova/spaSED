The modular spectral model
==========================

The spectrum of each model pixel is computed by a
:py:class:`~spased.spectral.ModelComponents` (package
:py:mod:`spased.spectral`). This page describes its design: the kinds of
components, how they exchange information, how a model is assembled and
evaluated, and the conventions that every component follows. The physics of
the individual components is in :doc:`stellar_emulator` and :doc:`emission`.

Motivation
----------

A neural emulator of a full stellar population synthesis model, such as the
speculator networks of the Prospector-α model (Alsing et al. 2020), is fast and
differentiable, but it fixes the physics it was trained on: the dust curve,
the dust emission, the AGN model and the nebular treatment are all baked into
the network, and anything that was left out (the stock networks have no
emission lines) cannot be added. The parts of a galaxy spectrum that are hard
to emulate, however, are the stellar templates; dust attenuation, dust
emission, nebular emission and AGN templates are cheap to compute exactly
from small tables and analytic curves.

The spectral model is built around that division. The emulator provides only
the dust-free stellar spectrum, and everything else is computed by separate
modules, each with its own parameters, that can be combined, replaced or
extended without retraining a network. Modules are linked by physical
quantities rather than by hard-coded dependencies, so that, for example, the
nebular lines follow the star formation rate of whatever stellar population is
in use, and the dust emission re-radiates whatever the dust stage absorbed.

Components
----------

A model is an ordered list of components of three kinds.

**Emitters** produce light in named *channels*. A continuum channel is a
rest-frame :math:`L_\nu` on the model's wavelength grid, shape
:math:`(n_{\rm pix}, n_\lambda)`; a line channel holds line luminosities, shape
:math:`(n_{\rm pix}, n_{\rm lines})`, on the emitter's own line list. Each
channel carries a flag saying whether dust has already been applied by the
emitter. Examples are the stellar emulator (channels ``stellar_young`` and
``stellar_old``), the nebular lines (``neb_young``, ``neb_old``), the torus
(``agn_torus``) and the dust emission (``dust_emission``).

**Stages** transform existing channels. The dust stage attenuates channels
that are not flagged as already attenuated; the IGM stage absorbs blueward of
Lyα.

**Derived** components compute parameters or quantities from other parameters,
for example a mapping from :math:`A_V` to :math:`\tau_V`, or a free parameter
that stands in for a quantity (``param_quantity``).

Each component declares:

* ``parameters``: the parameters it reads, as
  :py:class:`~spased.spectral.Parameter` declarations with a name, a default
  (a value, ``None`` for required, or ``OPTIONAL``), units, the number of values
  per pixel, and whether the parameter must be shared by all pixels;
* ``requires`` (and ``optional_requires``): the quantities it needs;
* ``provides``: the quantities it computes;
* ``channels``: for emitters, the channels it produces.

It implements ``__call__(p, q, ctx, xp)``, which receives the per-pixel
parameters ``p``, the resolved quantities ``q``, an evaluation context ``ctx``
(the wavelength grid, the number of pixels, and the channels produced so far),
and the array namespace ``xp``, and returns an
:py:class:`~spased.spectral.Output` with continuum channels (as
:math:`\ln L_\nu` or linear :math:`L_\nu`), line channels, quantities and
parameter overrides. A ``setup(model)`` hook, called once when the model is
built, lets the component put its tables on the model's wavelength grid.

Parameters
----------

The :doc:`/guide/spectral/index` reference lists the options, parameters and
limits of each built-in component. Constructor choices define which
parameters exist; :doc:`/guide/initialization/parameters` explains how to fix, fit or
share them in a scene.

Parameters are shared by name: if two components declare ``gas_logz``, they
see the same value. ``Component.rename_params({old: new})`` exposes one
component's parameters under other names (its ``__call__`` still reads the
old ones), which is how two copies of a component get separate parameters.
Parameters computed by a ``Derived`` component (its ``outputs_params``) are
not parameters of the model: they are set from the ``Derived`` output before
any other component runs. When a parameter is declared by several components, the
declarations must agree on the number of values per pixel and on whether it is
shared, and a declaration without a default wins over one with a default.
Each parameter is broadcast per pixel by ``pixel_param``: a scalar (or a
length-:math:`N` vector) is treated as shared and broadcast to every pixel,
and an array of :math:`n_{\rm pix} N` values is treated as spatial. A
parameter declared as shared (``zred``) must have exactly :math:`N` values.
The scene model's configuration therefore decides, parameter by parameter,
whether a value is shared or spatial, and the components need not know.

A parameter can be tied to another with ``param_ties``, given a parameter
name (equality, pixel by pixel) or a function ``f(p, xp)``. Tied parameters are
removed from the model's parameter list and computed from the others before
any component runs, so every component that reads them sees the same tied
value; setting a tied parameter raises an error. The usual tie is
``gas_logz = logzsol``, which makes the emulator input, the young/old split
and the nebular lines all use the stellar metallicity for the gas.

Quantities and how they are resolved
------------------------------------

Quantities are physical intermediate products that one component provides and
another requires. Every requirement is resolved once, when the model is
built, by looking in order for

1. an explicit tie in ``ties=``, either for this consumer only
   (``"<component>.<quantity>"``) or for all consumers (``"<quantity>"``); a
   tie can name a parameter (``"param:<name>"``, which is then declared), a
   providing component (``"from:<name>"``), or a function ``f(p, xp)``;
2. the first other component that provides it;
3. a parameter of the same name.

A requirement that cannot be resolved raises an error that names the
component and the quantity. The quantities used by the shipped components are:

.. list-table::
   :header-rows: 1
   :widths: 20 26 22 32

   * - Quantity
     - Units and shape
     - Default provider
     - Consumers
   * - ``sfr_young``
     - M☉/yr, :math:`(n_{\rm pix}, 2)`: mean SFR in [0, 10) and [10, 20) Myr
     - the stellar emulator's SFH
     - ``NebularLines``, ``NebularContinuum``, ``YoungStars``
   * - ``logzsol``
     - log10 Z\ :sub:`*`/Z☉
     - the stellar emulator
     - the nebular modules (through the ionising photon rate), ``YoungStars``
   * - ``mass_formed``
     - M☉
     - the stellar emulator
     - ``AGNLines("mass")``
   * - ``L_bol_star``
     - L☉, bolometric luminosity of the dust-free stars
     - the intrinsic stellar emulator
     - ``AGNTorus("fagn")``
   * - ``ln_L5500``, ``ln_L5500_intrinsic``
     - ln L☉/Hz at 5500 Å, as emitted and de-reddened
     - the stellar emulator
     - ``AGNDisk("galaxy_5500")``
   * - ``agn_log_l5500``
     - log10 λL\ :sub:`λ`\ (5500 Å)/L☉ of the disk
     - ``AGNDisk``
     - ``AGNLines("disk")``
   * - ``L_absorbed``
     - L☉, luminosity absorbed by dust
     - ``DustAttenuation``
     - ``DustEmission``
   * - ``tau_diffuse``
     - a function :math:`\lambda \mapsto \tau(\lambda)`, shape
       :math:`(n_{\rm pix}, n_\lambda)`
     - ``DustAttenuation``
     - ``DustEmission`` (self-absorption)
   * - ``L_bol_young``
     - L☉ of the stars younger than 10 Myr
     - ``YoungStars``
     - available for a user tie
   * - ``log_dust_mass``
     - log10 M☉
     - ``DustEmission``
     - diagnostic output

Each provider is told which of its quantities are actually consumed, so that
expensive ones, such as the absorbed luminosity, are only computed when some
component needs them.

The same mechanism is what makes the model adaptable. Replacing the emulator
by a network trained on a different SFH only requires that it provide
``sfr_young``; decoupling the nebular emission from the stellar SFH is a
``param_quantity`` and a tie; giving the nebular lines their own metallicity
is a scoped tie. None of this touches the components themselves.

Evaluation order
----------------

The order in which components run is a topological sort of the quantity
dependencies. Among the components whose dependencies are satisfied, derived
components run first, then emitters, then stages, and ties between these are
broken by the order in the list. This puts every emitter that does not depend
on a stage before the dust stage, and every emitter that does (dust emission,
which needs ``L_absorbed``) after it, without the user ordering anything. A
cycle of dependencies raises an error. The channels produced by emitters that
run after a stage are not seen by that stage, which is why dust emission is
flagged as final and is not attenuated again.

Evaluating the model
--------------------

:py:meth:`~spased.spectral.ModelComponents.evaluate` takes a dictionary of
parameter values and returns a
:py:class:`~spased.spectral.SpectralOutput`. It broadcasts the parameters,
applies the parameter ties, runs the components in order, and then:

* **sums the continuum channels in linear space**, giving the total
  :math:`L_\nu` (``lnu``) and its logarithm (``ln_lnu``). Channels can be stored
  as :math:`\ln L_\nu` or linear :math:`L_\nu`; storing linear values when a
  component computes them anyway saves exponentials and logarithms, which
  matters for gradients. Summing in linear space rather than with
  ``logaddexp`` halved the cost of the gradient.
* **maps the line channels onto a union line list.** Lines of different
  channels closer than 0.5 Å are merged into one entry, so that, for example,
  the AGN narrow lines add to the corresponding nebular lines; lines within
  one channel are never merged, so the full FSPS list survives intact. Each
  channel's lines are mapped by a fixed 0/1 matrix, and the total line
  luminosities are returned as ``line_lum`` on the sorted union list
  ``line_wave``.
* **collects the quantities**, keyed ``"<component>.<quantity>"``, for
  diagnostics.

Stages act on a channel according to how it is stored: an attenuation is a
subtraction of :math:`\tau` from :math:`\ln L_\nu`, or a multiplication by
:math:`e^{-\tau}` for linear channels.

Units
-----

Inside the spectral model, continuum channels are rest-frame :math:`L_\nu` in
L☉/Hz, *absolute*, with the pixel's mass already applied; lines are
luminosities in L☉ at rest-frame vacuum wavelengths in Å. A floor of
:math:`\ln L_\nu = -80` replaces :math:`-\infty` wherever a logarithm of zero
could appear, which keeps single-precision arithmetic finite. Conversion to
observed fluxes and projection through the filters happen in the scene model
(:doc:`/technical/observations/forward_model`).

One code path for numpy and JAX
-------------------------------

Every component is written against an array namespace ``xp``, which is either
numpy or ``jax.numpy``. The same code therefore runs in numpy (for analysis,
the tests, and the 1D Prospector interface) and inside the compiled,
differentiated scene model; the two agree to :math:`5\times10^{-5}`. Two
helpers make this safe:

* ``const(key, xp)`` caches each numpy constant (a table on the model grid, a
  curve) converted to the backend, created at compile time so that no JAX
  tracer is ever stored, and at the backend's working precision;
* ``matmul(a, b, xp)`` performs matrix products at full float32 precision on
  JAX (see :doc:`/technical/precision`).

There is no dependency on TensorFlow: the emulator's weights are read from
their pickles and the network is evaluated with ``xp`` operations.

Describing a model
------------------

:py:meth:`~spased.spectral.ModelComponents.describe` prints the evaluation
order, each component's channels and whether they are pre-attenuated, the
provider of every required quantity, the screens the dust stage applies to
each channel, and every parameter with its default, its units and the
components that use it. :py:meth:`~spased.spectral.ModelComponents.scene_configs`
turns the parameter list into the configuration of the scene model, and
:py:meth:`~spased.spectral.ModelComponents.get_galaxy_spectrum` lets the same
model serve as the ``sps`` object of an ordinary 1D Prospector fit.

Extending the model
-------------------

A new mechanism is a component class (an example is given in
:doc:`/guide/spectral/index`). The same interface covers larger changes.
To use a population synthesis code other than FSPS, for example Bagpipes, one
would train a network on its dust-free stellar spectra and load it with
``SpeculatorContinuum(model_dir, inputs=[...], output_units=..., sfh=fn,
attenuated=False)``, map Bagpipes' dust parameters to the attenuation stage
with a :py:class:`~spased.spectral.Derived` component, add its dust curve to
``CURVES``, and give ``NebularLines`` a table in the same format built from
Bagpipes' Cloudy grids.
