Setting up the parameters
=========================

Once the spectral model is chosen, each of its parameters needs two decisions:

* **spatial or shared**: does it take one value per model pixel (stellar mass,
  dust, metallicity, star formation history) or one value for the whole
  galaxy (redshift, the slope of the dust curve)?
* **free or fixed**: is it fitted, with a prior, or held at a fixed value?

Together with the model grid, these decisions define the scene model,
:py:class:`~spased.models.jax_scene_model.JaxSceneModel`. This page shows
how to make them and how to set starting values. Every parameter the spectral
components can take is listed, with units, defaults and suggested ranges, in
:doc:`parameter_reference`.

Building the configuration from the spectral model
--------------------------------------------------

:py:meth:`~spased.spectral.SpectralModel.scene_configs` turns the spectral
model's parameters into the two configuration dictionaries the scene model
takes:

.. code-block:: python

   zred = 1.2
   _, logmass_init, _ = initialize_logmass_from_image(obs_f160w, grid, band="i", zred=zred)

   shared, spatial = sm.scene_configs(
       spatial=["logmass", "logzsol", "logsfr_ratios", "dust2"],
       free={"logmass": T(4, 12),
             "logzsol": T(-1.98, 0.19),
             "logsfr_ratios": T(-5, 5),
             "dust2": T(0, 4),
             "dust_index": T(-1, 0.4)},        # free, but one value for the galaxy
       init={"logmass": logmass_init, "zred": zred,
             "logzsol": -0.5, "dust2": 0.3, "dust_index": -0.3})
   model = JaxSceneModel(shared, spatial, grid)
   print(model.ndim)          # 9 per pixel x 1600 pixels + 1 shared = 14401

The three arguments work like this:

``spatial``
   Parameters that vary from pixel to pixel. Everything else is shared.
   Parameters that must be one value for the whole scene, such as ``zred``,
   cannot be made spatial and raise an error if you try.
``free``
   Parameters to fit, each with its prior. Everything else is fixed.
``init``
   Starting values of free parameters and values of fixed ones. A spatial
   value can be a single number (the same in every pixel) or an array with one
   value per pixel (``n_pix`` values, or ``n_pix * N`` for a parameter with
   ``N`` values per pixel).

Parameters that appear in none of the three keep their defaults, which are
the Prospector-α values, so a longer parameter list in the spectral model does
not mean more free parameters. A free parameter without an ``init`` or a
default starts at the middle of its prior's bounds. A parameter with no
default that is not given a value (for example ``logzsol``) raises an error
that names it.

The stellar mass is an exception worth knowing: the emulator accepts either
``logmass`` (log10 M☉ formed) or ``mass`` (M☉ formed), so both are optional
and neither has a default. Put ``logmass`` in ``spatial``, ``free`` and
``init`` as above. ``logmass`` enters the model directly as a logarithm, which
keeps gradients well scaled; ``mass`` is only there for compatibility.

Writing the configuration by hand
---------------------------------

The configuration dictionaries use Prospector's usual format, so they can also
be written directly. ``N`` is the number of values *per pixel* for spatial
parameters:

.. code-block:: python

   shared = {
       "zred":        {"N": 1, "isfree": False, "init": 1.2},
       "dust_index":  {"N": 1, "isfree": True,  "init": -0.3, "prior": T(-1.0, 0.4)},
   }
   spatial = {
       "logmass":       {"N": 1, "isfree": True, "init": logmass_init, "prior": T(4, 12)},
       "logzsol":       {"N": 1, "isfree": True, "init": -0.5,  "prior": T(-1.98, 0.19)},
       "logsfr_ratios": {"N": 6, "isfree": True, "init": 0.0,   "prior": T(-5, 5)},
       "dust2":         {"N": 1, "isfree": True, "init": 0.3,   "prior": T(0, 4)},
   }
   model = JaxSceneModel(shared, spatial, grid)

Any parameter of the spectral model left out of both dictionaries takes its
default. A spatial ``init`` can be a scalar, one value per component (for
``N > 1``), or a map of shape ``(n_y, n_x)`` (``(n_y, n_x, N)``). Priors are
not copied per pixel: a scalar prior applies to the whole map. To let the
prior vary across the grid, give its parameters as maps, e.g.
``T(mini=floor_map, maxi=12)``. The scene model refuses configurations with
``depends_on``, because its compiled forward model would silently ignore them;
use ``param_ties`` in the spectral model instead (see
:doc:`spectral_models`).

The parameter vector
--------------------

The model stores every parameter in its natural shape: a shared parameter as
a vector of length ``N``, a spatial one as an ``(n_y, n_x)`` map, or
``(n_y, n_x, N)`` with several values per pixel. The samplers need a single
vector, so the free parameters are also collected into ``theta``, with the
shared parameters first and then the spatial ones, each spatial parameter
stored pixel by pixel in row-major order (and, for parameters with several
values per pixel, all values of one pixel together):

.. code-block:: python

   model.ndim                    # number of free parameters
   model.theta                   # current free-parameter vector
   model.theta_index             # {name: slice into theta}
   model.params                  # all parameters (free and fixed), as maps/vectors
   model.params["dust2"]         # (n_y, n_x) map of the current values
   model.set_parameters(theta)   # update from a new vector
   model.get_pixel_map("dust2")  # a copy of that map
   model.layout                  # the ParameterLayout: shapes, priors, packing

A spatial parameter's slice reshapes directly into a map:

.. code-block:: python

   idx = model.theta_index
   dust2_map = model.theta[idx["dust2"]].reshape(grid.n_y, grid.n_x)
   sfh_cube = model.theta[idx["logsfr_ratios"]].reshape(grid.n_y, grid.n_x, 6)

The dimension grows quickly. For a 10 × 10 grid with the typical set of free
parameters:

.. list-table::
   :header-rows: 1
   :widths: 30 20 20

   * - Parameter
     - Type
     - Count
   * - ``logmass``
     - spatial
     - 100
   * - ``logzsol``
     - spatial
     - 100
   * - ``logsfr_ratios``
     - spatial, 6 per pixel
     - 600
   * - ``dust2``
     - spatial
     - 100
   * - ``dust_index``
     - shared
     - 1
   * - **Total**
     -
     - **901**

A 40 × 40 grid has 14 401 parameters and an 87 × 87 grid about 68 000. This is
why the fitting relies on gradients, spatial priors and a good mass matrix,
and why the grid should be no finer than the data need.

A typical set of free parameters
--------------------------------

For optical to near-IR imaging, a good starting point is:

* ``logmass``, ``logzsol``, ``logsfr_ratios`` and ``dust2`` free and spatial,
  which is 9 parameters per pixel;
* ``dust_index`` free and shared, or fixed at 0;
* ``gas_logz`` tied to ``logzsol`` (see :doc:`spectral_models`);
* ``zred`` fixed at the galaxy's redshift;
* everything else fixed at its default.

Add ``fagn`` (and ``fagn_bbb`` for the disk) per pixel, with the radial AGN
prior, when a nucleus is expected, and the ``duste_*`` parameters, as shared
parameters, only with rest-frame mid- to far-IR coverage.
:doc:`parameter_reference` gives the reasoning parameter by parameter.

About the redshift
~~~~~~~~~~~~~~~~~~

``zred`` is always shared. It is normally fixed at the known redshift of the
galaxy. It can be free, in which case the filter weights are recomputed inside
the model as it moves, so both the distance and the movement of spectral
features through the filters respond to it. Remember that the stock emulator
was trained for :math:`0.5 < z < 2.5` (see :doc:`spectral_models`).

Priors on individual parameters
-------------------------------

Every free parameter needs a prior, given in Prospector's usual form, and the
log-posterior evaluates the full, normalised density of each. The supported
classes are ``Uniform``, ``TopHat``, ``Normal``, ``StudentT``,
``ClippedNormal``, ``LogUniform``, ``LogNormal`` and ``Beta`` (all in
``spased.priors``). Any other prior class raises an error, rather than
being silently treated as flat.

The optimiser and the sampler work in an unconstrained space: a parameter
whose prior has two finite bounds is mapped through a sigmoid, one with a
single bound through an exponential, and an unbounded one is left as it is.
Results always come back in physical units. Two consequences are worth
keeping in mind:

* **Bounded priors suit parameters with hard limits**, which is most of them:
  the emulator inputs have training ranges, and the data tables for nebular
  emission, dust emission and the torus have grid edges beyond which the model
  stops changing. Keep priors inside those ranges
  (:doc:`parameter_reference`).
* **Starting values must lie strictly inside the bounds.** A sigmoid only
  reaches its bounds at infinity, so a parameter started exactly at a bound
  (``dust2 = 0`` with a prior starting at 0, say) starts at an infinite
  unconstrained coordinate. Start it a little inside, such as ``dust2 = 0.3``.

Unbounded priors (``Normal``, ``StudentT``) matter mainly when the GMRF prior
of a parameter is whitened during sampling, which works best without a sigmoid
in the way (see :doc:`fitting`). Keep ``logsfr_ratios`` bounded, though:
Prospector-α's own ``StudentT(mean=0, scale=0.3, df=2)`` is unbounded and lets
the ratios leave the emulator's training range of ±5, so use
``TopHat(-5, 5)``.

Starting values
---------------

The sampler starts from the MAP, and the optimiser that finds the MAP starts
from ``init``, so reasonable starting values save optimiser time and help it
into the right region. Scalar values are fine for most parameters
(``logzsol = -0.5``, ``dust2 = 0.3``, ``logsfr_ratios = 0``, which is a
constant SFH). The stellar mass is different: it varies by orders of magnitude
across the galaxy, and a flat starting value leaves the optimiser a long way
to go. :py:func:`~spased.models.initialization.initialize_logmass_from_image`
builds a starting mass map from one image:

.. code-block:: python

   logmass_map, logmass_flat, sersic = initialize_logmass_from_image(
       obs_f160w, grid, band="i", zred=1.2)

It fits a Sérsic profile to the image, converts the image's total flux into a
total luminosity and then a total mass with a mass-to-light ratio, and spreads
that mass over the model grid following the Sérsic profile. ``band`` names the
*rest-frame* band that the image traces, which selects a default mass-to-light
ratio (Chabrier IMF, Bell et al. 2003):

.. list-table::
   :header-rows: 1
   :widths: 20 20

   * - Rest-frame band
     - M/L (M☉/L☉)
   * - ``u``
     - 2.0
   * - ``g``
     - 1.8
   * - ``r``
     - 1.5
   * - ``i``
     - 1.2
   * - ``z``
     - 1.0
   * - ``J``
     - 0.8
   * - ``H``
     - 0.6
   * - ``K``
     - 0.5

Pass ``ml_ratio=`` directly for other bands or if you have a better estimate.
The image must be in maggies (give the observation a ``zeropoint`` if it is in
counts). The function prints the Sérsic parameters, the total flux, luminosity
and mass, which are worth comparing with any published mass of the galaxy.
It is a rough starting point, not a measurement: there is no K-correction and
the solar absolute magnitude is taken as 4.83 in every band. Pixels far from
the galaxy get a floor of :math:`10^5` M☉ (``logmass_floor=5``), which should
lie inside the ``logmass`` prior. :doc:`/review/initialization` describes the
recipe in detail.

The next step is to decide how strongly neighbouring pixels are linked
(:doc:`spatial_priors`).
