Choosing the parameters
=======================

Each parameter of the spectral model needs two decisions:

* **spatial or shared**: does it take one value per model pixel (stellar mass,
  dust, metallicity, star formation history) or one value for the whole
  galaxy (redshift, the slope of the dust curve)?
* **free or fixed**: is it fitted, with a prior, or held at a fixed value?

:py:meth:`~spased.spectral.ModelComponents.scene_configs` takes these
decisions as one dictionary entry per parameter and returns the two
configuration dictionaries of the scene model:

.. code-block:: python

   params = {
       "logmass":    {"spatial": True, "prior": TopHat(mini=4, maxi=12), "init": logmass_map},
       "dust2":      {"spatial": True, "prior": TopHat(mini=0, maxi=4), "init": 0.3},
       "dust_index": {"prior": TopHat(mini=-1, maxi=0.4), "init": -0.3},     # shared, fitted
       "zred":       {"init": 1.2},                           # shared, fixed
   }
   model = Model(sm, params, grid, spatial_priors=spatial_priors)

If you prefer to group parameters by where they live, put each name in
``params["shared"]`` or ``params["spatial"]``. For a map generated from a
total luminosity and a centre, use ``params["parametric"]``. See
:doc:`point_source` for a complete source definition.

Each entry can have:

``spatial``
   One value per pixel (default False: one value for the scene). Parameters
   that must be one value for the whole scene, such as ``zred``, raise an
   error if made spatial.
``prior``
   The prior of a fitted parameter. A parameter with a prior is free.
``free``
   True by default when a prior is given; ``False`` fixes a parameter that
   has one.
``init``
   The value of a fixed parameter (an actual science input), or the
   provisional starting value of a free one (finite and inside its prior;
   the initialization stage replaces it unless ``method="configured"``): a
   number, or a map for a spatial parameter (:doc:`starting_values`). A free
   parameter without ``init`` or a default starts at the middle of its
   prior's bounds.

Parameters not listed are shared and fixed at their defaults (listed by
``sm.describe()`` and on the model pages of :doc:`/guide/spectral/index`), so
a long parameter list in the spectral model does not mean many free
parameters. A required parameter with no default and no value (such as
``logzsol``) raises an error that names it. Tied parameters
(``param_ties``) cannot be set.

The same can be written as lists, ``sm.scene_configs(spatial=[...],
free={name: prior}, init={name: value})``, or the two dictionaries can be
written by hand in Prospector's format (``{"N": 1, "isfree": True, "init":
..., "prior": ...}``, with ``N`` the number of values per pixel). The scene
model refuses ``depends_on``; use ``param_ties`` in the spectral model instead.

Priors on individual parameters
-------------------------------

Every free parameter needs a prior. The supported classes are ``Uniform``,
``TopHat``, ``Normal``, ``StudentT``, ``ClippedNormal``, ``ClippedStudentT``, ``LogUniform``,
``LogNormal`` and ``Beta`` (all in ``spased.priors``); any other raises an
error rather than being treated as flat. The model pages of
:doc:`/guide/spectral/index` suggest a prior for every parameter.

* **Use bounded priors for parameters with hard limits**, which is most of
  them: the data tables for the stars, nebular emission, dust emission and the
  torus have grid edges beyond which the model stops changing. Keep priors inside those ranges.
* **A prior is not copied per pixel**: a scalar prior applies to the whole
  map. To let it vary across the grid, give its parameters as maps, for
  example ``TopHat(mini=floor_map, maxi=12)``.
* **A Gaussian or Student t with cut-offs** is ``ClippedNormal(mean, sigma, mini,
  maxi)`` or ``ClippedStudentT(mean, scale, df, mini, maxi)`` (smaller ``df``: longer
  tails). With the mean at the left cut-off it is a half-Gaussian that peaks there,
  for example ``ClippedNormal(mean=0, sigma=0.3, mini=0, maxi=8)`` for ``dust2``. On a map it
  applies to every pixel, so its pull adds up over pixels the data do not constrain.
* **The NRPT sampler needs a prior it can draw from exactly**: ``TopHat``,
  ``ClippedNormal`` or ``ClippedStudentT`` with two finite cut-offs, with or without a
  ``ContinuityPrior``. It refuses others by name.
* **Keep** ``logsfr_ratios`` **bounded**, ``TopHat(mini=-5, maxi=5)``, rather than
  Prospector-α's unbounded ``StudentT``.

The optimiser and the sampler work in unbounded coordinates: a parameter with
two finite bounds is mapped through a sigmoid, one with a single bound through
an exponential, and an unbounded one is left as it is. Results always come
back in physical units (:doc:`/technical/initialization/priors`).

A typical set of free parameters
--------------------------------

For optical to near-IR imaging:

* ``logmass``, ``logzsol``, the SFH parameters and ``dust2`` free and
  spatial: 5 per pixel with a delayed-τ history, 9 with the seven-bin
  continuity history;
* the slope of the dust curve free and shared, or fixed;
* ``gas_logz`` tied to ``logzsol``;
* ``zred`` fixed at the galaxy's redshift;
* everything else fixed at its default.

Add the AGN amplitudes per pixel, with the radial prior, when a nucleus is
expected, and the dust-emission shape parameters, as shared parameters, only
with rest-frame mid- to far-IR coverage.

The number of free parameters grows quickly: 5 per pixel on a 69 × 69 grid is
23 805, and 9 per pixel on an 87 × 87 grid about 68 000. This is why the fit
relies on gradients, spatial priors and good sampler coordinates, and why the
grid should be no finer than the data need.

About the redshift
------------------

``zred`` is always shared. It is normally fixed at the known redshift of the
galaxy. It can be free, in which case the filter weights are recomputed inside
the model as it moves; ``SSPStars(basis="bins")`` needs it fixed.

The parameter vector
--------------------

The model stores every parameter in its natural shape: a shared parameter as
a vector of length ``N``, a spatial one as an ``(n_y, n_x)`` map, or
``(n_y, n_x, N)`` with several values per pixel. The optimiser and the
sampler need a single vector, ``theta``, with the shared parameters first and
then the spatial ones, each stored pixel by pixel in row-major order:

.. code-block:: python

   model.ndim                    # number of free parameters
   model.theta                   # current free-parameter vector
   model.theta_index             # {name: slice into theta}
   model.params["dust2"]         # (n_y, n_x) map of the current values
   model.set_parameters(theta)   # update from a new vector
   model.get_pixel_map("dust2")  # a copy of that map

A spatial parameter's slice reshapes directly into a map:
``model.theta[model.theta_index["dust2"]].reshape(grid.n_y, grid.n_x)``.
