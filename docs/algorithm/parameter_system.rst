Parameter System
================

Prospector 2D inherits parameter bookkeeping from the Prospector base
class :py:class:`~prospect.models.parameters.ProspectorParams` and
extends it with the concept of **shared** vs **spatial** parameters.

Configuration
-------------

Two dictionaries are passed to
:py:class:`~prospect.models.scene_model.SceneModel` /
:py:class:`~prospect.models.jax_scene_model.JaxSceneModel`:

.. code-block:: python

   shared = {
       "zred": {"N": 1, "isfree": True, "init": 0.5,
                "prior": priors.Uniform(mini=0.0, maxi=2.0)},
   }

   spatial = {
       "logmass": {"N": 1, "isfree": True, "init": 8.0,
                   "prior": priors.Uniform(mini=5.0, maxi=12.0)},
       "logsfr_ratios": {"N": 6, "isfree": True, "init": 0.0,
                         "prior": priors.Normal(mean=0.0, sigma=0.3)},
       ...
   }

Each entry uses the standard Prospector fields ``N``, ``isfree``, ``init``,
and ``prior``. The JAX scene posterior rejects ``depends_on`` transforms,
because arbitrary Python dependency functions cannot be traced. What
distinguishes the two dictionaries is *how the constructor expands
them*:

* **Shared** parameters are passed through unchanged — they appear
  once in the full parameter vector.
* **Spatial** parameters are **expanded** by the scene model so that
  each has length :math:`n_{\text{pix}} \cdot N_{\text{sub}}`, where
  :math:`N_{\text{sub}}` is the per-pixel sub-component count (1 for a
  scalar like ``logmass``, 6 for ``logsfr_ratios``, etc.). The
  ``init`` vector is tiled to the right length and the prior is
  vectorised so that ``len(prior) == n_pix * N_sub``.

The implementation (duplicated in the two back-ends because their
theta-vector constructors differ in JAX-vs-NumPy details) is

.. code-block:: python

   expanded = deepcopy(spec)
   n_per_pixel = spec.get("N", 1)
   n_total = self._n_pix * n_per_pixel
   expanded["N"] = n_total
   expanded["init"] = tile(spec["init"], n_total // size(spec["init"]))
   expanded["prior"] = self._expand_prior(spec["prior"], n_total)

The theta vector is then ordered as
:math:`[\theta_{\text{shared}}; \theta_{\text{spatial}}]`, and
``theta_index`` maps parameter names to the corresponding slices.

Prior Expansion
---------------

Scalar priors (e.g. a single ``Uniform(mini, maxi)``) are expanded to
act element-wise via
:py:meth:`~prospect.models.scene_model.SceneModel._expand_prior`:

.. code-block:: python

   new_prior = deepcopy(prior)
   for k in new_prior.prior_params:
       val = np.atleast_1d(new_prior.params.get(k, 0.0))
       if val.size < n_total:
           new_prior.params[k] = tile(val, n_total // val.size)[:n_total]
   return new_prior

Each bound / location / scale in the prior is broadcast to length
:math:`n_{\text{pix}} \cdot N_{\text{sub}}` so that evaluating the
prior against the per-pixel vector is a single vectorised call.

This design lets the same prior object be used for a scalar parameter
and a spatial field — the user configures one prior; the scene model
handles the broadcast.

Shared vs Spatial: Physical Examples
------------------------------------

* **Shared**
  * ``zred`` — the redshift of the galaxy, the same at every pixel.
  * ``lumdist`` — optional, used instead of a cosmology-computed
    distance.
  * global SED parameters that apply uniformly to every pixel.

* **Spatial**
  * ``logmass`` — stellar mass varies by orders of magnitude across
    the galaxy.
  * ``logzsol`` — metallicity gradient.
  * ``dust2`` — dust optical depth varies with ISM geometry.
  * ``logsfr_ratios`` — non-parametric SFH with 6 bins per pixel; each
    pixel has its own stellar age distribution.
  * ``fagn``, ``agn_tau`` — usually penalised away from the centre
    with :py:class:`~prospect.models.spatial_priors.RadialAGNPrior`.

A 20×20 grid with four "scalar" SFH parameters plus one 6-component
parameter therefore has a dimensionality of
:math:`400 \times (4 + 6) = 4000` plus a few shared params — which is
why the JAX path exists.

Getting 2-D Maps Back
---------------------

After setting parameters (via ``set_parameters`` or directly by
writing into ``self.params``), a 2-D map of any spatial parameter
can be recovered with
:py:meth:`~prospect.models.scene_model.SceneModel.get_pixel_map`:

.. code-block:: python

   logmass_map = model.get_pixel_map("logmass")       # (n_y, n_x)
   sfh_cube    = model.get_pixel_map("logsfr_ratios") # (n_y, n_x, 6)

Scalar parameters reshape to :math:`(n_y, n_x)`; multi-component
parameters reshape to :math:`(n_y, n_x, N_{\text{sub}})`. The row-major
ordering matches how the parameter vector was originally flattened by
the scene-model constructor.

Parameter Count and Dimensionality
----------------------------------

Given a grid of size :math:`n_y \times n_x`, shared parameters
:math:`\{s_i\}` with sizes :math:`N_{s_i}`, and spatial parameters
:math:`\{p_j\}` with per-pixel sizes :math:`N_{p_j}`, the total
free-parameter count is

.. math::

   n_{\text{dim}} \;=\; \sum_i N_{s_i} \;+\;
     n_y n_x \sum_j N_{p_j} .

For a typical 4-parameter spatial model on a 20×20 grid
(``logmass``, ``logzsol``, ``dust2``, ``logsfr_ratios`` with 6 bins),
:math:`n_{\text{dim}} = 1 + 400 \times (1+1+1+6) \approx 3600`.

Sanity-Checking the Parameter Layout
------------------------------------

After constructing the model, two attributes are worth printing:

.. code-block:: python

   print(model.ndim)            # total free parameter count
   for name, sl in model.theta_index.items():
       print(name, sl)          # slice into theta for each parameter

These are inherited from ``ProspectorParams``. The scene model does
not override them because once the configs have been expanded, the
base class does the right thing.
