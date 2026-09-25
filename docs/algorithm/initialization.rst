Initialization
==============

Starting NUTS (and, to a lesser extent, emcee) from a good point is
worth a lot of sampling time. For Prospector 2D the parameter that
most benefits from a non-trivial initial guess is ``logmass``:
stellar mass spans orders of magnitude across a galaxy, and starting
all pixels at a flat value gives the sampler a long, poorly-conditioned
ridge to traverse.

:py:func:`~prospect.models.initialization.initialize_logmass_from_image`
seeds a spatially varying ``logmass`` map from a **single reference
band image** and a **mass-to-light ratio**.

The Recipe
----------

.. code-block:: text

    reference image  ──>  Sersic fit (morphology)
                    \
                     ──> total flux  ──>  apparent magnitude
                                   └─ dist. modulus ─>  absolute mag.
                                                   └──>  luminosity (L_sun)
                                                        └── x M/L ──> total mass
    normalized Sersic profile on model grid
                    │
                    └── × total mass ──>  per-pixel mass
                                     └── log10  ──>  logmass map

Each step has a small design decision behind it; they are described
below.

Step 1: 2-D Sersic Fit
----------------------

:py:func:`~prospect.models.initialization.fit_sersic_2d` does a bounded
least-squares fit of

.. math::

   I(r) \;=\; I_e \, \exp\!\Bigl[
     -b_n \bigl((r/r_e)^{1/n} - 1\bigr)\Bigr] ,\qquad
   r = \sqrt{x'^2 + (y'/q)^2}

with :math:`q = 1 - e` and :math:`(x', y')` the rotated coordinates.
:math:`b_n = 1.9992 n - 0.3271` is the Ciotti & Bertin (1999)
approximation, accurate for :math:`0.5 < n < 10`.

Initial guesses are a flux-weighted centroid, a quarter-size effective
radius, and :math:`n = 1`. The seven free parameters are clipped to
physical ranges:

.. code-block:: python

   lower = [0,     0.5,        0.3, -n_x/2, -n_y/2, 0.0,  -π]
   upper = [∞, max(n,m)*2,     8.0,  n_x*1.5, n_y*1.5, 0.95, π]

The fit tolerates modest contamination in a single reference band
because the least-squares problem is well-conditioned for typical
galaxies; user-supplied masks are respected.

Only the *shape* of the Sersic profile — :math:`n`, :math:`r_e`,
:math:`x_0, y_0`, :math:`e`, :math:`\theta` — is retained from this
fit. The normalisation :math:`I_e` is replaced in a later step with a
value derived from the total observed flux.

Step 2: Scale Morphology to the Model Grid
------------------------------------------

The Sersic parameters are transformed to the model pixel grid by
multiplying :math:`x_0, y_0, r_e` by the pixel-scale ratio
``obs.pixel_scale / grid.pixel_scale``. The profile is evaluated on the
model grid and multiplied by ``(model_scale / obs_scale)^2``; this
converts the surface-brightness profile into a *flux-per-model-pixel*
profile (smaller pixels subtend smaller solid angles).

Step 3: Total Flux → Total Luminosity → Total Mass
--------------------------------------------------

The *total* flux is taken from the observation itself (not from the
Sersic fit), summed over unmasked pixels. This makes the initial mass
robust against a slightly-off Sersic fit:

.. code-block:: python

   total_flux = np.sum(observation.flux[observation.mask])
   total_mag_app = -2.5 * np.log10(total_flux)   # maggies -> AB mag

The apparent magnitude is converted to absolute magnitude using the
distance modulus for the galaxy's redshift:

.. math::

   \mu \;=\; 5 \log_{10}\!\Bigl(\frac{d_L}{10\,\text{pc}}\Bigr) .

The absolute AB magnitude is then inverted to a rest-frame luminosity
through the solar AB magnitude :math:`M_{\odot,\mathrm{AB}} = 4.83`:

.. math::

   L / L_\odot \;=\; 10^{-0.4\,(M_{\mathrm{abs}} -
     M_{\odot, \mathrm{AB}})} .

Finally the total stellar mass follows from the user-supplied
mass-to-light ratio,

.. math::

   M_\star^{\text{tot}} \;=\; L / L_\odot \cdot \Upsilon_\star .

Step 4: Default M/L Ratios
--------------------------

Exact :math:`\Upsilon_\star` depends on colour, SFH and metallicity,
but for initialisation a population-average value is good enough. The
defaults are drawn from Bell et al. (2003) for a Chabrier IMF at
intermediate rest-frame colour:

================  ================  ===========================
Band              Υ (M_⊙/L_⊙)       Typical survey coverage
================  ================  ===========================
``u``             2.0               SDSS / DECam / Pan-STARRS
``g``             1.8               SDSS / DECam / Pan-STARRS
``r``             1.5               SDSS / DECam / Pan-STARRS
``i``             1.2               SDSS / DECam / Pan-STARRS
``z``             1.0               SDSS / DECam / Pan-STARRS
``J``             0.8               2MASS
``H``             0.6               2MASS / WFC3 F160W
``K``             0.5               2MASS / IRAC ch1
================  ================  ===========================

Users should supply ``ml_ratio`` explicitly for non-standard bands or
for non-intermediate colours.

Step 5: Distribute Mass by the Sersic Profile
---------------------------------------------

The final per-pixel mass is

.. math::

   M_{\star,i} \;=\; M_\star^{\text{tot}} \cdot
     \frac{S_i}{\sum_j S_j} ,

where :math:`S_i` is the Sersic profile evaluated at pixel :math:`i` on
the model grid. A floor at :math:`10^{\text{logmass\_floor}}` (default
:math:`10^5 M_\odot`) is applied to avoid ``-inf`` in the empty outer
regions.

Taking ``np.log10`` then gives the ``logmass`` map, which is
flattened in row-major order and passed as the ``init`` field of the
``logmass`` spatial parameter.

Why This Recipe Works
---------------------

* **Sersic is unbiased against choice of band.** The morphology comes
  from a single band, but the *total* normalisation comes from the
  observed flux — so a filter that underestimates the galaxy's light
  does not bias the initial mass.
* **Logmass avoids zero-valued pixels.** The floor ensures no pixel
  starts at ``-inf``, which would be outside the prior range.
* **Only an initialisation.** The mass distribution is a starting
  point; sampling will shift it where the data demand it. The goal is
  to eliminate the very slow "low-mass everywhere → high-mass
  everywhere" exploration at the start of the chain.

Other Parameters
----------------

Parameters other than ``logmass`` are typically started at reasonable
scalar values (``logzsol = -0.5``, ``dust2 = 0.3``,
``logsfr_ratios = 0`` for all bins, etc.) via the ``init`` entry of the
parameter spec. Only ``logmass`` benefits enough from data-driven
initialisation to justify its own utility.

For AGN parameters, the default initialisation of ``fagn`` at a small
value (e.g. :math:`10^{-4}`) together with the
:py:class:`~prospect.models.spatial_priors.RadialAGNPrior` is usually
sufficient.
