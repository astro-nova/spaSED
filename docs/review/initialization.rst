Initialising the mass map
=========================

The optimiser starts from the ``init`` values of the parameters. For most
parameters a single value is a good enough start, but the stellar mass varies
by orders of magnitude across a galaxy, and a flat starting map leaves the
optimiser a long, poorly conditioned path to travel.
:py:func:`~prospect.models.initialization.initialize_logmass_from_image` builds
a spatially varying starting ``logmass`` map from a single image and a
mass-to-light ratio. This page describes the recipe and its limitations.

The recipe
----------

.. code-block:: text

   reference image ──► Sérsic fit ──► shape of the light distribution
          │                                    │
          └──► total flux ──► apparent mag ──► absolute mag ──► L ──► × M/L ──► total mass
                                                                                     │
               normalised Sérsic profile on the model grid  ×  total mass  ──►  mass per pixel

**Morphology.** :py:func:`~prospect.models.initialization.fit_sersic_2d` fits a
two-dimensional Sérsic profile,

.. math::

   I(x, y) = I_e \exp\Bigl\{-b_n\bigl[(r/r_e)^{1/n} - 1\bigr]\Bigr\},
   \qquad r = \sqrt{x'^2 + (y'/q)^2}, \quad q = 1 - e,

where :math:`(x', y')` are coordinates rotated by the position angle and
:math:`b_n = 1.9992\,n - 0.3271` (Ciotti & Bertin 1999, accurate for
:math:`0.5 < n < 10`), to the unmasked pixels of the image by bounded least
squares (trust-region reflective). It starts from the flux-weighted centroid
of the positive pixels, an effective radius of a quarter of the image size,
:math:`n = 1`, and the median pixel value. The Sérsic index is bounded to
0.3–8 and the ellipticity to 0–0.95.

**Placement on the model grid.** The centre is converted from image pixels to
model pixels about the grid centres, including any ``spatial_offset``, and the
effective radius is scaled by the ratio of pixel scales. The profile is
evaluated on the model grid with :math:`I_e = 1`, since only its shape is
used, and normalised to unit sum.

**Total mass.** The total flux is the sum of the unmasked image pixels, not
the integral of the Sérsic model, so that a poor fit of a complex galaxy does
not bias the normalisation. It is converted to an apparent AB magnitude, to an
absolute magnitude with the distance modulus
:math:`5\log_{10}(d_L/10\,{\rm pc})` for WMAP9, to a luminosity with a solar
absolute magnitude of 4.83, and to a mass with the mass-to-light ratio. The
default ratios are population averages for a Chabrier IMF from Bell et al.
(2003), for the rest-frame band that the image traces: 2.0, 1.8, 1.5, 1.2, 1.0,
0.8, 0.6 and 0.5 for *u, g, r, i, z, J, H* and *K*.

**Mass per pixel.** The total mass is spread over the model pixels in
proportion to the normalised profile, a floor of :math:`10^{5}` M☉ per pixel
(``logmass_floor``) is applied so that empty regions do not start at
:math:`-\infty`, and the logarithm is taken. The map is returned both as a 2D
array and flattened in row-major order, ready to be the ``init`` of
``logmass``.

Limitations
-----------

The result is a starting point, not a measurement. There is no
K-correction: the observed band is assumed to trace the named rest-frame band.
The solar absolute magnitude is the same in every band. The mass-to-light ratio
is a single population average, while real galaxies have colour gradients.
The Sérsic fit ignores the uncertainties and the PSF, which matters little for
the shape of the starting map. The function prints the Sérsic parameters, the
total flux, luminosity and mass, and the range of the map, so that a unit
error (the most likely failure, since the image must be in maggies) is easy to
spot against a known mass of the galaxy.

None of this affects the result of the fit, only how quickly the optimiser
gets to the MAP. The same holds for the floor, as long as it lies inside the
prior on ``logmass``: pixels far from the galaxy are then free to move to
whatever mass the data and the spatial prior prefer.
