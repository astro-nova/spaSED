The radial decay prior
======================

:py:class:`~spased.priors.RadialDecayPrior` encodes the
expectation that a kind of emission (typically the AGN) comes from a centre.
For each listed parameter,

.. math::

   \ln p(x) = -\frac{1}{2}\sum_i \frac{r_i^2}{r_{\rm scale}^2}\,(x_i - x_{\rm off})^2 ,

where :math:`r_i` is the distance of pixel :math:`i` from the centre (the
middle of the model grid unless given), in model pixels, and
:math:`x_{\rm off}` is the explicit off value of the parameter
(``off_values``, required). It is not a surface-brightness profile. At radius :math:`r` this is a Gaussian of width
:math:`r_{\rm scale}/r` around :math:`x_{\rm off}`, which leaves the central
pixel free and pulls the amplitude to "off" with increasing distance.

The centre may be a pair of shared parameters and may be sampled. The
per-pixel normalisation :math:`Z_i = \int_{\rm lo}^{\rm hi}
\exp[-\tfrac12 (r_i/r_{\rm scale})^2 (x - x_{\rm off})^2]\,dx` then depends
on the centre and is included (:math:`-\sum_i \ln Z_i`, exact for uniform
priors on the amplitudes). Without it, the prior would favour centres where
the penalised volume is smallest, i.e. the middle of the grid. The centre is
constrained only through the amplitudes, since the likelihood does not
depend on it. Its natural scale is the PSF: an AGN is a point source, and the
model should be able to place its light within about a PSF half-width of the
centre.

A new spatial prior only needs a ``log_prior(params, layout)`` method, written
in JAX: ``params`` maps each parameter to its field-shaped value (the
``(n_y, n_x)`` or ``(n_y, n_x, N)`` maps), and ``layout`` gives the grid,
which parameters are free, and their priors.
