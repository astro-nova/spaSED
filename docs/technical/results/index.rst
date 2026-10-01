Results
=======

.. note::

   Draft: to be added here, the regional summaries of ``compare_chains``
   (annuli of equal pixel count), and the definitions of rank-normalised split
   R-hat and bulk ESS used in its reports.

Spectra of pixels and apertures
-------------------------------

The same machinery gives the spectra behind a fit
(:doc:`/guide/results/seds`). A pixel's spectrum is the observed-frame
:math:`F_\nu` of that pixel on the full wavelength grid. For display, each
emission line is added to the continuum by spreading its luminosity over the
single wavelength bin that contains it (dividing by the bin's width in
frequency), so that the filter projection of the displayed spectrum reproduces
the delta-function line photometry of the fit whenever the transmission is
smooth over one bin.

For an aperture, the observed photometry of band :math:`b` is
:math:`a_b^{\mathsf T} d_b`, where :math:`a_b` holds the fraction of each image
pixel inside the circle (estimated on a sub-pixel grid) times the mask. The
matching model photometry is

.. math::

   a_b^{\mathsf T}\hat d_b = a_b^{\mathsf T}\mathcal{A}_b\,m_{\cdot b}
   = \bigl(\mathcal{A}_b^{\mathsf T} a_b\bigr)^{\mathsf T} m_{\cdot b} ,

so the aperture is carried back to a weight on every model pixel by the
transpose of the projection, computed as a vector–Jacobian product of the
(linear) convolution and resampling. The per-band model spectrum is the sum of
the pixel spectra with these weights, and its projection through the band's
filter is the PSF-matched model photometry. The intrinsic aperture spectrum,
with weights equal to the fraction of each *model* pixel inside the circle, is
returned alongside.
