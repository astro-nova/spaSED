Results
=======

.. note::

   Draft: to be added here, the regional summaries of ``compare_chains``
   (annuli of equal pixel count), and the definitions of rank-normalised split
   R-hat and bulk ESS used in its reports.

Spectra of pixels and apertures
-------------------------------

The spectra behind a fit (:doc:`/guide/results/seds`) come from
:py:meth:`~spased.models.Model.predict_scene`, which runs the forward model of
the fit once, in its usual order, with the full spectral model (never the
photometry emulator):

1. every model pixel's observed-frame :math:`F_\nu` on the full wavelength
   grid, kept per emitting component;
2. its projection through each filter, the fine image :math:`m_{\cdot b}`
   of band :math:`b`;
3. the band's PSF convolution and resampling :math:`\mathcal{A}_b`, the model
   image :math:`\hat d_b = \mathcal{A}_b\, m_{\cdot b}` on the observed pixels
   (what the likelihood compares with the data).

For display, each emission line is added to the continuum by spreading its
luminosity over the single wavelength bin that contains it (dividing by the
bin's width in frequency), so that the filter projection of the displayed
spectrum reproduces the delta-function line photometry of the fit whenever the
transmission is smooth over one bin.

For an aperture, :math:`a_b` holds the fraction of each observed pixel of band
:math:`b` inside the circle (the exact circle–pixel overlap, from photutils)
times the mask. The observed photometry and its uncertainty are

.. math::

   a_b^{\mathsf T} d_b , \qquad
   \Bigl(\sum_i a_{b,i}^2\, \sigma_{b,i}^2\Bigr)^{1/2} ,

the latter for independent pixels: it is the uncertainty of that weighted sum,
so a pixel half inside the circle contributes a quarter of its variance. The
matching model photometry is the same sum over the model image,
:math:`a_b^{\mathsf T}\hat d_b`, so it includes the light the PSF scatters into
the aperture and loses the light scattered out, as the data do. The aperture
spectrum is the sum of the pixel spectra with weights equal to the fraction of
each *model* pixel inside the circle, with no PSF; its filter projection is the
intrinsic aperture photometry. All of these are sums over arrays computed once,
so any number of apertures costs one evaluation of the model.
