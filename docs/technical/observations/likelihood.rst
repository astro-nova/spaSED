The likelihood
==============

The forward model of :doc:`forward_model` predicts every image; this page
describes how the prediction is compared with the data. The other terms of
the log-posterior are described in :doc:`/technical/initialization/priors`
and :doc:`/technical/spatial_priors/index`, and the assembled function in
:doc:`/technical/model/spatial_model`.


The pixels of each image are treated as independent Gaussian measurements:

.. math::
   :label: lnlike

   \ln p(d \mid \theta) = -\frac{1}{2}\sum_b \sum_{j \in \mathcal{M}_b}
   w_{bj}\,\bigl(\hat d_{bj}(\theta) - d_{bj}\bigr)^2 + \text{const},
   \qquad w_{bj} = \frac{1}{\sigma_{bj}^2},

where :math:`\mathcal{M}_b` is the set of unmasked pixels of band :math:`b`.
The weights are precomputed as :math:`w = \text{mask}/\sigma^2`, with masked
pixels given zero weight and a placeholder variance of one (so that no
division by zero occurs), and masked data values are replaced by zero before
any arithmetic, since in IEEE arithmetic :math:`0 \times \text{NaN}` is still
NaN. Pixels with a non-finite value or a non-positive uncertainty are masked
automatically.

The Gaussian normalisation, :math:`-\tfrac12\sum \ln(2\pi\sigma^2)`, is
omitted. The uncertainties are fixed, so it is a constant, and dropping it
keeps the log-posterior of order the number of pixels rather than of order
:math:`10^6` for fluxes in maggies. A noise parameter that depended on
:math:`\theta` would make this term informative again; none exists in the 2D
path. For the same reason, the scene likelihood has a single image noise
model, :py:class:`~spased.likelihood.IndependentGaussian`, which prepares the
masked flux and the weights :math:`1/\sigma^2` of each image; the chi-square
itself is formed in the log-posterior, where it can be reference-centred. A
plain Prospector ``NoiseModel`` without outliers or kernels (the old default)
is accepted as the same model; noise models with outlier fractions or
covariance kernels are refused rather than silently ignored.

Correlations between pixels
---------------------------

Neighbouring pixels of a real image are correlated through the PSF, but that
correlation is in the model: the prediction is convolved with the PSF before
it is compared with the data, so the residuals of a good fit are, to a good
approximation, independent. Correlated *noise*, such as the correlation
introduced by drizzling, is not modelled; the usual remedy is to scale the
uncertainties by the appropriate correlation factor.

The error floor
---------------

An optional fractional error floor is added to the uncertainties when the
observation is built, :math:`\sigma^2 \to \sigma^2 + (f\,|d|)^2`. It
represents the systematic accuracy of the model itself: stellar libraries,
isochrones and the emission templates reproduce real spectra to a few per
cent, so without a floor pixels with a signal-to-noise above 50–100 constrain
the model more tightly than it deserves, and the posterior is shaped by
template errors. A floor of 1–2% also bounds the
signal-to-noise of every pixel, which is part of what keeps single-precision
sampling accurate (:doc:`/technical/precision`). The floor uses the observed flux, so it
does not depend on the parameters.
