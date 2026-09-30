The forward model
=================

The forward model maps a parameter vector to one predicted image per band,
equation :eq:`review-forward`. It is implemented in
:py:mod:`spased.models.jax_scene_model` as a set of pure JAX functions
(``jax_predict`` and its helpers) wrapped by the
:py:class:`~spased.models.jax_scene_model.JaxSceneModel` class, which holds
the configuration and the precomputed constants. This page follows the
computation from the parameter vector to the predicted images, and then
describes the structure of the model that the optimiser, the preconditioners
and the SED extraction rely on.

Parameterisation of the scene
-----------------------------

The model is configured with two dictionaries in Prospector's format, one for
shared and one for spatial parameters. A
:py:class:`~spased.models.parameter_layout.ParameterLayout` stores each
parameter in its field shape: a shared one as a vector of length :math:`N`, a
spatial one as an ``(n_y, n_x)`` map, or ``(n_y, n_x, N)`` with :math:`N`
values per pixel (1 for most parameters, 6 for ``logsfr_ratios``). Priors are
not replicated per pixel: a scalar (or per-component) prior broadcasts over
the map, and a spatially varying prior gives its parameters as maps. The
spatial priors and the model state (``model.params``) use these field shapes;
the samplers need one vector, so the layout also defines the free-parameter
vector and its index. The parameter order is all shared parameters first,
then the spatial ones, so that

.. math::

   \theta = \bigl[\theta_s;\; \theta^{(1)}_{1..n_{\rm pix}};\; \theta^{(2)}_{1..n_{\rm pix}};\;\dots\bigr],

where each spatial parameter's block is stored pixel by pixel in row-major
order, with the :math:`N` values of one pixel together. The block of a spatial
parameter therefore reshapes to ``(n_y, n_x)`` or ``(n_y, n_x, N)`` without
any permutation. This order is the same as that of the earlier
``ProspectorParams``-based implementation, so stored samples and
preconditioners remain valid. Fixed parameters are not in :math:`\theta`;
their values are taken from the configuration inside the compiled function.
Prior bounds, prior widths and the log-prior are all derived from the
layout.

Two configuration features of Prospector are refused. ``depends_on``
transforms are arbitrary Python functions that the compiled forward model
would never call, so a configuration using them raises an error, and
parameter ties are expressed in the spectral model instead
(:doc:`spectral_model`). The redshift must be shared, because the filter
projection uses a single observed-frame wavelength grid for all pixels.

The spectrum of each pixel
--------------------------

The parameter vector is unpacked into a dictionary with one array per
parameter (free values from :math:`\theta`, fixed ones from the
configuration) and passed to the spectral model's
:py:meth:`~spased.spectral.SpectralModel.evaluate`. The spectral model is
described in :doc:`spectral_model`; for the forward model it returns, for all
pixels at once,

* the rest-frame continuum :math:`L_{\nu,i}(\lambda_k)` in L☉/Hz, *absolute*
  (the mass of the pixel already applied), on the model's wavelength grid
  :math:`\lambda_k`, as an array of shape :math:`(n_{\rm pix}, n_\lambda)`;
* the luminosities :math:`L_{i\ell}` in L☉ of the emission lines, at rest-frame
  vacuum wavelengths :math:`\lambda_\ell`, shape
  :math:`(n_{\rm pix}, n_{\rm lines})`.

All pixels are evaluated in one batched pass: the emulator's matrix products
and every module's arithmetic broadcast over the pixel axis.

From luminosity to flux
-----------------------

A source at redshift :math:`z` with rest-frame luminosity density
:math:`L_\nu(\lambda)` has an observed flux density

.. math::

   F_\nu(\lambda_{\rm obs}) = \frac{(1+z)\,L_\nu(\lambda_{\rm obs}/(1+z))}{4\pi d_L^2(z)} ,

where the factor :math:`(1+z)` converts the bandwidth from the rest to the
observed frame. In maggies, and with :math:`L_\nu` in L☉/Hz, this is
evaluated in logarithmic form as

.. math::

   \ln F_\nu = \ln L_\nu + \ln\!\left(\frac{L_\odot}{4\pi(10\,{\rm pc})^2\,3631\,{\rm Jy}}\right)
   + \ln(1+z) - 2\ln\!\left(\frac{d_L}{10\,{\rm pc}}\right) ,

where the constant (``LN_MAGGIES_10PC_OFFSET``) is 29.8117. An emission line of
luminosity :math:`L` has an integrated flux

.. math::

   F_{\rm line} = \frac{L\,L_\odot}{4\pi d_L^2} \quad [{\rm erg\,s^{-1}\,cm^{-2}}] ,

without a factor :math:`(1+z)`, since it is integrated over wavelength. These
are the conventions of Prospector's ``flux_norm``, and the conversion between
the network output and :math:`L_\nu` was verified against python-fsps
(:doc:`stellar_emulator`).

The luminosity distance is computed in JAX for a flat ΛCDM cosmology with the
WMAP9 parameters (:math:`H_0 = 69.32` km/s/Mpc, :math:`\Omega_m = 0.2865`,
radiation neglected), with Simpson's rule on 101 points, and agrees with
``astropy.cosmology.WMAP9`` to better than :math:`4\times10^{-4}`. Being written
in JAX, it is differentiable with respect to a free redshift. For a fixed
redshift it is computed once and stored. A floor of 10 pc avoids a division by
zero at :math:`z = 0`.

Filter projection
-----------------

Photometry is computed in the photon-counting convention used by sedpy and
Prospector. For a spectrum :math:`F_\nu` in maggies, the flux in band :math:`b`
is the transmission-weighted average

.. math::
   :label: photcount

   m_b = \frac{\int F_\nu(\lambda)\,T_b(\lambda)\,d\lambda/\lambda}
              {\int T_b(\lambda)\,d\lambda/\lambda} ,

which is equivalent to sedpy's
:math:`\int F_\lambda T_b \lambda\,d\lambda / \int F_\lambda^{\rm AB} T_b \lambda\,d\lambda`
for the same spectrum. On the discrete grid of observed wavelengths
:math:`\lambda_{{\rm obs},k} = (1+z)\lambda_k`, the integral becomes a weighted
sum with trapezoidal weights,

.. math::

   w_{b,k} = T_b(\lambda_{{\rm obs},k})\,\frac{\Delta\lambda_k}{\lambda_{{\rm obs},k}},
   \qquad
   \Delta\lambda_k = \tfrac12\bigl(\lambda_{{\rm obs},k+1} - \lambda_{{\rm obs},k-1}\bigr) ,

where the transmission is linearly interpolated onto the grid and set to zero
outside the filter curve. Each column is normalised to unit sum, and the
columns of all bands are stacked into a matrix :math:`W` of shape
:math:`(n_\lambda, N_b)`, so that the photometry of every pixel in every band
is one matrix product. Because the flux normalisation above is the same at all
wavelengths for a given redshift, it is applied *after* the product:

.. math::

   m_{ib}^{\rm cont} = \Bigl[\textstyle\sum_k L_{\nu,i}(\lambda_k)\,W_{kb}\Bigr]
   \times \dfrac{(1+z)\,L_\odot}{4\pi d_L^2\,3631\,{\rm Jy}} .

This keeps the matrix product in units of L☉/Hz, whose magnitudes are
comfortable in single precision, instead of the very small numbers of
observed fluxes. The product itself is evaluated at full float32 precision
(:doc:`precision`).

An emission line is a delta function in wavelength, so its contribution to a
band is the transmission at its observed wavelength. In sedpy's convention
this is

.. math::

   m_{ib}^{\rm lines} = \sum_\ell F_{{\rm line},i\ell}\;
   \frac{T_b(\lambda_{{\rm obs},\ell})\,\lambda_{{\rm obs},\ell}}{\mathcal{Z}_b},
   \qquad \mathcal{Z}_b = \int F_\lambda^{\rm AB}\,T_b\,\lambda\,d\lambda ,

where :math:`\mathcal{Z}_b` is sedpy's ``ab_zero_counts``. The line weights form a
second matrix of shape :math:`(n_{\rm lines}, N_b)`, which is always computed
inside the model, so that lines move correctly with a free redshift. The
photometry of pixel :math:`i` is :math:`m_{ib} = m_{ib}^{\rm cont} +
m_{ib}^{\rm lines}`. The tests check this convention against a direct
numerical integration (to :math:`10^{-6}` in double precision) and the
photometry of the float32 scene model against the same integration (to
:math:`3\times10^{-3}`).

When the redshift is fixed, :math:`W` is computed once, when the observations
are prepared. When it is free, the observed wavelengths move with :math:`z`,
and :math:`W` is recomputed inside the model at every evaluation from the
stored filter curves, with the same JAX operations; both the distance and the
movement of spectral features through the filters then contribute to the
gradient with respect to :math:`z`. A band whose redshifted curve has no
overlap with the model's wavelength grid at the starting redshift is rejected
when the observations are prepared; if a free redshift later moves a band off
the grid, its prediction becomes NaN. In neither case is zero flux predicted
silently.

The model images
----------------

The photometry of band :math:`b`, reshaped to :math:`(n_y, n_x)`, is the
model image :math:`I_b` on the fine grid: the flux that each model pixel
emits in that band. Each model pixel holds an integrated flux (not a surface
brightness), which is what the resampling below assumes.

PSF preparation
~~~~~~~~~~~~~~~

The PSF of each band is given on that band's pixel scale, possibly
supersampled, and is moved to the model grid once, when the observation is
built (``resample_psf`` in :py:mod:`spased.models.image_geometry`). A PSF is
a sampled kernel rather than an integrated image, so it is *interpolated*
rather than area-resampled: it is evaluated with cubic-spline interpolation at
the centres of the output pixels, whose physical coordinates are measured from
the PSF centre. The output grid has an odd number of pixels along each axis,
just large enough to contain the input footprint, so the PSF centre falls on a
pixel centre. Negative values from the spline's ringing are clipped, and the
kernel is normalised to unit sum.

The odd size matters. ``fftconvolve`` in ``"same"`` mode aligns the centre of
the kernel array with the output pixel, so an even kernel whose peak lies
between pixels shifts the convolved image by half a pixel; the shift is
largest when the PSF lands on a small grid. When a supplied PSF has an even
size and is narrower than about one of its own pixels, moving it to an odd
grid needs a half-pixel interpolation of a barely resolved function, and a
warning recommends a more finely supersampled PSF.

Convolution
~~~~~~~~~~~

Each model image is convolved with its band's PSF on the model grid, with
``jax.scipy.signal.fftconvolve`` in ``"same"`` mode, which keeps the shape of
the model grid. The convolution zero-pads the image, which means the model
assumes no emission outside its grid; a margin around the galaxy of about one
PSF width makes this harmless. There is one PSF per band. A PSF that varies
across a wide band with the colour of the source is not modelled; an effective
PSF for the typical colour is the practical substitute.

Convolving on the fine grid, before resampling, is what lets each band keep
its own resolution. The same underlying model is seen by every band through
that band's PSF and pixels. The alternative used by pixel-by-pixel codes,
convolving every image to the broadest PSF and rebinning to the coarsest
pixels, discards the information in the sharper images before the fit
begins.

Exact resampling
~~~~~~~~~~~~~~~~

The convolved image is integrated over the pixels of the observation. Along
one axis, a grid of :math:`n` pixels of size :math:`p` centred on :math:`c`
has edges

.. math::

   e_i = c + \bigl(i - \tfrac{n}{2}\bigr)\,p, \qquad i = 0, \dots, n .

The fraction of model pixel :math:`i` (size :math:`p_{\rm in}`) that falls
inside observation pixel :math:`j` is

.. math::

   W_{ji} = \frac{\max\!\Bigl(0,\;\min(e^{\rm out}_{j+1}, e^{\rm in}_{i+1})
            - \max(e^{\rm out}_{j}, e^{\rm in}_{i})\Bigr)}{p_{\rm in}} .

For aligned, axis-parallel grids the 2D overlap is the product of the two 1D
overlaps, so the predicted image is

.. math::
   :label: resample

   \hat d_b = W_y\,(I_b \star P_b)\,W_x^{\mathsf T} .

Every model pixel inside the observation's footprint has a column summing to
one, so the flux is conserved exactly, for any ratio of pixel scales and any
offset between the grids. This is an exact reprojection of integrated flux,
unlike interpolation of pixel values, which redistributes flux at compact
features. The two matrices depend only on the geometry and are computed once
on the host. When the ratio of pixel scales is an integer and the grids are
aligned, the operation is replaced by an equivalent block sum (a reshape and
a sum), and when the observation has the model's own pixels it is skipped.

The centres of the grids come from ``PixelGrid(center=...)`` and each
observation's ``spatial_offset``. By default the footprints must coincide: all
columns of both matrices must sum to one and all rows to the ratio of pixel
scales, otherwise an error is raised, because flux falling outside an image
would disappear silently. ``allow_partial_overlap=True`` relaxes this for
deliberate halos or crops. An image finer than the model grid is refused.

Structure of the model
----------------------

Two properties of equation :eq:`review-forward` are used repeatedly in later
pages.

**The spectral part is pixel-diagonal.** The photometry
:math:`m_{ib}` of model pixel :math:`i` depends only on that pixel's spatial
parameters and on the shared ones. The Jacobian of the model photometry with
respect to the spatial parameters is therefore block-diagonal, with one
:math:`N_b \times k` block per pixel.

**The spatial part is linear and fixed.** The PSF convolution and the
resampling are linear in the model image and do not depend on the parameters.
Writing :math:`\mathcal{A}_b` for this linear map, :math:`\hat d_b =
\mathcal{A}_b\,m_{\cdot b}`.

Together, the Jacobian of the predictions is :math:`J = \mathcal{A}\,G` with
:math:`G` block-diagonal. The fast Gauss–Newton estimator of the per-pixel
curvature uses this factorisation (:doc:`preconditioning`), and the
PSF-matched aperture photometry uses the transpose :math:`\mathcal{A}_b^{\mathsf
T}` to carry an aperture on an image back to weights on the model pixels
(below). It also shows where the pixels are coupled through the data: the
PSF mixes the *fluxes* of neighbouring model pixels, so
:math:`J^{\mathsf T}\Sigma^{-1}J` has non-zero blocks between pixels closer
than the PSF width, even though each pixel's photometry depends only on its
own parameters.

Preparation and caching
-----------------------

Everything that depends only on the observations and the grid is prepared
once, on the host, by
:py:meth:`~spased.models.jax_scene_model.JaxSceneModel.prepare_obs`: the
validated observations, the PSFs and overlap matrices as device arrays, the
filter matrix (or, for a free redshift, the filter curves), and the luminosity
distance for a fixed redshift. These are gathered in an immutable
``PreparedFilterProjection`` and per-observation dictionaries, and captured as
constants by the compiled functions. A hash of the relevant inputs (the
wavelength grid, the grid geometry, the redshift mode, each observation's
shape, scales, offset, PSF and filter curve, the identity of the spectral model
and the working precision) decides whether the cache is still valid, so a
changed input rebuilds it. The log-posterior closure also takes snapshots of
the parameter layout and configuration, so reconfiguring the model object
later does not alter a posterior that has already been built.

For the legacy emulator basis at a fixed redshift, only the wavelengths with
non-zero weight in some filter are evaluated by the network. The modular
spectral model always evaluates its full grid, because dust energy balance
and the young/old split integrate over it.

Cost
----

For one evaluation of the log-posterior and its gradient, the cost is
dominated by:

1. the spectral model, :math:`\mathcal{O}(n_{\rm pix}\,n_\lambda)` per
   continuum channel plus the emulator's matrix products
   (:math:`\mathcal{O}(n_{\rm pix}\,n_{\rm hidden}^2)` and
   :math:`\mathcal{O}(n_{\rm pix}\,n_{\rm PCA}\,n_\lambda)`);
2. the filter projection, :math:`\mathcal{O}(n_{\rm pix}\,n_\lambda\,N_b)`, one
   matrix product;
3. the convolutions, :math:`\mathcal{O}(N_b\,n_{\rm pix}\log n_{\rm pix})` with
   FFTs;
4. the resampling, two small matrix products per band.

In practice the spectral model dominates for small images and the
convolutions for large ones; :py:func:`~spased.fitting.diagnostics.profile_forward_model`
measures the split. Measured costs are in :doc:`/tutorial/tips`. The
gradient costs a small multiple of the forward pass, as usual for
reverse-mode differentiation.

Extracting spectra of pixels and apertures
------------------------------------------

The same machinery gives the spectra behind a fit
(:doc:`/tutorial/seds`). A pixel's spectrum is the observed-frame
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
