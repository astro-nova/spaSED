The spatial model
=================

spaSED describes a galaxy on one *model grid* of :math:`n_{\rm pix} = n_y\times n_x`
pixels (:py:class:`~spased.models.pixel_grid.PixelGrid`), at least as fine as
every image. Each model pixel :math:`i` carries its own *spatial* parameters
:math:`\theta_i` (stellar mass, star formation history, metallicity, dust, AGN
amplitude), and a few *shared* parameters :math:`\theta_s` (redshift, the
slope of the dust curve) are common to the whole scene. Pixel :math:`i` has a
spectrum :math:`L_{\nu,i}(\lambda;\,\theta_i,\theta_s)` computed by the spectral
model (:doc:`spectral_model`), and the prediction for band :math:`b` is

.. math::

   \hat d_b(\theta) = W_{y,b}\,\bigl[\,I_b(\theta) \star P_b\,\bigr]\,W_{x,b}^{\mathsf T},

where :math:`[I_b]_i` is the flux of model pixel :math:`i` through filter
:math:`b`, :math:`P_b` the band's PSF resampled onto the model grid and
:math:`W_{y,b}, W_{x,b}` the exact pixel-overlap matrices
(:doc:`/technical/observations/forward_model`). Pixels interact only through
the PSF convolution and the pixel integration in the likelihood, and through
the spatial priors (:doc:`/technical/spatial_priors/index`); the spectral model
itself is evaluated independently for every pixel.

.. note::

   Draft: expand with the definition of the model grid (centre, footprint,
   the relation between model and observation pixels), and the counting of
   free parameters, :math:`n_{\rm dim} = n_s + k\,n_{\rm pix}`.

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

The assembled log-posterior
---------------------------

In the unconstrained coordinates the function built by
:py:meth:`~spased.models.jax_scene_model.JaxSceneModel.build_log_posterior_fn`
evaluates

.. math::
   :label: logpost-u

   \ln p(u \mid d) = \underbrace{\ln p(d \mid g(u))}_{\text{likelihood}}
   + \underbrace{\sum_k \ln p_k\bigl(g_k(u_k)\bigr)}_{\text{parameter priors}}
   + \underbrace{\ln p_{\rm sp}\bigl(g(u)\bigr)}_{\text{spatial priors}}
   + \underbrace{\sum_k \ln|g_k'(u_k)|}_{\text{Jacobian}} + \text{const},

and returns it together with the bijection and its inverse. On top of this,
three optional changes of variables can be applied for sampling (GMRF
whitening, the per-pixel block stretch and the re-centring on a reference
point); all three are linear or affine with constant Jacobian, so they leave
equation :eq:`logpost-u` unchanged up to a constant (:doc:`/technical/fitting/preconditioning`).
