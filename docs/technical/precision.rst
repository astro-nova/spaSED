Numerical precision
===================

spaSED runs in single precision (float32) by default. Realistic grids
only fit in GPU memory that way: double precision doubles every array of the
forward and backward pass, and for grids of :math:`10^4` pixels with a few
thousand wavelengths per continuum channel it does not fit on a typical GPU.
Hamiltonian Monte Carlo, however, is sensitive to numerical error, and a naive
float32 implementation of this model does not sample. This page explains why,
and describes the three measures that make float32 sampling work, followed by
the rules the code follows to keep its arrays in the intended precision.

What NUTS needs from the arithmetic
-----------------------------------

NUTS accepts or rejects points along a trajectory according to the change in
the Hamiltonian, and it needs that change to be accurate to well below one. The
leapfrog integrator also needs position updates of size :math:`\epsilon v` to be
representable. Float32 carries about seven significant digits
(:math:`\epsilon_{\rm mach} \approx 6\times10^{-8}`). In this model three things
used to exceed that budget.

Full-precision matrix products
------------------------------

On NVIDIA GPUs from the Ampere generation onwards, JAX by default runs float32
matrix products on TF32 tensor cores, which keep only a 10-bit mantissa, a
relative error of about :math:`10^{-3}`. The emulator, the filter projection,
the SFH windows, the line maps and the resampling are all matrix products, so
every predicted flux carried a relative error of order :math:`10^{-3}`. For a
pixel with signal-to-noise :math:`S` that is an error of :math:`10^{-3}S`
standard deviations in the prediction; summed over the bright pixels it made
the log-posterior noisy by tens of units, and the NUTS energy check saw that
noise as integration error, so the adapted step size collapsed. Every matrix
product in the forward model now passes ``precision=jax.lax.Precision.HIGHEST``
(through the ``matmul`` helper of the spectral model and explicitly in the
scene model), which gives true float32 products. The matrices are small, so
the cost is negligible. Older GPUs, and CPUs, were never affected.

Re-centring and the delta-chi-squared form
------------------------------------------

The second problem is the size of the numbers. Near the MAP, the raw
log-posterior of a fit with :math:`10^5`–:math:`10^6` image pixels is of order
:math:`10^4`–:math:`10^6`, and in float32 its spacing between representable
values is :math:`10^{-3}`–:math:`10^{-1}`, too coarse for the order-one energy
differences NUTS works with. Likewise, with the block stretch the sampler's
coordinates at the MAP can be of order :math:`|L^{\mathsf T}u_{\rm MAP}| \sim
10^3`–:math:`10^4`, where float32 cannot represent a leapfrog step of
:math:`10^{-4}` or smaller at all.

Both are solved by re-centring on a reference point :math:`u_{\rm ref}`, the
MAP (``u_ref`` in
:py:meth:`~spased.models.jax_scene_model.JaxSceneModel.build_log_posterior_fn`,
``center_at_init=True`` in the sampler, ``center=True`` in the optimiser).
First, the sampler's variable becomes the offset from the reference,
:math:`u = u_{\rm ref} + \mathcal{W}(\mathcal{B}s)`, so positions are of the
order of the posterior width. Second, the data term is evaluated relative to
the reference predictions. With :math:`\delta = \hat d - \hat d_{\rm ref}` and
:math:`r_{\rm ref} = \hat d_{\rm ref} - d`,

.. math::

   \chi^2 - \chi^2_{\rm ref}
   = \sum_j w_j\bigl[(r_{{\rm ref},j} + \delta_j)^2 - r_{{\rm ref},j}^2\bigr]
   = \sum_j \bigl(2\,w_j r_{{\rm ref},j} + w_j\delta_j\bigr)\,\delta_j ,

so

.. math::

   \ln p_{\rm data} - \ln p_{\rm data}^{\rm ref}
   = -\sum_j \Bigl(a_j + \tfrac12 w_j\delta_j\Bigr)\,\delta_j ,
   \qquad a_j = w_j\,r_{{\rm ref},j} ,

with :math:`a_j` precomputed. The identity is exact, but the total
:math:`\chi^2` is never formed: each summand is of order one near the
reference. Third, the values of the parameter priors, the Jacobian and the
spatial priors at the reference are subtracted. The function then returns a
log-posterior of order one near the MAP, with the constant stored as
``lnp_offset``. A translation has unit Jacobian and does not change the
curvature, so the posterior and the geometry are unchanged; only the
arithmetic is.

The intrinsic rounding floor
----------------------------

What remains is the rounding of the predicted fluxes themselves. Each flux is
the exponential of a log-spectrum accumulated over the wavelength grid in
float32, with a relative rounding error of about :math:`10^{-5}`, which is
:math:`10^{-5}S` standard deviations for a pixel with signal-to-noise
:math:`S`. Summed over the pixels of a trajectory, this contributes much less
than one to the energy error as long as the maximum signal-to-noise per pixel
is below a few hundred. For signal-to-noise in the thousands the accumulated
error approaches one and float32 sampling degrades.

The error floor bounds this. Data with a signal-to-noise above 100 per pixel
already exceed the accuracy of the emulator (a few per cent), so they should
carry a fractional error floor of 0.01–0.02 on statistical grounds
(:doc:`/technical/observations/likelihood`), and the floor caps the signal-to-noise at 50–100,
comfortably within the float32 budget.

Other float32 safeguards
------------------------

* Log-luminosities are floored at :math:`-80` rather than :math:`-\infty`, and
  exponentials of log-spectra are clipped to :math:`[-87, 87]` (legacy path),
  the range where a float32 exponential is finite and normal.
* The continuum is projected through the filters in L☉/Hz and scaled to
  maggies afterwards (:doc:`/technical/observations/forward_model`), so the matrix product works on
  well-scaled numbers.
* The dust-emission templates are rescaled to a maximum of one when they are
  loaded.
* The unconstrained-to-physical map keeps its unused branches finite, and the
  inverse map clips to the open unit interval with the limits of the working
  precision, so that no NaN or infinity appears at a bound.

Keeping arrays in the intended precision
----------------------------------------

Double precision is enabled by the usual JAX switch, before the model is
imported:

.. code-block:: python

   import jax
   jax.config.update("jax_enable_x64", True)

Every precision-sensitive array in the JAX path is created with an explicit
dtype from one helper, ``spased.utils.jax_dtype.float_dtype()``, which
returns float64 when x64 is enabled and float32 otherwise. The explicit tagging
also prevents the opposite problem: under x64, an untagged ``jnp.array`` or
``jnp.linspace`` (the luminosity-distance grid, for example) defaults to
float64, becomes a strong float64 value, and promotes the whole spectrum array
to float64 downstream, doubling memory without anyone asking for it. The
spectral components create their constants through ``const`` and
``backend_const`` at JAX's default float type, which follows the same x64
switch.

``use_float_dtype(dtype)`` pins the helper temporarily. The mass-matrix
estimators use it to compute their Hessian products in float32 even in a
float64 run (``estimation_dtype="float32"``), since a preconditioner does not
need more precision, and it halves their memory. (The override applies to the
arrays created through ``float_dtype()``; the spectral components' constants
keep JAX's default type.) Two deliberate float32 edges
remain in double-precision runs: the emulator's weights are stored in float32,
so x64 gives float64 accumulation but not more accurate weights, and the
estimated mass matrices are computed in float32 as just described.

When float32 is not enough
--------------------------

If a float32 run with centring, the block preconditioner and an error floor
still shows high tree-depth saturation, while
:py:func:`~spased.fitting.jax_sampling.assess_inverse_mass_matrix` reports a
well-conditioned geometry, precision becomes a suspect. A float64 run of a
smaller grid or cutout, which fits in memory, is the direct test.
