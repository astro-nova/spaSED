SED Emulator
============

The per-pixel SED is produced by `speculator
<https://github.com/justinalsing/speculator>`_, a neural network trained
to emulate the Prospector-α SPS model (Alsing et al. 2020). For 2-D
scene fitting, speculator is wrapped in two classes:

* :py:class:`~prospect.sources.speculator_basis.SpeculatorBasis`
  (NumPy, used with emcee/dynesty)
* :py:class:`~prospect.sources.jax_speculator_basis.JaxSpeculatorBasis`
  (JAX, used with BlackJAX NUTS)

Both expose a ``log_spectrum_batch`` method that evaluates spectra for
:math:`n_{\text{pix}}` parameter vectors in one forward pass.

Why Neural Emulation?
---------------------

A Prospector-α SED call through FSPS costs :math:`\mathcal{O}(10)` ms
per pixel. For a 20×20 grid (400 pixels) and :math:`\mathcal{O}(10^5)`
likelihood evaluations in a sampler, that is days of wall time. The
speculator neural emulator replaces this with a small MLP that
evaluates in microseconds *and* admits a gradient. This is what makes
NUTS tractable at 3000+ dimensions.

Three Sub-Models Stitched in Wavelength
---------------------------------------

Speculator is trained in three wavelength ranges:

* ``100_400`` — UV (:math:`100\ \text{Å} \leq \lambda < 400` nm),
* ``400_1100`` — optical + NIR (400 nm – 1.1 μm),
* ``1100_30000`` — IR (1.1 μm – 30 μm).

``SpeculatorBasis.__init__`` loads all three, concatenates their
wavelength arrays, and uses ``np.unique(..., return_index=True)`` to
produce a single sorted wavelength grid
:math:`\boldsymbol{\lambda}_{\text{rf}}` and the index array needed to
re-assemble spectra in that order. The same index is stored as a JAX
array in :py:class:`~prospect.sources.jax_speculator_basis.JaxSpeculatorBasis`.

The full rest-frame grid has :math:`\approx 5000` wavelengths spanning
the UV through the mid-IR, ample for every optical/NIR photometric
filter in use.

Parameter Map
-------------

Speculator's native parameter vector
:math:`\boldsymbol{\theta}_{\text{spec}}` is in its own native units.
Prospector 2D uses the standard Prospector-α conventions, so the two
are related by a fixed per-parameter transform stored as
``DEFAULT_PARAM_MAP``. Each entry is a tuple
``(name, index_or_slice, transform)``:

.. code-block:: python

    DEFAULT_PARAM_MAP = [
        ("logzsol",        0,           lambda x: x * ln10),          # log10 -> ln
        ("logsfr_ratios",  slice(1, 7), None),                         # log10 SFR ratios; unchanged
        ("dust2",          7,           lambda x: sqrt(x)),            # tau -> sqrt(tau)
        ("dust_index",     8,           None),
        ("dust1_fraction", 9,           None),
        ("fagn",           10,          lambda x: ln(max(x, 1e-5))),   # floored
        ("agn_tau",        11,          lambda x: ln(max(x, 5.0))),    # floored
        ("gas_logz",       12,          lambda x: x * ln10),           # log10 -> ln
        ("zred",           13,          None),
    ]

Two choices here matter for sampling stability:

* **Floors on fagn and agn_tau.** Speculator was trained on
  :math:`\ln f_{\mathrm{agn}} \geq \ln(10^{-5})` and
  :math:`\ln \tau_{\mathrm{agn}} \geq \ln(5)`. The floors keep the
  emulator inside its training envelope even when NUTS proposes
  unphysical values, which is essential because an extrapolation here
  produces large-amplitude nonsense that destabilizes the chain.
* **``dust2 -> sqrt(dust2)``.** The native speculator input is
  :math:`\sqrt{\tau_V}`, which is more Gaussian-shaped over the prior
  range than :math:`\tau_V` itself and was used in training.

The map is exposed as an argument so a user can re-train speculator on
a different Prospector model and plug it in without editing code.

Batched Forward Pass
--------------------

The core of the 2-D pipeline is evaluating all :math:`n_{\text{pix}}`
spectra simultaneously. For a standard MLP this is free — matmuls
broadcast over the batch dimension.

``_build_theta_batch`` assembles a :math:`(n_{\text{pix}}, n_{\text{par}})`
array by, for each parameter:

* **Shared** (scalar or length-``n_sub``): broadcast to every row.
* **Spatial** (shape ``(n_pix * n_sub,)``): reshape to
  ``(n_pix, n_sub)`` and drop into the correct slot.

``log_spectrum_batch`` then runs the per-band sub-models and
concatenates on the wavelength axis. In NumPy:

.. code-block:: python

   log_specs = [m.log_spectrum_(theta_batch) for m in self._models]
   log_spec_full = np.concatenate(log_specs, axis=-1)
   return log_spec_full[:, self._wave_idx]

In JAX the sub-model is reimplemented in pure JAX so ``jit`` and
``grad`` work:

.. code-block:: python

   x = (parameters - parameters_shift) / parameters_scale
   for i in range(n_layers - 1):
       z = x @ W[i] + b[i]
       gate = jax.nn.sigmoid(alphas[i] * z)
       x = (betas[i] + (1.0 - betas[i]) * gate) * z    # gated linear
   x = x @ W[-1] + b[-1]                                # linear head
   pca_coeffs = x * pca_scale + pca_shift
   log_spec = pca_coeffs @ pca_transform_matrix \
              * log_spectrum_scale + log_spectrum_shift
   return log_spec

The *gated-linear activation* (a sigmoid-weighted linear combination)
is speculator's own design; it is smooth and bounded, so its gradient
is well behaved everywhere.

The output is a **log** spectrum (natural log), measured in
:math:`\ln(L_\odot / \text{Å} / M_\odot)` per formed solar mass.

Working in Log-Space
--------------------

Spectra in the Prospector-α framework span many orders of magnitude in
amplitude — far more than float32 can accommodate in linear
representation. The JAX path therefore keeps the spectrum in log form
up through the flux normalization step, only exponentiating just before
the filter integral:

.. code-block:: python

   log_norms = (log_mass
                + jnp.log(to_cgs)
                - jnp.log1p(zred)
                - 2.0 * jnp.log(lumdist * 1e5))
   log_flambda = log_spec_batch + log_norms[:, None]
   # exponentiate only at the filter projection
   flambda = jnp.exp(jnp.clip(log_flambda, -87.0, 87.0))

The clip to :math:`[-87, 87]` is a float32 safety net: outside that
range ``exp`` over- or underflows. The clipped range only matters at
wavelengths where the filter transmission is zero, so the result is
exact in the band.

Flux Normalization
------------------

Speculator returns a *rest-frame* luminosity density per solar mass
formed:

.. math::

   L_\lambda = L_\lambda^{\text{spec}} \quad
     \bigl[L_\odot \, \text{Å}^{-1} \, M_\odot^{-1}\bigr] .

To get an observed-frame flux density:

.. math::
   :label: fluxnorm

   F_\lambda \;=\;
     L_\lambda \cdot M_\star \cdot
     \frac{L_\odot^{\text{cgs}}}{4\pi d_L^2} \cdot
     \frac{1}{1+z} .

The :math:`1/(1+z)` factor converts from *per rest-frame Å* to *per
observed-frame Å* — it is the inverse of the analogous
:math:`(1+z)` used when one works in :math:`F_\nu`. Missing this factor
is a common bug; see the comments on ``_compute_flux_norms`` in
:py:meth:`~prospect.models.scene_model.SceneModel._compute_flux_norms`
and the JAX equivalent in
:py:func:`~prospect.models.jax_scene_model._compute_filter_fluxes`.

The numerical form used in the code is

.. math::

    F_\lambda = L_\lambda \cdot M_\star \cdot
      \frac{C_{10\,\text{pc}}}{(d_L / 10\,\text{pc})^2 \,(1+z)} ,

where :math:`C_{10\,\text{pc}} = L_\odot / (4\pi (10\,\text{pc})^2)` is
a precomputed constant (``to_cgs_at_10pc`` in the
``prospect.sources.constants`` module).

logmass vs. mass
----------------

Mass enters as a multiplicative factor, so in principle either
:math:`M_\star` or :math:`\log_{10} M_\star` can be the free
parameter. Prospector 2D strongly prefers **``logmass``**:

* **No ``exp``→``log`` round-trip.** The emulator output is already in
  ln-space; exponentiating then taking a log again loses precision at
  high masses and introduces spurious numerical error in the gradient.
* **Well-scaled gradients.** Using ``logmass`` equalizes the dynamic
  range of the mass gradient with the other parameters (metallicity,
  dust), which improves NUTS's mass-matrix conditioning by orders of
  magnitude.
* **Sampling in log-space.** Physical masses can span
  :math:`10^4`–:math:`10^{12} M_\odot`; sampling in :math:`\log_{10}`
  matches the natural prior range.

Both ``SceneModel._compute_flux_norms`` and
``_compute_filter_fluxes`` detect ``logmass`` in the parameter
dictionary and use

.. math::

    \log_{\mathrm{ln}} M_\star = \ln 10 \cdot \log_{10} M_\star

as the log-mass that combines with the log-spectrum. Linear ``mass`` is
still supported for backward compatibility but is not recommended with
NUTS.

A companion utility,
:py:func:`~prospect.models.initialization.initialize_logmass_from_image`,
seeds a spatially varying ``logmass`` field from a reference-band
Sersic fit (see :doc:`initialization`).
