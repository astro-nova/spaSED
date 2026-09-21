Overview
========

Motivation
----------

Modern extragalactic surveys provide multi-wavelength imaging with very
different angular resolutions:

* **Space-based** (HST WFC3 ≈ 0.13"/pix, JWST NIRCam ≈ 0.03"/pix) — high
  resolution, diffraction-limited PSF, excellent deep optical/NIR
  coverage.
* **Ground-based** (Pan-STARRS, DECam, UNIONS ≈ 0.2"/pix) — seeing-limited
  (0.6–1.2" FWHM), but essential for blue bands and wide-area coverage.
* **Mid-IR / far-IR** (Spitzer ≈ 0.6"/pix, Herschel ≈ 6–36"/pix,
  ALMA/Rubin LSST at their own resolutions) — broader PSFs, but carry
  unique information about dust and obscured star formation.

Classical "pixel-by-pixel" SED fitting tools handle this by convolving
*all* images to the worst common PSF and rebinning to the coarsest
pixel scale. Everything past that is lost. Prospector 2D takes the
opposite approach: the model is evaluated once at a *fine* pixel grid
and is forward-modelled into every filter individually, at that band's
own PSF and pixel scale. No observation is degraded.

What Prospector 2D Computes
---------------------------

For a multi-band galaxy image with :math:`N_{\text{filt}}` filters and
a model grid of :math:`n_y \times n_x` pixels, Prospector 2D samples the
joint posterior over:

* **Shared parameters** :math:`\theta_{\text{shared}}` that apply to the
  whole scene (redshift, luminosity distance).
* **Spatial parameters** :math:`\theta_{\text{spatial}}` that vary per
  pixel (``logmass``, ``logzsol``, ``dust2``, ``logsfr_ratios``,
  ``fagn``, …). A per-pixel parameter with :math:`N` sub-components
  (e.g., 6 SFR ratios) contributes :math:`n_y n_x N` dimensions.

For a 20×20 grid with 4 SED parameters (one with 6 sub-components), the
free-parameter count is :math:`400 \times (1 + 1 + 1 + 6) = 3600`
per-pixel plus a handful of shared parameters — well into the regime
where gradient-based sampling is necessary.

The Forward Model at a Glance
-----------------------------

A single call to :py:meth:`~prospect.models.scene_model.SceneModel.predict`
executes the following pipeline:

.. math::

   \text{theta} \;\longrightarrow\;
   \underbrace{\text{spectrum}(\theta_i)}_{\text{per-pixel}
   \ \text{speculator call}} \;\longrightarrow\;
   \underbrace{\sum_\lambda T_b(\lambda)\lambda\, F_\lambda\, d\lambda}_{\text{filter projection}} \;\longrightarrow\;
   \underbrace{I_b \star \text{PSF}_b}_{\text{convolution}} \;\longrightarrow\;
   \underbrace{\text{resize}}_{\text{rebin}}
   \;\longrightarrow\; \hat{d}_b .

Each operation is implemented once in NumPy
(:py:class:`~prospect.models.scene_model.SceneModel`) and once in JAX
(:py:class:`~prospect.models.jax_scene_model.JaxSceneModel`), so that
the likelihood and its gradient are both tractable.

The :doc:`algorithm/index` section walks through each step in detail,
including the design choices that make the pipeline stable and
differentiable.

High-Level Architecture
-----------------------

.. code-block:: text

    prospect/
      models/
        scene_model.py          # SceneModel (numpy forward model)
        jax_scene_model.py      # JaxSceneModel (JAX forward model)
        pixel_grid.py           # model spatial grid
        spatial_priors.py       # GMRF, RadialAGN, SpatialPriorSet (JAX)
        initialization.py       # Sersic-based logmass init
        parameters.py           # ProspectorParams base class
      observation/
        image_observation.py    # ImageObservation (2D per-filter data)
      sources/
        speculator_basis.py     # SED emulator (numpy)
        jax_speculator_basis.py # SED emulator (JAX)
      likelihood/
        likelihood.py           # lnlike / chi wrappers
        noise_model.py          # NoiseModel
      fitting/
        fitting.py              # lnprobfn, fit_model dispatch
        jax_sampling.py         # BlackJAX NUTS with window adaptation

Prospector 2D reuses the existing Prospector parameter system
(:py:class:`~prospect.models.parameters.ProspectorParams`), the
existing likelihood and noise model
(:py:class:`~prospect.likelihood.noise_model.NoiseModel`), and the
existing fitting loop
(:py:func:`~prospect.fitting.fitting.lnprobfn`). The new code is a thin
layer that generates multi-band image predictions.

Why This Works
--------------

Three observations make the implementation surprisingly compact:

1. **2D arrays flatten through boolean masks.** When the likelihood
   computes ``pred[obs.mask]`` it does not care that ``flux`` is 2D —
   NumPy's advanced indexing returns a 1-D vector of unmasked pixels,
   so the existing noise model works without modification.

2. **The speculator neural emulator is a stack of matmuls.** Evaluating
   the SED at all :math:`n_{\text{pix}}` pixels is one batched matrix
   multiplication. A 20×20 grid costs ~1 ms per spectrum batch.

3. **The forward model is a graph of differentiable primitives.**
   ``exp``, matmul, FFT convolution, and area-overlap projection are all
   implemented in JAX. Automatic differentiation gives an exact gradient
   of the log-posterior with respect to every parameter, which is what
   BlackJAX NUTS needs.

Who Should Read This
--------------------

* If you want to **use the code**, start with :doc:`installation` and
  :doc:`usage`.
* If you want to **understand the method** — e.g., to reference it in a
  paper — read :doc:`algorithm/index` in order.
* If you want to **extend or audit the code**, the :doc:`modules/index`
  section documents every public function with the argument conventions
  and design notes.
