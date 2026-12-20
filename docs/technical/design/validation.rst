Validation and limitations
==========================

This page summarises how the parts of spaSED have been checked, against
FSPS and against independent implementations, and collects the known
limitations of the model and the method in one place.

Comparison of the spectral model with FSPS
------------------------------------------

The spectral modules were compared with python-fsps in the Prospector-α
configuration, as :math:`\ln(F_{\rm model}/F_{\rm FSPS})`, averaged (with its
scatter) over wavelength ranges:

.. list-table::
   :header-rows: 1
   :widths: 44 14 14 14 14

   * - Set-up
     - UV 0.13–0.3 µm
     - optical 0.3–1 µm
     - NIR 1–5 µm
     - MIR 5–30 µm
   * - FSPS's own young and old stars → dust attenuation, dust emission,
       torus and lines (the modules alone), max :math:`|\Delta\ln F|`
     - 0.0000
     - 0.006
     - 0.002
     - 0.003

Fed FSPS's own stellar spectra, the modules reproduce the full FSPS spectrum to
0.6% or better (typically 0.3%) from 1200 Å to 300 µm. ``SSPStars`` sums FSPS's
own spectra; its only approximations are the interpolation between
metallicity nodes and, for parametric histories, the time grid (``n_t``).

The test suite
--------------

The tests live in ``tests``. Since 2026-10-09 they cover only the samplers
still under development (``tests/dev/``, ``tests/inference/``,
``test_slice_moves.py``; tests of finished development work moved to
``scripts/archive/`` on 2026-12-20). The tests below
checked the spectral and scene model; they passed and were retired with that
code finished, and remain in git history (commit ``c7e99de``) to restore when
that code changes:

``test_spectral_model.py`` (does not need FSPS)
   * the component machinery: broadcasting of parameters, resolution of
     quantities and its error messages, ties, ``param_ties``,
     ``param_quantity``, the union line list, channel sums, and the round trip
     of ``scene_configs`` through the scene model;
   * the SFH, dust curves and IGM against Prospector's ``transforms`` and
     ``fake_fsps`` (to :math:`10^{-10}` or machine precision);
   * the normalisation modes of the AGN components and the torus;
   * energy conservation of dust emission (bolometric luminosity conserved to
     0.5%), and that ``L_absorbed`` is only computed when used;
   * the Balmer jump of the shipped nebular continuum;
   * numpy and JAX evaluations agree, and gradients are finite;
   * the scene photometry against a direct integration (float32, to
     :math:`3\times10^{-3}`), the photometry of ``pixel_sed`` against the
     fine-grid images, and finite gradients of the log-posterior with a
     parameter tie.
``test_spectral_fsps.py`` (skipped without python-fsps)
   * nebular lines within 3% of FSPS for three settings;
   * FSPS young and old stars through dust, dust emission, torus and lines
     within 1% of full FSPS from 1200 Å to 300 µm (measured ≤ 0.6%);
``test_jax_scene_helpers.py``
   The layout of the per-pixel blocks and the GMRF log-prior against a direct
   computation.
``test_whitening_blockimm.py``
   The GMRF whitening (a round trip, and that the whitened prior is
   isotropic) and the shapes of the block mass-matrix transform.
``test_initialization.py``
   The Sérsic profile, the recovery of a known profile with noise and a mask,
   and the mass initialisation.

The original Prospector tests of the 1D machinery (parameters, priors, the
noise model) were retired at the same time.

Checks to run on a new set-up
-----------------------------

Some checks depend on the data and are best run on each new fit:

* the fast Gauss–Newton blocks against the reference estimator on a small
  grid;
* :py:func:`~spased.fitting.jax_sampling.assess_inverse_mass_matrix` with the
  chosen preconditioner;
* the residual images at the MAP and after sampling;
* convergence across chains with different seeds.

Known limitations
-----------------

The model
~~~~~~~~~

* **Table edges.** Interpolation in the nebular, dust-emission and torus tables
  is clamped (as in FSPS), so the model stops responding outside
  ``logzsol`` −2 to 0.5, ``gas_logz`` −1.98 to 0.2, ``gas_logu`` −4 to −1,
  ``duste_qpah`` 0.47 to 4.58, ``duste_umin`` 0.1 to 25 and ``agn_tau`` 5 to 150.
* **Lyα** is included with Case B strength, without an escape fraction, as in
  FSPS.
* **The ionising output** of MIST + C3K gives Hα 1.7 times Kennicutt's
  calibration; this is a property of the stellar models.
* **AGN disk normalisation** relative to the galaxy de-reddens the galaxy with
  ``dust2`` only, as Prospector does.

The forward model
~~~~~~~~~~~~~~~~~

* **One PSF per band**, with no colour dependence within a band and no
  variation across the field.
* **No emission outside the model grid**: the convolution zero-pads, so the
  grid needs a margin of about a PSF width around the galaxy.
* **Aligned, axis-parallel grids** with known centres; there is no WCS
  handling, and images must be cut and oriented consistently beforehand.
* **Independent Gaussian noise** per pixel; correlated noise and outliers are
  not modelled, and must be handled by inflating uncertainties and masking.

The inference
~~~~~~~~~~~~~

* **Smoothness is a prior choice.** Maps in regions where the data are weak
  are shaped by the GMRF strength, which should be varied as a check.
* **The per-pixel preconditioner** captures correlations within pixels but not
  the coupling of neighbouring pixels through the PSF, which is strongest for
  bands whose PSF is broad compared with the model pixels.
* **Whitening is exact only for unbounded priors**; with bounded ones it is an
  approximation (the posterior is still exact).
* **No built-in convergence statistics**; several chains and external tools
  are needed.
* **Single precision** is adequate with centring, full-precision matrix
  products and an error floor; data with a signal-to-noise in the thousands
  and no floor may need double precision, which needs about twice the memory.
