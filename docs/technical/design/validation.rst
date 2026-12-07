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
   * - stock network with its own dust, flat SFH, ``dust2`` = 0.3
     - +0.02 ± 0.04
     - −0.06 ± 0.07
     - −0.01 ± 0.05
     - −0.29 ± 0.30
   * - modular chain (intrinsic network + modules), same galaxy
     - +0.02 ± 0.06
     - −0.07 ± 0.07
     - +0.02 ± 0.07
     - −0.05 ± 0.04
   * - modular chain, rising SFH, ``dust2`` = 1
     - +0.01 ± 0.17
     - −0.12 ± 0.07
     - −0.14 ± 0.06
     - −0.10 ± 0.02
   * - modular chain, flat SFH, ``fagn`` = 0.3
     - +0.03 ± 0.07
     - −0.07 ± 0.07
     - +0.01 ± 0.05
     - +0.01 ± 0.02
   * - intrinsic network *without* the young/old split, rising SFH, ``dust2`` = 1
     - +1.22 ± 0.14
     - +0.45 ± 0.19
     - −0.07 ± 0.05
     - −0.15 ± 0.02

Three conclusions follow. First, the modules themselves are accurate: fed
FSPS's own stellar spectra, they reproduce the full FSPS spectrum to 0.6% or
better (typically 0.3%) from 1200 Å to 300 µm. Second, in the UV to near-IR the
modular chain is exactly as accurate as the network: its residuals there are
the network's own. Third, in the mid-IR the modular chain is much closer to
FSPS than the stock network. The stock networks have no inputs for the
dust-emission parameters, and their built-in dust emission disagrees with
FSPS's DL07 templates at Prospector's default values, most likely because they
were trained with other values, which could not be checked. The last row shows
why the young/old split is on by default.

The test suite
--------------

The tests live in ``tests``. Since 2026-10-09 they cover only the samplers
still under development (``test_replica_exchange.py``,
``test_simulated_tempering.py``, ``test_slice_moves.py``). The tests below
checked the spectral and scene model; they passed and were retired with that
code finished, and remain in git history (commit ``c7e99de``) to restore when
that code changes:

``test_spectral_model.py`` (needs neither FSPS nor the emulator)
   * the component machinery: broadcasting of parameters, resolution of
     quantities and its error messages, ties, ``param_ties``,
     ``param_quantity``, the union line list, channel sums, and the round trip
     of ``scene_configs`` through the scene model;
   * the SFH, dust curves and IGM against Prospector's ``transforms`` and
     ``fake_fsps`` (to :math:`10^{-10}` or machine precision);
   * the normalisation modes of the AGN components and the torus;
   * energy conservation of dust emission (bolometric luminosity conserved to
     0.5%), and that ``L_absorbed`` is only computed when used;
   * the scaling of the young stars with the SFR, and the Balmer jump of the
     shipped nebular continuum;
   * a synthetic speculator network against an independent forward pass: the
     units, the intrinsic mode (pinned inputs, young + old = total), and that
     ``max_resolution`` equals the bin-mean of :math:`\ln L_\nu`;
   * numpy and JAX evaluations agree, gradients are finite, and the legacy
     basis agrees with the new emitter;
   * the scene photometry against a direct integration (float32, to
     :math:`3\times10^{-3}`), the photometry of ``pixel_sed`` against the
     fine-grid images, and finite gradients of the log-posterior with a
     parameter tie.
``test_spectral_fsps.py`` (skipped without python-fsps)
   * nebular lines within 3% of FSPS for three settings;
   * FSPS young and old stars through dust, dust emission, torus and lines
     within 1% of full FSPS from 1200 Å to 300 µm (measured ≤ 0.6%);
   * the young-star table within 0.5% of FSPS (measured 0.1%);
   * with ``SPECULATOR_MODEL_DIR`` set, the conventions of the stock emulator
     and the modular emulator chain against FSPS.
``test_jax_scene_helpers.py``
   The layout of the per-pixel blocks, the GMRF log-prior against a direct
   computation, and that building the emulator inputs has no side effects on
   the stored parameters.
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
* for an emulator fit, the spectra of a few pixels against the exact-FSPS
  preset ``prospector_alpha(zred, backend="fsps_bins")`` at the same
  parameters (:py:meth:`~spased.models.Model.predict_scene`), especially
  below :math:`z = 0.5`;
* the residual images at the MAP and after sampling;
* convergence across chains with different seeds.

Known limitations
-----------------

The model
~~~~~~~~~

* **Emulator accuracy.** The stock networks reproduce FSPS to a few per cent;
  an error floor of 1–2% on the data represents this.
* **Training ranges.** The networks were trained for :math:`0.5 < z < 2.5` and
  within the Prospector-α priors; at lower redshift the oldest SFH bin is older
  than anything in the training set.
* **Table edges.** Interpolation in the nebular, dust-emission and torus tables
  is clamped (as in FSPS), so the model stops responding outside
  ``logzsol`` −2 to 0.5, ``gas_logz`` −1.98 to 0.2, ``gas_logu`` −4 to −1,
  ``duste_qpah`` 0.47 to 4.58, ``duste_umin`` 0.1 to 25 and ``agn_tau`` 5 to 150.
* **The young/old split** subtracts a young nebular continuum computed with
  ``gas_logu`` (default −2). If the networks were trained with another value
  the split is slightly inconsistent; the effect is second order, since the
  nebular continuum is a small part of the young stars' light.
* **The stellar bolometric luminosity** used by the torus includes the nebular
  continuum, a difference of a few per cent from FSPS's stellar ``lbol``.
* **Lyα** is included with Case B strength, without an escape fraction, as in
  FSPS; the emulator's treatment of the IGM blueward of 1216 Å has not been
  checked.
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
