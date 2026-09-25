Algorithm
=========

This section describes the algorithm that Prospector 2D implements.
Each page focuses on one stage of the forward model or one component of
the sampling machinery, and motivates the numerical and architectural
choices in enough detail to be cited directly from a methods paper.

Reading order
-------------

The pipeline proceeds top to bottom. Each page is self-contained, but
:doc:`forward_model` is the best place to start because it wires the
others together.

.. toctree::
   :maxdepth: 2

   forward_model
   sed_emulator
   filter_projection
   psf_convolution
   resampling
   parameter_system
   priors
   likelihood
   sampling
   reparameterization
   initialization

Notation
--------

Throughout, we use:

* :math:`\theta` — the full parameter vector.
* :math:`\theta_s`, :math:`\theta_p` — shared (scene-global) and spatial
  (per-pixel) parameter blocks.
* :math:`i` — index over model pixels
  (:math:`i = 1, \dots, n_{\text{pix}}`).
* :math:`b` — index over filters / observations.
* :math:`\lambda` — wavelength in the rest frame of the galaxy; a prime
  (:math:`\lambda'`) denotes the observed frame.
* :math:`F_\lambda` — flux density per observed Angstrom
  (erg s⁻¹ cm⁻² Å⁻¹).
* :math:`L_\lambda` — rest-frame luminosity density
  (:math:`L_\odot` Å⁻¹ :math:`M_\odot^{-1}`) per unit formed stellar
  mass, as produced by the speculator emulator.
* :math:`T_b(\lambda)` — transmission of filter :math:`b`; we use the
  photon-counting convention.
* :math:`z` — redshift (shared parameter ``zred``).
* :math:`d_L(z)` — luminosity distance.
