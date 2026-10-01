Filter bandpasses
=================

``filter_name`` is the name of a filter in sedpy's library, such as
``"wfc3_ir_f160w"``, ``"acs_wfc_f814w"``, ``"sdss_r0"``, ``"spitzer_irac_ch1"``
or ``"wise_w3"``. For a filter that sedpy does not have, build a sedpy
``Filter`` from its transmission curve and pass that object instead:

.. code-block:: python

   from sedpy.observate import Filter

   wave, trans = np.loadtxt("filters/Roman_WFI.F158.dat", unpack=True)   # Angstrom, throughput
   roman_f158 = Filter("roman_f158", data=(wave, trans))
   obs_f158 = ImageObservation(flux=..., uncertainty=..., mask=..., filter_name=roman_f158,
                               psf=..., pixel_scale=0.11, model_pixel_scale=grid.pixel_scale)

The transmission is in sedpy's photon-counting convention.

Wavelength coverage
-------------------

The filter curve must lie within the model's wavelength grid once redshifted.
The stellar emulator covers 1000 Å to 30 µm in the rest frame, so a band whose
curve falls entirely outside :math:`(1+z)` times that range raises an error
when the observations are prepared. The FSPS tables of ``SSPStars`` extend
well beyond 30 µm.

That check detects no overlap, not necessarily incomplete overlap. Inspect
the full transmission curve at the fixed redshift, or across the entire
redshift prior if the redshift is fitted. Missing UV or IR throughput can bias
a partially covered band even when preparation succeeds. Bands that reach
below rest-frame Lyα need IGM absorption (:doc:`/guide/spectral/igm/index`).
