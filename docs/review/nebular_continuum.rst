Nebular continuum: NebularContinuum
===================================

:py:class:`~prospect.spectral.NebularContinuum` supplies free–free, free–bound
and two-photon emission from the same FSPS/Cloudy calculation as
:doc:`nebular_lines`. It requires ``sfr_young`` and stellar ``logzsol`` and
emits separate 0–10 and 10–20 Myr continua. Their default channels receive
diffuse + birth and diffuse-only attenuation respectively.

The stock ``SpeculatorContinuum`` includes nebular continuum in both its
as-trained and intrinsic modes. Do not add this emitter to those models: it
would count the continuum twice. The intrinsic young/old split already uses
this table internally. A separate emitter is needed with a stellar-only
continuum: the table-based ``SSPStars``, which computes stars only, or a
custom emulator of old stars.

Why gas also emits between the lines
------------------------------------

Not every photon from ionized gas corresponds to a single bound-level
transition. In **free-bound** emission, an electron is captured and its
variable kinetic energy makes a continuum above the relevant recombination
threshold; edges such as the Balmer discontinuity near 3646 Å result.
In **free-free** emission, an electron is deflected by an ion and radiates
without becoming bound. In **two-photon** decay, hydrogen's metastable 2s
state reaches the ground state through two photons whose individual energies
vary while their sum is fixed.

These contributions can change broadband colors, especially for very young
populations. They therefore cannot always be absorbed into a smooth stellar
continuum correction. [Byler2017]_ treats them together with the lines;
the process diagram in :doc:`nebular_lines` shows their common energy source.

Constructor settings
--------------------

.. code-block:: python

   NebularContinuum(table=None, gas_logz="gas_logz", gas_logu="gas_logu",
                    gas_logu_default=-2.0, n_components=12,
                    channels=("nebc_young", "nebc_old"),
                    name="nebular_continuum")

``table``
   ``None`` loads ``nebular_cont_fsps_mist_svd.npz``. Alternatively supply a
   path or ``NebularTable`` with raw or compressed continuum data and two
   canonical age windows. A line-only table is rejected. With ``SSPStars``,
   use the table built for the same FSPS set-up,
   ``resolve_nebular()["cont"]`` (:doc:`/tutorial/spectral_models`).
``gas_logz``, ``gas_logu``, ``gas_logu_default``
   Parameter names and the ionization-parameter default, as in
   :doc:`nebular_lines`. Sharing names shares parameter values.
``n_components``
   Rank used when compressing a *raw* continuum table during setup, default
   12. The shipped precompressed table uses its stored 16 components per
   window regardless of this setting. Thus changing this argument does not
   change the shipped table's rank.
``channels``, ``name``
   Names of the young/old continua and component. Preserve their screen
   mappings if renamed.

Parameters, range and assumptions
----------------------------------

``gas_logz`` defaults to 0, in log10 solar units, with shipped support
−1.98 to 0.2. ``gas_logu`` defaults to −2, with support −4 to −1.
The stellar ``logzsol`` quantity has support −2 to 0.5. Start with gas
metallicity tied to the stars and fixed ``gas_logu=-2``; line-sensitive data
can justify freeing them. ``sfr_young`` is non-negative, in Msun/yr, with one
value per young window; it sets the amplitude, not another free continuum
normalization.

The stored wavelength range is 900 Å–100 µm. Outside it the continuum is
set to a numerical floor. Grid coordinates are clamped, and compressed
coefficients are interpolated before reconstructing log luminosity. The
shipped 16-component compression has a reported maximum log-spectrum error
of 0.005 (:doc:`emission`); that is a compression error, not an estimate of
the physical accuracy of the nebular model. IMF, ionizing stellar spectrum
and gas-grid assumptions must match the other components.
