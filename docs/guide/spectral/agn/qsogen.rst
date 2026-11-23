Quasar SED: QSOGen (Temple et al. 2021)
=======================================

The full empirical quasar model of QSOGen (`Temple et al. 2021 <Temple et al. (2021)_>`_):
a power-law continuum, hot-dust emission and emission-line templates that already
contain the broad and narrow lines, Fe II and the Balmer continuum. It replaces
:doc:`disk_temple21` together with the separate line components.

Create
------

.. code-block:: python

   sm = ModelComponents(
       [SSPStars(basis="ssp", sfh=DelayedTauSFH()),
        NebularLines(), NebularContinuum(),
        DustAttenuation("salim18", birth="dust1",
                        screens={"agn": Screen("dust4", "temple21_qso")}),
        QSOGenAGN(),                      # log_lagn_5500, one channel "agn"
        IGMAbsorption()],
       param_ties={"gas_logz": "logzsol"})

.. list-table::
   :header-rows: 1
   :widths: 20 20 60

   * - Argument
     - Default
     - Meaning
   * - ``lines``
     - ``True``
     - add the line templates; ``False`` keeps the continuum and hot dust only
       (then the modular line components can be added)
   * - ``hot_dust``
     - ``True``
     - add the hot-dust blackbody
   * - ``narrow_lines``
     - ``True``
     - ``False`` removes the narrow-line template (QSOGen ``scal_nlr = 0``) so
       :doc:`narrow_lines` can model them
   * - ``line_scaling``
     - ``"ew"``
     - ``"ew"``: lines scale with the local continuum (QSOGen's default);
       ``"intensity"``: with the continuum at the grid point nearest 5500 Å
   * - ``M_i``
     - ``None``
     - ``None``: the line type follows QSOGen's :math:`M_i(z)` table at
       ``zred``; a number fixes :math:`M_i` (SDSS absolute *i*, QSOGen's z = 2
       convention)
   * - ``table``
     - shipped
     - the QSOGen table (``spased/sources/agn_data/agn_qsogen_t21.npz``)

It refuses :doc:`disk_temple21`, :doc:`broad_lines`, :doc:`feii` and
:doc:`balmer_continuum` in the same model (their light is in the templates),
and :doc:`narrow_lines` unless ``narrow_lines=False``. With a torus component
it warns: the hot-dust blackbody already represents the inner torus.

It provides ``agn_log_l5500`` and ``agn_lbol_disk``: the power law alone,
integrated analytically over 979.3–30 000 Å (the same on any wavelength grid).

Parameters
----------

.. list-table::
   :header-rows: 1
   :widths: 22 38 12 28

   * - Parameter
     - Meaning
     - Default (T21)
     - Usually
   * - ``log_lagn_5500``
     - log10 :math:`\lambda L_\lambda(5500\,\text{Å})` / L☉ of the pre-line
       continuum (power law + hot dust), before dust
     - −10 (off)
     - spatial, with the radial prior
   * - ``agn_alpha_nu_blue``, ``agn_alpha_nu_red``
     - :math:`F_\nu \propto \nu^\alpha` blueward / redward of 3880 Å
       (one more unit of steepening below 1200 Å)
     - −0.349, 0.593
     - fixed or shared
   * - ``agn_tbb``, ``agn_bbnorm``
     - hot-dust temperature [K]; its :math:`F_\nu(2\,\mu\text{m})` over the
       power law's :math:`F_\nu(5500\,\text{Å})`
     - 1243.6, 3.961
     - fixed or shared
   * - ``agn_line_scale``
     - line-template scaling (QSOGen :math:`|`\ ``scal_emline``\ :math:`|`)
     - 0.9936
     - fixed or shared
   * - ``agn_scal_halpha``, ``agn_scal_lya``, ``agn_scal_nlr``
     - extra line scaling over 6000–7000 Å, below 1350 Å, and of the narrow
       lines
     - 1, 1, 1
     - fixed

Physics
-------

The continuum is QSOGen's three-piece :math:`F_\nu` power law plus a
blackbody for the hottest torus dust, normalised so that their sum has the
given :math:`\lambda L_\lambda` at 5500 Å. The lines are a mixture of four
templates set by the line type :math:`t = 0.183\,(M_i + 27)`: :math:`t > 0`
moves towards strong, peaked lines at the systemic velocity (capped at 3),
:math:`t < 0` towards weak, blueshifted ones (capped at −2). In the default
``"ew"`` mode each line keeps its template equivalent width against the model
continuum. :math:`M_i` comes from QSOGen's median luminosity–redshift relation
of SDSS DR16Q quasars, not from the fitted AGN amplitude, so ``t`` is one
number for the scene.

The templates are interpolated onto the model grid once, when the model is
built, in QSOGen's own order (negative template dips clipped before the
interpolation); a likelihood call only mixes the cached arrays. The AGN emits
nothing outside the templates' 979.3–30 000 Å; ``Model`` warns for every band
whose response reaches outside that range, with the fraction of the response
there.

Dust: the ``agn`` channel crosses the host's diffuse screen (``dust2``) and the
AGN screen (``dust4``). ``Screen("dust4", "temple21_qso")`` uses QSOGen's
quasar extinction curve; with ``dust4 = 0.4 ln(10) · 3.1 · E(B−V)`` and
``dust2 = 0`` it reproduces QSOGen's reddening exactly. Lines, hot dust and
continuum are attenuated alike.

Differences from running QSOGen: no host-galaxy template (the scene's stars
are the host), no IGM (``IGMAbsorption`` applies to all channels), luminosities
in L☉/Hz, and the line-scaling mode is a construction choice instead of the
sign of ``scal_emline``.

Build the table from a QSOGen checkout (MIT licence; the table records the
commit, file hashes, citation and licence)::

   python scripts/build_spased_data.py qsogen --dir /path/to/qsogen

.. _qsogen-scattered:

Scattered light
---------------

A heavily reddened quasar can still show a blue, unreddened copy of its
spectrum, with the disk shape and the broad lines: disk light scattered
towards us around the obscurer. `Stepney et al. (2024)`_ model it as

.. math::

   F(\lambda) = F_\text{int}(\lambda)\,10^{-0.4\,k(\lambda)\,E(B-V)}
              + f_\text{UV}\,F_\text{int}(\lambda),

with one grey fraction :math:`f_\text{UV}` and no dust on the scattered part.
``AGNScatteredLight`` adds this term per model pixel:
the scattered fraction (parameter ``log_agn_f_scat``, its log10) times that
pixel's intrinsic QSOGen SED (all of it: power law,
hot dust and lines), in a channel ``agn_scattered``. It sits where the AGN is,
never elsewhere. Put it after ``QSOGenAGN`` and before every stage:

.. code-block:: python

   sm = ModelComponents(
       [SSPStars(basis="ssp", sfh=DelayedTauSFH()),
        NebularLines(), NebularContinuum(),
        QSOGenAGN(),
        AGNScatteredLight(),              # log_agn_f_scat, channel "agn_scattered"
        DustAttenuation("salim18", birth="dust1",
                        screens={"agn": Screen("dust4", "temple21_qso")}),
        IGMAbsorption()],
       param_ties={"gas_logz": "logzsol"})

``log_agn_f_scat`` defaults to −10 (negligible). A TopHat prior on it is
log-uniform in the fraction and keeps exact prior draws available; a
continuity prior on it has its width in dex. ``fraction="linear"`` fits the
fraction itself instead (``agn_f_scat``, default 0); a ``LogUniform`` prior on
that is the same density but disables exact prior draws and leaves the sampler
a coordinate spanning decades.

The scattered light is not counted in ``L_absorbed`` (scattering is not
absorption). IGM absorption applies to it. To pass it through the host's
diffuse screen as well (the paper does not), add
``channel_screens={"agn_scattered": ("diffuse",)}`` to ``DustAttenuation``.
With the modular AGN components, scatter their continuum channels, e.g.
``AGNScatteredLight(source_channels=("agn", "agn_feii", "agn_balmer"))``;
line channels are not supported.

References: `Temple et al. (2021)`_, `Stepney et al. (2024)`_.
