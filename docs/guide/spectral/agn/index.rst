AGN
===

An active nucleus adds an accretion-disk continuum, infrared emission from a
dusty torus, narrow emission lines, and, for a type-1 nucleus, broad lines,
a Balmer continuum and Fe II emission from the broad-line region. Each is a
separate component, so you add only the pieces your data can see.

.. list-table::
   :header-rows: 1
   :widths: 28 38 34

   * - Model
     - Create with
     - Free parameters
   * - :doc:`disk_temple21`
     - ``AGNDisk()`` or ``AGNDisk("galaxy_5500")``
     - ``log_lagn_5500`` or ``fagn_bbb`` (``log_fagn_bbb``)
   * - :doc:`disk_powerlaw`
     - ``AGNDisk(template="powerlaw")``
     - + ``agn_alpha_nu``
   * - :doc:`disk_broken_powerlaw`
     - ``AGNDisk(template="broken_powerlaw")``
     - + ``agn_alpha_lam_blue``, ``agn_alpha_lam_red``
   * - :doc:`torus_nenkova`
     - ``AGNTorus("fagn")``, ``("absolute")`` or ``("disk")``
     - ``fagn``, ``log_ltorus`` or ``agn_cf``; ``agn_tau``
   * - :doc:`torus_table`
     - ``AGNTorusTable("skirtor")``
     - ``agn_cf``, ``agn_tau97``, ``agn_incl``
   * - :doc:`narrow_lines`
     - ``AGNLines("disk")``, ``("absolute")`` or ``("mass")``
     - ``log_hbeta_to_l5500``, ``log_lhbeta_agn`` or ``agn_elum``
   * - :doc:`broad_lines`
     - ``AGNBroadLines()``
     - ``log_lhbeta_broad_to_l5500``, ``agn_blr_fwhm``
   * - :doc:`bl_nl_ratio`
     - ``bl_nl_param()``
     - ``log_bl_nl``
   * - :doc:`balmer_continuum`
     - ``AGNBalmerContinuum()``
     - ``log_balmer_to_l5500``
   * - :doc:`feii`
     - ``AGNFeII(table)``
     - ``log_lfeii_to_l5500``
   * - :doc:`qsogen` (continuum, hot dust and all lines in one)
     - ``QSOGenAGN()``
     - ``log_lagn_5500`` (+ optional shape parameters)
   * - :ref:`scattered light <qsogen-scattered>` (unreddened copy of the AGN)
     - ``AGNScatteredLight()``
     - ``log_agn_f_scat`` (``agn_f_scat``)

.. toctree::
   :hidden:

   qsogen
   disk_temple21
   disk_powerlaw
   disk_broken_powerlaw
   torus_nenkova
   torus_table
   narrow_lines
   broad_lines
   bl_nl_ratio
   balmer_continuum
   feii

The AGN in the scene
--------------------

For an unresolved nucleus, a :doc:`point source </guide/initialization/point_source>`
places the total AGN luminosity at a fitted or fixed centre. You can also fit
one amplitude per model pixel, convolved with the same PSFs as the stars.
In that case the :doc:`radial prior </guide/spatial_priors/radial_agn>`
pulls the amplitude to its "no AGN" value away from the nucleus, so the AGN
light ends up where the data put it, within about a PSF of the centre. The
shape parameters (slopes, ``agn_tau``, line ratios, widths) are not
amplitudes; keep them shared or fixed.

Choosing a normalisation
------------------------

Each component can be normalised absolutely (a luminosity per model pixel),
relative to the galaxy, or relative to the disk. Normalising everything to the
disk keeps the disk as the one spatial amplitude, with the other components
following it through shared ratios:

.. code-block:: python

   sm = ModelComponents(
       [SpeculatorContinuum(MODEL_DIR, intrinsic=True, max_resolution=500),
        NebularLines(),
        AGNDisk(),                             # log_lagn_5500: lambda L_lambda(5500 A) [Lsun]
        AGNLines(normalization="disk"),        # narrow: log_hbeta_to_l5500
        AGNBroadLines(),                       # broad: log_lhbeta_broad_to_l5500, agn_blr_fwhm
        AGNBalmerContinuum(),                  # log_balmer_to_l5500
        AGNTorus("disk"),                      # L_torus = agn_cf x L_disk
        DustAttenuation("kc13"),
        DustEmission()],
       param_ties={"gas_logz": "logzsol"})

The galaxy-relative amplitudes are easier to interpret but are not observed
AGN fractions: ``fagn`` is a torus/stellar *bolometric* ratio, ``fagn_bbb`` a
disk/galaxy ratio at 5500 Å, and the two are not tied to each other.

Start with fixed template shapes and add amplitude freedom before fitting
slopes, extinction or line ratios. Disk amplitude, host age, disk slope and
``dust4`` can trade off in broadband colours; inspect nuclear residual images
as well as aperture SEDs, since a PSF mismatch can otherwise be absorbed into
an AGN map. For a galaxy without an AGN, leave the AGN components out
altogether.

.. figure:: /_static/figures/agn_regions.svg
   :alt: Disk radiation can escape directly, heat dusty clouds that emit infrared light, or ionize gas that emits narrow lines.
   :width: 100%

   Physical relationships, not a spatial scale drawing. The library treats the
   AGN components separately; luminosity ties between them are optional
   choices of normalisation.
