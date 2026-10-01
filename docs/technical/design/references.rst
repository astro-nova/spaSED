Spectral physics: references and further reading
================================================

These are the sources behind the physical explanations and model families.
Each component page distinguishes the original physical model from the
subset implemented here. A paper's full parameter space is not necessarily
available through this library. For numerical methods and inference
references, see :doc:`design_summary`.

Stellar populations and star formation
--------------------------------------

.. [Conroy2009] Conroy, C., Gunn, J. E., & White, M. (2009), *ApJ*, 699, 486.
   `The Propagation of Uncertainties in Stellar Population Synthesis Modeling.
   I <https://arxiv.org/abs/0809.4261>`_. Introduces the FSPS framework and
   explains how stellar evolution, spectra and the IMF affect inferred
   galaxy properties.

.. [Conroy2010] Conroy, C., & Gunn, J. E. (2010), *ApJ*, 712, 833.
   `The Propagation of Uncertainties in Stellar Population Synthesis Modeling.
   III: Model Calibration, Comparison, and Evaluation
   <https://arxiv.org/abs/0911.3151>`_. Calibration and limitations of SPS.

.. [Choi2016] Choi, J., Dotter, A., Conroy, C., et al. (2016), *ApJ*, 823, 102.
   `MESA Isochrones and Stellar Tracks (MIST). I: Solar-Scaled Models
   <https://arxiv.org/abs/1604.08592>`_. The stellar evolutionary tracks
   underlying the shipped population tables.

.. [Alsing2020] Alsing, J., Peiris, H. V., Leja, J., et al. (2020), *ApJS*,
   249, 5. `SPECULATOR: Emulating Stellar Population Synthesis for Fast and
   Accurate Galaxy Spectra and Photometry <https://arxiv.org/abs/1911.11778>`_.
   Explains the emulator, rather than a new source of stellar radiation.

.. [Leja2019] Leja, J., Carnall, A. C., Johnson, B. D., Conroy, C., &
   Speagle, J. S. (2019), *ApJ*, 876, 3. `How to Measure Galaxy Star Formation
   Histories. II: Nonparametric Models <https://arxiv.org/abs/1811.03637>`_.
   Read for continuity priors and the dependence of recovered histories on
   assumptions where photometry is weakly informative.

Gas and intergalactic absorption
--------------------------------

.. [Byler2017] Byler, N., Dalcanton, J. J., Conroy, C., & Johnson, B. D.
   (2017), *ApJ*, 840, 44. `Nebular Continuum and Line Emission in Stellar
   Population Synthesis Models <https://arxiv.org/abs/1611.08305>`_. Couples
   stellar ionizing spectra to Cloudy calculations of nebular radiation.

.. [Madau1995] Madau, P. (1995), *ApJ*, 441, 18. `Radiative Transfer in a
   Clumpy Universe: The Colors of High-Redshift Galaxies
   <https://doi.org/10.1086/175332>`_. The mean intervening-hydrogen
   absorption prescription used here.

Dust attenuation and infrared emission
---------------------------------------

.. [CharlotFall2000] Charlot, S., & Fall, S. M. (2000), *ApJ*, 539, 718.
   `A Simple Model for the Absorption of Starlight by Dust in Galaxies
   <https://arxiv.org/abs/astro-ph/0003128>`_. The physical motivation for
   separating birth-cloud and diffuse attenuation.

.. [Calzetti2000] Calzetti, D., Armus, L., Bohlin, R. C., et al. (2000),
   *ApJ*, 533, 682. `The Dust Content and Opacity of Actively Star-Forming
   Galaxies <https://arxiv.org/abs/astro-ph/9911459>`_. The empirical
   starburst attenuation law.

.. [KriekConroy2013] Kriek, M., & Conroy, C. (2013), *ApJL*, 775, L16.
   `The Dust Attenuation Law in Distant Galaxies: Evidence for Variation with
   Spectral Type <https://arxiv.org/abs/1308.1099>`_. Motivation for variable
   slope and its relation to the UV bump.

.. [Reddy2015] Reddy, N. A., Kriek, M., Shapley, A. E., et al. (2015), *ApJ*,
   806, 259. `The MOSDEF Survey: Measurements of Balmer Decrements and the
   Dust Attenuation Curve at Redshifts z ~ 1.4–2.6
   <https://arxiv.org/abs/1504.02782>`_. The empirical Reddy attenuation law.

.. [DraineLi2007] Draine, B. T., & Li, A. (2007), *ApJ*, 657, 810.
   `Infrared Emission from Interstellar Dust. IV. The Silicate-Graphite-PAH
   Model in the Post-Spitzer Era <https://arxiv.org/abs/astro-ph/0608003>`_.
   Grain populations, stochastic heating and the radiation-field mixture
   underlying the dust templates.

AGN continuum, torus and lines
-------------------------------

.. [ShakuraSunyaev1973] Shakura, N. I., & Sunyaev, R. A. (1973), *A&A*, 24,
   337. `Black Holes in Binary Systems. Observational Appearance
   <https://articles.adsabs.harvard.edu/pdf/1973A%26A....24..337S>`_. Classical
   thin-disk theory; physical background, not the numerical AGNDisk model.

.. [Temple2021] Temple, M. J., Hewett, P. C., & Banerji, M. (2021), *MNRAS*,
   508, 737. `Modelling Type 1 Quasar Colours in the Era of Rubin and Euclid
   <https://arxiv.org/abs/2109.04472>`_. Empirical quasar SED model motivating
   the continuum template. The library does not implement all its components.

.. [Wang2025] Wang, B., de Graaff, A., Davies, R. L., et al. (2025), *ApJ*,
   984, 121. `RUBIES: JWST/NIRSpec Confirmation of an Infrared-luminous,
   Broad-line Little Red Dot with an Ionized Outflow
   <https://arxiv.org/abs/2403.02304>`_. The joint galaxy/AGN Prospector
   implementation associated with the disk treatment. This preprint first
   appeared in 2024; the linked published version is from 2025.

.. [Nenkova2008a] Nenkova, M., Sirocky, M. M., Ivezić, Ž., & Elitzur, M.
   (2008), *ApJ*, 685, 147. `AGN Dusty Tori. I: Handling of Clumpy Media
   <https://arxiv.org/abs/0806.0511>`_. How illuminated clouds produce a
   distribution of dust temperatures.

.. [Nenkova2008b] Nenkova, M., Sirocky, M. M., Nikutta, R., Ivezić, Ž., &
   Elitzur, M. (2008), *ApJ*, 685, 160. `AGN Dusty Tori. II: Observational
   Implications of Clumpiness <https://arxiv.org/abs/0806.0512>`_. Torus SEDs
   and silicate features; the library exposes only a restricted template family.

.. [Richardson2014] Richardson, C. T., Allen, J. T., Baldwin, J. A., Hewett,
   P. C., & Ferland, G. J. (2014), *MNRAS*, 437, 2376. `Interpreting the
   Ionization Sequence in AGN Emission-Line Spectra
   <https://doi.org/10.1093/mnras/stt2056>`_. Narrow-line photoionization
   models; AGNLines adopts one fixed set of ratios, ``a42``.
