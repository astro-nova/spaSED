Checking the installation
=========================

A quick check that the tables are found and the spectral model works is to
build one and print its description:

.. code-block:: python

   from spased.spectral import (SpectralModel, SSPStars, DelayedTauSFH,
                                NebularLines, NebularContinuum, DustAttenuation)
   from spased.spectral.builders.fsps import resolve_nebular

   neb = resolve_nebular()
   sm = SpectralModel([SSPStars(basis="ssp", sfh=DelayedTauSFH()),
                       NebularLines(table=neb["lines"]), NebularContinuum(table=neb["cont"]),
                       DustAttenuation("calzetti")])
   print(sm.describe())

For the emulator, replace the stellar component by
``SpeculatorContinuum(MODEL_DIR, intrinsic=True)`` and drop
``NebularContinuum`` (the emulator includes it).

The test suite
--------------

The test suite runs from the repository root:

.. code-block:: bash

   python -m pytest tests/

``tests/test_spectral_model.py`` covers the spectral model and its use in the
scene model and needs neither FSPS nor the emulator, and neither do
``test_ssp.py``, ``test_attenuation.py``, ``test_dust_emission.py``,
``test_agn_modules.py`` and ``test_spectral_infra.py`` (they build synthetic
tables in a temporary ``$SPASED_DATA``). The JAX tests are skipped if JAX is
missing; ``tests/test_spectral_fsps.py`` and ``test_ssp_fsps.py`` compare the
spectral modules with python-fsps and are skipped without it (set
``SPECULATOR_MODEL_DIR`` to include the emulator checks); and the original
Prospector tests need ``$SPS_HOME``. :doc:`/technical/design/validation`
describes what the tests check.
