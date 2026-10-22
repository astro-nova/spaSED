Checking the installation
=========================

A quick check that the tables are found and the spectral model works is to
build one and print its description:

.. code-block:: python

   from spased.spectral import (ModelComponents, SSPStars, DelayedTauSFH,
                                NebularLines, NebularContinuum, DustAttenuation)
   from spased.spectral.builders.fsps import resolve_nebular

   neb = resolve_nebular()
   sm = ModelComponents([SSPStars(basis="ssp", sfh=DelayedTauSFH()),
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

The suite covers the samplers still under development (replica exchange,
non-reversible simulated tempering and the slice update); the JAX tests are
skipped if JAX is missing. :doc:`/technical/design/validation` lists what the
retired tests of the spectral and scene model checked.
