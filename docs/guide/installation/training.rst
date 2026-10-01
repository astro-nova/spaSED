Training new emulator networks
==============================

Training needs the speculator package, which depends on TensorFlow 2.13.
That version requires ``numpy`` <= 1.24.3, which in turn fixes the JAX stack.
The ``speculator`` extra installs a tested combination on Python 3.10:
TensorFlow 2.13.1, TensorFlow Probability 0.21.0, ``numpy`` 1.24.3, ``jax``
0.4.30 and ``blackjax`` 1.2.5. Fits run the same in this environment, only
with older libraries.

.. code-block:: bash

   bash conda_install.sh --speculator --gpu cuda12   # environment "spased-speculator"

With ``--speculator`` the script installs the speculator package from
``$SPECULATOR_DIR`` (by default ``~/software/speculator``).

A network trained on other spectra is used through the options of
:py:class:`~spased.spectral.SpeculatorContinuum` described in
:doc:`/technical/model/stellar_emulator` (custom inputs, output units and
fixed inputs).
