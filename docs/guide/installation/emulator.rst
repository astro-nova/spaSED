The emulator networks
=====================

The stock emulator networks (:doc:`/guide/spectral/emulator/index`) come
with the `speculator <https://github.com/justinalsing/speculator>`_
repository, which is cloned separately, for example to
``~/software/speculator``:

.. code-block:: bash

   git clone https://github.com/justinalsing/speculator.git ~/software/speculator

The networks are in its ``trained_models/prospector_alpha/``. They are read
from their pickle files, so the speculator package itself does not need to be
installed to fit. That directory has three sub-directories, ``100_400/``,
``400_1100/`` and ``1100_30000/`` (the UV, optical and infrared networks),
each holding a ``model.pkl`` file. The path you pass to
:py:class:`~spased.spectral.SpeculatorContinuum` is the parent directory,
``prospector_alpha``.
