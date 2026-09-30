Installation
============

spaSED is installed from the root of its repository, as a package that is
still imported as ``prospect`` (it is a fork of Prospector and keeps its
name). The 2D model and its sampler are written in JAX.

Installing the package
----------------------

From the repository root, install the package in editable mode together with
the JAX extra:

.. code-block:: bash

   pip install -e ".[jax]"

This installs the core dependencies (``numpy``, ``scipy``, ``astropy``,
``matplotlib``, ``scikit-image`` and ``astro-sedpy``) and the JAX stack
(``jax`` >= 0.4.30 and ``blackjax`` >= 1.2). For a GPU, install JAX first
following its own instructions for your accelerator, and then the package.

Two packages are easy to get wrong:

* The filter library is ``astro-sedpy``, which is imported as ``sedpy``. The
  package called ``sedpy`` on PyPI is unrelated.
* TensorFlow is not needed. The emulator networks are read from their pickle
  files without it, and the forward pass runs in JAX. TensorFlow is only needed
  to train new networks, through the ``training`` extra
  (``pip install -e ".[training]"``).

Alternatively, ``environment.yml`` and ``conda_install.sh`` set up a conda
environment. The script also installs the speculator package, for training,
from ``$SPECULATOR_DIR`` (by default ``~/software/speculator``) if it is
there.

The emulator networks and data tables
-------------------------------------

The stock emulator networks come with the `speculator
<https://github.com/justinalsing/speculator>`_ repository, which is cloned
separately, for example to ``~/software/speculator``:

.. code-block:: bash

   git clone https://github.com/justinalsing/speculator.git ~/software/speculator

The networks are in its ``trained_models/prospector_alpha/``. They are read
from their pickle files, so the speculator package itself does not need to be
installed to fit. That directory has three
sub-directories, ``100_400/``, ``400_1100/`` and ``1100_30000/`` (the UV,
optical and infrared networks), each holding a ``model.pkl`` file. The path you
pass to :py:class:`~prospect.spectral.SpeculatorContinuum` is the parent
directory, ``prospector_alpha``.

The other spectral components use small data tables that ship with the
package in ``prospect/spectral/data/`` (nebular emission, young stars, dust
emission templates and the AGN torus), so they need nothing else. Rebuilding
those tables, for example for another IMF or isochrone set, needs python-fsps
and ``$SPS_HOME``, through ``scripts/build_spectral_tables.py``
(see :doc:`/review/emission`).

Optional dependencies
---------------------

* ``python-fsps`` is needed for the stellar age ranges and the FSPS
  comparison of
  :py:meth:`~prospect.models.jax_scene_model.JaxSceneModel.component_sed`,
  and for rebuilding the data tables.
* ``tqdm`` gives a progress bar during sampling.
* ``arviz`` is convenient for convergence statistics of the returned samples
  (see :doc:`results`).

Checking the installation
-------------------------

The test suite runs from the repository root:

.. code-block:: bash

   python -m pytest tests/

``tests/test_spectral_model.py`` covers the spectral model and its use in the
scene model and needs neither FSPS nor the emulator. The JAX tests are skipped
if JAX is missing, ``tests/test_spectral_fsps.py`` compares the spectral
modules with python-fsps and is skipped without it (set
``SPECULATOR_MODEL_DIR`` to include the emulator checks), and the original
Prospector tests need ``$SPS_HOME``. :doc:`/review/validation` describes what
the tests check.

A quick check that the emulator loads and the spectral model works is to build
one and print its description:

.. code-block:: python

   import os
   from prospect.spectral import SpectralModel, SpeculatorContinuum, NebularLines, DustAttenuation

   MODEL_DIR = os.path.expanduser("~/software/speculator/trained_models/prospector_alpha")
   sm = SpectralModel([SpeculatorContinuum(MODEL_DIR, intrinsic=True),
                       NebularLines(), DustAttenuation("kc13")])
   print(sm.describe())

Building this documentation
---------------------------

The documentation is a Sphinx project in ``docs/``. It needs only Sphinx and
the Read the Docs theme (``docs/requirements.txt``), not JAX:

.. code-block:: bash

   pip install -r docs/requirements.txt
   cd docs && make html
