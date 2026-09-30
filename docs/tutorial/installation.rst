Installation
============

spaSED is installed from the root of its repository and imported as
``spased``. It is a fork of Prospector (whose package is ``prospect``), so
both can be installed side by side. The 2D model and its sampler are written
in JAX.

Installing the package
----------------------

From the repository root, install the package in editable mode:

.. code-block:: bash

   pip install -e .

This installs everything a fit needs: ``numpy``, ``scipy``, ``astropy``,
``matplotlib``, ``astro-sedpy``, ``tqdm`` and the JAX stack (``jax`` and
``blackjax``), at the newest versions available for your platform. For a GPU,
add the CUDA build of the same JAX version, for example
``pip install "jax[cuda12]==<installed version>"``.

Two packages are easy to get wrong:

* The filter library is ``astro-sedpy``, which is imported as ``sedpy``. The
  package called ``sedpy`` on PyPI is unrelated.
* TensorFlow is not needed to fit. The emulator networks are read from their
  pickle files without it or the speculator package, and the forward pass runs
  in JAX.

Optional extras add ``fsps`` (python-fsps, see below), ``test`` (pytest and
the ``dust_extinction`` cross-checks) and ``legacy`` (emcee, dynesty and h5py
for Prospector's original 1D fitting), for example
``pip install -e ".[fsps,test]"``.

Training new emulator networks
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Training needs the speculator package, which depends on TensorFlow 2.13.
That version requires ``numpy`` <= 1.24.3, which in turn fixes the JAX stack.
The ``speculator`` extra installs a tested combination on Python 3.10:
TensorFlow 2.13.1, TensorFlow Probability 0.21.0, ``numpy`` 1.24.3, ``jax``
0.4.30 and ``blackjax`` 1.2.5. Fits run the same in this environment, only
with older libraries.

The conda environment
~~~~~~~~~~~~~~~~~~~~~

``conda_install.sh`` creates a conda environment with either set of versions:

.. code-block:: bash

   bash conda_install.sh                           # newest versions, environment "spased"
   bash conda_install.sh --gpu cuda12              # the same, with CUDA JAX (Linux)
   bash conda_install.sh --speculator --gpu cuda12 # training set, "spased-speculator"
   bash conda_install.sh --fsps                    # also python-fsps and the FSPS source

With ``--speculator`` it installs the speculator package from
``$SPECULATOR_DIR`` (by default ``~/software/speculator``). ``environment.yml``
is the default environment for ``conda env create``.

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
pass to :py:class:`~spased.spectral.SpeculatorContinuum` is the parent
directory, ``prospector_alpha``.

The other spectral components use small data tables that ship with the
package in ``spased/spectral/data/`` (nebular emission, young stars, dust
emission templates and the AGN torus), so they need nothing else. Rebuilding
those tables, for example for another IMF or isochrone set, needs python-fsps
and ``$SPS_HOME``, through ``scripts/build_spectral_tables.py``
(see :doc:`/review/emission`).

Optional dependencies
---------------------

* ``python-fsps`` (the ``fsps`` extra, with ``$SPS_HOME`` pointing at the
  FSPS source) is needed for the stellar age ranges and the FSPS comparison of
  :py:meth:`~spased.models.jax_scene_model.JaxSceneModel.component_sed`,
  for the ``SSPStars`` tables and for rebuilding the data tables.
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
   from spased.spectral import SpectralModel, SpeculatorContinuum, NebularLines, DustAttenuation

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
