Installation
============

Prospector 2D is built on top of Prospector. The repository bundles a
compatible Prospector fork and a compatible `speculator
<https://github.com/justinalsing/speculator>`_ build, so cloning the
repo gets you a working stack.

Requirements
------------

**Core** (required):

* Python ≥ 3.9
* ``numpy``
* ``scipy``
* ``astro-sedpy``  — filter I/O (imported as ``sedpy``)
* ``scikit-image`` — Sersic initialization
* ``astropy``      — cosmology (WMAP9 is the reference)
* ``speculator``   — bundled in ``speculator/``; provides the trained
  neural SED emulator

**JAX back-end** (required for NUTS sampling on larger grids):

* ``jax``, ``jaxlib``
* ``blackjax`` ≥ 1.0

**Samplers** (optional, pick what you need):

* ``emcee`` — affine-invariant ensemble sampling
* ``dynesty`` — nested sampling
* ``tqdm`` — progress bar for NUTS

**Speculator models:**

The trained emulator weights are not bundled. You need
``trained_models/prospector_alpha/`` with three sub-directories
(``100_400/``, ``400_1100/``, ``1100_30000/``), each containing a
``model.pkl`` file. The path you pass as ``model_dir=...`` should point
at the parent of those three directories.

Setting Up with Conda
---------------------

The quickest path is the bundled environment file:

.. code-block:: bash

   cd prospector2D
   conda env create -f environment.yml
   conda activate prospector2d

or equivalently the bundled install script:

.. code-block:: bash

   cd prospector2D
   bash conda_install.sh

Editable Install
----------------

Prospector 2D lives in ``prospector2D/prospect/`` (intentionally
shadowing the ``prospect`` package name for drop-in compatibility).
Install it in editable mode so changes to the algorithm take effect
without reinstallation:

.. code-block:: bash

   # from the repository root
   pip install -e "./prospector2D[jax]"

TensorFlow is not required for inference. Install the ``training`` extra only
when training speculator models: ``pip install -e "./prospector2D[training]"``.

Testing the Install
-------------------

A minimal smoke test: load the package, create a tiny scene, and
confirm that the forward model runs end-to-end.

.. code-block:: python

   from prospect.models import SceneModel, PixelGrid
   from prospect.models import priors
   from prospect.sources import SpeculatorBasis

   grid = PixelGrid(n_x=4, n_y=4, pixel_scale=0.1)
   shared = {"zred": {"N": 1, "isfree": False, "init": 0.0}}
   spatial = {
       "logmass": {"N": 1, "isfree": True, "init": 8.0,
                   "prior": priors.Uniform(mini=5.0, maxi=12.0)},
   }
   model = SceneModel(shared, spatial, grid)
   sps = SpeculatorBasis(model_dir="/path/to/trained_models/prospector_alpha")

Running the unit tests:

.. code-block:: bash

   cd prospector2D && python -m pytest tests/

Tests do not require JAX; the JAX-specific tests are skipped if
``jax`` is not importable.
