Installing the package
======================

From the repository root, install the package in editable mode:

.. code-block:: bash

   pip install -e .

This installs everything a fit needs: ``numpy``, ``scipy``, ``astropy``,
``matplotlib``, ``astro-sedpy``, ``photutils``, ``tqdm`` and the JAX stack (``jax`` and
``blackjax``), at the newest versions available for your platform. For a GPU,
add the CUDA build of the same JAX version, for example
``pip install "jax[cuda12]==<installed version>"``.

Two packages are easy to get wrong:

* The filter library is ``astro-sedpy``, which is imported as ``sedpy``. The
  package called ``sedpy`` on PyPI is unrelated.
* TensorFlow is not needed to fit. The emulator networks are read from their
  pickle files without it or the speculator package, and the forward pass runs
  in JAX.

Optional extras add ``fsps`` (python-fsps, needed only to build new data
tables, see :doc:`data`), ``test`` (pytest and the ``dust_extinction``
cross-checks) and ``legacy`` (emcee, dynesty and h5py for Prospector's
original 1D fitting), for example ``pip install -e ".[fsps,test]"``.
``arviz`` is convenient for convergence statistics of the returned samples.

The conda environment
---------------------

``conda_install.sh`` creates a conda environment:

.. code-block:: bash

   bash conda_install.sh                           # newest versions, environment "spased"
   bash conda_install.sh --gpu cuda12              # the same, with CUDA JAX (Linux)
   bash conda_install.sh --fsps                    # also python-fsps and the FSPS source

``environment.yml`` is the default environment for ``conda env create``.
