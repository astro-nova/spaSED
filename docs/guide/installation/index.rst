Installation
============

spaSED is installed from the root of its repository and imported as
``spased``. Originally developed from Prospector (whose package is
``prospect``), spaSED is a standalone package and does not require a
Prospector installation. Both can be installed side by side. The 2D model
and its sampler are written in JAX and run best on a GPU.

What you need depends on how the stars are modelled:

.. list-table::
   :header-rows: 1
   :widths: 34 33 33

   * - You want to...
     - Install
     - Extra data
   * - Fit with **exact FSPS stars** in the standard set-up (Chabrier IMF,
       MIST isochrones); this is what the :doc:`/guide/quickstart` uses
     - ``pip install -e .`` (:doc:`base`)
     - the prebuilt data tables (:doc:`data`)
   * - Fit with **exact FSPS stars** with another IMF, other isochrones or
       other age bins
     - ``pip install -e ".[fsps]"`` on a machine with ``$SPS_HOME``
     - tables built once with python-fsps (:doc:`data`), then copied to the
       fitting machine
   * - Fit with the **emulator** (fastest; Prospector-α physics only)
     - ``pip install -e .`` (:doc:`base`)
     - the trained networks from the speculator repository
       (:doc:`emulator`); no TensorFlow
   * - **Train new emulator networks**
     - ``conda_install.sh --speculator`` (:doc:`training`)
     - —

.. toctree::
   :maxdepth: 1

   base
   data
   emulator
   training
   check
   building_docs
