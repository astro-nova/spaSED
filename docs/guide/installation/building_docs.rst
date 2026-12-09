Building this documentation
===========================

The documentation is a Sphinx project in ``docs/``. It needs only Sphinx and
its themes (``docs/requirements.txt``), not JAX:

.. code-block:: bash

   pip install -r docs/requirements.txt
   cd docs && make html

The theme is chosen with ``SPASED_DOCS_THEME``: ``book`` (the default) or
``rtd``.

The figures are checked in as SVGs, so the HTML build can use them directly.
To regenerate them from the checkout, run these commands from the project
root with Matplotlib and the relevant spaSED dependencies installed::

   python docs/figures/generate_spectral_figures.py
   python docs/figures/generate_pipeline_diagrams.py
