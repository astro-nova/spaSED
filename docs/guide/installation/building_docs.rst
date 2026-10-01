Building this documentation
===========================

The documentation is a Sphinx project in ``docs/``. It needs only Sphinx and
its themes (``docs/requirements.txt``), not JAX:

.. code-block:: bash

   pip install -r docs/requirements.txt
   cd docs && make html

The theme is chosen with ``SPASED_DOCS_THEME``: ``book`` (the default) or
``rtd``.

The quickstart notebook is rendered from its stored outputs; the
documentation build does not execute it.
