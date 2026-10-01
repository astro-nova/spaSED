Building this documentation
===========================

The documentation is a Sphinx project in ``docs/``. It needs only Sphinx and
the Read the Docs theme (``docs/requirements.txt``), not JAX:

.. code-block:: bash

   pip install -r docs/requirements.txt
   cd docs && make html

The quickstart notebook is rendered from its stored outputs; the
documentation build does not execute it.
