The data tables
===============

Exact FSPS stars (:doc:`/guide/spectral/ssp/index`) and the nebular emission
that goes with them are computed from precomputed tables. They live in a data
directory, ``$SPASED_DATA`` (``~/.spased`` if the variable is not set). Each
table ``<kind>/<name>.npz`` has a readable ``<name>.json`` next to it
recording how it was built (the FSPS version, isochrones and spectral
library, IMF, every FSPS parameter, and the bins and redshift for a bin
table), and ``index.json`` lists them all. Components find their table **by
these build parameters**, not by name, so a fit always uses tables built for
the physics it asks for.

A fit only reads the tables: the fitting machine does not need FSPS.

The prebuilt tables
-------------------

.. note::

   Planned, not yet available. The standard tables (the Chabrier/MIST SSP grid
   and its nebular tables) will be a separate download from Zenodo, fetched
   automatically: by ``conda_install.sh`` at the end of the installation, by
   a ``spased-data fetch`` command (for machines whose compute nodes have no
   internet access: fetch on a login node), and on first use when a component
   asks for a table the archive contains. ``SPASED_OFFLINE=1`` will disable
   the automatic download. Until then, build the tables as below.

Building other tables
---------------------

Other IMFs, isochrones, spectral libraries or SFH bins need tables built with
python-fsps, which needs ``$SPS_HOME`` pointing at the FSPS source. Build them
once, on any machine with FSPS (a CPU node is fine), then copy
``$SPASED_DATA`` to the fitting machine:

.. code-block:: bash

   export SPASED_DATA=/path/to/tables
   python scripts/build_spased_data.py ssp            # the SSP table (once per FSPS set-up)
   python scripts/build_spased_data.py nebular        # the nebular tables
   python scripts/build_spased_data.py bins --zred 1.2   # a bin table, only for basis="bins"
   python scripts/build_spased_data.py list           # what is there

The SSP table depends only on the FSPS set-up (isochrones, spectral library,
IMF, ...): not on the SFH, the redshift or the priors. Only ``basis="bins"``
needs a table per set of bins and redshift. Pass ``sps_kwargs={"imf_type":
...}`` to ``SSPStars`` (and ``resolve_nebular``) for another IMF.

If a component does not find its table and python-fsps is installed, the
table is built and registered on the spot; if it is not installed (say, on a
GPU node), the error message gives the command to run elsewhere.
``auto_build=False`` forbids building.

The small tables used by the other components (young stars, dust emission
templates, the AGN torus, and the nebular tables matching the emulator) ship
with the package in ``spased/spectral/data/``. Rebuilding them, for example
for another IMF, uses ``scripts/build_spectral_tables.py``
(:doc:`/technical/model/emission`).
