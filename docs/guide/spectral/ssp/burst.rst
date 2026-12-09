Burst (single stellar population)
=================================

All the stellar mass formed in one instantaneous burst ``burst_logage`` ago.

Create
------

.. code-block:: python

   SSPStars(basis="ssp", sfh=BurstSFH())

``BurstSFH()`` takes no arguments; the options of the emitter are in
:doc:`index`.

Parameters
----------

.. list-table::
   :header-rows: 1
   :widths: 15 25 10 20 15 15

   * - Parameter
     - Meaning
     - Default
     - Suggested prior
     - Suggested start
     - Usually
   * - ``burst_logage``
     - age of the burst, log10 yr
     - 8
     - ``TopHat(mini=6, maxi=log10(t_univ_yr))``
     - 9
     - spatial

Physics
-------

A single stellar population: the spectrum of stars of one age and one
metallicity. The spectrum at an age between two SSP ages of the table is the
linear-in-log-age mixture of the two, as FSPS interpolates, so it changes
smoothly with ``burst_logage``.

A burst younger than 20 Myr powers nebular emission: the SFR in the
0–10 and 10–20 Myr windows is the burst mass divided by the window length when
the burst falls inside it, and zero otherwise.

A single age is rarely a good description of a galaxy region, but it is
useful for star clusters, for tests, and as one component of a more complex
model.
