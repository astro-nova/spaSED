Constant SFH
============

A constant star formation rate since ``tage`` ago.

Create
------

.. code-block:: python

   SSPStars(basis="ssp", sfh=ConstantSFH())

``ConstantSFH()`` takes no arguments; the options of the emitter are in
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
   * - ``tage``
     - time since star formation began, Gyr
     - 5
     - ``TopHat(mini=0.1, maxi=t_univ)``
     - ``0.5 * t_univ``
     - fixed, or spatial with care (below)

Physics
-------

The simplest history: the stellar mass is spread uniformly over the last
``tage``. It is a useful reference for young, star-forming regions.

As with :doc:`exponential`, the SFR switches on at full strength, so the
spectrum changes with ``tage`` only in steps between SSP ages and the
gradient is zero in between. Fix ``tage``, or use :doc:`delayed_tau` with a
long :math:`\tau` for a nearly constant SFR whose start is smooth.
