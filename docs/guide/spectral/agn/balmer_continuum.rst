Balmer continuum
================

The Balmer continuum of the broad-line region, blueward of the Balmer edge at
3646 Å.

Create
------

.. code-block:: python

   AGNBalmerContinuum(T_e=15000.0, tau_be=1.0, channel="agn_balmer", name="agn_balmer")

``T_e`` (K) is the electron temperature and ``tau_be`` the optical depth at
the edge. It needs ``agn_log_l5500`` from :doc:`disk_temple21`, and is seen
through the disk's screens.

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
   * - ``log_balmer_to_l5500``
     - log10 :math:`L_\nu` just blueward of the edge / disk :math:`L_\nu(5500)`
     - −0.5
     - illustrative ``TopHat(mini=-1.5, maxi=0.5)``
     - −0.5
     - shared

Physics
-------

.. math::

   L_\nu \propto B_\nu(T_e)\,\bigl[1 - e^{-\tau_{\rm BE}(\lambda/3646\,\text{Å})^3}\bigr],
   \qquad \lambda \leq 3646\,\text{Å},

and zero redward of the edge: free–bound emission of partially optically thick
gas (`Grandi 1982 <Grandi (1982)_>`_). Together with the blended high-order Balmer lines and Fe II
it forms the "small blue bump" of quasar spectra.

References: `Grandi (1982)`_; `Dietrich et al. (2002)`_.
