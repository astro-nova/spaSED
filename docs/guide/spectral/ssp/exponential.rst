Exponential SFH
===============

A parametric history that declines exponentially:
:math:`\mathrm{SFR} \propto e^{-t/\tau}`, started ``tage`` ago (FSPS
``sfh=1`` without a burst or constant component).

Create
------

.. code-block:: python

   SSPStars(basis="ssp", sfh=ExponentialSFH())

``ExponentialSFH()`` takes no arguments; the options of the emitter are in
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
     - spatial, or fixed
   * - ``tau``
     - e-folding time, Gyr
     - 1
     - ``TopHat(mini=0.1, maxi=10)``
     - 1
     - spatial

Physics
-------

Star formation starts at full strength ``tage`` ago and declines with
e-folding time :math:`\tau`; a long :math:`\tau` approaches a constant SFR. The
classic "τ model" of SED fitting.

The SFR jumps from zero to its maximum at ``tage``, so the spectrum changes
with ``tage`` only when the start of star formation crosses from one SSP age
to the next, and is flat in between. The gradient with respect to ``tage`` is
then zero almost everywhere, which stalls the optimiser and the sampler. Fix
``tage`` (for example at the age of the universe) or use :doc:`delayed_tau`,
whose SFR starts at zero.

Exponentially declining histories cannot describe a rising SFR, which biases
the ages and masses of star-forming galaxies (`Carnall et al. 2019 <Carnall et al. (2019)_>`_; Leja et
al. 2019).

.. note::

   Figure to add: SFR(t) for a few values of :math:`\tau`.
