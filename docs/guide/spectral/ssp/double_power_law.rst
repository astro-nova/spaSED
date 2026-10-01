Double power-law SFH
====================

A history that rises and falls as power laws of cosmic time, in the form used
by Bagpipes (`Carnall et al. 2018 <Carnall et al. (2018)_>`_).

Create
------

.. code-block:: python

   SSPStars(basis="ssp", sfh=DoublePowerLawSFH())

``DoublePowerLawSFH()`` takes no arguments; the options of the emitter are in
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
   * - ``dpl_tau``
     - roughly the time of the peak, Gyr after the Big Bang
     - 3
     - ``TopHat(mini=0.1, maxi=t_univ)``
     - ``0.5 * t_univ``
     - spatial
   * - ``dpl_alpha``
     - falling slope
     - 2
     - ``LogUniform(0.01, 1000)`` (`Carnall et al. 2019 <Carnall et al. (2019)_>`_)
     - 2
     - shared or spatial
   * - ``dpl_beta``
     - rising slope
     - 2
     - ``LogUniform(0.01, 1000)``
     - 2
     - shared or spatial

Physics
-------

With :math:`t` the time since the Big Bang,

.. math::

   \mathrm{SFR}(t) \propto \left[\left(\frac{t}{\tau}\right)^{\alpha}
       + \left(\frac{t}{\tau}\right)^{-\beta}\right]^{-1} ,

which rises as :math:`t^{\beta}` before :math:`\tau` and falls as
:math:`t^{-\alpha}` after it. The rising and falling slopes are independent,
so the history can describe both slow declines and rapid quenching. Unlike
:doc:`delayed_tau`, it is defined in cosmic time, so star formation starts at
the Big Bang rather than at a fitted ``tage``.

The slopes are often poorly constrained by broadband photometry; sharing them
across the galaxy, with spatial ``dpl_tau``, is a common choice.

References: `Carnall et al. (2018)`_; `Carnall et al. (2019)`_; `Behroozi et al. (2013)`_ for the form.

.. note::

   Figure to add: SFR(t) for a few slope combinations.
