Log-normal SFH
==============

A history that is log-normal in cosmic time (`Gladders et al. 2013 <Gladders et al. (2013)_>`_; Diemer et
al. 2017).

Create
------

.. code-block:: python

   SSPStars(basis="ssp", sfh=LogNormalSFH())

``LogNormalSFH()`` takes no arguments; the options of the emitter are in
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
   * - ``lognorm_t0``
     - centre, ln of Gyr after the Big Bang
     - 1.5
     - ``TopHat(mini=-2.3, maxi=ln(t_univ))``, i.e. 0.1 Gyr to the age of the universe
     - ``ln(0.5 * t_univ)``
     - spatial
   * - ``lognorm_tau``
     - width, in ln t
     - 0.5
     - illustrative ``TopHat(mini=0.1, maxi=2)``
     - 0.5
     - shared or spatial

Physics
-------

With :math:`t` the time since the Big Bang in Gyr,

.. math::

   \mathrm{SFR}(t) \propto \frac{1}{t}\,
       \exp\!\left[-\frac{(\ln t - T_0)^2}{2\tau^2}\right] .

`Gladders et al. (2013)`_ showed that the cosmic star formation history and the
histories of individual galaxies are well described by this form, and
`Diemer et al. (2017)`_ found it a good fit to galaxies in simulations. The
history peaks at :math:`e^{T_0 - \tau^2}` Gyr and is asymmetric in linear time,
with a faster rise than decline.

References: `Gladders et al. (2013)`_; `Diemer et al. (2017)`_; `Carnall et al. (2019)`_.

.. note::

   Figure to add: SFR(t) for a few values of ``lognorm_t0`` and
   ``lognorm_tau``.
