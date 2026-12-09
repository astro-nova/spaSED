Delayed-τ SFH
=============

A parametric history that rises and then declines:
:math:`\mathrm{SFR} \propto t\,e^{-t/\tau}`, started ``tage`` ago. The model
of the :doc:`/guide/quickstart`.

Create
------

.. code-block:: python

   SSPStars(basis="ssp", sfh=DelayedTauSFH())

``DelayedTauSFH()`` takes no arguments. It needs the SSP table
(:doc:`/guide/installation/data`); the options of the emitter are in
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
     - ``TopHat(mini=0.1, maxi=t_univ)``, with ``t_univ`` the age of the universe at ``zred``
     - ``0.5 * t_univ``
     - spatial
   * - ``tau``
     - e-folding time, Gyr
     - 1
     - ``TopHat(mini=0.1, maxi=10)``
     - 1
     - spatial

``t_univ = age_of_universe_yr(zred) / 1e9`` (from ``spased.utils.cosmology``).

Physics
-------

With :math:`t` the time since star formation began,
:math:`\mathrm{SFR}(t) \propto (t/\tau)\,e^{-t/\tau}`: the SFR rises for a time
:math:`\tau` and then declines. One family therefore covers rising histories
(:math:`\tau \gg` ``tage``), histories that peaked in the past, and
quenched-looking ones (:math:`\tau \ll` ``tage``). The mass formed at each age
is spread over the neighbouring SSP ages as FSPS does for tabular histories.

When :math:`\tau` is much longer than ``tage``, the SFR rises almost linearly
over the whole history, and ``tage`` and ``tau`` become degenerate: many
combinations give the same spectrum. The best fit then lies on a flat ridge,
and optimisations from different starts stop at different points of it; the
multi-start search merges them (:doc:`/guide/fitting/map`).

Prefer this history to :doc:`exponential` and :doc:`constant` when ``tage``
is fitted: those switch on at full strength ``tage`` ago, so their spectrum
changes with ``tage`` only in steps between SSP ages, and the gradient that
the optimiser and the sampler use is zero in between. The delayed-τ SFR starts
at zero, so its spectrum changes smoothly with ``tage``.

References: `Carnall et al. (2019)`_ on what parametric histories can
and cannot measure; `Leja et al. (2019)`_ on their biases relative to
non-parametric ones.

.. note::

   Figure to add: SFR(t) for :math:`\tau` = 0.3, 1, 3 and 10 Gyr at fixed
   ``tage``.
