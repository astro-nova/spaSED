Other conventions: Charlot & Fall, Bagpipes
===========================================

Two derived components replace ``dust2`` and the birth-cloud parameter by
those of other codes.

Create
------

.. code-block:: python

   from spased.spectral import cf00_dust_derived, bagpipes_dust_derived

   sm = SpectralModel([..., DustAttenuation("power_law", birth="dust1"),
                       cf00_dust_derived()])                  # tau_V_total, mu
   sm = SpectralModel([..., DustAttenuation("calzetti"),
                       bagpipes_dust_derived(type="Calzetti")])   # Av, eta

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
   * - ``tau_V_total``
     - total :math:`\tau_V` seen by young stars (``cf00_dust_derived``)
     - 1
     - ``T(0, 4)``
     - 0.5
     - spatial
   * - ``mu``
     - fraction of it in the diffuse ISM
     - 0.6
     - ``T(0.1, 1)``
     - 0.3
     - shared
   * - ``Av``
     - diffuse attenuation, mag (``bagpipes_dust_derived``)
     - 1
     - ``T(0, 4)``
     - 0.3
     - spatial
   * - ``eta``
     - total / diffuse attenuation of young stars
     - 1
     - ``T(1, 3)`` (:math:`\eta \geq 1`)
     - 2
     - shared

``bagpipes_dust_derived`` also maps Bagpipes' ``n`` (the CF00 slope),
``delta`` and ``B`` (the Salim slope and bump) for ``type="CF00"`` and
``"Salim"``.

Physics
-------

``cf00_dust_derived`` sets ``dust2 = mu * tau_V_total`` and
``dust1 = (1 - mu) * tau_V_total`` (use it with ``birth="dust1"``), the
parameterisation of Charlot & Fall (2000) and of MAGPHYS (da Cunha et al.
2008).

``bagpipes_dust_derived`` sets ``dust2 = Av / 1.0857`` and
``dust_ratio = eta - 1``, so that young stars see ``eta`` times the diffuse
attenuation in total. This matches Bagpipes exactly only if the birth-cloud
screen uses the same curve as the diffuse one; by default it is a power law
(:doc:`birth_cloud`).

References: Charlot & Fall (2000, ApJ 539, 718); da Cunha, Charlot & Elbaz
(2008, MNRAS 388, 1595); Carnall et al. (2018, MNRAS 480, 4379).
