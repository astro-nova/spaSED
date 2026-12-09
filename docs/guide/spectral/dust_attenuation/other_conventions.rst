Other conventions: Charlot & Fall, Bagpipes
===========================================

Two derived components replace ``dust2`` and the birth-cloud parameter by
those of other codes.

Create
------

.. code-block:: python

   from spased.spectral import cf00_dust_derived, bagpipes_dust_derived

   sm = ModelComponents([..., DustAttenuation("power_law", birth="dust1"),
                       cf00_dust_derived()])                  # tau_V_total, mu
   from spased.spectral import Screen, Parameter

   same_curve = Screen(lambda p, xp: p["dust_ratio"] * p["dust2"], "calzetti",
                       params=(Parameter("dust_ratio", 1.0),))
   sm = ModelComponents([..., DustAttenuation("calzetti", screens={"birth": same_curve}),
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
     - ``TopHat(mini=0, maxi=4)``
     - 0.5
     - spatial
   * - ``mu``
     - fraction of it in the diffuse ISM
     - 0.6
     - ``TopHat(mini=0.1, maxi=1)``
     - 0.3
     - shared
   * - ``Av``
     - diffuse attenuation, mag (``bagpipes_dust_derived``)
     - 1
     - ``TopHat(mini=0, maxi=4)``
     - 0.3
     - spatial
   * - ``eta``
     - total / diffuse attenuation of young stars
     - 1
     - ``TopHat(mini=1, maxi=3)`` (:math:`\eta \geq 1`)
     - 2
     - shared

``bagpipes_dust_derived`` also maps Bagpipes' ``n`` (the CF00 slope),
``delta`` and ``B`` (the Salim slope and bump) for ``type="CF00"`` and
``"Salim"``.

Physics
-------

``cf00_dust_derived`` sets ``dust2 = mu * tau_V_total`` and
``dust1 = (1 - mu) * tau_V_total`` (use it with ``birth="dust1"``), the
parameterisation of `Charlot & Fall (2000)`_ and of MAGPHYS (`da Cunha et al. 2008 <da Cunha et al. (2008)_>`_).

``bagpipes_dust_derived`` sets ``dust2 = Av / 1.0857`` and
``dust_ratio = eta - 1``, so that young stars see ``eta`` times the diffuse
attenuation in total. This matches Bagpipes only if the birth-cloud screen
uses the same curve as the diffuse one, as in the example above; the default
birth-cloud screen is a power law (:doc:`birth_cloud`).

References: `Charlot & Fall (2000)`_; `da Cunha et al. (2008)`_; `Carnall et al. (2018)`_.
