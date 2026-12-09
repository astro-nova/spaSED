Custom screens and channel mapping
==================================

Screens can be added or replaced, and each channel's screens chosen, so the
same stage can describe, for example, a separate dust screen for the nucleus.

Create
------

.. code-block:: python

   from spased.spectral import Screen, Parameter

   dust = DustAttenuation(
       "kc13",
       screens={"nuclear": Screen("tau_nuclear", "power_law", -0.8,
                                  params=(Parameter("tau_nuclear", 0.3),))},
       channel_screens={"agn": ("nuclear",)},
       energy_balance=["stellar_young", "stellar_old", "neb_young", "neb_old"])

``Screen(tau, curve="power_law", index=None, params=(), shape={},
f_unobscured=None)`` takes a parameter name or a function ``f(p, xp)`` for
:math:`\tau_V`, a curve name, the curve's ``index`` and other ``shape``
parameters (each a parameter name, a constant or a function), and
``params``, declarations of new parameters with their defaults. A new
parameter declared here behaves like any other.

``channel_screens`` maps a channel to a tuple of screens and is merged with
the defaults (:doc:`screens`); an empty tuple leaves a channel unattenuated.
For example, to send custom AGN broad lines through the disk's screens:

.. code-block:: python

   DustAttenuation("kc13", channel_screens={"agn_broad": ("diffuse", "agn")})

and to attenuate the AGN narrow lines by the host:

.. code-block:: python

   DustAttenuation("kc13", channel_screens={"agn_lines": ("diffuse",)})

Energy accounting
-----------------

``energy_balance`` lists the channels whose absorbed light counts in
``L_absorbed``; the example above keeps the absorbed AGN light out of the host
dust emission. Without it, all attenuated channels count, including the AGN.
``screen_buckets`` assigns each screen to one of the birth-cloud, AGN and
diffuse parts of the absorbed luminosity (an unassigned custom screen counts
as diffuse, with a warning), and ``bucket_order`` is the order in which light
passes the screens when that split is computed: birth cloud, then AGN, then
diffuse. Choose this accounting deliberately: absorbed light left out here
does not reappear in the dust emission.
