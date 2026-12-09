Linking components
==================

Components are linked by named *quantities*: the stellar component, for
example, provides ``sfr_young`` (the mean SFR in the last 0–10 and 10–20 Myr)
and ``logzsol``, which the nebular lines require; the dust stage provides
``L_absorbed``, which the dust emission requires. The model resolves every
link when it is built and raises an error naming the component and the
missing quantity if something cannot be found.
:doc:`/technical/model/spectral_model` lists all the quantities.

Three tools change how components share parameters and quantities.

Tying one parameter to another
------------------------------

``param_ties`` makes a parameter follow another one instead of being set:

.. code-block:: python

   sm = ModelComponents([...], param_ties={"gas_logz": "logzsol"})                        # equal, per pixel
   sm = ModelComponents([...], param_ties={"gas_logz": lambda p, xp: p["logzsol"] - 0.2})  # any function

A tied parameter stops being a parameter of the model. It disappears from the
parameter configuration, ``describe()`` lists it under "Tied parameters",
every component that reads it sees the tied value, and trying to set it raises
an error. A function tie receives the per-pixel parameters in ``p`` and must
use ``xp`` (numpy or jax.numpy) for any array operation, so that it works in
both. Prospector's ``depends_on`` mechanism is not supported by the scene
model, which refuses it, because its compiled forward model would ignore it.

Untying a quantity
------------------

The nebular emission normally follows the stellar component's SFH. To fit the
nebular SFR separately, for example with narrow-band Hα imaging, make it a
parameter of its own:

.. code-block:: python

   from spased.spectral import param_quantity

   sm = ModelComponents([SSPStars(basis="ssp", sfh=DelayedTauSFH()),
                       NebularLines(), NebularContinuum(), DustAttenuation("kc13"),
                       param_quantity("sfr_young", "log_sfr_young", log=True)],
                      ties={"sfr_young": "from:log_sfr_young"},
                      param_ties={"gas_logz": "logzsol"})

``log_sfr_young`` (log10 M☉/yr) is then an ordinary parameter that can be
spatial and free. A tie can also be scoped to one consumer, for example
``ties={"nebular_lines.logzsol": "param:logzsol_neb"}`` gives the nebular lines
their own stellar-metallicity parameter while the stars keep ``logzsol``.
The stars keep their own SFH (including the split at 10 Myr for birth-cloud
dust), so untying the nebular SFR affects the nebular emission only. If two components provide
the same quantity, ``ties`` also chooses which one is used.

Two copies of a component
-------------------------

Parameters are shared by name, so two copies of the same component read the
same parameters. ``rename_params`` gives one of them its own:

.. code-block:: python

   warm = ModifiedBlackbody(channel="warm_dust", name="warm_dust").rename_params(
       {"dust_temp": "warm_temp", "dust_beta": "warm_beta"})
   cold = ModifiedBlackbody(channel="cold_dust", name="cold_dust")

Renaming onto an existing name ties the two again, deliberately. Renaming a
component (``name=``) or a channel (``channel=``) does not rename its
parameters; a renamed channel may need its own dust-screen mapping
(:doc:`dust_attenuation/custom_screens`).
