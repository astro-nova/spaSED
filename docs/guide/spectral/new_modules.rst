Adding new modules
==================

A new emission mechanism is a small class: it declares its parameters, the
channels it produces and the quantities it requires or provides, and computes
its output with array operations from ``xp``. The component then works in the
scene model and is differentiable.

An emitter
----------

.. code-block:: python

   import numpy as np
   from spased.spectral import Emitter, Parameter, ChannelInfo, Output, LN10

   class PowerLawXRB(Emitter):
       channels = {"xrb": ChannelInfo("continuum", attenuated=False)}

       def __init__(self):
           super().__init__(name="xrb")
           self.parameters = [Parameter("log_lxrb", -10.0, "log10 Lsun/Hz", "at 1 um")]
           self.requires = ["sfr_young"]    # arrives in q["sfr_young"]

       def setup(self, model):
           self._ln_shape = -0.5 * np.log(model.wave / 1e4)

       def __call__(self, p, q, ctx, xp):
           ln = p["log_lxrb"][:, None] * LN10 + self.const("_ln_shape", xp)[None, :]
           return Output(continuum={"xrb": ln})       # ln L_nu, (n_pix, n_wave)

The parts:

``channels``
   Each channel is a :py:class:`~spased.spectral.ChannelInfo`: ``"continuum"``
   or ``"lines"``, and whether dust is already applied. Line channels
   implement ``line_wavelengths(channel)`` and may declare a ``width``.
``parameters``
   :py:class:`~spased.spectral.Parameter` declarations, with defaults, units
   and a description; ``default=None`` means required.
   ``coordinate="log"`` asks samplers to move in the logarithm of a positive
   scale (see :ref:`sampling-coordinate`).
``requires``, ``provides``
   The quantities the component consumes (they arrive in ``q``) and produces.
``setup(model)``
   Called once with the assembled model, for constants on its wavelength grid.
``__call__(p, q, ctx, xp)``
   ``p`` holds the per-pixel parameters, shape ``(n_pix,)`` (or
   ``(n_pix, N)``). Return an :py:class:`~spased.spectral.Output`: continuum
   channels as :math:`\ln L_\nu` in L☉/Hz (``continuum``) or linear
   (``continuum_lin``), line channels as luminosities in L☉, and any
   quantities.

Three rules keep a component usable inside the fit: use ``xp`` (never ``np``)
for anything that depends on parameters, so that it runs in JAX and can be
differentiated; build constant arrays through ``self.const`` (or
``backend_const``), so that they follow the working precision; and use
``xp.where`` instead of Python ``if`` on parameter values.

Map the new channel to dust screens with
``DustAttenuation(channel_screens={"xrb": ("diffuse",)})``; an intrinsic
channel without a mapping receives the diffuse screen, with a warning.

Stages and derived components
-----------------------------

A :py:class:`~spased.spectral.Stage` modifies the channels of other
components (as dust and the IGM do). A :py:class:`~spased.spectral.Derived`
computes parameters or quantities from others, ``func(p, q, xp) -> dict``:

.. code-block:: python

   from spased.spectral import Derived, Parameter

   av = Derived(lambda p, q, xp: {"dust2": p["Av"] / 1.0857},
                parameters=[Parameter("Av", 1.0, "mag")],
                outputs_params=["dust2"], name="av_to_dust2")

.. _sampling-coordinate:

Choosing the sampling variable
------------------------------

For a positive scale such as a timescale, a fixed step is large when the value
is small and negligible when it is large, which makes the posterior hard to
sample. The component can ask for steps in the logarithm:

.. code-block:: python

   Parameter("tau", 1.0, "Gyr", "e-folding time", coordinate="log")

This changes how the sampler moves and nothing else. The prior stays the one you
gave the parameter: a uniform prior in Gyr is still uniform in Gyr, because the
sampler includes the Jacobian. Values and results stay in Gyr, and saved results
stay valid. The prior's lower bound must be above zero.

``DelayedTauSFH`` declares it for ``tage`` and ``tau``. The sampler follows the
declarations when the configuration sets ``sampler.nrpt.coordinates: declared``;
the default, ``physical``, ignores them.

Tables
------

A component that needs a data table can store it in ``$SPASED_DATA`` with
``spased.spectral.data.save_table(path, arrays, meta)``, which writes the
table, a readable ``.json`` record of how it was built, and its entry in the
index; ``load_table`` reads it back and validates it against a schema
(``SCHEMAS``).

Checking a new component
------------------------

Evaluate the spectral model with numpy first (``sm.evaluate(params,
n_pix=1)``, ``sm.describe()``), then with JAX
(``sm.evaluate(params, xp=jax.numpy)``), and compare. The full interface is
described in :doc:`/technical/model/spectral_model`.
