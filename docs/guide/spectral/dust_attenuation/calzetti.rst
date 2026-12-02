Calzetti (2000)
===============

The empirical attenuation curve of local starburst galaxies, with a fixed
shape (FSPS ``dust_type=2``).

Create
------

.. code-block:: python

   DustAttenuation("calzetti")

Curve shape
-----------

The wavelength dependence is fixed. Set the diffuse optical depth with
``dust2`` (see :doc:`screens`).

Physics
-------

`Calzetti et al. (2000)`_ derived the curve from the UV-to-near-IR SEDs of
starburst galaxies: it is greyer than the Milky Way extinction curve, with
:math:`R_V = 4.05`, and has no 2175 Å bump. It is the most widely used
attenuation curve, and the default of many SED-fitting codes. With a fixed
shape, only the amount of dust varies; a tilt or a bump can be added with
:doc:`salim18` or :doc:`kc13`.

The birth-cloud screen is a power law by default (:doc:`birth_cloud`), not
the Calzetti curve.

Original set-up and screens
---------------------------

Calzetti et al. measured the curve for the *stellar continuum* of starburst
galaxies, as one effective screen in front of all the stars, whatever their
age. They found the emission lines of the ionised gas more attenuated than
the stars, :math:`E(B-V)_{\rm stars} \approx 0.44\,E(B-V)_{\rm gas}`, and
attenuated the lines with a Milky Way curve. In FSPS (``dust_type=2``) the
curve is applied to all the light, with the birth-cloud screen switched off.

By default spaSED adds the birth-cloud screen (:doc:`index`), so
``DustAttenuation("calzetti")`` puts young stars and their lines behind
``dust2`` through the Calzetti curve *and* a further ``dust2`` through a power
law. That is the Charlot & Fall geometry with a Calzetti diffuse screen, not
Calzetti's own set-up. To reproduce:

* **The FSPS / Calzetti continuum**: one screen for all the light. Fix
  ``dust_ratio`` at 0.

  .. code-block:: python

     DustAttenuation("calzetti")
     # in scene_configs: "dust_ratio": {"init": 0.0}

* **Calzetti's extra attenuation of the lines**, approximately: fix
  ``dust_ratio`` at 0 and multiply the optical depth of the lines by
  :math:`1/0.44 \approx 2.3` (:doc:`line_tau_scale`). The lines then go
  through the Calzetti curve rather than a Milky Way one.

  .. code-block:: python

     DustAttenuation("calzetti", line_tau_scale=True)
     # in scene_configs: "dust_ratio": {"init": 0.0}, "line_tau_scale": {"init": 2.27}

* **Bagpipes**: the Calzetti curve for both screens, with young stars behind
  ``eta`` times the diffuse attenuation (:doc:`other_conventions`).

Adding the birth-cloud screen does not turn the Calzetti curve into
:doc:`kc13`: the birth cloud is a separate screen for young stars, while the
two curves differ in the diffuse screen itself (the KC13 slope and bump).

Reference: `Calzetti et al. (2000)`_.
