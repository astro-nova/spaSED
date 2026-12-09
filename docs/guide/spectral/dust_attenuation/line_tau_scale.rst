Line optical-depth scaling
==========================

A free factor on the optical depth seen by the emission lines, relative to
the continuum.

Create
------

.. code-block:: python

   DustAttenuation("kc13", line_tau_scale=True)        # parameter "line_tau_scale"
   DustAttenuation("kc13", line_tau_scale="my_name")   # or your own name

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
   * - ``line_tau_scale``
     - line / continuum optical depth
     - 1
     - illustrative ``TopHat(mini=0.5, maxi=3)``
     - 1
     - shared

Physics
-------

Every screen's optical depth is multiplied by this factor for line channels
only. The birth-cloud screen already attenuates the lines of the youngest
stars more than the average continuum; this factor adds freedom on top of
that, for example to match a measured ratio of nebular to stellar
attenuation (Calzetti et al. 2000 found :math:`E(B-V)_{\rm stars} \approx
0.44\,E(B-V)_{\rm gas}`). It is only constrained by data sensitive to the line
emission, such as narrow- or medium-band images.
