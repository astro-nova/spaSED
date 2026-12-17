Starting values
===============

In the fitting workflow, ``init`` tells spaSED where a free parameter can
start. The default :doc:`initialisation </guide/fitting/index>` builds a
scene from the integrated fit and refines its amplitudes against the
images. Choose ``method="configured"`` to use the values you supplied, or
pass ``custom_init_map`` to replace selected fields before refinement.
For a fixed parameter, ``init`` sets its value throughout the fit.

A single value or a map
-----------------------

A spatial parameter's ``init`` can be:

* a single number, the same in every pixel (``"logzsol": {..., "init": -0.3}``);
* a map of shape ``(n_y, n_x)``, or a flat array of ``n_pix`` values in
  row-major order;
* for a parameter with ``N`` values per pixel (``logsfr_ratios``), ``N``
  values (the same in every pixel), or an ``(n_y, n_x, N)`` array.

Single values are fine for most parameters: ``logzsol = -0.3``,
``dust2 = 0.3``, ``logsfr_ratios = 0`` (a constant SFR), ``tage`` at half the
age of the universe. The stellar mass is different: it varies by orders of
magnitude across the galaxy, and a flat starting value leaves the optimiser a
long way to go; build a map from an image (:doc:`mass_map`).

Other maps can be built by hand. For example, an AGN amplitude can start as a
single bright pixel at the nucleus, at the floor elsewhere:

.. code-block:: python

   agn_init = np.full((grid.n_y, grid.n_x), 3.0)   # "off" everywhere
   agn_init[yc, xc] = 9.0                           # on at the nucleus
   params["log_lagn_5500"] = {"spatial": True, "prior": TopHat(mini=3, maxi=12), "init": agn_init}

Start strictly inside the bounds
--------------------------------

A parameter with two bounds is mapped through a sigmoid, which reaches its
bounds only at infinity, so a parameter started exactly on a bound (``dust2 =
0`` with a prior starting at 0, say) starts at an infinite coordinate. Start
it a little inside, such as ``dust2 = 0.1``. The same holds for every pixel of
a map: clip a map to lie inside the prior.
