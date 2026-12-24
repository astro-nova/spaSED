Replica exchange, metrics and local moves
=========================================

Both replica-exchange workflows connect an easy-to-sample reference
density :math:`q(\theta)` to the image posterior :math:`\pi(\theta)`.
At inverse temperature :math:`\beta`, a rung targets

.. math::

   \pi_\beta(\theta) \propto q(\theta)\,\exp[\beta V(\theta)],
   \qquad V(\theta) = \log \pi(\theta) - \log q(\theta).

When the reference is the joint prior, :math:`V` is the log likelihood up
to a constant. Each sweep makes local moves at the rungs and proposes
exchanges between adjacent ones. Even and odd sweeps use alternating pairs
(:doc:`/guide/fitting/nrpt`). The swap of states :math:`i,j` has log
acceptance ratio :math:`(\beta_j-\beta_i)(V_i-V_j)`. Closely spaced
temperatures help where neighbouring distributions have little overlap.

The old six-stage sampler (frozen)
----------------------------------

Until 2026-12-17 ``warmup`` built Gauss–Newton preconditioners around the
spatial starting scene at several temperatures. Per-pixel blocks describe
local correlations and a coarse-grid correction describes smooth changes
across the image. A rung uses the coordinate transform for its temperature
band. Set ``kernel.metric="fixed"`` to use those coordinates directly,
or ``"diag"`` to learn a scale for each coordinate at each rung. The
default, ``"lowrank"``, also learns up to 16 correlated directions from
the rung's recent states and gradients during warmup. The learned metric
stays with its temperature as replicas move through it. These settings
lived in ``sampling.default.yaml`` under ``preconditioners`` and ``kernel``; the code and its configuration are
frozen in :py:mod:`spased.dev.regional`. The workflow's sampler is NRPT with the physical kernel
(:doc:`/guide/fitting/nrpt`).

The local move is fixed-length Hamiltonian Monte Carlo (HMC). Warmup uses
NUTS trajectories to calibrate integration lengths and tunes the step sizes.
It also adjusts the temperature spacing and, with automatic replica count,
the number of rungs. Exploration uses the frozen sampler. Discovery lanes
at fixed temperatures look for distinct solutions, and heating and
confirmation lanes test where those solutions merge. Stage 6 uses the
frozen region definitions for probability estimates. If their relative
weights remain unresolved, the result labels the available samples as
conditional on a region.

The physical kernel
-------------------

The workflow's sampler, :doc:`NRPT </guide/fitting/nrpt>`, uses
``NRPTSettings`` and the reflective HMC kernel in
``spased.inference.physical_kernel``. A trajectory takes :math:`L` leapfrog
steps of size :math:`\epsilon`. It reflects off a physical prior bound
when it reaches it. Momentum reflects about the wall normal in the
metric's coordinates, so a hit on the dust bound can also change the
trajectory along an age–dust correlation. A drift that needs more than
``max_collisions`` reflections (default 100) rejects that transition.

By default the driver starts with ten rungs. Warmup uses doubling rounds
of at least ``min_round_sweeps`` (32) sweeps, so that each resizing of the
ladder rests on several swaps per pair, with a pilot for each rung's step sizes and trajectory lengths. Between
rounds the measured pair rejection sets the spacing. If the sum of the
pair rejections is :math:`\Lambda`, the target ladder size is
:math:`\max(3,\lceil 2\Lambda\rceil+1)`. With the default Buchholz pilot rule,
production starts after the last pilot half-round, with the ladder, metric
and distribution of :math:`(\epsilon,L)` frozen together. With
``step_rule="dual_averaging"``, supply ``target_accept``. The last round's
second half tunes the step size before the freeze.

The frozen ladder first explores; chains at :math:`\beta=1` then start from its
cold states and sample with its cold kernel and no swaps (``run_chains``). Each
transition leaves the posterior invariant, so the starts affect only how the
chains are shared between solutions they cannot leave.

Rungs with similar :math:`L` run together. With ``fill=True`` (default), a
rung with a short trajectory can make several complete transitions while
the longest trajectory in its batch finishes. The default
``step_limit="none"`` uses the pilot's selected steps directly. The report
gives rates for energy errors and collision-cap rejections
so you can see where attempted moves are being lost.

What the metric measures
------------------------

A metric gives the trajectory a distance scale and directions to move
along. Age and dust can be strongly coupled within a pixel, a bright pixel
can be much better constrained than its neighbour, and the whole galaxy
can change colour together. The structured metrics in
``spased.inference.scalable_metric`` incorporate the image derivatives, PSFs,
resampling and noise weights. They also account for the shared parameters
and the mean of each free spatial field.

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - ``NRPTSettings.kind``
     - Spatial part of the metric
   * - ``"m1"`` (default)
     - Local parameter correlations within each pixel, plus a correction
       coupling patches of pixels. The default patch is 2 × 2. Larger
       patches reduce the size of the dense coarse matrix.
   * - ``"m2"``
     - Per-pixel correlations followed by a multiscale wavelet transform
       with a small block for each coefficient.
   * - ``"b0"``
     - A cosine basis for the continuity prior with one parameter block
       per spatial frequency and spatially averaged image curvature.

The default builds a metric for each rung above :math:`\beta=0`. For a large
grid, ``rungs_per_band=3``, for example, shares one metric across three neighbouring rungs. Each rung still tunes
its own steps. ``resident=False`` keeps the metrics on the host and copies
them to the device per batch, trading transfer time for device memory.

Broad continuity priors
-----------------------

A prior draw for a bounded, smoothly varying field has to satisfy the
bounds in every pixel. If the allowed step between neighbours is large
compared with the whole interval, drawing a valid map by rejection can be
very slow. In ``scene_target(..., tempered_continuity=["log_lagn_5500"])``,
for example, the named free AGN map is drawn from its box at the hot end,
and its continuity term enters :math:`V` along with the images. At
:math:`\beta=1` the full continuity penalty is present.

The metric follows that choice. It scales the tempered continuity precision
by :math:`\beta`. For a uniform spatial parameter with no reference
continuity or radial term, it uses the box's inverse variance,
:math:`12/(b-a)^2`, as a scale. A fixed-centre radial decay prior contributes
its per-pixel curvature. These terms set proposal scales. The acceptance
test uses the target density itself.
