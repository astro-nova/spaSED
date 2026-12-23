Saving and resuming
===================

Keep the work directory together. Repeating a stage with matching inputs
loads its finished result or resumes the saved work. You can also read a
stage directly in a fresh session::

   from spased.fitting import load_result

   initial = load_result("my_fit", 3)
   initial.plot_thumbnails()
   posterior = load_result("my_fit", 5, run="main")

The work directory holds the stage files ``01_model.h5``,
``02_integrated.h5`` and ``03_initialization.h5`` (with their restart files in
``restart/``), and one directory per run, ``runs/<run>/``, with the sampler's
checkpoint (``nrpt.pkl``: only what continues the run), its records
(``nrpt.records.h5``: every sweep's records, the stored states, snapshots),
the state at the freeze (``frozen.pkl``), and ``04_warmup.h5`` /
``05_fit.h5``. The resolved settings are in ``science.resolved.yaml``,
``inference.resolved.yaml`` and ``execution.resolved.yaml``.
``InferenceConfig.load`` reads ``inference.resolved.yaml`` back, seed included.

Copy a run with both files, checkpoint and records: spaSED refuses to continue
a run whose records are missing. A result keeps describing the sweeps it was
made from. If you extend the run, the earlier result still returns its own
samples.

Pass ``rerun=True`` to a stage to repeat it deliberately; the previous run is
archived under ``revisions/`` from that stage onward. ``fit(adapted,
n_production=...)`` with more sweeps continues a finished fit; ``fit(adapted,
rerun=True)`` restarts production from the freeze. Stage 1-3 results saved
before 2026-12-17 still load (their configuration is converted); a fit of the
old six-stage pipeline is read with :py:mod:`spased.dev.regional`.

Saving local NUTS chains
------------------------

Each local NUTS result is a dictionary of NumPy arrays and plain values, so it can be
pickled: the MAP result, the warm-ups, and each production chunk with its
``continue_from``. To resume sampling in a later session, rebuild the same
model, observations and spatial priors from the same script, load the pickled
``continue_from`` and pass it to ``run_jax_nuts``.

For analysis, a simple archive is the samples, diagnostics and MAP together:

.. code-block:: python

   np.savez("fit.npz", samples=chains[0], theta_map=ms["best"]["theta_map"],
            theta_ref=prep["reference"]["theta_map"],
            mass_chol=prep["mass_chol"], S_coarse=prep["coarse_correction"]["S"])

Rebuilding the same ``model`` (from the same script) then recovers
``theta_index`` for reading the samples back. Keep the configuration script,
the package revision, the table and emulator versions, the filter curves,
masks, PSFs, priors, seeds and sampling settings with the arrays.
