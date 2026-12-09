Saving and resuming
===================

For the six-stage fit, keep the work directory together. Repeating a stage
with matching inputs loads its finished result or resumes the saved work.
You can also read a stage directly in a fresh session::

   from spased.fitting import load_result

   initial = load_result("my_fit", 3)
   initial.plot_thumbnails()

Pass ``rerun=True`` to a stage to repeat it deliberately. The previous run
is archived under ``revisions/`` from that stage onward. To extend stage 6
with additional production sweeps, use ``sample(discovery, extend_prod=...)``.
The :doc:`physical-coordinate sampler <nrpt>` uses its own checkpoint path.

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
