Saving and resuming
===================

Every result is a dictionary of NumPy arrays and plain values, so it can be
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
