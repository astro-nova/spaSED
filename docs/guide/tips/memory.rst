Fitting in GPU memory
=====================

* **The fit runs in single precision** (float32), which halves the memory of
  every array (:doc:`precision`).
* **The per-pixel estimate in** ``prepare_sampling`` has a one-time step that
  can run out of memory on large grids; lower its chunk size,
  ``gn_kwargs={"w_chunk": 128}``.
* **Samples** are moved to the CPU before being transformed back to physical
  units, so a long chain does not need GPU memory for the final conversion.
  The chain itself is kept on the device during sampling, so very long runs of
  very large grids are better split into several production calls
  (``continue_from``).
* **Components you write yourself** should build their constant arrays
  through ``self.const`` (or ``backend_const``), so that they follow the
  working precision; an untagged ``jnp.array`` can promote the whole spectrum
  array to double precision (:doc:`/guide/spectral/new_modules`).
* ``XLA_PYTHON_CLIENT_MEM_FRACTION`` (set before importing JAX) controls how
  much of the GPU JAX reserves; 0.9 leaves room for other processes.
