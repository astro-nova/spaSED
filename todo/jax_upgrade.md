# JAX / BlackJAX upgrade (proposed, not started)

**2026-12-24:** steps 2 and 3 done with `scripts/make_new_env.sh` (JAX 0.12.2, Python 3.12, CUDA 12, cuDNN 9.10.2 run on the GTX 1080 Ti). Step 6 on the Mac: ln L within 1e-4, gradients within 3e-4 of their rms.
Step 7: TNG's size 1.2-1.4x faster, the mock quasar 10-20% slower (one run each). Step 4 in part: two tests call `np.trapz`, gone from numpy 2 (`tests/test_clipped_priors.py`, `tests/dev/test_log_coordinates.py`).
Open: the rest of the suite, BlackJAX (step 5), adoption.

Opened 2026-12-09. Speculator support is gone (it held the environment on an old
JAX), so the stack can move to current JAX and BlackJAX. Nothing below has been run.

## Constraints

- GPU server: NVIDIA GeForce GTX 1080 Ti (Pascal, compute capability 6.1);
  `nvidia-smi` reports "CUDA Version 13.0". That is the newest runtime the
  **driver** accepts, not the toolkit we have to use; CUDA 12 runtimes run on it.
- **Believed, to verify on the server:**
  - The CUDA 13 toolkit dropped GPUs below compute capability 7.5, so
    `jax[cuda13]` does not run on this card. Use `jax[cuda12]`.
  - The 580 driver branch is the last with Pascal support, so this server stays
    on CUDA 12 builds from now on.
  - Current `jax[cuda12]` wheels still run on sm_61 (natively or by PTX JIT).
    If the newest wheel no longer does, take the newest version that does.
- Pascal has no tensor cores (the TF32 matmul issue in CLAUDE.md does not apply)
  and runs float64 at 1/32 rate.
- `pyproject.toml` has lower bounds only (jax >= 0.4.30, blackjax >= 1.2), and
  `conda_install.sh` already installs the newest versions. The upgrade is a fresh
  environment, not a code change, unless something breaks.

## When

Between experiments, never during a run: XLA changes move float32 results at the
rounding level, so a run must not switch versions partway through (clean-restart
rule). Keep the current environment until the new one is adopted.

## Steps

1. Record the current server versions: `pip show jax jaxlib jax-cuda12-plugin blackjax numpy scipy`.
2. Fresh env alongside the old one: `bash conda_install.sh --gpu cuda12 --name spased-new`.
3. Device check: `python -c "import jax; print(jax.__version__, jax.devices())"`
   (it must list a CUDA device, not fall back to CPU), then one jitted matmul.
4. Test suite: `python -m pytest tests/` (and `tests/dev/`). Run `--run-slow`
   only if a fast test fails in a way that points at sampler internals.
5. BlackJAX API surface (the custom HMC kernels don't depend on it; these do).
   Smoke-test each on the toy scene:
   - `blackjax.nuts`, `blackjax.mcmc.nuts.init`: `run_jax_nuts`
     (`fitting/jax_sampling.py`), the NUTS calibration in `fitting/jax_pt.py`,
     `dev/jax_smc.py`, `dev/jax_batched.py`, `dev/jax_pt_dev.py`.
   - `blackjax.window_adaptation`: `run_jax_nuts` already branches on its signature
     (`inspect.signature`); check that both branches still apply.
   - `blackjax.adaptation.step_size.dual_averaging_adaptation`: private-ish path,
     most likely to move (`jax_sampling.py`, `dev/jax_smc.py`, `dev/jax_batched.py`).
   - `blackjax.diagnostics.effective_sample_size` (`fitting/diagnostics.py`).
6. Numerical parity, old env vs new env, same prepared toy and AGN-host scenes:
   log posterior and gradient at one fixed theta (float32 and, on the toy, float64).
   Expect rounding-level differences only. Anything larger needs an explanation
   before adoption.
7. Speed, old vs new: `profile_forward_model` (now blocks on every output) and a
   short fixed-seed HMC run, same scenes. Report the numbers; the user decides
   whether a regression blocks adoption.
8. Adopt: make `spased-new` the working env; record jax/jaxlib/blackjax versions in
   `todo/history.md`.

## Follow-ups once adopted

- `conda_install.sh` and the comment in `pyproject.toml`: say that `--gpu cuda13`
  needs compute capability >= 7.5 and Pascal/Volta cards use `cuda12`.
- Check whether run manifests (`production.sampler_manifest`, the stage HDF5
  records) store the jax/jaxlib/blackjax versions. As far as a grep shows they
  don't; add them so results stay attributable across environments.
- Raise the `pyproject.toml` lower bounds only if the code starts using an API the
  old versions lack.
