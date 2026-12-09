# Execution-only speedups: implementation and validation

Companion to `new_plan.md` (the active work order) and
`new_plan_compute_review.md` (the summary table; item numbers below refer
to it). Covers items #1–19: changes that keep the model, likelihood,
priors, float32 precision, ladder, kernels, proposals, tolerances, HMC
length schedule (batch membership and RNG streams) and exact resume.
Outputs may differ only at float32 rounding.

## Revisions

| Revision | Commit | `DRIVER_REVISION` |
|---|---|---|
| Baseline | `72dd05b` | `2026-10-06c` |
| Implemented package | `80f835f` ("speedup rework") | `2026-10-07a` |

There are no switches: the two revisions are compared by running each from
its own checkout. For example:
```bash
git worktree add ../prospector2D_base 72dd05b
```
In a separate notebook kernel, run `import sys;
sys.path.insert(0, "/home/liza/projects/prospector2D_base")` before
importing `spased`. Never load both revisions in one kernel, and run
`clear_kernel_cache()` before any new call in a session that ran the
other revision.

## What the package contains

| Item | Code | Tests |
|---|---|---|
| #14 V and summaries from the local kernels; only slot 0 is observed separately (padded to a quarter batch) | `jax_pt._finish_local`, kernel builders, `run_sweep`, `_make_observer` | `test_replica_exchange.py::test_slice_moves_with_fused_observation`, plus the existing resume and moment tests |
| #8 Slice density carried between lines | `jax_sampling._slice_line_core`, `_slice_sweep(has_aux=)` | `test_slice_moves.py::test_slice_sweep_carried_density` |
| #9 Slice tables once per slice sweep, when no pattern moves a shared parameter | `jax_pt._slice_tables` | scene tests on the server |
| #15 Fast-length PSF FFT, `psf_rfft` precomputed in `prepare_obs`, bands batched by PSF shape | `jax_scene_model._fftconvolve_same`, `_convolve_all` | `test_fft_convolution.py` |
| #2 B builds with and without the border | `jax_compensated.make_kernels` | `test_compensated.py::test_unbordered_build_matches_padded_spec` |
| #4 B tables once per solve (unbordered) | `jax_compensated` (`scene_context` `prepare`) | the error contract on the server |
| #5, #7 Newton residual from the fresh factors; conditioning carried | `jax_compensated` | existing B tests |
| #1 Single-loop window | `jax_compensated._orbit_window` | `test_window_matches_oracle` (20,160 cases), stationarity test |

**Test status:**
- **CPU tests: passed (2026-10-07).** The four files: `test_compensated.py`,
  `test_slice_moves.py`, `test_fft_convolution.py` and
  `test_replica_exchange.py`.
- **Still open, server only:** the scene tests (#9 slice tables) and the B
  error contract with tables (#4).

## Validation and timing (next)

1. **CPU tests (passed 2026-10-07):**
   ```bash
   JAX_PLATFORMS=cpu python -m pytest tests/test_compensated.py tests/test_slice_moves.py \
       tests/test_fft_convolution.py tests/test_replica_exchange.py -q
   ```
   Run the scene tests on the server.
2. **Fixed-key equivalence (GPU, short, per image).**
   - Each revision continues a copy of the same production checkpoint for
     20 sweeps with `continue_from=` (same stored RNG state, no checkpoint
     writes).
   - Compare the swap decisions, `identity`, V and the final states.
   - Expected: identical decisions, with states and V equal to float32
     rounding until the first decision whose log ratio is within rounding
     of its threshold. Report any such flip with its log ratio.
3. **Timing (GPU, per image, per revision).**
   - One short warm-up call (compiles), then 20 timed sweeps.
   - Report median seconds per sweep, the per-batch `dt` and the time
     outside the batch calls, all from the sweep records, with compile time
     separate.
4. **Profile (#20) and chunk/checkpoint tuning (#17), on both revisions.**
   - On 16 frozen states at a cold, a middle and a hot slot:
     - HMC alone against slices alone;
     - the observation;
     - inside one gradient: emulator terms (table build separately),
       PSF/rebin, priors, amplitude-map transform;
     - slice trials per line and lane waiting;
     - checkpoint save time.
   - Then `chunk_elements` and `jax.checkpoint` in `_term_flux` against
     peak memory at batch 16.
5. **Pick one remaining item** from the measured bottleneck. Build it only
   if its saving `f·(1 − 1/s)` (f its share of the sweep, s its plausible
   speedup) is ≥ 0.05 on at least one image. Then repeat steps 2–3 for it.

Results go into `new_plan.md`'s log: per image, sweep seconds and phase
shares for both revisions, the equivalence outcome, and compilation added.

## Remaining items

Deferred pending timing, not judged unimportant: #3, #6, #10–13, #16, #18,
#19. The reasons are in the summary table.

#21–26 change finite-run behaviour and are gated in `new_plan.md`. #24
(B schedule, window and arm selection) is required before B enters the
sampler.

**Before B enters the sweep,** estimate the added seconds per sweep from
measured whole batched windows × menu frequency (the replica-aware cost
rule), and ask if it could approach 2×.
