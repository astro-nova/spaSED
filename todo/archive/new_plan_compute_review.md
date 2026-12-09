# Compute review: summary

Condensed 2026-10-07 from the full compute review. Every item keeps the
target distribution. **Quality?** means the item can change finite-run
behaviour (exploration, ESS); those changes are measured and gated in
`new_plan.md`. "Passed (CPU)": the CPU tests passed on 2026-10-07; server-only checks are listed as such.
Implementation details for the implemented items are in
`new_plan_compute_impl.md`.

Gains are the review's rough engineering guesses, not measurements, and
they do not multiply. "B link" and "B window" are relative to the generic
B path; "sweep" is the full replica-exchange sweep; "slice" is the slice
work only.

| # | Improvement | Expected gain | Quality? | Implemented (if not, why) | Tested |
|---|---|---|---|---|---|
| 1 | B: single-loop window schedule | 1.5–1.9× batched B window (1.94× fewer rounds at B = 16, L = 13) | No | Yes | Passed (CPU) |
| 2 | B: separate builds with and without the border | 1.3–2.0× B link (AGN host); 1.0–1.15× (TNG) | No | Yes | Passed (CPU) |
| 3 | B: compact active pixel/rank groups | 1.1–1.5× B link beyond #2 | No | No: needs a subset-photometry path; wait for the profile and the B integration | — |
| 4 | B: emulator tables once per solve | 1.2–1.8× B link (AGN host); ~1× (TNG); overlaps #2, #5, #6 | No | Yes | Error contract (server) |
| 5 | B: Newton residual from the fresh factors' flux | ≤ 1.1× B link (may already be CSE'd) | No | Yes | Passed (CPU, existing B tests) |
| 6 | B: endpoint likelihood from the endpoint flux | 1.0–1.2× B link (mostly taken by #4) | No | Deferred pending timing: #4 removes table rebuilds but not interpolation, amplitude or PSF work (TNG has no tables at all); build as one shared flux→likelihood path used by both callers | — |
| 7 | B: carried endpoint conditioning; shared LU | 1.02–1.10× B link | No | Conditioning only; LU not done: small batched `inv` may be as fast, so benchmark first | Passed (CPU, existing B tests) |
| 8 | Slice density carried between lines | 1.05–1.2× slice; 1.01–1.06× sweep (with #10) | No | Yes | Passed (CPU) |
| 9 | Slice tables once per slice sweep | 1.2–2.0× slice (AGN host); 1.0–1.15× sweep (with #11) | No | Yes | Server scene tests |
| 10 | GMRF closed form along slice lines | within #8's range | No | No: the forward model dominates each trial, so the gain is small, and it needs a new SpatialPrior interface | — |
| 11 | Amplitude-only slice lines (quadratic χ²) | within #9's range | No | No: applies to a subset only; per-component images need plumbing; build only if the profile shows these lines matter | — |
| 12 | Cache unchanged emulator terms along a slice line | 1.2–2× slice photometry; 1.02–1.15× sweep | No | No: field-specific dependency tracking; only if the profile shows slice photometry matters | — |
| 13 | Slice lane-waiting (phase scheduling) | 1.1–1.5× slice; 1.03–1.12× sweep (TNG) | No, if the draws are kept | No: needs trial-count measurements first | — |
| 14 | V and summaries from the local kernels | 1.01–1.08× sweep | No | Yes | Passed (CPU) |
| 15 | Fast-length PSF FFT, precomputed spectra, batched bands | 1.2–2× image projection; 1.03–1.20× sweep | No | Yes | Passed (CPU) |
| 16 | Sparse area-overlap resampling | 1.00–1.08× sweep | No | No: small dense matmuls may win; profile first | — |
| 17 | Interpolation chunk/checkpoint tuning | 1.02–1.15× sweep | No | **Next** (with #20): a measurement, on both code revisions | — |
| 18 | Fused interpolation value + derivative | 1.03–1.20× sweep | No | No: multi-day build; only if interpolation dominates the gradient | — |
| 19 | Append-only checkpoint history | 1.00–1.05× wall time | No | No: only if I/O shows in the profile; risk to exact resume | — |
| 20 | Phase profile of the current sweep (0a offline, 0b GPU) | none (decides which items matter) | — | **Next**: 0a snippet written; 0b on the GPU after P0, profiling both the baseline and the new revision | — |
| 21 | Replica batch size (8/16/20/24) | 1.0–1.2× sweep (1.3× optimistic) | Yes | No: changes the HMC length schedule, so it is a tuning experiment | — |
| 22 | Target rejection 0.4 / 0.5 (fewer replicas) | 1.3× / 1.4–1.7× sweeps per hour; 1.0–1.4× ESS per hour | Yes | No: ladder changes are gated until the evaluation passes; separate E4 arm | — |
| 23 | Shorter warmup (measured stopping rule) | saves 0.5–1.5 h per run | Yes | No: needs the warmup timing accounting first; changes the adaptation | — |
| 24 | B settings: cheapest whole-window schedule, short windows, frozen arm mix | 1.2–2.0× useful B movement per second | Yes | No: **required before B integration**; settings experiment after the B kernels are timed and TNG F2 has run | — |
| 25 | Spatially coupled prior-aware B features | 1.5–3× useful movement per second (could be slower) | Yes | No: changes the map and determinant; needs its own review | — |
| 26 | Stabilized variational reference | 2–5× useful cold samples per hour if it works (regression possible) | Yes | No: gated; only if communication still limits after #22–23 | — |

## Items

1. **Single-loop window.** One while loop of at most L−1 rounds per lane:
   backward until offset r, reset to the start, then forward, with one
   link call per round and separate validity per side. Batched rounds fall
   from about `L−1+max r−min r` to `L−1`, about 1.94× at B = 16, L = 13.
2. **Bordered and unbordered builds.** The unbordered build has M = 0 (no
   shared-follower tangents, no Schur work; AGN host 13 → 4 tangents), with
   dispatch on the spec's shapes. Settings stay dynamic inputs.
3. **Compact pixel groups.** Solve only pixels with k_p > 0, with scalar
   solves for k_p = 1. This needs a subset-photometry path, and the full
   scene is still needed for the likelihood and global features.
4. **Tables per solve.** Without shared followers, the shared values are
   fixed within a solve: build `conditional_tables` once and pass them to
   flux, Jacobians and the endpoint likelihood. Never cache when shared
   followers move.
5. **Residual reuse.** After a Newton refactorization, form the residual
   from `fac["l"], fac["fh"]`. Chord steps still need fresh fluxes.
6. **Endpoint likelihood from flux.** Apply PSF, resampling and the centred
   Δχ² to the endpoint flux instead of calling the full likelihood. Use one
   shared flux→likelihood function for both callers, so nothing is
   duplicated. #4 removes the table rebuilds but not the interpolation,
   amplitude or PSF work, so the remaining gain is open until it is timed.
7. **Housekeeping.** Carry `condA` and `sminS` with the factors into the
   next link (done). An LU shared between solve and log-det, for bordered
   blocks, only if benchmarked faster than the batched `inv`.
8. **Carried slice density.** Each line starts from the previous line's
   accepted value `(val, aux)` and returns its own. This saves one density
   evaluation per pattern.
9. **Slice tables.** When no pattern moves a shared parameter, build the
   emulator tables once per slice sweep and use `V_tables(θ, tables)` for
   every trial.
10. **GMRF along a line.** ΔlogP = −a·bᵀQ(x−m) − ½a²·bᵀQb, with bᵀQb
    precomputed per pattern. Small gain, since each trial still needs the
    forward model.
11. **Amplitude-only lines.** A constant log-amplitude shift scales one
    component's image, so χ² along the line is a quadratic in the scale.
    Precompute it once per line. Not for radial hats.
12. **Emulator term caching.** Along a line, reuse the interpolated terms
    whose inputs do not change (an amplitude-only line keeps the spectrum).
    Reapply PSF/rebin.
13. **Slice lane-waiting.** Under vmap the stepping-out and shrink loops
    wait for the slowest lane. Measure trial counts first, then group or
    phase-schedule.
14. **V from the local kernels.** Return V(θ_end) and θ_end @ A from the
    kernel; slot 0 is observed separately. This removes the full-ladder
    `observe_all` pass.
15. **PSF FFT.** Pad to 2·3·5·7-smooth sizes ≥ the full linear size, crop
    as `mode="same"` (offset (k−1)//2), store `psf_rfft` in `prepare_obs`,
    and batch bands with equal PSF shape.
16. **Sparse resampling.** Gather/reduce over the nonzero overlaps for
    non-integer ratios. Only if profiled; small dense matmuls may win.
17. **Chunk/checkpoint tuning.** Tune `chunk_elements` and `jax.checkpoint`
    in `_term_flux` against memory at a fixed batch. Avoid the TNG
    batch-32 out-of-memory.
18. **Fused interpolation.** Compute value and exact partials from the same
    cell indices and stencil. Keep the slope limiter, boundaries, higher
    derivatives and a reference path.
19. **Append-only checkpoints.** Appendable history plus an atomic state
    file with the history offset and both RNG states. Only if I/O shows in
    the profile.
20. **Profile.**
    - 0a: per-batch `dt = c0 + c1·L` and time outside the batch calls, from
      the stored records.
    - 0b: GPU timings of HMC, slices, observe, the gradient components and
      lane waiting.
    - Rule: reject a 2× claim if the removable work is less than half the
      sweep.
21. **Batch size.** Changes the per-batch HMC length quantile, so it is
    tuning. Measure s per replica and peak memory at 8/16/20/24.
22. **Fewer replicas.**
    - TNG Λ ≈ 51: 172 → ~129 replicas at 0.4 rejection, ~103 at 0.5. That
      is 1.3× / 1.4–1.7× sweeps per hour, and ~1.2× ideal tours per hour at
      0.5.
    - Rebuild the ladder from P0's rejection profile and states, then
      re-equilibrate.
    - Run as a separate E4 arm.
23. **Shorter warmup.**
    - Separate the one-off feasibility and compile time from warmup that
      must repeat.
    - Stop adaptation on per-pair information, stability of the rejection
      profile and kernel tuning, not on total Λ alone.
    - Expected saving 0.5–1.5 h.
24. **B settings.**
    - Pick the cheapest Newton/chord schedule that passes whole-window
      checks (later links, both signs).
    - Windows of about ±0.5–1 sd.
    - Fixed frozen/A/B mix per driver class, chosen in warmup by expected
      squared driver displacement per second.
25. **Coupled B features.** Spatially coupled damping (GMRF precision across
    pixels) for a true conditional-mode compensation. It changes the map and
    the determinant, so it needs its own review.
26. **Variational reference.**
    - A structured-covariance reference in the unconstrained coordinates,
      plus a fixed-prior leg (Surjanovic et al. 2022).
    - Budget both legs and fresh adaptation.
    - Only if communication is still limiting after #22 and #23.

## Next

1. ~~Run the CPU tests~~ (passed 2026-10-07).
2. Validate and time the implemented package against the baseline revision
   (`new_plan_compute_impl.md`).
3. Profile (#20) and tune chunking and checkpointing (#17), on both
   revisions.
4. Pick one remaining optimization from the measured bottleneck.

The deferrals are a priority order, not a finding that the remaining items
are unimportant. #24 is required before B enters the sampler: a fast map can
still waste most of its time on badly chosen windows.

## Cost rules

- **Whole sweep:** speeding up a fraction f of a sweep by s gives
  `(1−f) + f/s` of the original time. That saves `f·(1 − 1/s)` of the sweep;
  build only if this is ≥ 0.05 on at least one image.
- **Adding B:** added s/sweep = Σ over structural batches of (frequency ×
  measured seconds per full batched window), including tables, failures and
  padding. Not per link against a sweep.
- **Rough targets:**
  - execution-only (#1–19): 1.3–1.8× sweep throughput;
  - with #22 and #23, if quality holds: about 2× the production sweeps in
    10 h.
