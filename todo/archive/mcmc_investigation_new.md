# Global posterior sampling for the 2D fit: state, decisions, next steps

Compact status (rewritten 2026-10-05). The full record, with every
measurement, both external reviews, Astra's driver and map reviews and the
superseded plans, is `mcmc_investigation_full.md` (§10 there holds the
detailed 2026-10-04 sections this summary replaced); the earlier
NUTS-geometry work is summarised in `history.md` (full record in `archive/`). All
runs: GTX 1080 Ti, float32.

## Current development decision (2026-10-03; supersedes older work orders)

**Active work order (2026-10-06): `new_plan.md`** — compensated collective
moves inside the replica exchange (stages F0–F3, build, evaluation E1–E5),
with its own findings and decisions log. The general decision below still
holds; §5 records how the investigation got there.

**Build and test one adaptive global posterior sampler. Do not first require a
demonstration that cold NUTS cannot mix.** The current candidate is
non-reversible replica exchange with the existing local kernels. This is a
development decision, not a claim that replica exchange has been shown to be
efficient. No image-specific region labels, hand-chosen connecting
coordinates, separate regional runs, or manual weighting of regions afterwards.

Multistart, emulator validation, preconditioner construction and
dispersed-start cold chains can supply initial states, geometry and
diagnostics. A cold-chain check is optional validation, not a gate. Agreement
in monitored summaries does not establish unimodality or complete
exploration; persistent disagreement may be slow relaxation, poor geometry or
distinct modes and does not identify which.

The reference must cover the target's support. Unsupported priors or
components need explicit implementation or another valid reference, never a
silent change of the scientific prior. Automatic adaptation may give different
settings on different images; the rules and validation criteria are shared,
not tuned per image. No finite run certifies that all posterior regions were
found. Production needs evidence of posterior exploration and precision across
independent runs, not only temperature communication; if the budget cannot
meet that, report the unresolved bottleneck rather than falling back to
separate regional NUTS runs.

**Working rules (user):** short feasibility checks with cost projections
(minutes) before any long run; such checks go to the user as Jupyter
snippets, not library functions with tests; tqdm on anything that can take
more than a few minutes; every change evaluated on both images.

## 1. Background

**Images.** *TNG galaxy* (non-AGN; called the "current galaxy" in older notes): 69×69 grid, 10 bands (CASTOR uv/u/g, Roman
F087–F213), delayed-τ SFH, 5 spatial parameters per pixel (ndim 23,805),
TopHat priors through a sigmoid bijection, θ-space GMRF (λ = 30 logmass /
logzsol / dust2, 137 tage, 183 tau). *AGN host:* z = 2.22, 8 bands, 13 free
parameters, 9 galaxy-wide (tage, tau, dust_index, dust_bump, dust1, dust4, two
line ratios, agn_blr_fwhm), per pixel logzsol, logmass, dust2,
log_lagn_5500 (absolute, RadialAGNPrior, no GMRF, so exact prior draws
apply). Its earlier chains never mixed at β = 1.

**Within a region, geometry is solved for the tested configurations.**
Saturated trees came from curvature summed over many pixels (smooth GMRF
modes, PSF), invisible to per-pixel blocks: coarse-grid correction T (5×5
patches) on `mass_chol` at the Jacobian-adjusted mode gives cond ~120, ~127
leapfrog. Slice moves add ~2× ESS/h on the slowest regional summaries. Still
slow: regional means of tage / logzsol / logmass (0.03–0.05 effective samples
per draw); outskirts need ≥ 1000 warmup iterations. With many shared
parameters the stiffest direction can lie in the shared block
(`estimate_shared_block` fixes it).

**Between regions there are no cheap weights.** Historical fit: two regions
(tage ~1.5 vs ~7.8 Gyr), EXP/BAR and Laplace weights disagree by thousands of
nats. Multistart on the TNG galaxy: 10 starts → 10 distinct optima spanning
3,628 nats.

**Negative results.** *Tempered SMC* (TNG galaxy): HMC moves left regional
means correlated at r = 0.99–1.00 per temperature; lineages collapsed (128 →
43) at β ≈ 2×10⁻⁴. *Fixed-ridge transport:* on posterior draws the ridge is
~0.002 prior scales wide; < 0.5% of moves accepted. Collective moves must follow
the degeneracy from the current state.

**Batched fixed-temperature exploration (TNG galaxy, 4 dispersed optima).**
β = 1: max R-hat 1.05, all reach one region (tage ≈ 5.3 Gyr); β = 0.1, 0.01:
R-hat ≈ 2, old/clear vs young/dusty branches coexist (the young branch is
~1,280 lnL worse at β = 1); β = 0.001: prior-level drift. C(β) = β² Var lnL ≈
28, 57, 205, 525 at β = 10⁻³ … 1. Local validation, not a region count.

## 2. Tools built

- **Photometry emulator** (`photometry_emulator.py`): flux = Σ exact
  amplitude × interpolated table; galaxy-wide spectral parameters handled by
  *conditional* terms (table over ≤ 3 per-pixel axes rebuilt from the exact
  model at the current shared values). Tables in asinh(F/s_b), slope-limited
  Hermite cubic (no overshoot, zero stays zero), adaptive refinement,
  validation over every band, non-finite predictions rejected. Current
  galaxy: importance weights sd(log w) 0.05–0.06; AGN host: stars 893 points
  (logzsol × stretched dust2), faint fluxes |ΔF|/σ p99 ≤ 1.2×10⁻³, measurable
  |Δ ln F| p99 ≤ 3×10⁻³. Gradients: AGN host exact 8.55 ms, emulator 3.81 ms,
  batched ~1.55 ms per chain (no gain beyond B ≈ 16; each chain rebuilds its
  conditional stellar table, which dominates).
- **Amplitude map** (`amplitude_map.py`): components declare their absolute
  amplitudes (`logmass`, `log_lagn_5500`, …); sampled coordinate y = v + a,
  a = the component's flux in noise units at the current galaxy-wide values
  (`shared="current"`, default); triangular, exact Jacobian, Newton inverse
  with implicit derivatives; conditional tables shared with the likelihood.
  Default in `build_tempered_preconditioners`.
- **Tempered preconditioners** (`build_tempered_preconditioners`): per band
  (β = 1, 0.1, 0.01, 0.001) per-pixel GN blocks, dense shared block, coarse
  correction, amplitude map. Gauss–Newton curvature (prior and log-Jacobian
  PSD-projected) by default; coarse S regularized (non-positive eigenvalues →
  per-pixel metric, stretch ≤ 30). At a mode GN matches exact curvature (ε
  0.138 vs 0.137 on the TNG galaxy).
- **Batched NUTS** (`jax_batched.py`): `run_batched_nuts`, `compare_starts`,
  `global_sampler_preflight`.
- **Replica-exchange driver** (`jax_pt.py`): path π_β ∝ q exp(βV), V = ln L +
  ln p − ln q, q = exact joint prior (or the prior minus unsampleable spatial
  priors, their terms in V). Sweep: fresh q draw at β = 0, independence
  proposals from q in the hottest replicas, local move per replica in its
  nearest band's coordinates (NUTS, fixed-length HMC or MAMS, optionally
  in an adapted metric, + slice moves),
  deterministic even/odd swaps of physical states. First ladder: hot rungs
  from 1024 reweighted reference draws, geometric fill. Warmup rounds respace
  to equal rejection (N = ⌈Λ/0.3⌉ + 1, second-half rejection), per-replica
  dual-averaging step sizes, then a step-size phase; production frozen.
  Whole-call `time_budget`, exact stop/resume in warmup and production,
  `stop_after_sweeps`, timing split (setup/compile/warmup/production/
  reestimation), per-sweep records (V, swaps, acceptance, leapfrog,
  divergences, step sizes, group calls, local vs swap movement), persistent
  compilation cache. Diagnostics: `pt_report`, `compare_pt_runs`,
  `pt_emulator_check`, `pt_feasibility` + `project_pt_cost`. Experimental:
  per-band preconditioner re-estimation from warmup states (`reestimate=`).
  *Local kernels* (`local_kernel`): NUTS; fixed-length HMC (integration
  time T = ε × NUTS leapfrog per slot from settled NUTS sweeps; a batch runs
  the 0.75 quantile of `hmc_length_scale` × T_k/ε_k, jittered 1 ± 0.5u;
  divergence = energy error > 1000 anywhere on the trajectory); MAMS
  (adjusted isokinetic dynamics, full velocity refresh, leapfrog, log α =
  Δ ln p − ΔK as in BlackJAX `adjusted_mclmc`, step in HMC-equivalent
  units, target acceptance 0.9). Dual averaging starts at `mu = ln(10 ε)`
  only in round 0; later phases re-adapt around their inherited steps.
  *Metric adaptation* (`metric="diag"|"lowrank"`, `_fit_metric`): per
  temperature slot from end states and tempered-density gradients of each
  round's second half, applied as a linear map outside the kernels, refit at
  round ends, frozen before production. Records: `local_change` (local
  displacement per slot and summary), `keep_warmup_states` (per-slot
  physical states). Targets and compiled kernels reused within a session
  (`clear_kernel_cache`); `DRIVER_REVISION` in every result. Tests: moments
  and region probability under all kernels and metric modes, ladder
  respacing, bit-identical resume (metric statistics included), kernel
  switch, continuing twice from one result, the metric estimator on a
  Gaussian, scene smoke tests.

## 3. Findings (AGN host unless stated; 2026-10-04/05)

1. **Cold-end bottleneck was amplitude cliffs.** A log amplitude is flat
   below the noise and has curvature ∝ A² above it; one short β = 1 run took
   λ_max from 5.7 to 1.2×10⁵. No fixed linear preconditioner covers it.
2. **The amplitude map fixes the cliffs** (+21% per gradient, 3.8 → 4.6 ms):

   | β | step | leapfrog / transition | saturated | physical movement per minute |
   |---|---|---|---|---|
   | 1 (displaced state) | 0.0023 → 0.0172 | 1023 → 511 | 100% → 0% | 4–50× (AGN-related), 3.8× total mass |
   | 0.3 | 0.0045 → 0.0115 | 1023 → 511 | 100% → 0% | 1.7–9× |
   | 0.01 | 0.016 → 0.033 | 255 → 127 | 0% → 0% | 1.1–5× |

   Short runs: kernel efficiency, not convergence. TNG galaxy (logmass
   above the noise everywhere): neutral per gradient, +40% cost (~30% slower
   per minute) until the flux per unit amplitude is shared between map and
   likelihood.
3. **Next β = 1 limiter: a state-dependent degeneracy** (stars vs AGN in the
   central pixel: λ ≈ 0.009 at the reference, ≈ 2×10³ at a displaced state
   with the same preconditioner). Open whether re-estimated metrics help.
4. **Leapfrog scans started at a mode are not a stability test** at ~16k
   dimensions (energy error adds coherently; a quadratic model reproduces
   it). Judge kernels on typical states by physical movement per second.
5. **Preconditioners built away from a mode need PSD curvature** (exact
   Hessians: 70% non-positive coarse eigenvalues on the TNG galaxy, step
   collapsed).
6. **Hot end is cheap:** Λ ≈ 2.3 up to β = 10⁻⁴ from reweighted prior draws;
   independence proposals accept in the hottest ~6 replicas.
7. **Non-finite derivatives fixed at the source:** floored logs
   (`safe_log`: nebular ln SFR at 10⁻¹⁰ Msun/yr, bin SFRs linear, etc.); the
   finite-difference fallback in the shared/coarse estimators stays as a
   safety net.
8. **First `pt_feasibility` runs (NUTS, 2026-10-04).** AGN host: round 0
   (16 replicas) Λ = 10.2, round 1 (36) Λ = 16.0 with the worst pairs at β ≈
   0.018–0.07 (rejection 0.92–1.00, V mean −2,631 → −964: a localized
   barrier, plausibly the stars-vs-AGN nucleus change) → 55 replicas.
   TNG galaxy: Λ 9.8 → 25.4 and rising (cold half saturated, V still
   drifting) → 86 wanted, capped at 64; from C(β) Λ ≈ 25–50 → 85–170
   replicas. Both: lockstep efficiency 0.14–0.24 dominated the sweep cost.
   If Λ ≈ 50 makes the pilot too costly: variational reference (Gaussian
   fitted to the cold replicas, alongside the prior-referenced ladder;
   Surjanovic et al. 2022).
9. **NUTS vs fixed-length HMC in the replicas (2026-10-05).** From the
   round-1 checkpoint (round 2, 55 replicas), 16 sweeps per kernel, same
   start and seeds, `hmc_calibration_fraction=0`. The server still ran the
   code from before the fraction-0 path, so the HMC run began with 2 NUTS
   sweeps.
   - *Step-size restart transient (driver issue).* Every restart of dual
     averaging (`mu = log(10 ε)`: each round start and the switch to HMC)
     makes the second sweep run at ~13× the adapted step (median; one
     replica 325× in the HMC run, where the HMC restart compounded the NUTS
     one): acceptance 0.00–0.07, 47–53 of 54 replicas divergent, then ~4
     sweeps of oscillation. This explains the totals of 80 (NUTS) and 131
     (HMC) divergences. Afterwards (sweeps 6–15) 3.1% (NUTS) vs 3.5% (HMC)
     of transitions diverge, spread over the ladder (no cold-end cluster).
   - *Cost (sweeps 6–15).* NUTS 105 s per sweep, lockstep 0.28–0.45; HMC
     42 s, lockstep 0.83–0.87 (the rest is batch padding): 2.5× cheaper per
     sweep. Acceptance comparable (0.72–0.88 vs 0.68–0.89); swap acceptance
     ~0.6 for both (depends only on V, as it must).
   - *Movement.* Equal per sweep at the cold end (~0.5 reference sd RMS
     local movement): HMC at the 0.75 quantile of NUTS integration times
     (430–510 leapfrog at the cold end) moves as far per transition as
     NUTS. β = 1 summary path per minute HMC/NUTS over 21 summaries: median
     3.05, range 1.00–4.73; the eight slowest under NUTS gain 1.9–4.7×
     (tage 3.1×, logmass[core] 1.9×, dust2[core] 3.6×, logmass[outer]
     4.7×). The gain is removed waiting, not shorter trajectories; the
     hoped-for ~5× needs shorter lengths (`hmc_length_scale` 0.5 untested).
     One summary at 1.00 not identified. These are movement-per-time
     gains, not ESS gains: the β = 1 summaries are recorded after swaps,
     so their path includes exchanged states, and back-and-forth movement
     adds path without exploring (Astra).
   - *Elapsed time:* whole calls 41.8 (NUTS) vs 34.0 min (HMC), only 1.23×,
     because of compilation; kernel reuse matters most for short checks.
   - *Open.* HMC step sizes spread wider than NUTS (ε relative to the start
     0.03–50 vs 0.1–4 in sweeps 6–15); unexplained, watch in the
     continuation. Not measured: ESS/mixing (10 usable sweeps), Λ (round
     unfinished; replicas copied at respacing swap with probability 1 early
     in a round; V lag-1 0.74–0.92 at the cold end includes relaxation).
   - *Side findings.* The `pt_feasibility` projection printed after these
     calls is stale: it uses only finished rounds (0–1, NUTS p90 leapfrog;
     260 s per sweep vs 105 measured) and ignores the kernel. Compilation
     15 min (NUTS) and 24 min (NUTS + HMC) per call, more than HMC's 10 min
     of sweeps: kernels are rebuilt in every call.
   - *Decision:* HMC is the replicas' local kernel for the continuation.
9a. **Bounded check of the fixed driver (AGN host, revision 2026-10-05,
   HMC at `hmc_length_scale` 1, 16 sweeps from the round-2 checkpoint).**
   The server ran the new code (only HMC compiled); the restart spike is
   gone (median ε 0.5–1.7× its start, ≤ 6 divergent replicas per sweep);
   the projection now uses the HMC sweeps. But sweeps were slower than in
   §3.9 (60–114 s): calibration from settled NUTS sweeps gave a longer T
   than §3.9's two-sweep calibration (whose spiked sweep shortened it), and
   HMC settled at ~0.5–0.6× the NUTS step, so L = T/ε ≈ 950 in the β = 1
   band (cap 1023). Divergences (now counted along the trajectory)
   concentrate at the cold end: β = 1 band 12.5% of transitions, β ≈ 0.01
   band 7%, others 1–2%; one β = 1 replica's step 5× below its band median
   (a stiff stars/AGN state?). Against §3.9: local movement per sweep at the
   cold band is the same (~0.55 reference sd) for NUTS, HMC with §3.9's
   short length and this run, so the doubled length bought nothing (1.7×
   slower per minute).
9b. **HMC trajectory length and acceptance target (AGN host, 2026-10-05;
   16 sweeps per arm from the round-2 checkpoint, sweeps 6–15).** `hmc_length_scale` 1.0 / 0.5 / 0.25 and 0.5 with target
   acceptance 0.65, against the earlier NUTS arm:

   | arm | s/sweep | cold-band leapfrog | cold-band local movement/min | divergences | tage | logmass[core] | dust2[core] |
   |---|---|---|---|---|---|---|---|
   | NUTS | 116 | 646 | 0.29 | 17 | 4.7e-4 | 0.0063 | 0.0068 |
   | HMC 1.0 | 78 | 893 | 0.42 | 18 | 8.5e-4 | 0.0215 | 0.0196 |
   | HMC 0.5 | 45 | 722 | 0.71 | 22 | 1.6e-3 | 0.0145 | 0.0120 |
   | HMC 0.25 | 24 | 396 | 1.31 | 17 | 4.8e-3 | 0.0341 | 0.0837 |
   | HMC 0.5, acc 0.65 | 31 | 529 | 0.87 | 70 | 4.2e-3 | 0.0294 | 0.0442 |

   (last three columns: β = 1 path per minute, reference sd.) The shortest
   length is best on every slow summary (3.4–12× NUTS); acceptance 0.65
   triples divergences. Local RMS movement per sweep is ~0.53 for every
   length 0.25–1.0, so that measure is dominated by directions that
   decorrelate within the shortest trajectory, and the β = 1 path includes
   swaps; per-summary *local* displacement is now recorded
   (`local_change`) to judge the slow directions. The unexplained
   "1.00" summary of §3.9 was `log_lagn_5500[mid]`. *Decision:*
   `hmc_length_scale=0.25` and target acceptance 0.8 for the next checks
   (passed explicitly; the code default stays 1.0 until the TNG galaxy
   confirms it).
   **Confound found afterwards:** resuming used the checkpoint's step-size,
   V and dual-averaging arrays by reference and updated them in place, so
   arms continued from one in-memory checkpoint started from the previous
   arm's adapted step sizes (and stale V in the first independence step).
   Fixed (copies; test `test_continuing_twice_from_one_result_is_identical`);
   the ranking is unlikely to change (step sizes readapt within each arm)
   but the arms were not identical starts.
9c. **Metric/MAMS check, Part A (AGN host, revision 2026-10-05d, shared
   kernel; round 2 from its start, 24 sweeps, HMC at length 0.25, low-rank
   statistics collected; 19.7 min).**
   - *Compilation:* three batch sizes (24, 16, 8: per-band batching), each
     ~63 s tracing + ~37 s lowering + ~125 s XLA ≈ 3.7 min (one XLA step
     4.5 s: a persistent-cache hit); 9.4 min of the call, about half the
     per-call cost of four band kernels. Tracing and lowering (~100 s per
     size) are never cached; revision e reduces the sizes to one.
   - *Sampling:* 27 s per sweep (55 replicas); β = 1 acceptance 0.80, mean
     leapfrog 159 (121 per batch, median); local / swap movement 0.7 / 0.8
     reference sd per sweep; frozen 0%.
   - *Ladder:* Λ = 22.5 (second half, ≥ 6 attempts per pair), series 10.2
     → 16.0 → 22.5, still rising; max pair rejection 0.94, so the first
     estimate not flagged as a lower bound. The rule asks for 77 replicas
     (fixed at 55 in this test); projection 36 s per sweep, idealized
     aggregate round trip every 66 sweeps ≈ 0.65 h.
   - *Metric fit (12 states per cold slot, 54 slots fitted):* diagonal
     corrections 0.13–9.9 overall (cold band 0.14–6.7): the reference
     preconditioner is off by up to ~10× in scale for some coordinates at
     visited states. Low rank weak: median one direction per slot,
     eigenvalues 2.0–4.8, all stretched, mostly just above the cutoff of 2,
     near the noise level for 12 states (no strong rotated direction found
     yet, which does not show there is none). After respacing all 11 cold
     slots (β ≥ 0.36) carry a non-identity metric; warmup states kept
     (6 × 55 × 16,393).
9d. **Metric/MAMS check, Part B (AGN host, revision 2026-10-05e, from the
   Part A state at the start of round 3; 6 NUTS calibration + 12
   fixed-length sweeps per arm, HMC/MAMS at length 0.25; 9–10 scored
   sweeps).**

   | arm | s/sweep | cold leapfrog | cold ε | acc | cold div. | call |
   |---|---|---|---|---|---|---|
   | HMC, fixed metric | 25 | 319 | 0.026 | 0.80 | 11 | 22.4 min (~9 min compiling) |
   | HMC, low-rank metric | 10 | 89 | 0.032 | 0.78 | 6 | 10.8 min (no compile) |
   | MAMS, low-rank metric | 11 | 89 | 0.022 (HMC units) | 0.87 | 0 | 15.1 min (MAMS compile) |
   | HMC, diagonal metric | 10 | 75 | 0.046 | 0.78 | 3 | 9.6 min (no compile) |

   - The adapted metric cut the NUTS-calibrated trajectory length 3.6× (319
     → 89) with a slightly larger step: sweeps 2.5× cheaper, plus somewhat
     more movement per sweep. The fitted low-rank part was weak (§3.9c),
     so the ~7–10× diagonal corrections are the likely source; a
     diagonal-only arm has to confirm it.
   - β = 1 kernel displacement per minute vs HMC fixed: HMC low-rank
     1.9–5.5× on 9 of 10 summaries (tage 3.0×, logmass[core] 5.5×,
     dust2[core] 3.9×, log_lagn_5500[core] 4.9×), log_lagn_5500[outer]
     0.6×; MAMS low-rank 1.2–4.7× on all ten. Across the cold band both
     metric arms ~2× the fixed arm in every slot. MAMS vs HMC (both with
     the metric): no clear winner (MAMS ahead on tage and the logmass/dust2
     outskirts, HMC on the core summaries); MAMS had 0 divergences.
   - Kernel displacement ≈ whole local update at β = 1: slice moves add
     little there.
   - Projection (77 replicas, Λ ≈ 22.5, idealized): metric arms 14–15 s per
     sweep, ~4 h for warmup + 10 round trips (fixed metric: 41 s, 11 h).
   - Caveats: 9–10 scored sweeps, 12 metric states per slot, movement per
     minute not ESS; later rounds give the fit more states.
   - **Diagonal-only arm (rerun from the Part A state with the same fitted
     diagonal, low-rank directions zeroed): the diagonal does the work.**
     Same cost as low-rank, larger usable step (0.046 vs 0.032 vs 0.026
     fixed), fewest divergences (3). Against the fixed metric ≥ 2.1× per
     minute on every β = 1 summary (logmass[core] 8.6×, logmass outskirts
     ~5×, dust2 2.9–3.5×, log_lagn_5500 2.2–2.9×); against low-rank ahead
     on 6 of 10 (logmass[mid] 2.7×, log_lagn_5500[outer] 3.5×), level on
     dust2[core/mid], behind on tage (0.7×) and log_lagn_5500[core] (0.5×);
     highest cold-band median movement in most slots (0.08–0.17).
     Projection 12.5 s per sweep, ~3.4 h for warmup + 10 idealized round
     trips. The low-rank directions from 12 states per slot (eigenvalues
     just above the cutoff of 2) look like noise imposing mis-scaled
     directions (smaller step, more divergences); this does not rule out
     low rank with more states or a higher cutoff.
   - First diagonal-only attempt invalid: continuing the low-rank state
     with `metric="diag"` dropped the fitted metric entirely (driver rule
     for any mode change), so it ran in the band coordinates — in effect a
     replicate of the fixed arm (projected 38.7 vs 40.9 s per sweep). Fixed
     (revision after e): low-rank ↔ diag keeps the fitted diagonal (the
     diagonal-only fit, same estimator); test
     `test_lowrank_to_diag_keeps_the_fitted_diagonal`. Rerun from a copy of
     the Part A state relabelled "diag" with zeroed low-rank directions.
   - *Next:* the same Part A/B on the TNG galaxy with the diagonal metric
     (arms: fixed, HMC diag, MAMS diag, HMC diag with adaptive lengths); then metric adaptation as the default for the
     longer feasibility continuation (HMC; MAMS kept as an option).
9e. **Metric / MAMS / adaptive-length check on the TNG galaxy (revision
   2026-10-05f, `batch_size` 16; Part B from the Part A state at the start
   of round 3; 4 NUTS calibration + 8 fixed-length sweeps per arm, 24 for
   the adaptive arms; each scored on its last 6 sweeps).**

   | arm | s/sweep | cold leapfrog | cold ε | acc | cold div. | call |
   |---|---|---|---|---|---|---|
   | HMC, fixed metric | 11 | 70 | 0.076 | 0.79 | 0 | 5.4 min |
   | HMC, low-rank | 9 | 35 | 0.091 | 0.77 | 5 | 3.6 min |
   | HMC, low-rank, adaptive length | 8 | 38 | 0.063 | 0.81 | 3 | 3.3 min |
   | HMC, diagonal | 9 | 30 | 0.089 | 0.82 | 4 | 3.3 min |
   | MAMS, diagonal | 9 | 36 | 0.070 | 0.90 | 1 | 4.2 min |
   | HMC, diagonal, adaptive length | 11 | 14 | 0.082 | 0.81 | 1 | 4.0 min |

   - The TNG band preconditioner already fits (fixed metric: 70 leapfrog
     at ε 0.076, no divergences; AGN host 319 at 0.026), so there is less
     to gain. Sweeps cost 8–11 s for 14–70 leapfrog: the sweep cost is
     dominated by something other than trajectories (candidates: the
     collective slice moves inside each kernel call, up to ~40 density
     evaluations per replica, and the V evaluation of all replicas).
   - β = 1 kernel displacement per minute vs HMC fixed: **low-rank** better
     on 14 of 15 summaries (median ~1.5×, 1.1–2.7×; tau[outer] 0.75×);
     **diagonal** ≈ fixed (median ~1.0×, 0.44–2.0×); MAMS diagonal ≈ fixed.
     Low-rank vs diagonal: low-rank ahead on 13 of 15 (up to 3.4×,
     tage[core]). The reverse of the AGN host: "the diagonal does the
     work" was AGN-specific. Across both images low-rank is the consistent
     gain (AGN 1.9–5.5×, TNG ~1.5×). Differences below ~1.5× are within
     the noise of 6–10 scored sweeps.
   - **Adaptive trajectory length not ready:** the integration time swung
     1.6 → 3.7 → 0.8 within 24 sweeps and ended short; diagonal + adaptive
     was the worst arm (0.2–0.8× fixed). Causes: a noisy slope from ~10
     points driving e^0.3 steps; and an objective (movement per leapfrog
     step) that assumes cost ∝ L, whereas on the TNG galaxy a sweep costs
     about the same at 14 or 70 steps. Rework before retesting: movement
     per second with a cost model (overhead + per-step, fitted from the
     recorded batch timings), smaller rate, longer window. NUTS-calibrated
     lengths stay meanwhile.
   - Divergences slightly up with the metric (1–5 vs 0), at larger steps.
   - *Decision:* `metric="lowrank"` as the default for the longer
     continuation (rank chosen by the data, falling back to the diagonal
     where nothing more is supported; its fit gets more states in later
     rounds). *Next quick test:* slice moves off (`slice_moves=None`) on
     both images, for their cost vs movement in replica exchange.
9f. **Slice moves off (TNG galaxy, same Part A state, HMC low-rank, 4 NUTS
   + 8 HMC sweeps, last 6 scored).** 6 s per sweep instead of 9 with the
   same trajectories (34 vs 35 cold leapfrog), fewer divergences (2 vs 5):
   the slice moves were about a third of a TNG sweep. β = 1 movement per
   minute against the slice arm's whole local update (slice moves
   included): median ratio ~1.0 (0.5–2.3; logzsol[core/mid] ~2×,
   logmass[mid] 1.7×; tage[outer] 0.5×, dust2[mid] 0.56×; within noise);
   cold-band per-slot medians highest of all arms in most slots (0.054–0.13
   vs 0.057–0.11). So on the TNG galaxy the slice moves bought about as
   much movement as the same time spent on more sweeps. (An earlier version
   of this note concluded that 1.5× more sweeps per minute means 1.5× more
   round trips per hour. That is too strong: the round-trip rate from Λ
   assumes stationarity and efficient local exploration of the energy, and
   changing the local update can change how well that holds. Swaps and the
   adapted metric do not automatically replace local moves; Syed et al.
   2022, §3.3.) Their original purpose was slow within-region directions
   in single-chain NUTS (~2× ESS/h).
   **AGN host (same arm, fresh compile, 9 scored sweeps): reverses the
   tentative decision.** Cost unchanged (8 s per sweep vs 8–10; AGN sweeps
   are dominated by trajectories). β = 1 movement per minute vs the
   low-rank arm with slice moves (whole local update): per-pixel summaries
   about even (logmass 0.85–1.8×, dust2 1.0–2.1×, log_lagn_5500 0.75–5.8×;
   median ~1.1) but **tage 0.29×** — the slowest summary on the AGN host
   under every arm. The TNG galaxy shows the same pattern (without slices
   its tage regions lost: 0.8×, 0.8×, 0.5×). Possible mechanism
   (unconfirmed): the patterns are collective shifts of each *spatial*
   parameter (constant + radial hats), so any effect on the AGN host's
   galaxy-wide tage is indirect — e.g. coordinated logmass/dust2 shifts
   across the galaxy letting tage follow the age–mass–dust degeneracy.
   Effect sizes from 6–10 scored sweeps are imprecise. *Decision:* keep slice moves
   on in replica exchange; make them cheaper on the TNG galaxy later (fewer
   patterns per sweep, or weight towards the slowest summaries) rather than
   remove them. Caveat: tage's small values are the noisiest at 6–10
   scored sweeps, but both images agree in direction.
   *Bug seen:* one AGN no-slice call reused the slice-move target from the
   session cache although `slice_moves=None` is in the reuse key and the
   module had been reloaded since; not reproduced from the code; the driver
   now prints "slice moves on/off" at the start of every call; cleared with
   `clear_kernel_cache()` for the valid run.
10. **Compilation is a real cost:** ~150 s per band kernel in a fresh build,
    ~4 min per band kernel per call when resuming in a session (tracing and
    lowering are never cached).
11. **Training round and stage-1 affine transport (AGN host, revision i,
    2026-10-05): ladder settled, affine transport negative.**
    - *Training round* (round 3 continued from the A/B start checkpoint:
      HMC, low-rank metric, length 0.25, slices on, 55 replicas fixed,
      200 sweeps, every second-half state kept → 100 × 55 × 16393):
      Λ = 22.2 (≥ 50 attempts per pair; round 2 with 24 sweeps gave 22.5) —
      encouraging stabilization over the states visited so far, not proof
      that the earlier rise 10.2 → 16 → 22.5 was only short-round error
      (Astra). Max pair rejection 0.74 (was 0.94); the weakest edges are
      in the cold half (β 0.21–0.43: acceptance 0.21–0.38), besides
      0.0012–0.0017, 0.009–0.012, 0.015–0.017 and 0.039–0.047 (0.32–0.38).
      5–6 s per HMC sweep late in the round; compile ~16 min of the first
      20-min call.
    - *0 round trips in 200 sweeps: expected; no round trip has been
      recorded on either image so far* (every earlier round also reports
      0; the "round trip every ~65 sweeps" figures were projections).
      Astra's check (20 000 simulated runs of the DEO schedule with this
      round's 54 edge acceptances, independent swap decisions and the
      driver's endpoint bookkeeping reset at each round): **99.6 % record
      zero trips in 200 sweeps**. The ~65-sweep figure was for the
      projected respaced 76-replica ladder and is a steady-state aggregate
      rate, not a waiting time after the reset; for this 55-replica
      profile the ideal steady-state spacing is ~92 sweeps, after a
      substantial start-up delay (a replica must first cross the ladder).
      Script: `scripts/pt_roundtrip_null.py` (Astra; reads the printed
      edge acceptances from a saved log). Not a prerequisite for the transport work. The
      projection's "warmup + 10 round trips" omits this start-up delay
      (to fix in `project_pt_cost`).
    - *Energy autocorrelation per slot* (`trace["V"]`, second half): lag 1
      0.01–0.76, lag 5 mostly ≤ 0.15, lag 20 ≈ 0; slower at β 0.0012–0.0021
      (lag 5 0.4–0.6) and 0.31–0.43 (0.25–0.40), the highest-rejection
      regions. **Descriptive only:** `trace["V"]` is recorded after swaps,
      so this measures the combined sampler at a slot (states arriving
      from neighbours included), not energy relaxation under the local
      kernel, which is what the round-trip theory assumes (Syed et al.
      §3.3). Separating them needs V just before and after the local
      update at the same β, or a short frozen-kernel run from
      representative states.
    - *Transport fit* (`fit_scene_pt_transport`, rank 8, coordinates of the
      β = 0.1 band, blocks 50/25/25, 4.5 min): every nonzero strength
      rejects every transport swap (Λ = 54 = N − 1); selection fell back to
      plain swaps (α = 0; the identity reproduces plain swaps exactly,
      22.12 = 22.12, as the tests require).
    - *Diagnosis (strength scan and per-edge table on the test block;
      narrowed after Astra's review):*
      1. **Centring flaw (real).** Locations are shrunk toward their
         global average while scales are adjusted separately, so a small
         scale change acts about a centre 1–2.5 × 10³ slot-σ away from the
         states and becomes a large unintended translation. (What matters
         is the difference between the neighbouring maps applied to the
         displaced states, not the distance alone.)
      2. **Mean correction: failed; cause not established.** Estimated
         neighbour mean differences |Δm/σ| ≈ 20–40 (norm over 16 393
         coordinates). This is *not* a measured 25:1 noise ratio: swap
         acceptance does not bound mean separation by ~1 σ without strong
         distributional assumptions, and the fitted σ is not a marginal sd
         (for a correlated Gaussian it gives σ_k² = √(C_kk / (C⁻¹)_kk)), so
         |Δm/σ| is neither a Mahalanobis distance nor a sampling-error
         measure. Noise is a plausible contributor; scale misspecification,
         correlations and unfinished relaxation remain alternatives. The
         gradient control variate made little difference either way.
      3. **Hot end (β ≤ 6 × 10⁻⁸): estimates jump wildly** (|Δm/σ|
         180–900). Small β alone does not make neighbouring targets
         identical (what matters is Δβ·V; acceptance there is 0.71–0.80),
         and bounded priors need not give heavy-tailed scores (a uniform
         prior through a logit has a bounded score), so the cause is open.
    - *Conclusion (narrowed):* **this estimator, regularization and map
      family failed on these states** — not "sample-estimated
      per-coordinate corrections cannot work". The failure justifies
      changing the map construction, not abandoning data-driven transport
      or concluding that local mixing limits the sampler. The test block
      has now informed the redesign; a final evaluation needs fresh data.
      Next: §5 "Transport after stage 1".
12. **Per-pixel curvature transport prototype (AGN host, revision k,
    2026-10-05): negative at every strength.** Coordinates of the
    β = 0.1 band's amplitude map; blocks 4096 × 4 built in 2.9 min; Q
    (prior + Jacobian) eigenvalues min / median / max −0.014 / 200 / 215
    (floored at 10⁻⁶ × max), H (likelihood GN) 2 × 10⁻¹⁴ / 1 × 10⁻⁵ /
    4 × 10³; gradients at the reference |g_q| 91, |g_V| 94,
    |g_q + g_V| 47 (the reference is not stationary in these
    coordinates). Strength selection on every second kept sweep of the
    first half (13 settings, 3.4 min): every nonzero strength raises Λ
    (plain 21.99; cold node 0.25 → 34.6, 1 → 41.6; middle node 0.25 →
    41.7; hot node 0.25 → 28.2, 1 → 29.8); selected strengths 0, 0, 0.
    Candidate reasons (not separated yet):
    - *Cross-pixel prior couplings omitted.* Q's median ~200 per
      coordinate is mostly the GMRF diagonal (4λ/s² in these units); the
      GMRF's collective (smooth) modes have far smaller precision, so the
      block surrogate makes each pixel ~70× too tight and gets the
      direction in which tempering changes the posterior wrong.
    - *Data-poor pixels and flat prior directions.* H is ≪ Q for most
      blocks (median 10⁻⁵), so most maps are nearly the identity, but in
      directions where Q is ~0 (floored) small βH changes produce large
      surrogate scale changes that the real (bounded, non-Gaussian) prior
      does not have — a plausible reason the hot node also hurts.
    - *Centres from a non-stationary reference:* one Newton step with
      block curvature from a point with |∇| = 47 in these coordinates.
    *Variant check* (25 evaluation sweeps from the second half; strength 1
    at the cold node only / at every node; plain Λ 22.03):

    | maps applied to | cold node only | all nodes |
    |---|---|---|
    | full surrogate | 41.69 | 51.94 |
    | scale only (no centre shift) | 40.48 | 51.92 |
    | centre only (no scale change) | 36.29 | 43.19 |
    | the 2 pixels where data curvature exceeds the prior's | 41.76 | 51.94 |
    | those 2 pixels, scale only | 40.52 | 51.92 |

    Only **2 of 4096 pixels** have likelihood curvature above the block
    prior curvature (the GMRF diagonal makes the prior ~200 per coordinate
    in these units). Maps on those 2 pixels alone (identity on the other
    4094 and on the shared parameters) do **all** the damage of the full
    family (41.76 vs 41.69; 51.94 vs 51.94); on the other pixels the maps
    are nearly the identity and change nothing. Centre-only and
    scale-only both fail, centre-only somewhat less.
    *Reading:* the 2 pixels are the bright core, where the posterior
    geometry is strongly state-dependent (§3, finding 3: the stars/AGN
    curvature goes from 0.009 at the reference to ~2 × 10³ at visited
    states), so a surrogate expanded at the reference is wrong exactly
    where it is not trivial; elsewhere the per-pixel surrogate has
    nothing to transport (prior-dominated as modelled; collective modes
    are absent from it). **Conclusion:** curvature maps from a single
    expansion point do not help on the AGN host — useless on the faint
    pixels, harmful on the core. Not established: whether the plain-swap
    barrier itself lives in the core parameters (a decomposition of the
    swap log ratio by pixel/region would say), and whether maps built at
    representative states per temperature (rather than at the reference)
    would work there.
13. **Plain-swap pilot, AGN host (revision k, 2026-10-05/06): no replica
    crossed the ladder.** Continued from the training round: round 4 (55
    replicas, 150 sweeps, Λ = 22.8) → 78 replicas, round 5 (Λ = 23.5) → 80,
    50 step-size sweeps, then 3,442 production sweeps at 9.0 s per sweep in
    hourly resumable calls (checkpoint resume worked throughout).
    Production: Λ = 23.66, pair rejection mean 0.30, max 0.41 (the ladder is
    well equalized); β = 1 acceptance 0.94 (0.80 during step adaptation:
    steps probably too small), lockstep 0.97, divergences negligible; β = 1
    bulk ESS at 3,055 sweeps min 101 (logmass[core]), median 607.
    **0 tours, 0 round trips.**

    | replica paths (3,442 sweeps) | observed | independent-swap null |
    |---|---|---|
    | tours / round trips | 0 / 0 | 34.6 / 34.3 (P[0] = 0.000) |
    | replica span, median (slots of 79) | 43 | 79 |
    | replicas that visited both ends | 0 | most |
    | MSD of slot at lag 10 / 100 / 1000 | 11.6 / 52.9 / 209 | 19.2 / 183 / 879 |
    | move persistence (same direction) | 0.71 | 0.76 |
    | replicas crossing an edge, β ≲ 0.012 | 31–37 | 65–78 |
    | replicas crossing an edge, β 0.02–0.8 | 41–57 | 69–80 |

    Null: DEO with the measured per-pair mean acceptances, independent
    swaps, the driver's bookkeeping, 200 simulations
    (`scripts/pt_roundtrip_null.py` logic). 27 replicas reached β = 1; the
    hottest temperature any of them visited is β = 0.0059 (slot 20), most
    only 0.015–0.05; 31 replicas visited the hot end. Log-likelihood rank z
    (V standardized per slot) followed along replicas: autocorrelation
    0.60 / 0.11 / 0.08 / 0.05 / 0.03 at lags 1 / 10 / 50 / 200 / 1000; the
    sd over replicas of their mean z is 0.16 (independent sweeps: ~0.02), a
    small but persistent per-lineage offset.
    *Reading:* swap acceptance overstates communication. The replica index
    walks are 3–4× slower (MSD at lag ≥ 100) than the independent-swap
    model, with no single barrier edge (crossing deficit everywhere,
    largest at the hot end), so the Λ-based round-trip projection is wrong
    by far more than the start-up delay. No replica connected β = 0 and
    β = 1 in production; reference-to-posterior communication is **not
    demonstrated**, which does not show the β = 1 samples are wrong (local
    moves and intermediate-temperature excursions still help), and 27
    visiting identities are not 27 independent draws. The minimum β of the
    β = 1 visitors are finite-run extrema selected by cold-end visitation
    (and say nothing about the order of visits): they do not establish a
    barrier at β ≈ 0.015. The acceptance-based trip projections (`Λ`,
    `project_pt_cost`) are optimistic benchmarks, not runtime forecasts:
    the independent-swap model assumes stationarity and efficient local
    energy exploration (Syed et al. 2022, §3.3), which high mean acceptance
    does not establish.
    *Astra's leading hypothesis (agreed):* slow state relaxation restricting
    temperature travel, possibly compounded by continuing equilibration;
    not yet distinguished from metastable structure. The z tail (0.05 at
    lag 200) accumulates over lags, and the replica-mean spread is ~64×
    the independent-sweep variance; but neither z autocorrelation measures
    fixed-β relaxation under the local kernel (fixed slots include swaps,
    replicas change temperature). Checks: (1) replica slot histories
    coloured by last endpoint, with edge acceptance, travel, endpoint
    penetration and V per time block (stationarity); lineage-class offsets
    of V and regional summaries at the same slot against a placebo split
    (structure); (2) a short controlled test with more local work between
    exchanges on a fixed ladder at matched wall time, with fixed-β energy
    relaxation from several representative states. Not first: a denser
    ladder (worst mean acceptance already 0.58).
    *Lineage classes (hot-end: visited slot 0, 31 replicas; β = 1: visited
    slot 79, 27; neither: 22).* Home ranges with continuous overlap: hot-end
    lineages hold ≥ 85% of the states up to β ≈ 0.01 and < 10% from
    β ≈ 0.04; β = 1 lineages hold ≥ 60% from β ≈ 0.45 and ~18% down to
    β ≈ 0.02; β 0.02–0.3 is shared by "neither" (~55%) and β = 1 lineages
    (~40%). Mean z at the same slot: hot/neither lineages in the cold
    quarter −0.4 to −2.3 (β 0.45–0.93), β = 1 lineages at β 0.006–0.02
    +0.6 to +1.7: lineages carry their fit with them and are pushed back
    toward their home range (partly by construction near the ends, since
    the classes select on endpoint visits). Regional summaries at the 25
    shared slots (β 0.016–0.32), hot-end minus β = 1 lineages in slot sd:
    per-slot max |offset| median 0.74 (placebo split by identity parity
    0.19); individual summaries 0.3–0.4 (placebo 0.06–0.10) with
    consistent signs: dust2 (all regions), dust4, dust1, tage,
    logzsol/logmass[core], log_hbeta_to_l5500 — largely the summaries with
    the lowest β = 1 ESS in this pilot. Graded memory in the local kernel's
    slow directions, no ≳ 1 sd separated groups: supports slow relaxation;
    small metastable structure not excluded.
    *Time blocks (5 × 688 sweeps).* Stationary energy population: mean
    pair acceptance 0.69–0.71 in every β range and block; mean V at
    β 0.043 / 0.32 / 1 within ~1% between blocks, no trend. Travel slows:
    slot MSD at lag 100 65 → 55 → 52 → 45 → 44 (null 183, i.e. ~4× slower
    late), plausibly lineages sorting into home ranges as memory builds
    (production started on a freshly respaced ladder); slow-summary drift
    not yet checked. Endpoint fronts: the highest slot reached by a
    reference-end lineage per block 28, 34, 37, 49, 62 (≈ √t growth), the
    lowest by a β = 1 lineage 39, 28, 28, 28, 23; "neither" lineages still
    hold part of slots 35–60 at the end. Extrapolated first
    reference → β = 1 tour ~5–6k sweeps (~14 h); a rough steady state with
    4× slower travel than the null would give ~1 round trip per ~280
    sweeps (~40 min) after that start-up — an order of magnitude, not a
    forecast.
    *Slow-summary drift (block means vs block 0, slot sd).* Block 0 differs
    from blocks 1–4 by ~0.3–0.6 in the slow directions (β = 1
    logmass[core] −0.3 to −0.6; dust2/dust4 at β 0.006–0.04 ±0.2–0.6),
    blocks 1–4 flat within noise: production was still settling for its
    first ~700 sweeps (discard as burn-in; part of block 0's higher MSD).
    Block 4 at β 0.32: tage +0.62, logmass[core] −0.85 — the block where
    the reference-end front first reached slot 62; first contact or a
    fluctuation, open.
    *Status of the β = 1 samples:* after the first ~700 sweeps a stationary
    sample of the region the cold end holds; usable for preliminary plots,
    not a validated global posterior (no reference-to-posterior
    communication shown).

## 4. Driver status and open issues

Implemented, driver tests pass on the server: budget/resume, timing split,
projection from group records, first ladder from reweighted draws, warmup
records, independence proposals, compilation cache. Untested on a real
run: preconditioner re-estimation.

**Revision 2026-10-05 (confirmed by the bounded check, §3.9a):**
- *Dual-averaging restart:* `mu = ln(10 ε)` (standard for a first guess)
  only in round 0; later phases re-adapt around inherited steps; a kernel
  switch restarts once from the averaged step (≥ 4 updates) or the phase's
  starting step; same-kernel resume keeps the adaptation state.
- *HMC calibration from settled NUTS sweeps:* second half of the NUTS
  sweeps, per slot only transitions with acceptance ≥ 0.5 and no
  divergence; this phase's sweeps when ≥ 4, else the previous round's (same
  metric only). NUTS counts tree work, so T stays a heuristic
  (`hmc_length_scale`).
- *HMC divergence* along the whole trajectory (as BlackJAX NUTS); not a
  like-for-like robustness comparison with NUTS.
- *Projection:* Λ from finished rounds; cost from the 32 latest
  non-compiling sweeps of the run's kernel (`cost_from`).
- *Kernel reuse within a session* (confirmed: later arms compiled nothing):
  same model, data, priors, preconditioners (e.g. via an in-memory
  `continue_from`) and emulator objects and the same `model.params`; not
  with `reestimate`; `clear_kernel_cache()` after editing model code. A
  checkpoint loaded from disk again recompiles.

**Revision 2026-10-05b (used in the A/B tests §3.9c–f):**
- *Metric adaptation* (`metric="diag"|"lowrank"`, `metric_rank` 16,
  `metric_window` 32, `metric_cutoff` 2, `metric_shrinkage` 5,
  `metric_max_stretch` 30). `_fit_metric` per slot: diagonal
  σ² = √(Var x / Var g), shrunk in log space toward 1; low rank from
  candidate directions (leading singular vectors of draws and of
  gradients, at most (n − 1)/2 so the projected covariances are determined
  by n draws), matrix geometric mean of C_x and C_g⁻¹ on their span,
  eigenvalues beyond the cutoff kept (rank 0 allowed), log-shrunk; no
  dense d × d matrices. Applied as u = σ ⊙ (z + U(s ⊙ Uᵀz)) outside every
  kernel; fixed within a phase, refit at ladder-round ends, mapped to the
  nearest old slot after respacing (identity across bands), reset by
  preconditioner re-estimation, frozen after the last ladder round.
  Fixed-length kernels recalibrate T with 4 NUTS sweeps after each change.
  All metric modes share one compiled kernel per kind, band and batch
  (rank-16 arrays, end-state statistics always returned).
- *MAMS* (`local_kernel="mams"`), §2.
- *Records:* `local_change` in every trace; `keep_warmup_states=k` keeps
  per-slot physical states (`rounds[i]["slot_states"]`) for the transport
  evaluation.
- *Bug fixed:* resuming used the checkpoint's step sizes, V, dual-averaging
  state (and now metric buffers) by reference and updated them in place;
  arms continued from one in-memory result therefore started from the
  previous arm's state (affects §3.9b). Resume now copies everything it
  updates; test `test_continuing_twice_from_one_result_is_identical`.

**Revision 2026-10-05c (Astra's review of the A/B snippet; used in §3.9c–f):**
`kernel_change` (per slot and summary: the gradient-based kernel alone,
from its start, i.e. after any accepted independence proposal, to its end,
before the slice moves) next to `local_change` (the complete local update:
independence proposal, kernel and slice moves; slice moves could explain
why displacement barely changed with trajectory length);
`hmc_calibration_min` (default 4) sets the minimum and forced number of
NUTS calibration sweeps. Snippet rules: Part A stops exactly at the start
of round 3 (stop after the remaining round-2 sweeps; assert round 3,
sweep 0, metrics fitted, cold slots non-identity), keeps warmup states;
scored sweeps are those where every cold slot ran the requested kernel and
nothing compiled; β = 1 reported separately from the cold band, on fixed
named summaries (tage, regional logmass, dust2, log_lagn_5500); elapsed
time per call measured separately from execution. A 24-sweep round gives
≤ 12 metric states per slot: a smoke test, not a verdict on low rank.

**Revision 2026-10-05d (used since §3.9d): one compiled kernel for all bands.**
The four bands' log-densities differed only in arrays (per-pixel blocks,
coarse matrices, shared-block factors, reference point and the log-Jacobian
there, the amplitude map's β), but each was its own closure and so its own
compilation (×4 per kernel kind and batch size). `build_log_posterior_fn`
now keeps those arrays in one pytree `P` and exposes
`log_posterior.parametric` (the same functions taking `P`, the build's own
`P`, and a structural signature); the usual closures bind their own `P`
(numerics unchanged). The amplitude transform takes `ln_beta` as an
argument. `replica_exchange(shared_kernel=True)` (default) compiles one
kernel per kernel kind and batch size when every band has a parametric
form with one signature and array shapes, and passes each batch its band's
`P` (batches stay per band: one HMC length per batch); otherwise per-band
kernels. Band k run through band 0's functions with `P_k` equals band k's
own density up to a constant (the delta-chi2 reference point), with the
same gradient and transforms (test
`test_scene_shared_kernel_reproduces_each_band`); one compile per kind and
batch size checked on toy targets (`test_one_compiled_kernel_for_all_bands`).
Whether moving the arrays out of the compiled program also shortens each
compilation is unmeasured (`jax_log_compiles`).

**Revision 2026-10-05e (used since §3.9d): equal batches across bands.** With
per-band batches the shared kernel saved little: the four bands had 19, 13,
15 and 7 replicas, padded to 24, 16, 16 and 8, so three sizes still
compiled (AGN host, 55 replicas). Now, with one shared kernel, the n
replicas form ⌈n / `batch_size`⌉ equal batches of consecutive temperatures
across band boundaries (padding < 1 replica per batch, one compiled size
per ladder); the kernel receives every band's arrays stacked (not
batched) and each replica's band index, and selects its band's arrays
once per call. HMC still runs one length per batch (the 0.75 quantile
protects the slower replicas where a batch straddles a band boundary).
Per-band batching is unchanged without sharing.

**Revision 2026-10-05f (tested §3.9e: unstable, off by default; rework pending): trajectory length without NUTS.**
`hmc_length="adapt"` (default `"nuts"`): no NUTS sweeps or NUTS compile.
Integration times start at π/2 per slot (half period of a unit Gaussian in
well-whitened coordinates); after every warmup sweep each batch's time is
multiplied by exp(0.3 · clip(a − 1, −1, 1)), where `a` is the growth
exponent of the squared kernel displacement with the integration time
(ε·L, the per-sweep ±50% jitter supplying the spread), regressed per
summary over the last 10 sweeps and averaged over the slower half of the
summaries. Computed from the phase's own records (exact resume), frozen for
production, kept across metric changes; `hmc_length_scale` ignored. Tests:
moments with no NUTS sweep anywhere; exact resume (MAMS, low-rank metric,
adaptive length). Also since e: low-rank ↔ diag keeps the fitted diagonal;
progress bars end at `stop_after_sweeps`.

*Equal batches and GPU memory (2026-10-05):* on the TNG galaxy (63
replicas, `batch_size` 32) equal batching gave 2 × 32 replicas, larger than
any per-band group had been, and the HMC kernel ran out of GPU memory (a
2.25 GiB allocation, ~75 MB of gradient intermediates per replica). Use
`batch_size=16` there (4 × 16; no per-chain speed loss beyond ~16 measured on
the AGN host). Out-of-memory in a kernel call now raises a MemoryError
naming the batch size; the checkpoint continued from is unchanged.

**Revision 2026-10-05g** (bookkeeping, no numerical change): the edits made
after f under f's label: `batch_length` rename (pickling), the slice-move
status in the start line, low-rank ↔ diag keeping the diagonal, the
MemoryError wrapper, the progress bar ending at `stop_after_sweeps`.

**Revision 2026-10-05h (Astra's review; untested): cost projection.**
`project_pt_cost` charged all batch time to leapfrog steps, so slice moves
and other fixed work scaled with the trajectory length in the projection.
Each batch call's seconds per padded replica are now fitted as fixed +
per-step cost against its leapfrog steps (`_batch_cost_model`, least
squares, both non-negative; pooled over bands with the shared kernel; all
per-step when the lengths have no spread). Batch records now carry the
kernel kind and configuration (kernel, metric mode, slice moves); the
projection uses only sweeps of the active configuration (older records:
kernel kind only, flagged in `cost_from`). Projections in §3 made before h
are provisional.

**Revision 2026-10-05i (untested): transport swaps, stage 1 (affine).**
New module `jax_pt_transport.py`: `fit_pt_transport(result, target)` /
`fit_scene_pt_transport(result, obs, model, sm, ...)` fit the family from
one round's kept states (time blocks fit / select / test) and return it
with a report (Λ plain vs transport on the selection and untouched test
blocks, per-edge acceptance, selection table); `evaluate_pt_transport`
scores a family on any round's kept states (e.g. an independent run).
Driver: `replica_exchange(transport=family | "inherit" | None,
transport_probability=0.5)`; per sweep records `swap_prob_plain`,
`swap_prob_transport`, `swap_transport`, `transport_seconds`; the family is
stored in the result (inherited on resume); not combined with
re-estimation. Scene bands gained `parts` (log_ref and V in one transform
evaluation). Design and its review in §5 ("Transport-assisted swaps").
Tests (`tests/test_pt_transport.py`): identity = plain swap in nonlinear
band coordinates; involution with ln r changing sign; exact Gaussian
transport accepted always; β = 1 moments under deliberately wrong maps;
V/summary caches after accepted transports; exact continuation with the
inherited family; fit on held-out sweeps.

**Revision 2026-10-05j/k (untested): curvature transport prototype** (k: strengths per pair, below).
`build_scene_curvature_transport(result, obs, model, sm, ...)`: per-pixel
blocks of the likelihood Gauss–Newton curvature H and of the prior/Jacobian
curvature Q at the reference (`estimate_gn_block_diag_imm_fast`, data term
only / prior terms only), gradients of both parts at the reference, in the
coordinates of one band's amplitude map without its linear preconditioner
(new scene-target entry `coordinate_bands`); `curvature_family` (kind
`"blocks"`): per pixel P_β = Q + βH, centre one Newton step μ_β = y0 +
P_β⁻¹(g_q + β g_V), map T_p(y) = μ_j + L_j⁻ᵀ L_iᵀ (y − μ_i), shared
parameters unchanged; strengths α at a few β nodes (default 10⁻⁴, 10⁻²,
1; linear in ln β), applied **per pair**: pair (k, k+1) uses the
surrogate's transport from β_k to β_k + α(β_{k+1} − β_k) (α = 1: full;
α = 0: identity, the plain swap; monotone in between). A first version
applied α per slot as an effective temperature 1 + α(β − 1); with α
varying along the ladder that effective temperature is not monotone in β
(neighbouring maps then point the wrong way), and the selection test
caught it (the exact family made swaps worse at partial strength).
`select_transport_strength(family, result, target)`: coordinate-wise over
the nodes on selection sweeps (default every second kept sweep of the
first half), then plain vs transport on the evaluation sweeps (default
second half). Driver: `_transport_maps` / `_make_transport_pairs(band,
kind)` take per-slot map arrays as dicts (affine or blocks). Tests: zero
strength = plain swap and involution (nonlinear coordinates), exact
block-Gaussian transport always accepted, β = 1 moments under a wrong
surrogate in the sampler, strength selection on held-out sweeps.

**Revision 2026-10-06a (untested): fixed-temperature relaxation diagnostic.**
`replica_exchange(..., exchange=False)`: no swaps (production only; raises
if the call would start in warmup). `fixed_temperature_start(result, slots,
theta, match_steps=True, burn_in=0)`: a production-phase `continue_from`
whose replicas are chains at the temperatures of `slots` (repeats allowed;
slot 0 stays the reference), started from any states (e.g. rows of
`ladder_samples`), each with its slot's step size, adapted metric and
integration time; independence proposals off, per-sweep records empty.
`match_steps`: integration times set so that the result's
`hmc_length_scale` reproduces each slot's median production leapfrog count
(production batches mix temperatures, so a per-slot batch would otherwise
use a different count); another `hmc_length_scale` scales it. States
without `V` are evaluated on resume. Test: chains keep their temperatures,
step sizes and leapfrog counts, nothing swaps, β = 1 chains started from a
hotter slot's states recover the posterior mean; warmup with
`exchange=False` refused.

**Revision 2026-10-06b (untested): temperature-aware shared coupling, and
adaptation without swaps.**
- `estimate_gn_block_diag_imm_fast(..., shared_coupling=True)` accepts
  β ≠ 1: β weights the data in the per-pixel compensation fit
  (`G_i K_i ≈ h_i`, damping by the prior unchanged, so K shrinks toward 0
  as the data weaken) and in S_data / A_cond. New
  `coupling_min_curvature`: floor the eigenvalues of S there (as
  `estimate_shared_block`'s `min_curvature`) instead of the relative
  jitter — the old excessive-scale failure for a shared parameter without
  data dependence (e.g. an AGN centre) now gives unit scale. The
  compensation fit's damping now uses the amplitude map's bijection
  curvature (previously the plain bijection's). K is fitted in the
  current sampling coordinates (the amplitude map already carries part of
  the shared dependence), i.e. it describes the remaining coupling.
- `build_tempered_preconditioners(..., shared_coupling="photometric")`:
  per band, the coupled shared block from the same GN call as the
  per-pixel blocks (S = GN data + PSD-projected exact prior along
  e_s − K e_s, floored at 1); coarse correction rebuilt on it. Default
  `"block"` (unchanged: `estimate_shared_block`, K = 0). Prints the
  compensation residual |h − GK|/|h| and the step gains per band.
- `exchange=False` now also in warmup (for a `fixed_temperature_start`):
  fixed ladder (no respacing), ladder rounds still adapt step sizes,
  NUTS-calibrated integration times and the metric.
  `fixed_temperature_start(..., phase="warmup")`: fresh warmup (no metric,
  no integration times, no earlier rounds) for new coordinates
  (`preconditioners=` on the continuing call).
- Tests: `test_scene_tempered_photometric_shared_coupling` (K ≠ 0 at both
  temperatures, smaller at β = 0.01, S ≥ 1, same per-pixel blocks as the
  uncoupled build; replica exchange in the coupled coordinates;
  fixed-temperature warmup without swaps keeps the ladder and calibrates
  integration times; measurement chains from it).

Open:
- **Compilation not separated from the compiling call's execution**
  (deferred, user): exact split by ahead-of-time compilation; (b) one
  kernel for all bands would cut compilation further.
- **Copied states after respacing** inflate early swap acceptance; the
  second-half rule covers it only if rounds are long enough.
- **Bridge-preconditioner mismatch** with an omitted spatial prior
  (irrelevant while both images use exact prior draws).
- Deferred: (d) denser cold-end bands.

## 5. Next steps, open tests, path to production

*Historical as a work order since 2026-10-06:* the active plan is
`new_plan.md` (compensated collective moves). The steps below record how the
investigation got there; their results stay valid as background.

**Next steps (in order).**
1. Server: `test_replica_exchange.py` and `test_amplitude_map.py` on
   revision 2026-10-05d (MAMS and metric variants, shared kernels, the
   parametric log-posterior); the regional NUTS tests too, since
   `build_log_posterior_fn` changed internally.
2. Done (§3.9c–e): metric/MAMS check on both images. Low-rank metric:
   AGN host 1.9–5.5×, TNG galaxy ~1.5× per minute on the slow summaries;
   the diagonal alone helps only on the AGN host; MAMS ≈ HMC with the
   metric. Default for the continuation: `metric="lowrank"`. Adaptive
   trajectory length needs rework (§3.9e). Next quick test: slice moves off.
3. Slice moves (§3.9f): keep on — without them tage (the slowest summary)
   loses on both images; cost negligible on the AGN host, ~1/3 of a TNG
   sweep → make them cheaper later rather than remove them.
4. **Transport paused (user + Astra, 2026-10-05).** Two constructions
   failed on the AGN host's stored states: the stage-1 affine family
   fitted from states (§3.11) and per-pixel curvature maps from the
   reference (§3.12). This pauses transport development; it does not show
   that transport fails in general (the curvature surrogate omits the
   collective spatial couplings; maps built at representative states were
   not tried). A successor needs a substantive redesign, informed by the
   pilot below. The code stays (`jax_pt_transport.py`, `transport=None` by
   default). Adaptive trajectory length is deferred during the pilot so
   its interpretation stays clear.
5. **Now: budgeted, resumable plain-swap pilot on both images** (AGN host
   first, overnight; then the TNG galaxy). HMC, `metric="lowrank"`,
   NUTS-calibrated length 0.25, slices on, independence proposals, no
   transport. AGN host: continue from the training round (round 3 done,
   Λ = 22.2): two more ladder rounds of 150 sweeps with `n_replicas="auto"`
   (round 4 on 55 replicas, then respaced to ~76), 50 step-size sweeps,
   then production with everything frozen, in resumable calls with
   checkpoints. Record: Λ per round and the bottleneck location; in
   production round trips and tours with physical change (`pt_report`:
   tour jump vs sweep jump), β = 1 samples (every 5 sweeps) and every
   replica's state every 50 sweeps (fresh states for any later transport
   evaluation), ESS per elapsed time of the regional summaries if the
   segment is long enough. Interpret round trips with the start-up delay
   (identities reset at the start of production; first round trips need
   a passage across the ladder, §3.11).
   *AGN host done (§3, finding 13):* 0 tours / 0 round trips in 3,442
   production sweeps against ~35 each expected from the measured swap
   acceptances; replica walks 3–4× slower than the independent-swap model.
   Lineage classes (finding 13): graded lineage memory in the slow
   directions (dust, core, AGN lines, tage), no separated groups → slow
   relaxation. Time blocks: stationary energies, travel slowing, first
   ~700 sweeps still settling in the slow summaries.
   **Next (Astra, agreed 2026-10-06): fixed-temperature relaxation screen
   (~45 min) before any full-ladder arm.** No exchanges, frozen ladder and
   adaptation (revision 2026-10-06a). Target slots near β 0.006, 0.02,
   0.1, 1; at each, 8 chains started from states of the slot 8 below and 8
   from the slot 8 above (8 below and 16 below at β = 1), stored
   `ladder_samples` after burn-in — displaced starts mimic what a replica
   must absorb after travelling, with offsets large enough to track
   (lineage-history starts at the same slot differ by only 0.3–0.4 sd).
   Arms at equal wall time (10 min after compilation, same starts):
   baseline length (repeated updates also show what `n_local` 2, 4, …
   would buy), `hmc_length_scale` 0.5, `slice_patterns_per_sweep` 20.
   Recorded after every update: offsets of V (z) and the slow summaries
   (dust2, dust4, tage, logmass[core], log_hbeta_to_l5500) from the target
   slot's stationary pilot mean; acceptance, divergences.
   Decision: memory gone within a few updates at acceptable cost → that
   setting against a control on the full ladder, bounded; longer
   trajectories better per second → prefer them to repeated short ones;
   memory barely changes → stop adding local work, work on the coupled
   slow directions (coordinates, joint moves), or the reference/path.
   The 4-arm overnight full-ladder test is shelved until the screen says
   which setting deserves it. Not first: more replicas.
   *Screen result (AGN host, 2026-10-06): memory barely changes → stop
   adding local work.* 64 chains (4 slots × 2 start groups × 8), 10 min
   per arm. Base 6.9 s per update, `hmc_length_scale` 0.5 9.9 s (1.43×
   for 2× length), 20 slice patterns 16.6 s (2.4×: not "almost free"
   here). Offsets from the pilot's stationary slot mean (slow |d| = mean
   |offset| of 6 slow summaries, noise floor ~0.28; V z):

   | target β | start | slow \|d\| start → 64 updates | V z start → 64 |
   |---|---|---|---|
   | 0.006 | 8 slots hotter | 1.1 → 1.5 | −13.8 → −5.8 |
   | 0.006 | 8 slots colder | 0.9 → 0.5 | +4.4 → +0.8 |
   | 0.02 | 8 slots hotter | 2.4 → 2.2 | −5.6 → −2.4 |
   | 0.02 | 8 slots colder | 0.5 → 0.5 | +2.2 → +0.7 |
   | 0.1 | 8 slots hotter | 0.5 → ~0.3–0.6 (floor) | −8.4 → −0.1 (8 updates) |
   | 0.1 | 8 slots colder | 0.2 → floor | +3.5 → −0.1 |
   | 1 | 16 slots hotter | 2.3 → 1.6 | −11.1 → −1.5 |
   | 1 | 8 slots hotter | 1.4 → 1.4 | −5.5 → −1.8 |

   V recovers partly within a few updates (fast directions); the slow
   summaries keep most of their offset for ~85 updates when the start is
   hotter than the target (except at β ≈ 0.1, which relaxes in ~8
   updates); colder starts relax much better (asymmetry: moving a state
   toward β = 1, into a narrower data-dominated configuration, is the
   slow direction). Matched wall time: length 0.5 slightly better on the
   slowest groups (9 min: 1.29 vs 1.65 at β = 1 from 16 hotter; 1.02 vs
   1.35 at β 0.006), slightly worse elsewhere, mostly within noise; slices
   no better at 2.4× cost. Repeated base updates already show what
   `n_local` 2…64 would buy: not enough. Caveat: the stationary means come
   from the pilot (not well mixed), but the hot-started chains' V is still
   rising at 64 updates, so they have not finished relaxing regardless.
   *Per-summary decomposition (base arm; start → mean of the last 10
   updates, slot sd; \* = shared parameter):* the stuck offsets are
   galaxy-wide modes — a shared parameter with a same-sign shift of a
   pixel field in all three regions:

   | target | start | largest remaining offsets |
   |---|---|---|
   | β = 1 | 16 slots hotter | dust1\* +53 → +44; logmass core/mid/outer +7 → +5; dust2 +2 → +1 |
   | β = 1 | 8 slots hotter | dust1\* +33 → +33; logmass +4 → +4 (all regions); dust2 +1 → +0.8 |
   | β 0.02 | 8 slots hotter | dust2 all regions +6.9 → +5; dust_index\* +3 → +2.5; logmass +0.5 → +2 |
   | β 0.006 | 8 slots hotter | dust4\* +2.0 → +2.2; dust2 all regions +1.7 → +2.0; dust_index\* −4.4 → −1.3 |
   | β 0.1 | 8 slots hotter | tage\* +1.8 → +0.9; logmass all regions → −1.3 (relaxing) |

   *Reading:* the slow direction is the **shared-vs-pixel ridge** (dust1 or
   the attenuation-curve shape against every pixel's mass/dust). The
   tempered preconditioners scale the shared parameters by
   `estimate_shared_block`, i.e. `shared_coupling` with K = 0 —
   conditional curvature with pixels held fixed, "the shared-pixel ridge
   (the marginal) is left to the sampler" (its docstring); slice patterns
   shift one spatial field with the shared parameters fixed. Neither can
   follow the ridge, which explains the screen. Caveat: dust1's slot sd at
   β = 1 comes from the pilot's own β = 1 chain (underestimated if dust1
   barely moved there), which inflates +33–53; the mismatch itself is real
   (states from β 0.3–0.7 carry a very different dust1 and cannot shed it),
   consistent with round 5's worst pair at β 0.95–1.
   *Candidate:* `shared_coupling` with K ≠ 0 per temperature
   (`estimate_gn_block_diag_imm_fast(..., shared_coupling=True)`: a shared
   step carries each pixel's photometry-level compensation); parked for
   single-chain NUTS, built at one reference (risk: the dust1 shift is
   large, the ridge may curve). *Astra (agreed):* test K = 0 vs K ≠ 0,
   not a production default yet; "the slow direction **is** the ridge" is
   stronger than shown (a plausible coupled direction; whether a fixed
   linear compensation speeds movement along it is the test), and "neither
   can follow the ridge" overstates it — HMC can move along coupled
   directions without explicit K, only inefficiently, and the amplitude
   map already carries part of the shared dependence, so K must describe
   the remaining coupling in the current coordinates. Required code
   (revision 2026-10-06b): temperature-aware estimator, coupled block in
   `build_tempered_preconditioners`, unit-scale floor for weak shared
   directions, coarse correction rebuilt on it.
   **Test (relaxation screen 2):** targets β ≈ 0.02 and β = 1, displaced
   starts as before (8 chains each from 8 slots hotter and 8 colder; 8 and
   16 hotter at β = 1). Two arms, identical protocol: K = 0 (the pilot's
   preconditioners) and K ≠ 0; each re-adapts in its own coordinates on
   16 home-state chains per target without swaps (rounds of 30 and 60
   sweeps with metric fits, 30 step-size sweeps, NUTS-calibrated lengths),
   then the displaced chains run 10 min with those settings. Judge by
   physical relaxation per second (slow summaries, V) and stability
   (acceptance, divergences), not predicted step gains.
   *Result (2026-10-06): K ≠ 0 neutral — no gain, no harm.* Build: the
   compensation removes 85–93% of the shared parameters' photometric
   effect (median |h − GK|/|h| 0.077 / 0.066 / 0.09 / 0.15 at β 1 / 0.1 /
   0.01 / 0.001; step gains 0.56–2.4 at β = 1, ≤ 1.1 below; 4–6
   eigenvalues of S floored at 1 per band). Adaptation without swaps
   worked in both arms (rounds 0/1/step: 22 + 10 + 4 min; round 0 is NUTS
   from an identity metric, ~400 leapfrog), 0 divergences, acceptance
   0.88–0.92, β = 1 step 0.068 (K = 0) vs 0.061 (K ≠ 0), 3.3–3.4 s per
   update with 32 chains. Relaxation at matched wall time
   indistinguishable: β = 1 from 16 slots hotter, dust1 +105.7 → +92.1
   slot sd and logmass +11.3 → +10.6 in **both** arms, V z ≈ −3 to −4 after
   10 min in both; from 8 slots hotter K slightly better on logmass/dust2,
   slightly worse on dust1; at β 0.02 from 8 slots hotter K = 0 slightly
   better (dust2[core] +2.2 vs +2.8, tage +0.8 vs +1.2) — all within noise.
   A fixed linear compensation at the reference does not speed up these
   modes; `"photometric"` stays an experimental option, not pursued.
   *Open:* the β = 1 states from β ≈ 0.3–0.7 sit ~100 slot sd away in dust1
   (logmass ~10 sd higher everywhere) and do not move in 10 min under
   either coordinate system, with a persistently worse fit. Either
   (a) dust1 is pinned near a prior bound at β = 1 (tiny slot sd;
   approaching a bound in transformed coordinates is a long walk), or
   (b) a separate, worse dust1–logmass basin the hotter states fall into.
   Check: physical dust1 values and bounds at the pilot's cold slots vs
   the chains, V offset in nats.
   *Answer: (b), a separate basin — dust1 is bimodal along the cold half
   of the ladder.* dust1 prior uniform 0–8:

   | | dust1 | logmass[core] |
   |---|---|---|
   | pilot β = 1 | 0.08 ± 0.07 (5–95% 0.005–0.21), at the lower bound | 6.57 ± 0.06 |
   | pilot β = 0.69 | mean 1.05, 5–95% 0.01–6.5 (mostly low, high tail) | 6.74 ± 0.24 |
   | pilot β = 0.41 | mean 4.26, sd 2.98 (> uniform's 2.31), 5–95% 0.05–7.65: both ends | 7.10 ± 0.28 |
   | β = 1 chains from β 0.41 states, 10 min | 7.0 → 6.1, now 4.1–7.8 (still high) | 7.29 → 7.24 |

   A narrow low-dust1 basin at the lower bound (the β = 1 chain) and a
   broad high-dust1 basin with ~0.6–0.7 dex more mass in every region,
   ~30 nats worse in V at β = 1 (V sd there 10.1 nats; the chains' V was
   still rising, so the final gap is uncertain). At intermediate β the
   broad basin's prior volume compensates its worse fit; toward β = 1 the
   narrow one takes over: a first-order-like transition along the path.
   Crossing it needs a replica to switch basins locally (dust1 by ~6 with
   every pixel's mass), which HMC, more local work and the fixed linear
   compensation cannot do — consistent with all three screens and with
   the restoring force on lineages. The lower bound adds only a few units
   of distance in the sampler coordinates. Confirmation pending: P(basin)
   per slot and basin switches along replica paths in the pilot trace.
   *Confirmed (pilot production after burn-in, every 5th sweep):*

   | β | P(dust1 < 1) | logmass[core] low / high basin |
   |---|---|---|
   | 0.03–0.25 | 0.02–0.04 | 6.86–7.01 / 7.28 |
   | 0.32 | 0.10 | 6.77 / 7.29 |
   | 0.45 | 0.41 | 6.71 / 7.28 |
   | 0.57 | 0.62 | 6.66 / 7.28 |
   | 0.73 | 0.91 | 6.63 / 7.27 |
   | ≥ 0.93 | 1.00 | 6.58 / — |

   Basin switches (dust1 < 1 ↔ > 3) along replica paths: 3,570 in 2,745
   sweeps — 2,613 at β < 0.01, 955 at 0.01–0.1, 2 at 0.1–0.3, **0 above
   0.3**, i.e. none where the basins coexist. A round trip needs a replica
   to switch in the hot part, climb β 0.1–0.3 as one of the 2–4%
   low-basin states and pass the transition without switching. The
   ladder is fine (acceptance 0.7 per pair); the path from this prior to
   this posterior passes through a regime the broad high-dust1 basin
   dominates.
   *Astra's review (accepted):* the evidence supports a serious
   interaction between path, basin geometry and local dynamics, not the
   path as sole cause; "first-order-like" is a description, not a
   confirmed equilibrium transition (occupancies come from the same poorly
   communicating run); "local kernels can't fix it" holds only for the
   tested settings and budgets; a replica need not switch basin to cross
   (it can stay low throughout — the difficulty is generating and
   transporting low states); the ~30-nat gap does not give basin weights
   (prior × likelihood integrated per basin, chains still relaxing).
   A variational reference keeps the target exactly
   (π_β ∝ q^{1−β}(pL)^β, V = log p + log L − log q, Jacobians included);
   its risk is coverage: a Gaussian fitted to the cold chain may only
   refresh the low basin, and the stabilized second leg preserves a route
   without guaranteeing traffic (its restart-rate result assumes efficient
   local exploration). Other directions: learned global proposals spanning
   both basins (mixtures/flows, exact MH), gradual collective proposals
   with relaxation (NCMC), neural transport PT, optimized nonlinear paths.
   **Feasibility criterion before any driver rewrite: effective
   communication between the alternatives**, not more round trips from a
   reference fitted to the cold chain.
   *Offline test (proposed):* learned subspace proposals — radial hats of
   every spatial parameter + every shared parameter (~40 dims, fixed
   linear decomposition, fine-scale remainder kept, exact MH against the
   full tempered posterior), Gaussian mixture fitted unsupervised to
   stored states at β 0.25–1; cross-basin acceptance in both directions at
   β 0.32 / 0.45 / 0.57 / 0.73 / 1 on stored states; "shared only"
   ablation.
   *Revised after Astra's review (adopted):* fit and evaluation on
   time-separated blocks of snapshots (fit on the first half after
   burn-in, evaluate on the second, with a gap); standardized coordinates,
   basis rank and conditioning reported, 5 mixture initializations.
   Reported per starting basin: proposal frequency of a crossing,
   acceptance given a crossing, **crossing yield per proposal**
   (mean of 1{crossing}·α over all proposals), expected crossings per
   1000 proposals and measured time per proposal. Rejections explained:
   out-of-bounds proposals rejected before any forward evaluation (never
   clipped), with the parameters responsible; for valid crossings the
   prior, β·log-likelihood and proposal-density terms separately. β = 1
   high → low only on the screen-2 displaced states (unequilibrated:
   proposal behaviour, not transition rates or weights). No fixed
   thresholds and no "failure ⇒ flows": a low yield shows only that this
   fitted marginal proposal with a fixed remainder fails (causes to
   separate: bounds, pooled temperatures, Gaussian fit, missing
   directions, remainder dependence); a useful yield justifies a short
   online test showing repeated communication from different starting
   states, not basin weights.
   *First result (the pre-revision cell: pooled fit on all post-burn-in
   states, no time split, no breakdown):* the unsupervised mixture finds
   the two basins (hats + shared, 25 dims: 2 components, dust1 6.12 /
   0.12, weights 0.43 / 0.57; shared only, 9 dims: 3 components), but the
   proposals are rejected **even within a basin**: hats + shared,
   crossings ≤ 1e-140 and same-basin ≤ 1e-52 (β = 1: ~1e-301); shared
   only, crossings 0 and same-basin at best 7e-3 (high→high, β 0.45),
   3e-5 at β = 1. As built the move cannot measure crossing. Candidate
   causes: pooled temperatures (proposals several times too wide at
   β = 1: logmass[core] sd 0.28 at β 0.32 vs 0.06 at β = 1, hundreds of
   nats over 25 dims) and dependence of the kept remainder on the coarse
   coordinates. Next: the revised cell (term breakdown) plus mixtures
   fitted per temperature (slot ± 2, training block). Per-temperature
   same-basin success with crossings still ~0 → the remainder blocks
   crossings; same-basin still ~0 → one-shot subspace jumps are too large
   even within a basin. Either way the next candidate is gradual moves
   with relaxation (NCMC): screen 1 showed fast directions recover within
   a few updates (V z −13 → ~−5 in 8) while the slow coordinates do not,
   which is the condition NCMC exploits (drive the slow coordinates in
   small steps, relax the rest with HMC, accept the whole path exactly).
   *Revised cell + per-temperature fits (time-split; fit on sweeps
   700–1900, evaluate on 2150–3400):* one-shot subspace proposals fail at
   every temperature, within a basin and across. Term breakdown of the
   valid proposals: **β·Δlog-likelihood dominates** — hats + shared −270
   to −11,000 nats (median, by slot), shared only −2,000 to −29,000; prior
   tens of nats (0 for shared only); proposal-density ratio a few nats.
   Same-basin acceptance ≤ ~1e-3 (shared only, high → high at β 0.32),
   mostly ≤ 1e-15. Per-temperature mixtures (slot ± 2, mostly one
   component by BIC) do not help → pooling was not the cause. Bounds:
   ~98% of hats + shared proposals leave the prior box, nearly all through
   `log_lagn_5500` (smooth physical shifts push its bound-adjacent pixels
   out); shared only ~36% (tage, tau, agn_blr_fwhm). The mixtures still
   find both basins unsupervised (2 components, dust1 0.10 / 6.14).
   *Reading:* given the pixel fields, the shared parameters are pinned far
   more tightly than their spread across states; replacing the
   collective coordinates with the remainder fixed costs 10³–10⁴ nats.
   This rules out the fitted marginal proposal with a fixed remainder,
   not moves that let the remainder follow. Any collective move must act
   in the sampler's bijection / amplitude-map coordinates, not physical
   ones (bounds). Rough NCMC scale: dissipation ~C/N for N fully relaxed
   steps with C ≈ 10³–10⁴ nats → ~10³ relaxed steps per crossing attempt,
   assuming no barrier along the path (not measured).
   *Options for Astra:* (a) NCMC in the collective coordinates at fixed
   β; (b) a path on which neither basin is a tiny minority at
   intermediate β — e.g. a reference covering both basins (mixture over
   the collective coordinates in unconstrained coordinates × prior for the
   rest), exact density and draws required; (c) accept slow PT mixing and
   estimate the basin weight separately (conflicts with the one-sampler
   goal unless automated). My recommendation: (b) first, (a) if (b) cannot
   be made exact. Note: the ladder already provides a relaxed path between
   the basins (thousands of switches at β < 0.1); it fails because the
   low basin is a 2–4% minority over β 0.03–0.25 and its replicas must
   travel ~40 slots.
   *Astra (on the first output; adopted):* stop this mixture-proposal
   approach before any online integration; the mixture approximates the
   marginal q(z) while the move needs the conditional p_β(z | r). Decide
   the next intervention from a rejection breakdown per proposal class,
   especially low → low: bounds dominate → repair coordinates/support;
   likelihood dominates within a basin → conditional compensation or
   gradual collective moves with field relaxation; prior dominates →
   identify the violated prior terms. Also report the best log acceptance
   ratio, not only means, and nonfinite evaluations. The revised cell
   already gives bounds (hats: ~98%, log_lagn_5500; shared only: ~36%)
   and the crossing-term quantiles (likelihood dominates); pending: the
   same-basin breakdown, best log ratio and nonfinite fraction (small
   cell, pooled 2-component mixtures, β 0.45 / 0.57 / 1). The
   both-basin reference stays an option alongside NCMC, not the default:
   whether a full-state reference would work is not established.
   *Same-basin breakdown (pooled 2-component mixtures, evaluation block):*
   shared only — low → low median log r −1,642 / −1,515 / −3,126 at
   β 0.45 / 0.57 / 1, **best** −25 / −78 / −52; high → high (β 0.45)
   median −969, best −17; crossings median −2,800 to −12,500, best −743
   (low → high), −6,233 (high → low). Prior term 0, proposal-density
   ratio a few nats, no nonfinite evaluations; 30–46% out of bounds
   (tage, tau, agn_blr_fwhm). Hats + shared 97–100% out of bounds
   (log_lagn_5500: 13% of its pixels within 0.1 of the floor at 4,
   proposals push 28–37 below it; the floor is the radial prior's "off"
   value, so the far pixels sit there by design — harmless for the
   sampler, only an edge for physical-space proposals). By Astra's rule:
   **likelihood losses dominate even within a basin** (no proposal within
   17 nats of acceptance) → not a cheap conditional fix; gradual
   collective moves with field relaxation (NCMC) are the leading
   candidate. Floors: logmass and log_lagn_5500 at 4 → 4096 × 10⁴ ≈ 4×10⁷,
   negligible for totals.
   *Running:* screen-2 chains extended 1 h at fixed β (no swaps) to see
   whether the β = 1 high-basin chains settle and at what fit gap (stakes
   of the barrier at β = 1). Next: TNG galaxy plain-swap pilot (same
   barrier type at its β 0.01–0.1 bimodality?); NCMC design for Astra.
   *NCMC draft, revised after Astra's review (not built).* A collective
   move at fixed β, per replica, in the coordinates z where the replica's
   kinetic metric is the identity (band coordinates u → adapted metric:
   `u = sig·(z + U s Uᵀz)`, linear, so a direction in u maps to z exactly).
   - **Direction (automatic, regularized):** at a coexistence temperature,
     cluster stored warmup states (unsupervised mixture on the regional
     summaries); Δ = difference of the cluster means of the full states in
     the band's u, estimated on two separate time blocks; components that
     do not reproduce between the blocks are dropped or shrunk (a raw
     16k-dimensional mean difference carries noise from thousands of
     weakly constrained pixels, as in the transport work). Fixed after
     warmup; d = Δ_z / |Δ_z|, P = I − d dᵀ.
   - **Move (Nilmeier et al. 2011, §4.1):** sign s = ±1 with probability ½,
     independent of the state; palindromic protocol K, P_1, K, …, P_T, K with
     translations P_t: z ← z + sΔ_z/T (unit Jacobian) and K = n_relax
     **constrained HMC** updates: fresh momentum projected with P, the force
     projected with P at every leapfrog step, ordinary Metropolis correction
     on the projected Hamiltonian, momenta discarded afterwards — this
     samples the complement with the collective coordinate fixed and is
     reversible w.r.t. π_β. No slice moves inside the protocol. Work
     W = Σ_t [log π_β(z before P_t) − log π_β(z after P_t)] with the full
     tempered density in z (prior, βV, all Jacobians); accept the endpoint
     with min(1, e^{−W}), else keep the start. With n_relax = 0 and T = 1
     it is the ordinary Metropolis translation (a test).
   - **Interpretation:** W contains the endpoint free-energy difference as
     well as dissipation; a persistently large W can mean insufficient
     relaxation, an unsuitable direction or displacement, an unfavourable
     endpoint, or difficult intermediate conditionals — not uniquely a bad
     path. At β = 1 rare low → high acceptance may be correct; success does
     not require symmetric crossing rates. (No cost prediction: the
     one-shot losses of the mixture test do not calibrate a dissipation
     law.)
   - **Staged tests:** (1) toy target with two basins coupled to a field,
     known moments and basin weights; the no-relaxation limit reproduces
     the Metropolis translation; (2) one coexistence temperature
     (β ≈ 0.45), several held-out starts per basin: direct translation
     (control), T = 10 and 30 with one constrained HMC update per block;
     work distributions, endpoint basin changes, acceptance, stability,
     measured cost. Expand (T = 100/300, more relaxation, more
     temperatures) only if justified. Criterion: accepted cross-basin
     moves per unit time from different starting states.
   - **Role:** a move inside the replica exchange at coexistence
     temperatures, not a replacement for tempering — it moves only along
     given directions (no discovery of unseen regions), and its directions
     come from the tempered states.
   Remedy candidates (for Astra): **variational reference** (q fitted to
   the posterior so the path avoids the broad regime; stabilized form with
   a second leg on the exact prior reference, Surjanovic et al. 2022 —
   generic, prior unchanged; my recommendation), or mode-jump moves for
   shared parameters with a compensating mass shift (more targeted, harder
   to make automatic and exact). Open scientific question: the weight of
   the high-dust1 basin at β = 1.
6. Decide from the pilot: measured round trips, tour jumps, ESS per hour
   and sweep cost against the target budget; whether transport (redesigned)
   or something else is worth building, and where the barrier lives (a
   decomposition of the swap log ratio by region would say whether it is
   the core).
7. Map cost (performance target): share each declared amplitude's flux per
   unit amplitude between map and likelihood.
8. If the pilot supports it: a longer production run per image with the
   same rules (outcome categories: implementation/numerical failure;
   unaffordable cost; unresolved overlap or local relaxation; enough
   evidence for production).
9. Comparator: redesigned tempered SMC with the same local kernel.
10. Only if physical movement remains the bottleneck: gradual collective
    proposals with relaxation, then multilevel delayed acceptance. The
    luminosity reparameterization stays parked (user preference).

**Methods plan (2026-10-05; hypotheses to test, not predicted gains).**
- *Scope (user):* implement the best-suited version of each method, not a
  scaled-down one for less code; reuse JAX libraries (BlackJAX,
  flowjax/Equinox, optax as optional extras). Real constraints: training
  data (hundreds of correlated warmup states per slot), one GTX 1080 Ti in
  float32, exactness, one automatic procedure for both images.
- *Established:* the reference preconditioner becomes inappropriate at
  visited states (stars/AGN curvature 0.009 → ~2×10³); one β = 1 band
  serves β 0.35–1; longer HMC trajectories did not buy movement (§3.9a–b).
  *Not established* (Astra): a condition number or attainable speedup from
  ε ≈ 0.013 (no universal "good" ε), that conditioning is the only limit,
  or the optimal HMC time from capped NUTS trees.
- *Local metric (implemented, §4):* diagonal + low rank from draws and
  gradients (Fisher-divergence / nutpie-style estimators, arXiv
  2603.18845), rank chosen by the data. A diagonal cannot remove a rotated
  stars/AGN correlation; a fixed low-rank metric is still a compromise if
  the important directions move with the state. Compare with the curvature
  re-estimation and a diagonal-only arm, by physical-summary efficiency
  per second, not by ε.
- *MAMS (implemented, §2):* the full adjusted transition; compared with
  HMC under the same metric, appropriate tuning and comparable budgets,
  total cost including adaptation.
- *Trajectory length:* from measured comparisons (§3.9b); ChEES/SNAPER
  assume chains on one common target, which temperature slots are not.
- *Trajectory length without NUTS (implemented 2026-10-05f; first test
  §3.9e: unstable, wrong cost model — rework before retesting).* Today HMC/MAMS lengths come
  from NUTS calibration sweeps (T = ε × NUTS leapfrog, times
  `hmc_length_scale` 0.25 measured once on the AGN host). Step sizes do not
  depend on NUTS (dual averaging per replica on the kernel actually used).
  Problems with the NUTS length: capped trees (1023) truncate it where the
  geometry is worst; NUTS counts tree work, not one forward trajectory, so
  the 0.25 correction is image- and coordinate-specific; the NUTS sweeps
  (70–140 s each, plus a NUTS compile) are now the most expensive part of
  every test and of every phase after a metric change. Proposal: use the
  ±50% per-sweep length jitter as the experiment — record each replica's
  displacement per leapfrog step against the length used and steer each
  batch's length toward the maximum of expected squared jump distance per
  gradient (on the slow summaries or in whitened coordinates, pooled over
  neighbouring temperatures to tame one-chain noise); warmup only, frozen
  for production (exact). Removes NUTS from the pipeline. Risks: noisy
  signal (more warmup sweeps), and fast directions that saturate after a
  short trajectory can mislead the measure (§3.9b). Test against the
  NUTS-calibrated 0.25 rule on both images.
- *Transport-assisted swaps:* exact paired proposal (x, y) → (T⁻¹(y), T(x))
  for a map T from slot i to slot j, accepted with
  π_i(T⁻¹y) π_j(Tx) |J_T(x)| |J_{T⁻¹}(y)| / (π_i(x) π_j(y)) (Jacobians
  cancel for affine T); plain swaps kept as a mixture component; everything
  frozen before production. Learned maps trained by a density-based
  objective (expected log swap acceptance or symmetric KL), capacity by
  evidence: shared parameters across pixels and temperatures, conditioned
  on parameter type, temperature and shared variables, started at the
  identity or an affine map, affine vs nonlinear (splines, coupling layers
  with convolutional conditioners) under the same training budget.
  Validation on held-out contiguous time blocks or independent runs:
  acceptance per temperature interval, map cost, then exploration per
  elapsed time. The earlier "Gaussian part Λ ≈ 10" was a Gaussian
  approximation at the reference, not a measured part of Λ. **Open
  architecture decision:** pairwise maps T_{i→j} (plus a separately fitted
  reference) vs common-base maps F_β with T_{i→j} = F_j ∘ F_i⁻¹ (F_1 then
  defines a reference whose base-to-posterior fit must be trained and
  validated); a pairwise map fed N(0, I) draws is not a reference.
  **Design after Astra's review (2026-10-05; stage 1 implemented, revision
  i): common-base affine family in one common coordinate system.**
  - *Coordinates:* every map acts in the sampling coordinates w of **one**
    band for all temperatures (not each slot's own band): with the identity
    map the transport swap *is* the plain swap (checked in a test), and
    band boundaries do not enter the family (a slot changing band at a
    respacing does not change its map). The kernels keep their own band
    coordinates. Band chosen as the one carrying most plain-swap rejection
    in the fitting round (or given).
  - *Family:* A_β(z) = m(β) + diag(σ(β)) (I + U(R(β) − I)Uᵀ) z,
    T_{i→j} = A_j ∘ A_i⁻¹, one basis U for all temperatures (no smoothing
    of per-slot eigenvectors), R = expm(L/2). Temperature coordinate s(β):
    normalized cumulative plain-swap rejection of the fitting ladder,
    finite at β = 0 (linear below the first positive rung, ln β above);
    quantities interpolated in s, so the family exists for any ladder.
  - *Proposal and acceptance:* (x, y) → (T⁻¹y, Tx) with
    ln r = ℓ_i(T⁻¹y) + ℓ_j(Tx) − ℓ_i(x) − ℓ_j(y), ℓ the band's tempered
    log density in w (band Jacobian inside; affine determinants cancel);
    the inverse is the exact inverse of the same map; mixture with plain
    swaps at a fixed probability per pair (`transport_probability`); the
    transported states' V and summaries are recomputed on acceptance (the
    plain-swap path only permutes them). Cost: four density evaluations
    per pair (two per replica) per sweep, no gradients, measured
    (`transport_seconds`), not assumed.
  - *Estimation (noise is the main risk):* per slot from the fitting
    block, σ² = sqrt(Var w / Var g) and the mean with a gradient control
    variate, mean(w) + γ σ² mean(g) (for a Gaussian with this covariance
    the estimate has no Monte Carlo error; mean error otherwise scales as
    √(d / n_eff), not with the number of stored states); low rank from
    pooled draws and gradients (geometric mean on U, logm); every quantity
    smoothed over slots (second-difference penalty, GCV) and shrunk toward
    the identity map by α_mean, α_scale ∈ [0, 1] (σ and the low-rank
    stretch bounded; invertible for any α).
  - *Validation:* kept states split in contiguous time blocks — fit,
    selection of (α_mean, α_scale, γ) by summed rejection over the edges
    (α = 0, plain swaps, always a candidate), untouched test block; then
    the short integrated comparison in the sampler (acceptance per edge,
    transport overhead, physical change of accepted exchanges), since
    held-out acceptance does not decide by itself. Density-based training
    does not reveal regions absent from the training states.
  - *Ladder adaptation with transport:* the respacing uses the mixture's
    measured rejection per pair (maps frozen within a phase); plain and
    transport rejection are recorded for every attempted pair (round
    records `rejection_plain`, `rejection_transport`). Equal-rejection
    respacing has a counterpart for transport swaps under the assumptions
    of accelerated-PT work (arXiv 2502.10328, App. C); the plain-swap Λ
    and round-trip projections are not reused for transport.
  - *Justification, corrected (Astra):* common-base vs pairwise is not
    about expressiveness (adjacent maps on a fixed ladder compose either
    way, even nonlinear) nor about pairwise maps needing independent
    retraining (they can share parameters too); the practical differences
    are parameter sharing, regularization, interpolation in β, and cost.
    Restricted families (diagonal + low rank) need not stay in the family
    under composition.
  - *Stage 2 gate (softened):* a small nonlinear experiment is justified
    when the affine results diagnose a reproducible nonlinear mismatch,
    even without an affine gain; estimation noise or insufficient coverage
    call for more data or regularization instead.
- **Transport after stage 1 (2026-10-05).** Stage 1 failed with that
  estimator, regularization and family (§3.11; cause of the mean failure
  not established, centring flaw real).
  - *Questions sent to Astra* (short): (1) is a Gauss–Newton (GN)
    curvature map sound for non-Gaussian tempered targets, and how should
    the bounded priors enter; (2) where should the locations come from;
    (3) is a likelihood-informed subspace meaningful when the data inform
    nearly every pixel; (4) hot end; (5) which diagnostics separate swap
    rejection from slow local relaxation, and when do more replicas beat
    transport; (6) selection criterion.
  - *Astra's answers (adopted):*
    1. Curvature maps are sound as **proposals** (exact with the Metropolis
       correction on the real target), approximate as transports: "free of
       sample-moment estimation noise", not "noise-free" — approximation
       error over thousands of coordinates can still destroy acceptance.
       P_β = P_q + β H_GN needs one fixed coordinate system and reference
       point, with the prior and the coordinate Jacobian included
       consistently (a GMRF quadratic in physical parameters is not
       quadratic after bounded transforms); an SPD regularization may
       define the proposal geometry, acceptance uses the actual target.
       β-dependent nonlinear coordinates would need the Jacobian accounting
       revisited (affine cancellation no longer applies).
    2. **Derive centres and scales from the same surrogate first**: its
       linear term gives the predicted location (precision alone does not
       define a Gaussian). Test that before any mode-continuation path.
       Scale-only maps still have a centre; centres fixed within a phase.
    3. Subspace: target the **residual** transport error, not all
       likelihood information; rank 8–32 is a budget, not a property of
       the posterior. Structured curvature handles pixel-level effects; a
       small correction then uses coarse/shared directions chosen by
       held-out transport performance (prior-scaled gradient/Hessian
       constructions are candidates; a raw pooled gradient Gram matrix is
       dominated by units and temperature).
    4. Hot end: identity is a reasonable fallback, chosen by measured
       proposal quality (not β's size), with a smooth transition.
    5. `trace["V"]` is after swaps — see §3.11; measure local energy
       relaxation directly if needed. Compare more replicas by measured GPU
       batch costs and finite-run exchange simulations; N ∝ Λ and cost ∝ N
       are not automatic laws here. Diagnosing the 0 round trips is not a
       prerequisite.
    6. A few regional strengths (identity included), smooth across the
       ladder; not one global strength (a failing hot end vetoes a useful
       cold end), not one per edge (overfitting). Expected log acceptance
       may guide fitting; ordinary rejection compares communication;
       select on held-out data with measured overhead; final evaluation on
       fresh data.
  - **Prototype (built as revision j/k; negative, §3.12; transport now
    paused, next step 4):** curvature transport in the
    coordinates of one band's amplitude map *without* the band's linear
    preconditioner (unconstrained parameters, amplitudes at flux level,
    centred at the reference; the same for every temperature):
    - per-pixel blocks of the likelihood GN curvature H_p and of the
      prior/Jacobian curvature Q_p from the existing fast exact estimator
      (`estimate_gn_block_diag_imm_fast`, once with the data term only,
      once with the prior terms only), so P_β,p = Q_p + β H_p for any β;
      gradients g_q, g_V at the reference; surrogate centre
      μ_β,p = P_β,p⁻¹ (g_q + β g_V)_p (one Newton step from the reference,
      ≈ 0 at β = 1 where the gradient vanishes); blocks PSD-floored;
    - map per pixel T_p(y) = μ_j + L_j⁻ᵀ L_iᵀ (y − μ_i) (P = L Lᵀ),
      identity on the shared parameters; exact paired proposal and
      acceptance as before (affine per pixel, determinants cancel);
    - strengths α(β) at a few nodes in ln β (hot / middle / cold),
      smooth between them: each slot's surrogate is interpolated toward
      the β = 1 surrogate, α = 0 everywhere = plain swaps;
    - evaluation on the stored AGN states (selection on the first half of
      the kept sweeps, evaluation on the second half), then on fresh
      states (TNG training round; a new AGN round) before any in-sampler
      comparison. The low-dimensional data correction stays a separate
      later addition, so its contribution is measurable.
    Not included: cross-pixel couplings (PSF, GMRF off-diagonals, coarse
    modes) — the block-diagonal surrogate is the first test of whether
    curvature-derived maps help at all.
- *Fitted reference* (two-reference construction, Surjanovic et al. 2022):
  one covering several regions can also improve global communication; the
  prior path's barrier is unchanged, the combined sampler's need not be.
  The preconditioners make a Gaussian easy to define, not necessarily a
  good approximation.
- *Not pursued, for reasons other than effort:* standalone flow/diffusion
  samplers (corrected ones need not be biased, but a learned map does not
  guarantee discovering missed regions); RMHMC (structured metrics and
  explicit integrators exist, but no affordable metric/integrator is
  demonstrated for this model); ChEES/SNAPER (no common target).

**Tests still to do.**
- Server: `test_amplitude_map.py`, `test_replica_exchange.py`,
  `test_photometry_emulator.py` (`tables=`), `test_spectral_model.py`,
  `test_ssp.py`, batched-NUTS tests.
- Re-estimation: β = 1 from the displaced AGN state with the re-estimated
  band (does the stars/AGN split stop limiting the step?).
- Emulator vs exact likelihood on replica states and swap ratios
  (`pt_emulator_check`).
- Bridge preconditioner before any run that omits a prior from the
  reference.
- TNG galaxy, after map-cost sharing: map cost (target ≲ +10% per
  gradient). Its short-adaptation check gave ε 0.137 at acceptance 0.81 but
  ~2.7× longer trajectories than the overnight runs (weaker GMRF, λ = 30 vs
  100, and continued relaxation are the candidate causes).

**Path to a general pipeline and a clean production run.** One procedure
for every image; only the rules are fixed, settings come from adaptation.
1. *Setup (exists).* Data and model; emulator build and validation;
   multistart → Jacobian-adjusted reference.
2. *Preconditioners (exists).* Tempered bands with the amplitude map,
   shared block and coarse correction, GN curvature.
3. *Adaptive warmup (exists; metric adaptation and MAMS screened in short A/B tests, §3.9c–e).*
   Reference draws → hot rungs from reweighting → geometric fill → rounds
   that respace the ladder, adapt step sizes, HMC lengths and the per-slot
   metric, optionally re-estimate preconditioners,
   switch on independence proposals; resumable under a time budget.
4. *Bounded pilot on both images* with identical rules.
5. *Production.* Frozen ladder and kernels; at least two independent runs
   (different seeds and reference draws). Criteria fixed in advance: round
   trips with physical change at tour arrivals; local movement at every
   temperature; Λ stable between runs; β = 1 regional summaries agree
   across runs (R-hat, ESS); emulator importance weights near uniform.
6. *Output.* β = 1 samples in physical parameters, region occupancy, and an
   explicit report of any unmet criterion, never a fallback to separate
   regional runs.

**Later speed-ups (aspirational; after the pilot shows the ladder is
viable).** Measured so far (AGN host): HMC at length 0.25 is 4.8× cheaper
per sweep than NUTS and 3.4–12× faster per minute on the slowest β = 1
summaries (path including swaps). Being tested: metric adaptation, MAMS.
Remaining levers (unmeasured): one kernel for all bands (~1.5× + compile
time), independence proposals (~1.15×), re-estimation at the cold end,
cheaper AGN-host conditional stellar table (~1.5×), transport-assisted
swaps (fewer replicas). A newer GPU (A100/H100, likely 4–7×) or several
GPUs would make 3–5 h per image comfortable.

**Not pursued:** full-dimension nested sampling, fixed-ridge transport,
full-space mode-jump maps, ensemble samplers, unstructured flows,
Laplace/INLA weights; regional sampling and restrained integration only as
validation.

## 6. Decision log

- 2026-10-03: one self-adapting global procedure; regional sampling and
  restrained integration only validate; image-specific fixes count against
  the method. Dispersed-start β = 1 check withdrawn as a prerequisite.
- 2026-10-03: emulator generalized (absolute AGN, SSP-age basis, conditional
  terms, adaptive refinement); replica-exchange driver built; SMC kept as
  comparator; feasibility snippets before the pilot.
- 2026-10-04: emulator tables in asinh with slope-limited cubics (Astra);
  NebularContinuum and other logs floored (`safe_log`).
- 2026-10-04: cold-end bottleneck = amplitude cliffs; amplitude map adopted
  (rule-based declarations, current galaxy-wide values, shared tables,
  default). Luminosity shear stays parked.
- 2026-10-04: GN curvature with regularized coarse S default for tempered
  bands; driver plan (budget/resume, timing, projection, first ladder,
  records, independence, cache) and experimental re-estimation
  implemented; Astra's plan review adopted (no cold-chain gate, 3–5 h
  aspirational).
- 2026-10-04: first feasibility runs: lockstep waste dominates; current
  galaxy Λ 25–50 expected. Fixed-length jittered HMC next (integration time
  calibrated from NUTS, batch length from a quantile, equal-time comparison
  on movement).
- 2026-10-05: NUTS vs HMC comparison (§3.9): HMC 2.5× cheaper per sweep,
  same movement per sweep, 1.9–4.7× per minute on the slowest β = 1
  summaries, same divergence rate after the transient → HMC for the
  continuation (movement per time, not ESS). Repeated dual-averaging
  restarts at `log(10 ε)` (standard only for a first guess) gave one sweep
  of ~13× steps per restart.
- 2026-10-05: Astra's review adopted: re-adapt around inherited steps,
  calibrate HMC lengths from settled NUTS history, divergence along the
  trajectory, projection from recent sweeps of the run's kernel, kernel
  reuse within a session (all implemented, untested); then short bounded
  continuations on both images before any long run (user: the last test
  took > 10 h).
- 2026-10-05: bounded check confirmed the driver fixes (no restart spike,
  projection from HMC sweeps, kernel reuse). HMC length: 0.25 × the NUTS
  time best on every slow summary; target acceptance 0.8 kept (0.65 tripled
  divergences). Longer trajectories bought no movement.
- 2026-10-05: methods plan (user: best-suited version, not the least
  code); Astra's corrections adopted (hypotheses not predictions, rank by
  data, MAMS as the full adjusted transition, held-out validation by time
  blocks, transport architecture to decide before nonlinear maps).
- 2026-10-05: metric adaptation (diagonal + low rank, per slot) and MAMS
  implemented (revision 2026-10-05b, untested); resume no longer modifies
  the result it continues from (the §3.9b arms were affected).
- 2026-10-05: one compiled kernel for all preconditioner bands
  (`shared_kernel`, revision 2026-10-05d; the log-posterior's band arrays
  as an argument), after compilation took 15–25 min per call on the AGN
  host.
- 2026-10-05: equal batches of consecutive temperatures across bands with
  the shared kernel (revision 2026-10-05e): one compiled size per kernel
  kind and ladder instead of one per band size.

- 2026-10-05: metric/MAMS check on the AGN host: adapted metric 2–5× more
  movement per minute on most slow summaries (trajectories 3.6× shorter,
  sweeps 2.5× cheaper); MAMS ≈ HMC with the metric (0 divergences). Next:
  diagonal-only arm, TNG galaxy, then the metric as the default.
- 2026-10-05: NUTS-free trajectory-length adaptation from the length jitter
  implemented (`hmc_length="adapt"`, revision 2026-10-05f), to be tested
  as an extra arm on the TNG galaxy. The non-AGN image is called the TNG
  galaxy from now on.
- 2026-10-05: AGN host diagonal-only arm: the diagonal metric carries the
  whole gain (≥ 2.1× per minute vs fixed on every slow summary, larger
  step, fewest divergences); low-rank directions from 12 states per slot
  do not help. Candidate default `metric="diag"`; TNG galaxy check runs
  with diag arms (incl. MAMS and adaptive lengths).
- 2026-10-05: TNG galaxy metric check: low-rank ~1.5× over fixed, diagonal
  ≈ fixed (the reverse of the AGN host); low-rank is the consistent gain
  on both images → default `metric="lowrank"`. Adaptive trajectory length
  unstable and optimizes the wrong cost on the TNG galaxy (sweep cost
  barely depends on length) → rework. Sweep cost there dominated by
  non-trajectory work → test slice moves off.
- 2026-10-05: slice moves off on the TNG galaxy: sweeps 1.5× cheaper, same
  movement per minute (the inference "more round trips per hour" was too
  strong, §3.9f). Default off in replica exchange once the AGN host
  confirms (it did not; next entry).
- 2026-10-05: slice moves stay on in replica exchange: the AGN no-slice arm
  lost 3.5× on tage (slowest summary) at the same cost, and TNG tage
  regions lost too; reduce their cost on the TNG galaxy later instead.
- 2026-10-05: Astra's review of the metric/slice results: direction sound,
  efficiency claims tentative (movement in short warmup segments, not ESS).
  Next is the ladder continuation (Λ still rising 10.2 → 16 → 22.5, few
  attempts per pair, max rejection 0.94), not another kernel ranking.
  Revision h: cost projection separates fixed batch work (slices) from
  per-step cost and uses only the active configuration's sweeps; the
  "1.5× sweeps = 1.5× round trips" inference withdrawn.
- 2026-10-05: transport before the ladder test (user, Astra). Astra's
  review of the transport design adopted: one common coordinate system
  (identity map = plain swap; no band boundaries in the family), s(β)
  finite at 0, shared basis instead of smoothed eigenvectors, exact
  inverse, caches recomputed after accepted transports, fixed mixture
  probability, three time blocks, cost measured; justification of the
  common base corrected (sharing/regularization/interpolation/cost, not
  expressiveness). Stage 1 (affine) implemented as revision i, untested.
- 2026-10-05: AGN training round: Λ settled at 22.2 (200 sweeps); 0 round
  trips in 200 sweeps. Stage-1 affine transport negative: per-coordinate
  sampled corrections noise-dominated ~25-fold in 16k dims (overclaim,
  narrowed in the next entry), plus a centring flaw in the scale part;
  hot-end scale estimator broken.
  Proposed next: noise-free maps from the β-continuous curvature model
  plus data only in a low-dimensional subspace; questions to Astra in §5.

- 2026-10-05: Astra's review of the stage-1 diagnosis: 0 round trips in
  200 sweeps is expected (99.6 % of simulated runs); my 25:1 noise claim,
  the "practically identical hot end" and the energy-autocorrelation
  reading were overclaims (narrowed in §3.11). Answers to the six
  questions adopted (§5). Next: block-diagonal curvature-transport
  prototype with centres and scales from the same surrogate, regional
  strengths, evaluated on stored states, then fresh data.

- 2026-10-05: per-pixel curvature transport (revision k) negative on the
  AGN host at every strength; only 2 of 4096 pixels have data curvature
  above the block prior's, and maps on those 2 core pixels alone do all
  the damage (state-dependent core geometry; reference expansion wrong
  there). Proposal: pause transport, run the plain-swap pilot for
  measured round trips/ESS (reverses the transport-first order; pending
  the user's and Astra's decision).
- 2026-10-05: transport paused (user + Astra agree); next is the
  budgeted, resumable plain-swap pilot on both images (AGN host first,
  overnight), adaptive length deferred during it; next-steps list
  rewritten so no work order still says "transport next".
- 2026-10-06: AGN pilot (§3.13): ladder equalized (Λ 23.7, 80 replicas,
  rejection ≤ 0.41) but 0 tours / 0 round trips in 3,442 production
  sweeps vs ~35 expected under independent swaps (0 of 200 simulations
  gave zero); no lineage visited both ends. Swap acceptance is not a
  sufficient design target. Astra (agreed): leading hypothesis slow state
  relaxation (± continuing equilibration); next the time-block/endpoint
  check and lineage-class offsets on the existing trace, then a controlled
  more-local-work test at matched wall time; no denser ladder first.
- 2026-10-06: lineage classes and time blocks done (graded memory in the
  slow directions; energies stationary; first ~700 production sweeps
  settling). Astra and I agree on the three questions (geometry-caused but
  a sampling problem; reliability unresolved, not "wrong"; slow relaxation
  is the leading cause). Next step settled on Astra's version: a ~45-min
  fixed-temperature relaxation screen without exchanges (revision
  2026-10-06a) instead of an overnight full-ladder arm comparison.
- 2026-10-06: relaxation screen: slow summaries of states started hotter
  than their temperature barely relax in ~85 updates (β 0.006, 0.02, 1;
  β 0.1 fast); colder starts relax; doubled length marginal, 20 slice
  patterns 2.4× cost and no better. Per Astra's rule: no more local-work
  arms; next identify the coupled slow directions (per-summary offsets,
  shared vs regional).
- 2026-10-06: the coupled slow directions are galaxy-wide shared-vs-pixel
  modes (dust1 ↔ logmass everywhere at β = 1; dust2 everywhere ↔
  dust4/dust_index at β 0.006–0.02), which the K = 0 shared block leaves
  to the sampler by design. Candidate: `shared_coupling` with K ≠ 0 per
  temperature; test design to agree with Astra.
- 2026-10-06: K ≠ 0 (revision b, `shared_coupling="photometric"`) vs
  K = 0, each re-adapted without swaps: indistinguishable relaxation and
  stability; not pursued. The β = 1 stuck mode is dust1 (~100 slot sd)
  with logmass everywhere; next: bound-pinned dust1 vs a separate basin.
- 2026-10-06: separate basin. dust1 is bimodal at β ≈ 0.4–0.7 (low mode
  at the lower bound with less mass — the β = 1 chain; broad high mode
  with ~0.6–0.7 dex more mass, ~30 nats worse at β = 1): a first-order-
  like transition that replicas must cross by switching basins locally.
  Proposed remedy: stabilized variational reference; alternative:
  mode-jump moves for shared parameters. Pending: basin-switch count in
  the pilot trace; Astra's view.
- 2026-10-06: confirmed — P(low basin) 0.02–0.04 for β 0.03–0.25, 0.10 /
  0.41 / 0.62 / 0.91 at β 0.32 / 0.45 / 0.57 / 0.73, 1.00 from 0.93; of
  3,570 basin switches along replica paths none above β = 0.3. Remedy
  choice (stabilized variational reference vs basin-switching moves vs
  path family) to Astra before building.
- 2026-10-06: Astra: basin separation established, path-as-sole-cause and
  "weights from the V gap" not; variational reference only with coverage
  of both basins; criterion = communication between basins. Next: offline
  cross-basin acceptance of learned subspace proposals (no driver change).
- 2026-10-06: learned subspace proposals (hats + shared, shared only;
  pooled and per-temperature mixtures, time-split) fail even within a
  basin: β·Δlog-likelihood −10²–10⁴ nats dominates (remainder pins the
  collective coordinates), hats leave bounds through log_lagn_5500.
  Options to Astra: NCMC; a reference covering both basins; separate
  weight estimation. Recommendation: the covering reference first.
- 2026-10-06: Astra supports a small NCMC prototype with corrections
  (constrained HMC projecting momentum and force in the identity-metric
  coordinates, full tempered density in the work, state-independent
  sign, split-half-regularized direction, no cost prediction, staged
  screen: toy target then β ≈ 0.45, T = 10/30). NCMC is a move inside the
  replica exchange, not a replacement (no discovery; directions come from
  tempered states). Also open: the shared-parameter reference factor
  (offline reweighting check).
- 2026-10-06: Astra reframed (agreed): for one sampler that discovers
  unknown structure, tempering stays responsible for exploration; learned
  basin moves (cluster-direction NCMC, mixtures) only accelerate, since
  they depend on what the pilot already found. New first feasibility
  question: can a **prescribed temperature excursion** (Neal's tempered
  transitions, using the existing ladder and kernels) return substantially
  changed, accepted states at affordable cost? Revision 2026-10-06c
  (untested): `tempered_transition_log_ratio` + toy test (identity
  kernels → ratio 1; the move alone recovers 0.3/0.7 basin weights).
  Screen designed (excursions from held-out β = 1 states to β ≈ 0.1 and
  0.01 along the pilot ladder, fresh random numbers per kernel
  application, slices off for reversibility; control: the same number of
  β = 1 updates) but on hold: an outside review (Fable) of the overall
  framing comes first.
