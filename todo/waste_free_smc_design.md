# Waste-free tempered SMC: design and screen W

Draft reviewed 2026-10-26; **built 2026-10-26 (CPU side; not run)**: `smc_run_wastefree`, `multinomial_resample`, `lane_chain_mutator`, `wastefree_terminal_samples` in `spased.dev.jax_smc2`; tests in `tests/dev/test_smc2.py`; W0 cell `scripts/cells/smcw_wastefree_screen_cell.py`. If W1 passes (user, 2026-10-26): waste-free becomes the default behind one entry point, `smc_run(..., method="wastefree" | "basic")`. This review authorizes document changes only. Settings and GPU budgets
below are proposals. Follows [smc_screen_design.md](smc_screen_design.md); results in [history.md](history.md),
"SMC screen S1" onward. Current work order: [new_plan.md](new_plan.md).

## Why

- **Observed:** S1's two populations (N = 256, K = 20, CESS 0.8) reached β = 1 in 85 steps, 6.96 GPU h each;
  log Z differed by 0.43 nat. Each step computed 5120 particle-sweeps and retained 256 endpoints. The other states
  were discarded, but their computation contributed to movement: this is not a demonstrated 20× efficiency loss.
- **Observed:** the 300-sweep β = 1 extensions brought A/B means and quantiles into closer agreement. B's endpoint
  showed relaxation over roughly 30–100 sweeps; slow fluctuations remained. The original drift rule failed as
  stated. The proposed retained sample starting at sweep 100 is a comparison reference, not an exact posterior.
  Extension cost was approximately 1.3 GPU h per population.
- **Open:** precision per GPU hour, uncertainty inherited from the tempering path, and coverage beyond S1's screen.

The redesign tests whether retaining intermediate states permits cheaper stages at comparable accuracy. It includes
a terminal sampling phase. Neither improved accuracy, calibrated error bars nor a particular speedup follows from
the number of retained states alone.

## Algorithm and target convention

Use the code's convention **π_β(θ) ∝ q(θ) exp(+β V(θ))**, where V is the driver's log-density ratio to its exact
reference q. With q equal to the scientific prior, this is the likelihood contribution in the driver's convention.
The increment is **exp(+Δβ V)**, not exp(−Δβ V). Keep the same reference, additive constants and target as S1 so
its log Z is comparable; do not change the model or its priors.

**Initialize:** draw N = M × P independent exact samples from q at β = 0, evaluate their V and summaries, set
log W = −log N and log Z = 0, and assign one root ID per prior draw. Do not initialize by copying M prior samples
P times. Initial evaluation of N states must be batched and included in the cost.

At each step, the incoming N states have equal weights and approximate π at the previous temperature:

1. **Next temperature:** use `next_beta(logW, V, beta, cess_target=0.8)` on all N states. Preserve its float64
   log-space arithmetic, representable β, no minimum increment, and explicit numerical-stop behavior.
2. **Reweight:** `reweight(logW, V, beta_new - beta)` gives normalized new weights and
   log R = logsumexp(log W + Δβ V). Add log R once to log Z. With uniform incoming weights this is
   log mean_N exp(Δβ V). Record the weighted population diagnostics before resampling.
3. **Resample M seeds:** independent categorical draws with replacement from those N weighted states
   (**multinomial**, every step). Carry parent indices and root IDs. Use a new explicit-M helper; the current
   `systematic_resample` returns N indices and is not the proposed resampler.
4. **Move:** each seed starts a chain at β_new with the frozen production kernel and its own random stream.
   Keep the seed at position 0 and all P − 1 post-sweep states, including repeated states after rejection.
   The resulting array has shape (M, P, ndim); flatten it only with a documented state/weight/ancestry ordering.
   All N states have weight 1/N. Cache their own V and summaries for the next temperature.
5. **Checkpoint:** commit the complete stage, or retain a pending move for deterministic replay. Do not reuse the
   pre-move weights on the expanded population. Do not pool unweighted samples across different temperatures.

This is the reweight–resample–move indexing of the waste-free construction, followed by a final move at β = 1.
One transition is one full production sweep; do not discard intermediate sweeps within these P states.

**Theory checked:** [Dau & Chopin, Algorithm 2 and §2.5](https://arxiv.org/html/2011.02328v2#S2) use multinomial
seed selection and retain P states per chain. Their fixed-schedule result gives consistency as M grows at fixed P;
Proposition 2 concerns unbiasedness of the normalizing-constant estimator Z-hat, not log Z-hat. Their long-chain
results require mixing assumptions. §4.3 uses autocovariances, with a reversibility caveat, to estimate variance.
These results do not make finite resampled seeds exact target draws or prove equilibrium after a fixed burn-in.

Multinomial selection is chosen to match that construction and the conditional-independence argument below.
Systematic selection is not intrinsically invalid, but it couples the seeds; its ordering, consistency and variance
accounting would need a separate justification, especially with contiguous states from the same chain.

Here the temperatures depend on the current population. Do not transfer fixed-schedule unbiasedness or confidence
interval claims to this adaptive implementation. [Dai et al., §§2.3–2.4 and Appendix D](https://arxiv.org/html/2007.11936v3)
distinguish adaptation from independent runs with the learned schedule and kernels frozen. Test both fixed and
adaptive schedules on known targets; report adaptive log Z as an estimate without a finite-N unbiasedness claim.

## Mapping to `spased.dev.jax_smc2`

- Add `smc_run_wastefree` and a chain-returning mutator alongside the existing S1 interfaces. Reuse `next_beta`,
  `reweight`, exact prior initialization and compatible frozen pilot settings. No changes to the S1 algorithm.
- The new lane runner uses `keep_ladder_every=1`, `trace_every=1`, `exchange=False`, `region=None` and S1's
  independence eligibility. `lane_mutator` currently returns endpoints and summary traces only; setting the runner's
  storage flags is insufficient without extracting `ladder_samples`, `V` and `summaries` into the new return type.
  Exclude reference slot 0 from every array. Prepend each seed and its cached V/S exactly once; the driver's
  zero-based sweep label 0 already denotes a post-sweep state. Verify alignment at non-slot β and band changes.
- Preserve the source slot's frozen metric, step size, integration length and slices. No within-stage tuning,
  trajectory-dependent stopping or replacement of the scientific prior. Cloned seeds receive distinct RNG streams;
  replay restores the same streams. Labels remain evaluation only, including for terminal allocation.
- Store β, log Z, parent/root IDs, chain/time IDs, settings/pilot provenance and RNG state. A pending stage stores
  its selected seeds and mutation seed after reweighting/resampling; restart never repeats either operation.
  Terminal progress has its own phase and completed-sweep count. Budget stops are incomplete, not successful draws
  of a shorter, state-selected chain. Charge failed/replayed work and setup to the cumulative wall budget.
- Record weighted diagnostics before resampling and equal-weight diagnostics after movement separately. Include
  unique selected states, represented chains, roots, per-summary movement and label crossings. Ordinary weight ESS
  returns to N after every move by construction; it is not an independent-sample count. CESS also ignores dependence.

**Memory:** at M = 64, P = 40, ndim = 16,395, float32 coordinates alone occupy
64 × 40 × 16,395 × 4 = 167,884,800 bytes (0.168 GB; 160 MiB) per population. Two coordinate copies are ~0.336 GB.
Measure peak host/device memory with old/new populations, driver lists, stacking, summaries and checkpoint buffers;
do not call 0.168 GB a peak estimate. Full terminal coordinates for 128 × 200 sweeps are ~1.68 GB, or ~0.84 GB for
the last 100. Stream/chunk terminal output and keep diagnostic summaries from all sweeps. Intermediate tempering
populations may be released after the next checkpoint, while their diagnostic traces and ancestry are retained.

## Terminal β = 1 phase

After the final tempering move, resample M_end seeds multinomially from its equal-weight population and run
P_end **additional sweeps** per seed at β = 1. This is a second sampling allocation, with its own resampling noise;
it does not update log Z. Proposed values: M_end = 128, P_end = 200, B_end = 100. Number additional sweeps 1…200,
discard 1…100 from the reported posterior sample, and retain **101…200**, exactly 100 states per chain. Each
retained state has weight 1/[M_end × (P_end − B_end)]. Save phase, parent/root IDs, sweep indices and weights with
the samples; when pooling WA/WB, give each completed population half the total weight.

B_end is a fixed, provisional choice informed by S1, not a guarantee that relaxation is over. Keep pre-discard
summaries and compare time blocks, slow summaries and FeII quantiles. There are only 100 retained sweeps per chain,
roughly one reported slow timescale: that limits autocorrelation/error assessment. Persistent drift or disagreement
leaves the sample unresolved; do not silently increase B_end or extend P_end until the screen passes. A separately
specified longer terminal experiment may follow. The final phase cannot repair log Z errors accumulated earlier.

Chains are unrestricted. Regional masses can change if they cross regions; absent crossings, the extension largely
inherits the selected regional allocation. Save both the weighted terminal pre-resampling mass estimate and the
post-extension occupancy. Neither terminal resampling nor extra local sweeps establishes recovery of a lost mode.

## Monte Carlo uncertainty: diagnostics first

For a summary f, let a_m be the retained mean of terminal chain m. Report
SE_cond(f) = sample_sd(a_1,…,a_M_end) / sqrt(M_end), explicitly as a **conditional** standard error.
Independent multinomial seeds and independent chain randomness make this estimate describe variation conditional
on the incoming SMC population. It omits variation of that population across complete SMC runs:

Var(estimate) = E[Var(estimate | population)] + Var(E[estimate | population]).

The second term includes inherited regional-mass and distributional errors. Shared ancestry is therefore not fixed
by applying a generic independent-chain formula. SE_cond is not a total posterior-mean error bar or a bound on bias.
Likewise, post-move chain-mean scatter is not an error estimate for the preceding evidence increment.

For W1, report these conditional errors, time-block comparisons and independent-population discrepancies. Do not
claim calibration from one WA/WB pair or from the fraction of correlated summaries falling within 3 SE. Full
waste-free autocovariance-based errors are a follow-up: specify the estimator, use a method suitable for the
composed HMC/slice kernel (individual reversible updates do not make their fixed-order composition reversible),
and validate repeated-run coverage. P = 40 is shorter than the observed ~100-sweep slow scale; neither it nor a
100-sweep terminal retained segment justifies a long-chain approximation automatically.

## Proposed settings and cost

| Setting | Proposal | Interpretation |
|---|---|---|
| M seeds, P states | 64, 40 (N = 2560) | 2496 particle-sweeps/stage, 48.75% of S1; 10× the stored states, not 10× ESS |
| CESS* | 0.8 | Same nominal overlap criterion; not a guarantee of the same schedule |
| Terminal M_end, P_end, B_end | 128, 200, 100 | 25,600 particle-sweeps; 12,800 retained states |
| Pilot and kernel | S1's frozen P2 exploration pilot | Same target and kernel; seed resampling differs from S1 |

Using 85 stages and the draft's assumed 62.7 ms per particle-sweep gives **3.70 h tempering + 0.45 h terminal
= 4.14 GPU h**, before unaccounted setup, initialization and I/O. This is a work-based scenario, not a measured
prediction. S1 + extension was ~8.3 h. The number of stages can change with population accuracy, correlation and
resampling even at fixed CESS*. More states do not necessarily permit larger steps. Measure throughput at the
actual M, P and batch size; fewer simultaneous lanes and longer serial trajectories can change GPU efficiency.

**Main statistical risk:** only M seeds survive each resampling. For weighted regional mass r, the probability that
multinomial selection chooses none is (1 − r)^M. At r = 1%, M = 64 this is ~53%, despite N = 2560 stored states.
Mutation may re-enter the region, but the screen must not assume it will. Record selected regional counts and mass
trajectories without protecting benchmark labels or requiring negligible regions to survive to β = 1.

M = 128, P = 20 is an alternative (2432 particle-sweeps/stage): more seeds, shorter trajectories. It reduces
immediate seed-loss risk at a given r, but cannot restore a lost root or prove coverage. Keep 64 × 40 as a candidate,
not an optimum. Freeze the choice before WA/WB from toy results and the bounded timing/memory screen; any change
gets an updated manifest and projection. No automatic run-until-mixed rule is introduced here.

## Tests before W1

CPU tests in `tests/dev/test_smc2.py`; add tests for the new interfaces without changing S1 expectations:

1. Analytic Gaussian path: check the **positive V sign**, known moments and Z under a fixed schedule over repeated
   seeds, then the adaptive schedule. Include correlated invariant mutation, not just independent exact draws.
   Predeclare replicate counts/tolerances; compare Z-hat, not log Z-hat, when testing fixed-schedule unbiasedness.
2. Known bimodal target with a mode rare along the path: repeated-run mass errors, mode-loss frequency and dependence
   on M/P. Include deliberately poor mixing/missing-mode cases that must remain flagged; one successful run is not
   a coverage test. Assess rare-region seed loss separately from large post-move weight ESS.
3. Bookkeeping: N independent prior draws; explicit M-of-N multinomial selection; seed plus exactly P − 1 states;
   rejection repeats; normalization; inherited root IDs; aligned θ/V/S; no terminal evidence increment. P = 1 must
   work as a resampling-only edge case. At constant V, log Z is the known constant and CESS is one.
4. Exact resume: interruptions after reweighting, after seed selection, inside mutation and inside the terminal phase
   reproduce uninterrupted samples. Shape/settings mismatches fail explicitly. Terminal indices and pooled weights
   are checked, and incomplete work is charged to the wall ledger.
5. Driver integration on a toy: explicit non-slot β, band-compatible frozen settings, reference-slot exclusion,
   independent child RNGs, all-sweep state/V/S alignment and terminal chunk equivalence.
6. Conditional-SE scope: repeated terminal simulations from one frozen population assess conditional variance;
   repeated complete SMC runs assess total error. Demonstrate that conditional SE can miss inherited error. No
   nominal full-run coverage requirement is imposed on an estimator that intentionally omits that component.

**W0, proposed GPU cap 0.5 h total:** first M = 8, P = 5, three stages for shape/resume checks. Then bounded
mutation calls with the actual candidate shapes at representative hot/front/cold β, using existing checkpoints as
timing inputs only. Measure initialization, storage and terminal chunk cost too. Small-shape first-stage timing is
not a whole-run projection. Keep one GPU job at a time; stop on the cap and report unmeasured costs explicitly.

## Screen W1 (AGN host; proposed, separate run authorization)

Two independent populations WA/WB with separate prior draws and random streams, identical frozen settings, cap
5 GPU h wall each including setup, replay and terminal sampling. W0 costs are reported separately. Record code,
pilot and settings provenance. S1's post-100 reference must be explicitly selected before this comparison; use
particle weights within A/B and equal total weight per population. Also show A and B separately so pooling cannot
hide their disagreement. The following numerical thresholds are screening proposals to freeze before W1.

**Accuracy/completion gates:**

1. Both reach β = 1 and finish the terminal phase within the cap, with bookkeeping and target checks passing.
2. log Z: |WA − WB| ≤ 1 nat and each within 1 nat of S1's mean (2685.54). This is reproducibility against an
   uncertain reference, not a calibrated evidence-accuracy test.
3. Compare WA versus S1's selected sample, WB versus that sample, and WA versus WB: absolute mean differences
   ≤ 0.3 S1 reference posterior sd on every declared physical summary, median ≤ 0.1. Show sd ratios and 5/50/95%
   quantiles. For FeII,
   additionally require each quantile difference ≤ 0.3 × (reference IQR / 1.349), a proposed robust spread scale;
   a missing/zero scale is unresolved. Report the full posterior and regional masses; region-0 conditional summaries
   alone cannot pass a global comparison if an appreciable mass appears elsewhere.
4. Regional trajectories: ln(m1/m0) within 0.5 nat of S1's A/B average at matched β where both reference runs and
   the WF population have regional **weight** ESS ≥ 20. Use weighted pre-resampling masses; interpolate only between
   supported bracketing points, never across zero mass or beyond observed support. Show chain/root counts too:
   correlated states can inflate weight ESS. Dropout below this support is reported, not a failure by itself.

**Diagnostics, not calibrated pass/fail tests:** time-block means/quantiles before and after the terminal discard,
FeII tail behavior, seed loss, crossings, SE_cond and WA/WB discrepancies in combined conditional-SE units. Clear
persistent drift or disagreement leaves the result unresolved even if pooled means pass. One WA/WB pair cannot
validate error-bar coverage; W1 does not adopt a total Monte Carlo error estimator.

**Speed target:** total wall per population ≤ 0.6 × the measured S1 tempering-plus-extension wall (approximately
4.98 h using 8.3 h). Report the ratio, stage count and initialization/mutation/storage costs, as well as stored
sample counts. Meeting this target is useful only with comparable posterior behavior.

Outcomes: **promising for the next TNG comparison** if accuracy/completion gates and speed target pass without an
unresolved mixing signal; **accuracy promising, speed target missed** if only cost fails; **unresolved** for inadequate
mixing/support; **failed screen** for a clear gate violation, naming it. No automatic production adoption or new GPU
run follows. TNG remains required before adopting the method; global accuracy and total-error calibration remain
separate from these two-population screens.

## Remaining decisions before implementation/run

- Accept or revise the proposed terminal length and screen thresholds; validate the S1 comparison sample choice.
- Implement/test the new chain-returning interface and multinomial helper, then measure memory and throughput in W0.
- Freeze M/P and a realistic budget from those results before W1. A 5 h cap is a test constraint, not a promise.
- **W0 (2026-10-26):** smoke 6/6 PASS; 58–72 ms per particle-sweep at 64 and 128 lanes (one compilation); projection 4.15–4.37 GPU h per population at 85 stages (assumed). Proposed freeze: **M × P = 128 × 20** (same cost; more seeds for the ~100-sweep directions; lower seed loss). Awaiting the user's go for W1.
