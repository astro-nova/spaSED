# Global sampler: current work order

Updated **2026-10-15**, including the user's K1b run-2 output, the decision to
audit inherited geometry (G0/G2) before another learned move, and the G0 result.
This is the source of truth for the current diagnosis, queue and adoption gates.
[History](history.md) holds experiment details; the
[cell index](../scripts/cells/README.md) distinguishes current tools from completed experiments.
The [previous plan](archive/new_plan_snapshot_2026-10-15.md) is archived, not an additional queue.

**Goal:** one general, adaptive global sampler for scene fits, under 10 h per
source, across images, models, filters and supported priors. No manual regional
fits merged with unknown weights. Adoption requires evidence on both the AGN host
and TNG galaxy. No tested global sampler has yet met this goal.

**Current decision:** improve and validate joint shared–spatial relaxation before
adding more temperature/bias machinery. M/M′ is the AGN test case; its posterior
weight is not a prerequisite. K1b's learned straight-line slice candidate failed
its screen in both physical and unconstrained coordinates. **Before building
another learned move, audit the inherited geometry** (section G): K1b run 3 (the
metric-mapped direction) is **paused**, not rejected.

**Hypothesis under test:** the inherited band preconditioner, possibly combined
with insufficient subsequent adaptation, makes local relaxation inefficient away
from the pilot's configurations. **G0 does not support its population-specific
part** in the tested quantities. At frozen settings, L, H and M′ show the same
acceptance (0.91–0.93), zero divergences, equal HMC cost and equal local
movement along K1a's direction. The slow component of that direction is present
in every population, L included: drift-removed τ ≈ 8–9 against raw τ 28–47 in
the last third. A uniform deficiency is untested; realized acceptance of
0.91–0.93 against the HMC default target of 0.8 is the one uniform hint.

**G0b + G1′ ran (2026-10-15; details in history).**
- **Pre-stated check failed marginally:** one control's R_lin is 2.00–2.09
  against ≤ 2. The θ-space R definitions are invalid for bounded quantities, so
  there is no formal verdict on s.
- **Robust result (z-space, held out, both splits):** the frozen β = 1 metric is
  far too narrow in a few directions (held-out within-chain variance ≈ 47,
  pooled up to ~2000) and moderately too narrow along s (R_lin ≈ 5 within,
  about 2–4× the controls). Those top directions carry only 1–3% of ∂s/∂z.
- **Other findings:** lanes keep their offsets along s for ≥ 500 sweeps in every
  population. Absolute lag-1 movement is M′/L 0.87 and H/L 0.8.
- **Acceptance:** 0.91–0.96 in every β = 1 run against the 0.8 target. This is a
  cost issue, not a bias, and is consistent with an adaptation tighter than the
  production chains need.
- **Decision pending (user):** proposed is a short CPU follow-up (G1′b), then a
  reduced G2 (arm 1 vs arm 2, pooled training states). G1′b would cover:
  - which parameter blocks carry the mis-scaled directions;
  - the bulk reference tr Cov(z)/D;
  - the relative round trip;
  - the pilot's warmup acceptance and step per round at the top slot, to tell
    whether dual averaging converged in the warmup.

Under the widened rule, arm 2 would be a test of a general metric improvement,
**not a test of s**.

Superseded queue entry (kept for the record): the G0b + G1′ cell
([g1p_metric_scale_cell.py](../scripts/cells/g1p_metric_scale_cell.py)) contains:
- the corrected multi-lag MSD, with no per-lane detrending;
- the absolute lag-1 check;
- R = actual variance / |∂s/∂z|² in the frozen kernel's coordinates z, with
  the fast controls as a check;
- the Cov(z) spectrum, cross-fitted by chain, with its overlap with ∂s/∂z.

Pre-stated reading (in the cell):
- **Mis-scaled along s** (held-out R_s ≥ 4 and ≥ 4× the controls, in both
  splits): run arm 2 trained on pooled L/M/M′/H states.
- **Calibrated** (R_s ≤ 2): skip G2.
- **Held-out mis-scaling off ∂s/∂z only:** arm 2 is possible as a general
  metric improvement, but it is then **not a test of s**.

There is no τ conversion of R, and neither variance is Var_π. The options as
they stood:

- (a) **Measure the slow component first** (CPU, seconds, from the same
  records). Use non-detrended MSD over the whole run up to lag ~T/2, the decay
  of between-lane differences, and which summaries (shared vs spatial) co-move
  with each lane's slow centre of s. This defines the outcome measure that
  either (b) or (c) needs.
- (b) **Reduced G2:** arm 1 vs arm 2, with arm 2's adaptation trained on pooled
  dispersed L/M/M′ states so that the low-rank metric can see the
  between-population directions. Judged on the slow component. Arm 3 deferred.
- (c) **Skip G2** and return to joint collective moves (K1) with the refined
  diagnosis: a narrow local conditional and slow wandering of its centre, in
  every population.

G1 stays optional. G2 as designed (three arms) is on hold, not implemented and
not ready to run. No GPU run is queued. Do not rerun K1b, build run 3, integrate a slice move or
advance to K1c. Secondary CPU work on TNG and V2a remains available below; neither
is a prerequisite.

## Current diagnosis

| Question | What is established | What remains unresolved |
|---|---|---|
| Does the existing baseline help? | Emulator, amplitude coordinates, HMC, adapted metrics, collective slices and execution improvements give measured local/cost gains. | These gains have not produced adequate global mixing. |
| Can temperature change AGN configurations? | C2's prescribed free heating/cooling trips changed the coarse label in 22/32 lanes; biased trips steered 32/32. | Those trips bypass exchange acceptance and do not demonstrate exact equilibrium transport or complete coverage. |
| Do arrivals equilibrate? | C2c to 600 free sweeps: L generally settles; H is mixed; most M arrivals retain a likelihood deficit, with some slow relaxation. | A3b is a reference population, not certified equilibrium. Agreement in likelihood or two coordinates is insufficient. |
| What is M′? | A convenient name for M-labelled arrivals with persistent differences, initially dust4/dust_bump and fit. | Separate basin, posterior mass and hot-side preference are unestablished. K1a populations overlap along its learned projection. |
| Why does AGN sampling stall? | Origin memory and coupled collective relaxation are repeatable problems, including cold metastability on a mock (A3b). | There is no complete causal separation of path, local dynamics and configuration weights. The specific M/M′ distinction is not mock-validated. |
| Is inherited geometry limiting local relaxation? | Historically (`mcmc_investigation_new.md` §3, finding 3; earlier model/states) the core stars–AGN curvature went from ≈ 0.009 at the reference to ≈ 2×10³ at a displaced β = 1 state under the same preconditioner; the displaced-state re-estimation check was left unfinished. C2c ran with the pilot's frozen band *and* frozen adaptation; A3b's cold runs briefly re-adapted metric, step and integration time (16 sweeps) on the inherited band. | **G0 (C2c, frozen):** no population-specific difference in acceptance, divergences (zero), HMC cost or local movement along K1a's direction; the slow component is present in L too. Whether a uniformly re-adapted or rebuilt geometry speeds the slow component is untested (decision pending). The historical numbers motivated the test; they did not establish the cause. |
| What limits TNG? | The prior path is long (Λ ≈ 51), even under the ideal-swap benchmark; memory occurs at β 0.01–0.1. | A better AGN local kernel alone does not solve TNG's path length. U2 found no cold hysteresis in its tested windows, not proof of global convergence. |

L/M/H are diagnostic clusters in two summaries, not an exhaustive basin catalogue.
M′ shares the M label in that projection. Lower likelihood alone neither excludes
posterior mass nor justifies ignoring an algorithmic trap. The 15-nat median gap
cannot determine a volume ratio or be integrated unchanged across temperature.
Persistence under a tested kernel does not by itself establish a discrete barrier.

C2b's W ≈ 100–140 and broad temperature hysteresis are **diagnostics of the fast
schedule**. Its asymmetric, partly trajectory-learned protocol was not implemented
with a valid paired reverse construction. The quoted exp(−W) values are not a
measured acceptance rate of an exact sampler; a 40× slowdown is an extrapolation.
They do not establish a single kernel defect at every temperature.

## Active work: G — inherited-geometry audit

Scope: the AGN host's local kernel at β = 1, using the K1 populations. It tests
the hypothesis above; it does not change the target, priors or baseline.

**Two layers, kept distinct throughout:**

- **Band preconditioning:** the underlying coordinate geometry — per-pixel blocks
  (`mass_chol`), shared block, coarse correction (and the amplitude map and
  centring reference the band carries).
- **Adaptation on top:** the adapted diagonal/low-rank metric, step sizes and
  integration times.

C2c inherited both frozen from the pilot (`fixed_temperature_start(...,
phase="production")`). A3b's cold real/mock runs re-adapted the second layer
briefly (`phase="warmup", keep_adaptation=True`, 16 sweeps) but kept the pilot's
band. So it is not correct that every part of every tested kernel was trained only
in L; it is correct that no tested kernel rebuilt the band away from the pilot.

### G0 — existing-record diagnostic (CPU; **completed 2026-10-15**)

**Result** (details in [history](history.md)): the record checks pass.
- **No stiffness signal:** M′/L acceptance 0.99 [0.98, 0.99], zero divergences,
  A3b's per-chain step M/other 0.97 [0.82, 1.15].
- **No movement deficit:** HMC MSD(1) along s, M′/L 1.00 [0.91, 1.11] and held-out
  1.06. H moves more, 1.35. V and the fast controls ≈ 1.
- **Slices** give about 1–2% of the lag-1 movement along s.
- **Two time scales in every population:** drift-removed τ 8–9 equals the lag-1
  AR(1) estimate, while raw τ is 28–47 (last third) and K1a's τ ≈ 96.
- **Correction:** the cell's "4 s_w²/(MSD(K)/K)" and "crossing" columns are
  window artifacts (≈ 2K for every observable). Drift-removed MSD in a finite
  window saturates at 2σ_w² and cannot measure the slow component.

Design as specified (kept for the record):

**C2c is the test; A3b is a sanity check.** C2c: 600 sweeps, 64 lanes, frozen
pilot band and adaptation. Every lane took the top slot's step size, metric and
integration time (`fixed_temperature_start`, production phase).

**HMC cost is equal across lanes by construction** (checked in the driver):
fixed-length HMC uses one leapfrog count per batch (`batch_length`; the jitter is
drawn per batch, not per lane), and a divergence only sets a flag — the full
trajectory still runs. Confirm on the records that `n_leapfrog` is equal within
each batch and matches in mean across populations; then per-sweep HMC movement
*is* movement per unit HMC cost and no proxy is needed. Slice moves are the
exception: their evaluation counts vary by lane and were not saved, so slice
movement is reported separately and **uncosted**.

**Computations,** per destination population (L, H, M′; free/biased arms kept
separate where counts allow), over the last third and over the whole run as a
check:

1. Acceptance (the recorded mean Metropolis probability) and divergence rate.
2. HMC movement per sweep: E[Δs²] along K1a's observable s = S·w from
   `kernel_change` (× `sd_ref`, projected on w), plus the same along V and a
   couple of fast summaries. Slice movement (`local_change − kernel_change`)
   alongside, uncosted.
3. **Multi-lag MSD** (user, 2026-10-15): E[(s_{t+k} − s_t)²] for k = 1, 5, 25,
   100 per population, after removing each lane's linear drift. Flat MSD(k)/k is
   genuine diffusion; falling MSD(k)/k is mostly reversible jitter, and then the
   useful diffusion coefficient is the large-k slope MSD(K)/K, not lag 1. Lag 100
   in a 200-sweep window has few pairs and is noisy.
4. **Diffusion check.** With per-sweep movement δ, crossing a spread σ takes
   ~(σ/δ)² sweeps. Convention: `pooled_tau`, τ = 1 + 2Σρ. For AR(1),
   E[Δs²] = 2σ²(1−ρ) and τ = (1+ρ)/(1−ρ) = 2(1+ρ)σ²/E[Δs²] → 4σ²/E[Δs²]. The
   factor would be 2 under the e-folding convention. Compare the measured τ (raw
   and detrended) with 4σ_w²/MSD(1) and with 4σ_w²/(MSD(K)/K). Use the
   full-update movement, since τ was measured under HMC + slices. A measured τ
   well above the lag-1 estimate is the jitter case. Crossing estimate:
   σ_p²/(MSD(K)/K), with σ_p² the pooled spread of s over A3b M and C2c M′.
   C2c's M′ lanes still drift; the drift is reported separately.

**Pre-stated readings** (descriptive; G2 decides):

- **M′ accepts less or diverges more at the same frozen step size:** stiffer
  there than in L. Supports the mismatch; arm 3 should help more than arm 2,
  whose re-adaptation would mainly shrink the step and slow everything.
- **Equal acceptance, normal movement along V and fast summaries, low movement
  along s only:** either the metric's scale/orientation along that direction is
  wrong for M′, or the posterior is genuinely narrow there. G1 along the
  direction separates these; G2 decides.
- **Equal acceptance, equal E[Δs²] across populations, σ²/E[Δs²] consistent with
  τ:** M′ random-walks at the normal rate over a long distance — a distance
  problem, not a population-specific geometry problem, pointing back to collective
  moves for a stated reason. This does not exclude a uniform mis-scaling along s
  under the pilot metric (arm 2 tests that); whether G2 still runs, or runs
  reduced, is then a decision to take on the G0 result.

Screening heuristic used by the cell for "differs": the 90% lane-bootstrap
interval of the M′/L ratio excludes 1 and the point estimate lies outside
[0.8, 1.25]. It is not a calibrated test.

**A3b sanity check.** Dual averaging there was per slot, and each cold chain is
its own slot, so the final step sizes were adapted per chain: compare them by
configuration label (U1-start M chains against pilot-start chains). Smaller steps
where the geometry is stiffer would be a direct stiffness signal under the
inherited band. Caveats: only 16 dual-averaging updates centred on the inherited
step (noisy), and each chain also re-fitted its own metric, which can absorb part
of the stiffness. Otherwise A3b contributes acceptance and movement only.

**Optional, from C2c's endpoints** (sweep 0 and the end, two states per lane):
M′ against L in ln L and in each prior term (GMRF, radial AGN prior, 1-D prior
densities, and the u-coordinate log-Jacobian separately). Note what V contains:
with an exact joint-prior reference V = ln L, so the ~15-nat V deficit is a
likelihood deficit by definition and the prior terms are a separate comparison
outside V; if the pilot's reference omitted spatial priors, those enter V. Check
the pilot's reference description first. Point values at states are not weights.

**What the files hold** (from the cell scripts and the driver's production record):

| Diagnostic | C2c (`c2c_agn_relax.pkl`, the driver checkpoint; 600 sweeps, trace every sweep) | A3b cold (`a3b_agn.pkl` `out["cold_real"/"cold_mock"]`; 24 chains, 40 min each) |
|---|---|---|
| HMC acceptance | Per sweep, per lane (`acceptance`) | Per sweep, per chain (`acc`) |
| Divergences | Per sweep, per lane (`divergent`) | **Not saved** |
| Leapfrog steps (gradient cost) | Per sweep, per lane (`n_leapfrog`, `hmc_steps`); equal within a batch by construction | **Not saved** |
| Step size / integration time / metric | Frozen top-slot values: `step_size`, `state["T_hmc"]`, `state["metric"]` | Final step size per chain only; re-adapted T and metric **not saved** (the warmup result was discarded) |
| Seconds | Per sweep for the whole batch (`seconds`, `groups` per batch); not separable by lane or population | Per sweep, compile time removed (`sec`); same limitation |
| Movement | Summaries every sweep; per-lane per-summary change from the HMC kernel alone (`kernel_change`) and from the full update incl. slices (`local_change`), in `state["sd_ref"]` units | Summaries every sweep only (no kernel/slice split) |
| K1a observable s = θᵀAw | From the summaries (S·w), every sweep; kernel-only change via `kernel_change`·sd_ref·w | From the summaries, every sweep |
| V | Per sweep, per lane | Per sweep, per chain |
| ln L and prior terms (beyond V) | **Not saved**; recomputable only from stored states: sweep 0 (`ladder_samples`) and the final state | **Not saved**; recomputable from states every 25 sweeps (`a3b_agn_states_<arm>.npy`) |
| Slice-move cost (evaluations, budget hits) | **Not saved** | **Not saved** |

Per-population wall time is not available from either file (lanes share lockstep
batches); in C2c it is not needed for HMC (equal leapfrog counts), and slice cost
is unknown. **Report unavailable diagnostics as unavailable; do not infer them.**

G0 describes the frozen kernel by population; it does not by itself decide the
hypothesis. Good acceptance does not exclude poor geometry — small steps can
accept well while moving slowly. A problem with the records or the design that G0
exposes should change G2 first.

### G2 — decisive three-arm intervention (GPU; designed, not implemented)

| Arm | Band | Adaptation (metric, step size, integration time) |
|---|---|---|
| 1 | Pilot band, as C2c | Pilot's, frozen (current baseline) |
| 2 | Pilot band | Fresh adaptation on the training states, then frozen |
| 3 | Rebuilt from representative M/M′ training states | The same procedure as arm 2, then frozen |

Arm 3 can use `reestimate_preconditioners` (averages per-pixel Gauss–Newton
blocks, the shared block and the coarse curvature over several states, regularized
relative to the current blocks; keeps the band's amplitude map and centring
reference). It is experimental and has never been run on a real fit; check its
output and per-state cost on a few states first. Arms 2 and 3 must use one
identical adaptation procedure (the cell must state which: fresh
`phase="warmup"`, or `keep_adaptation=True` as A3b).

Design requirements:

- **Evaluation starts:** held-out **L, M and M′** states. L tests whether
  improving M/M′ harms performance elsewhere.
- **Training/evaluation separation** by whole chains and, where possible,
  independent ancestry (C2c arrivals and A3b chains share ancestry; state what
  independence remains). Training states for arm 3's band and for arms 2–3's
  adaptation come only from the training split.
- **Freeze** all settings before measurement; restart every arm from identical
  physical evaluation states with matched seeds/streams where possible.
- **Matched measurement time.** Report rebuild, compilation and adaptation costs
  separately, and include them in overall efficiency and adoption decisions.
- **Measures:** movement and reduction of start dependence in K1a's observable,
  withheld summaries (not used to learn that direction), and the likelihood and
  prior components of V. A better likelihood alone is insufficient; success is
  approach to a common distribution across starts, not reaching higher-V states.
  Judge movement on the slow component, not lag 1: an arm that only adds
  reversible jitter looks better at lag 1 and no better at long lags. Use
  **non-detrended** MSD at lags up to ~T/2 over records long against the slow τ,
  or the decay of between-start differences. Drift-removed MSD in a short window
  saturates at the local spread and cannot see the slow component (G0's
  correction).
- **τ** only when stationarity and record length support it. A short screen can
  reject an ineffective arm without resolving equilibrium mixing; a positive
  relaxation claim needs adequate evidence (≈ 10τ is a planning heuristic for
  that, not a requirement for every screen).
- **Budget:** the suggested hour-scale cost is an estimate to check with a
  bounded feasibility pass, not a promised runtime. Ask before anything that
  could approach doubling total sampling cost.

- **Records to save, per arm** (what C2c/A3b lacked). The arms will differ in
  step size and length, so here leapfrog counts and measured seconds are the real
  cost measure:
  - the adapted metric, step sizes and integration times (keep the warmup
    result; A3b discarded it);
  - per-sweep divergences, leapfrog counts and the `kernel_change` /
    `local_change` split (`trace_every=1`);
  - slice evaluation counts — **needs a driver change**: `_finish_local` does not
    return them today. Vmapped slice loops likely run to the batch's slowest
    lane, so record per-lane counts and per-batch seconds;
  - ln L and prior terms: V per sweep already holds ln L (plus any omitted
    spatial priors); compute the prior terms offline from the stored states
    (prior-only, cheap) unless the fused `parts` evaluation exposes them at no
    extra cost;
  - states every ~25 sweeps (`keep_ladder_every`);
  - measured seconds per arm, with rebuild, compile and adaptation separate.

Before it runs, the cell must state its preregistered reading (comparison
yardstick, thresholds, what counts as harm on L). The plan does not fix numeric
thresholds yet.

### G1 — optional geometry evidence (supports interpretation only)

Measure geometry under the **complete effective preconditioning** HMC actually
uses (band + adapted metric + step size), at evaluation states of each population.

- K1a defines a scalar observable s(θ) = θᵀ A w; it does **not** define a unique
  full-state displacement. Transform ∇s into effective HMC coordinates and, where
  affordable, measure its overlap with estimated stiff and soft modes.
- Curvature along K1b's regression response may be reported, labelled as
  curvature along that candidate displacement.

Rejected shortcuts (do not use):

- "Condition numbers within 2× rule out geometry mismatch."
- "A directional Rayleigh quotient and λ_max determine the steps needed to move one
  unit along the observable." The √(λ_max/λ_d) timescale applies to a locally
  Gaussian eigendirection; general projections mix modes, and endpoint spectra do
  not capture the geometry along trajectories.

G2, not G1, tests whether changing geometry helps.

### G3 — only after a demonstrated G2 gain

- First a fixed, state-independent mixture of frozen invariant kernels (e.g. both
  bands). A trade-off between populations motivates testing a mixture; it does not
  establish its efficiency.
- State-dependent kernel selection needs a valid reversible-component or
  extended-state construction, specified before it is built. A simple
  selection-probability correction does not automatically wrap the full
  HMC-then-slices composition; GIST is a relevant framework, not a substitute for
  that specification.
- Then the downstream gates below are unchanged: representative temperatures, the
  exact ladder (K1c-type step), the same automatic rule on TNG, E1–E5 on both
  images.

## K1 joint parameter relaxation (paused for G)

### K1a — completed diagnostic, direction provisional

Cell: [c3a_m_residual_direction_cell.py](../scripts/cells/c3a_m_residual_direction_cell.py).
Uses A3b M chains and C2c M-labelled arrivals, all shared/spatial summaries, with
whole-chain/repetition and time holdouts. These trajectories share ancestry, so
this tests reproducibility across trajectories rather than independent discovery.

- Initial 200-record test: unresolved; τ 54–78 exceeded T/10.
- After extending C2c to 600 sweeps, T = 494 (limited by A3b): held-out
  between/within ratios 1.22 and 1.73, conservative noise level 0.39,
  leading-direction |cos| = 0.94. Carriers: dust4, core AGN, tage, dust_bump,
  dust1 and logzsol. The earlier dust2-level family no longer showed a clear excess.
- **Formal verdict remains unresolved:** τ ≈ 96 > T/10. The user authorized
  using this direction provisionally for K1b; do not relabel this as a passed gate.
- Populations overlap on the projection. It is not established that this direction
  explains the residual likelihood deficit or supplies a good transition route.

Retain the original heuristic: held-out ratio ≥ 3× conservative 2τ/n in both
splits, τ ≤ T/10, and vector or leading-subspace agreement ≥ 0.7. Nominal noise is
τ/n with the implemented τ convention. Unresolved means insufficient evidence;
unsupported means the resolved test does not support the direction. Neither
verdict establishes posterior topology. No further extension is queued.

### K1b — both screens completed; this candidate screened out

Cell: [c3b_learned_slice_screen_cell.py](../scripts/cells/c3b_learned_slice_screen_cell.py).
Candidate: frozen response d = Cov(θ, s)/Var(s), or its u-coordinate counterpart,
learned on split A; raw and 5×5 patch-smoothed spatial responses. Held-out split-B
starts: 16 per population, 30 slice moves, no HMC between moves. Width 2 s-units,
stepping-out budget 8, shrinkage cap 30. The u density includes the log-Jacobian.

Run 2, supplied by the user on 2026-10-15:

| Variant | Main limit | MSD at comparable time, A3b M / M′ | Outcome |
|---|---|---|---|
| θ raw | Support 0.05 / 0.08 vs population gap 1.93; all 64 binding endpoints are log_lagn_5500 | 0.000 / 0.001 | Fails: bounds pinch the direction. |
| θ smoothed | Support 0.17 / 0.35; log_lagn_5500 binds 55/64 endpoints | 0.000 / 0.001 | Fails: smoothing does not resolve support. |
| u raw | No box; little movement along the conditional line | 0.016 / 0.018 | Fails: about 4% / 7% of HMC's MSD. |
| u smoothed | No box; little movement along the conditional line | 0.019 / 0.016 | Fails: about 5% / 6% of HMC's MSD. |

HMC yardstick: 0.376 / 0.270 at 3.62 s/sweep for 32 lanes; compared with 8–10
slice moves at 0.37–0.45 s/move. This is the screen's timing yardstick, not a fresh
baseline-plus-candidate run. u expansion-budget hits were 1–3%, shrink failures
zero. The inf/nan support quantiles and NumPy warning describe unbounded u support,
not a reported non-finite target density.

The preregistered gate was ≥ 3× HMC MSD at comparable time **in both populations**;
θ also required median support ≥ max(2× gap, 2). Every variant fails by a wide
margin. u removes the bound obstruction but does not make this fixed line useful;
the result is consistent with a narrow conditional along it. It does not rule out
joint moves, curved responses or a different learned subspace.

**Do not run the planned baseline-plus-this-slice comparison.** The candidate did
not earn that stage. Keep the cell and saved results as evidence; no implementation
or sampler settings change follows from this result.

### Paused proposal and downstream gates

**Paused for G: metric-mapped direction (K1b run 3, not built, untested).** Revisit
after G2; if G2 changes the band or adaptation, the metric it would use changes too.
Keep the population-learned summary combination, but construct the joint response
from the pilot's adapted β = 1 covariance: d = Σ̂a/(aᵀΣ̂a), in the corresponding
band coordinates, with a fixed at a reference state. Before a screen, verify the
metric's covariance convention, coordinate transforms and projection normalization.

The proposed motivation is noise in the high-dimensional regression. For a
Gaussian target and linear projection, the exact covariance response gives a
line conditional with the projection's marginal variance. That identity motivates
a covariance-based alternative; it does **not** show that this non-Gaussian screen's
small movement is caused by regression noise. Curvature, heterogeneous populations
and finite slice settings remain possible contributors. The claimed ~600× precision
inflation / D/n_eff explanation is a hypothesis, not a measured diagnosis.

Keep the K1 objective and baseline fixed. Before another GPU screen, state what
changes relative to the failed straight lines, shared-only moves, map B, fixed
compensation and C1. A learned discriminating direction is not automatically a
useful proposal. Regression dominated by population separation can resemble a
mean difference; spatial smoothing and line-length adaptation have now been tested.

For any future candidate:

1. A bounded feasibility screen from held-out states of both populations, with
   explicit density/coordinate/reverse accounting and cost. Freeze learned settings.
2. Only after a gain: baseline versus baseline plus candidate at matched wall time,
   full-state relaxation retained. Judge loss of start dependence in the learned
   direction and withheld summaries, likelihood/prior parts and actual movement.
   Success is agreement in distribution, not reaching the higher-likelihood states
   or forcing equal directional rates.
3. **K1c, only after that gain:** representative problematic temperatures, then the
   unchanged exact ladder; require cold sampling and communication per hour gains.
4. The same automatic adaptation/evaluation rule on TNG before adoption.

Implementation lessons retained: shared-containing θ patterns trigger full
likelihood evaluation. Give a future learned move its own sweep so ordinary
spatial slices retain conditional-table caching. Existing low-rank metrics can
see between-population variation if their training draws contain it; the proposed
advantage is deliberately learning from dispersed populations, not a categorical
limitation of metrics.

## What worked, what failed, what is only diagnostic

“Kept” means measured benefit in its stated scope, not proof of global convergence.
“Screened out” applies to the tested construction/settings, not the whole method.
Details and run numbers are in [history.md](history.md); older designs and experiment
IDs are preserved in the [plan snapshot](archive/new_plan_snapshot_2026-10-15.md).

| Work / IDs | Status | Practical consequence |
|---|---|---|
| Exact joint-prior draws, photometry emulator | **Kept** | Baseline reference and forward-model acceleration. |
| Amplitude map; fixed-length HMC; per-temperature diagonal/low-rank metric; collective slices; execution improvements | **Kept** | Measured local/cost gains; retain as baseline. |
| Coarse geometry correction | **Worked locally** | Fixed historical TNG local curvature problem; not a global-mixing result. |
| NRPT driver / pilots | **Framework retained; global gate unmet** | Both pilots had zero tours; no production adoption. |
| A3b cold real/mock | **Diagnostic finding** | Cold configuration persistence also on mock; model misspecification is not an adequate general explanation. |
| L1/A1/A3a/A3d, N1/N2/P1 | **Diagnostic findings** | Origin memory and path/cost estimates; do not turn unequilibrated occupancies into weights or proven phase transitions. |
| A3f/K1a slow-direction rule | **Useful diagnostic; K1a provisional** | Finds repeatable collective differences, not their full transition geometry. |
| U1 AGN-front umbrella | **Fails within-window agreement** | Hidden shared/coupled memory remains. |
| U2 TNG cold umbrella | **Inconclusive, no detected hysteresis** | No positive global-mixing result or proof of unimodality. |
| U3 one-coordinate / U4 two-coordinate pulls | **Partial displacement, insufficient relaxation** | Coordinate changes can leave a residual family behind; no full umbrella sampler adopted. |
| C2 prescribed free/biased heating–cooling | **Coarse reachability shown** | Bias steers destinations; free trips also convert. No exact transport or weights established. |
| C2b work / C2c endpoint continuation | **Diagnostic findings** | Schedule lag and residual memory; C2c extended to 600 sweeps. |
| K1b learned line slices, θ and u | **Screened out** | θ support failure; u displacement far below HMC. No full comparison queued. |
| K1b run 3, metric-mapped direction | **Paused, not built** | Waits for G0/G2; regression noise as K1b's cause is a hypothesis. |
| G0 frozen-kernel record diagnostic | **Completed** | No population-specific stiffness or movement deficit; a slow component in every population. Arm 3's motivation weakened; G2 decision pending. |
| Preconditioner re-estimation at visited states | **On hold (G2 arm 3; not implemented); never run on a real fit** | G0 found no population-specific signal for it; the old curvature result remains untested under today's model. |
| C1 translation NCMC, θ and u, K ≤ 50 | **Screened out** | No accepted conversion; shared-only moves leave pixel configuration behind, full directions costly. Steered NCMC untested. |
| F1/F2 compensated maps A/B | **Per-move gains only** | Exact/cheap constructions, no demonstrated gain on the decisive slow direction. |
| A1 old-posterior compensation; A3b hot +S/B/Bb | **No matched-time gain** | Stop these tested arms. A3b hot test had little power; no general impossibility claim. |
| Fixed shared coupling K ≠ 0 | **Neutral** | Not a default fix for collective relaxation. |
| Extra trajectories/slice patterns; stand-alone scale move A3e | **Screened out** | Cost without useful gain/reach in those tests. |
| Fixed-ridge, affine/curvature transport, earlier mixture/subspace proposals | **Screened out** | Tested estimators/maps fail; general transport remains untested. |
| Tempered SMC | **Parked after lineage collapse** | No restart without a changed construction. |
| NRST N3b on prior path | **Gate failed** | Zero tours in 3 h; matched NRPT also zero, so drivers not ranked. N3c not run. |
| Diagonal variational reference V0c / V1 | **Stopped** | TNG path not shortened; AGN bridge cancelled. Structured V2 remains untested. |
| D0–D0d reference diagnostics | **Useful diagnostic** | Field-level-dependent spreads explain missing dependence; variance inflation/low-rank q did not solve it. |
| R0b native-scale downsampling, SMC AGN screen; user-selected Fe II UV/Balmer continuum | **Adopted target setup** | Preserve current data/model. Comparisons on older targets are historical. |
| M1–M8b core/model investigations | **Completed, not a sampler fix** | Core residual remains; χ² localization does not decide posterior mass or sampler design. |

## Parked and secondary work

These are not additional GPU jobs in the active queue.

| Work | Current disposition / condition for revisiting |
|---|---|
| TNG slow-direction analysis at β 0.01–0.1 | Secondary CPU work on saved pilot origins; not yet written. Cold U2 is not a substitute. |
| TNG coverage route | Deferred decision: the current zero-tour ladder and a cold ensemble both leave coverage unresolved; compare their evidence and efficiency within the budget later. A negative quench diagnostic does not authorize cold-only production. |
| Scientific prior changes | Separate from sampler tests. Neither prior-volume dominance of a configuration nor removal of the configurations by alternative priors is established. |
| V2a structured reference | Secondary CPU line, both images: field level plus level-dependent pixel spread; evaluate actual held-out q, dependence excess and shape. |
| V2b bridge | Only if V2a removes most dependence excess on both images; then TNG bridge gate Λ_var ≤ half prior-path length, retaining the independent-prior route. |
| New umbrella/bias network, steered NCMC, optimized paths, mode-aware jumps | Unvalidated alternatives, not automatically next after K1b or G. Need a concrete changed mechanism and bounded screen. |
| R1 fewer replicas; E2a cold compensation; S3 detailed cost profile | Not run / lower priority; ideal cost or per-move gains are not observed sampling gains. |
| Exact conditional amplitude draws | Deprioritized, not disproved by the amplitude map. |
| M/M′ per-band/per-region χ² comparison | Optional interpretation, not a prerequisite or a test of mass/barriers/misspecification. |
| T0 reduced testbed | Available development idea, not a substitute for both scene tests. |
| A1b/A2, V1, N3c, old U3 line profile | Cancelled, stopped, gated off or dropped; no pending rerun. |
| Explore-then-weight separate regional runs | Outside the requested general pipeline unless the user changes the objective. |

## Evaluation and production gates

Keep E1–E5; clearing a short candidate screen does not waive these comparisons.
All arms are compared at matched wall time; adoption requires clear gains on both images.

| Gate | Required evidence |
|---|---|
| E1 | Fixed-temperature relaxation from dispersed/displaced starts. |
| E2 | Cold ESS per hour and Monte Carlo error for the reported quantities; stuck-chain ESS alone is insufficient. |
| E3 | Configuration communication in coexistence ranges, with residual summaries checked. |
| E4 | Ladder passages, lineage flux, physical changes and total cost. |
| E5 | Two independently initialized 10 h production runs per image, only after the earlier gates. |

E5 assesses agreement across runs, stability across blocks, adequate ESS/error,
relaxation of origin dependence and reference arrivals with real physical change.
No single statistic proves complete exploration. Keep **exploration unresolved**
when evidence is inadequate. E5 is an evaluation budget, not a change to the
under-10-h-per-source pipeline goal. No production run is currently queued.

## Standing rules

- Keep the HMC/amplitude-map/metric/slice baseline, emulator and scientific priors.
  The ladder remains the global framework; alternative paths/drivers need their gates.
- Use the same automatic learning/adaptation rule across images. The user permits
  learned mode/direction information (2026-10-14); no hand-named mode menus,
  per-image code or assumption that the discovered configurations are exhaustive.
- Freeze adapted settings in production. Recompute any state-dependent compensation
  at the current state. Exact target/reverse/Jacobian accounting is required.
- One GPU job at a time; short bounded screens before long runs. Ask before a
  change that could roughly double total sampling time; existing authorization stands.
- Initial AGN feasibility screens may precede TNG; both images are required for adoption.
- Do not require cold-chain convergence or proof that cold NUTS fails before developing
  the global sampler. This does not waive E1–E3.
- Do not change priors or target components to make a sampler pass. Unsupported
  components must be resolved explicitly. Fit quality, cluster labels and quench
  frequencies are not posterior weights.

## Records and maintenance

- [History](history.md): dated observations, numbers, corrections and failed attempts.
- [Cell index](../scripts/cells/README.md): which cells are tools, completed experiments
  or dropped; scripts remain in place for reproducibility.
- [Pre-cleanup plan snapshot](archive/new_plan_snapshot_2026-10-15.md): complete old
  phases, designs and decision log, including the pending K1b run-2 interpretation.
- [Original maps/exactness log](archive/new_plan_log_2026-10-07.md),
  [NRST design](n3_nrst_design.md), [variational-reference design](v0_variational_reference.md),
  [deferred ideas](ideas.md): background, not competing work orders.

When a result arrives, append details to history, update its status and the next
action here, and update the relevant cell row. Do not append a second queue or
leave a failed candidate's downstream stages marked “next.” Keep CLAUDE.md brief:
it points here rather than duplicating the experiment chronology.
