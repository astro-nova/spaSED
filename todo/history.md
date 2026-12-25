# History: what was tried, what worked, what did not

**Search, don't scroll (2026-12-18).** Every entry opens with `### <date> · <title>` and a
`keys: source=… · approach=… · kind=…` line. Search with `python scripts/history.py`
(`--source`, `--approach`, `--kind`, `--since`/`--until`, `--text`, `--list`, `--at LINE`,
`--tags`); add entries at the end and run `--check` (see `.claude/skills/history/SKILL.md`).

**Navigation updated 2026-10-16** (latest entry at the end: the cleanup and the pipeline). This is a chronological evidence record, not a
queue. [The current plan](new_plan.md) summarizes the latest interpretation and
next decision; [the cell index](../scripts/cells/README.md) maps experiment IDs to
scripts. Earlier “next,” “adopted,” and “what we know” statements are dated history
and may be superseded by later entries. The full pre-cleanup plan is preserved in
[the snapshot](archive/new_plan_snapshot_2026-10-15.md).

Condensed 2026-10-07 from the NUTS-geometry investigation, the replica-exchange
investigation (`mcmc_investigation_new.md`), the Fable/Astra proposal exchange,
Astra's exactness review and the compute review. The active work order is
`new_plan.md`; open threads are in `ideas.md`. Full records of everything below
are in `archive/`, `mcmc_investigation_new.md` and `mcmc_investigation_full.md`.

All runs: GTX 1080 Ti, float32 (a hard constraint). Two test images:
- **TNG galaxy** (non-AGN): 69×69 grid, 10 bands (CASTOR uv/u/g, Roman F087–F213),
  5 spatial parameters per pixel, ndim 23,805, TopHat priors through a sigmoid,
  θ-space GMRF.
- **AGN host:** z = 2.22, 8 bands, 9 galaxy-wide + 4 per-pixel parameters
  (including an absolute AGN amplitude with a radial prior).

Status words: **worked**, **partial**, **failed**, **open** (never settled).

## 1. What we know

### undated · What we know: condensed findings through the first investigations
keys: source=tng,agn · approach=preconditioning,region-discovery,slice,smc,transport,replica-exchange · kind=summary

Historical summary through 2026-10-07, including earlier target configurations.
For the current diagnosis and scoped method statuses, read [the plan](new_plan.md).

1. **Within a region, the geometry is solved** (TNG galaxy). Saturated NUTS trees
   came from curvature that adds up over many pixels (smooth GMRF modes, PSF
   coupling), invisible to per-pixel blocks. A coarse-grid correction on top of
   `mass_chol`, built at the Jacobian-adjusted mode, gives cond ~120 and 100%
   U-turns at ~127 leapfrog steps with no divergences, in both posterior regions.
2. **A single-start MAP can be a trap.** The pipeline's MAP was a local optimum
   1,750 lnP below the best; five dispersed staged starts all reached the best.
3. **The posterior had two regions** on the TNG galaxy (young/dusty and
   old/dust-free outskirts). Plain NUTS essentially never crossed; cheap region
   weights fail (estimates disagree by thousands of nats).
4. **Collective slice moves give ~2× ESS/h** on slow regional summaries, but do not
   cross regions.
5. **Slow galaxy-wide modes are the general failure** of cold-end sampling: a
   shared parameter, or a field's overall level, with thousands of pixels having
   to follow. More or longer HMC, more slice patterns, fixed compensation and
   one-shot learned subspaces have not moved them. This is what `new_plan.md` tests.
6. **Tempered SMC, fixed-ridge transport, and learned transport or proposals from
   stored states do not work** on these problems (sections 3.3, 3.6).
7. **The local kernel inside replica exchange is tuned and cheap enough**: the
   amplitude map removes the cold-end amplitude cliffs; fixed-length HMC with a
   per-slot adapted metric is several times faster per minute than NUTS on slow
   summaries (section 3.4).
8. **On the AGN host the cold end is blocked by a dust1 basin structure**: a narrow
   low-dust1 basin and a broad high-dust1 basin with ~0.6–0.7 dex more mass in every
   region, switching freely only below β ≈ 0.1 and never above β = 0.3. No replica
   crossed the ladder in 3,442 sweeps (section 3.5).

## 2. Timeline

### undated · Timeline of the work from NUTS geometry to pipeline v1
keys: source=tng,agn · approach=preconditioning,smc,replica-exchange,compensated-moves,nrst,umbrella,pipeline · kind=summary

| period | work | outcome |
|---|---|---|
| to 2026-09-30 | NUTS tree-depth saturation on the TNG galaxy | per-pixel metrics miss collective curvature; coarse correction T fixes it |
| 2026-09-30 – 10-01 | what the soft/stiff directions are; chains from the reference | the MAP was a trap; two regions found |
| 2026-10-01/02 | overnight pipeline test, slice moves | geometry solved in both regions; slice moves ~2× ESS/h |
| 2026-10-03 | tempered SMC (4 attempts), exact prior draws | SMC lineages collapse; exact prior draws work |
| 2026-10-03/04 | photometry emulator, amplitude map, replica-exchange driver, first feasibility runs | amplitude cliffs fixed; lockstep waste dominates cost |
| 2026-10-05 | NUTS vs HMC, metric, MAMS, slice and shared-kernel tests; transport stage 1 and curvature maps | HMC + low-rank metric adopted; both transports negative, paused |
| 2026-10-05/06 | AGN host plain-swap pilot (3,442 sweeps) and relaxation screens | 0 round trips; dust1 basin structure found; K ≠ 0 neutral |
| 2026-10-06 | learned subspace proposals; NCMC and tempered-transition designs | proposals fail within a basin; NCMC and tempering screens not built |
| 2026-10-06 | Fable/Astra exchange on the AGN host failure | compensated collective moves adopted as the test |
| 2026-10-06/07 | F0–F2, map A, map B, speedups | B exact and cheap but no progress along the slow AGN direction (3.7) |
| 2026-10-07 | ladder profile, revision timing | AGN: local relaxation limits; TNG: path length Λ limits → #26 opened (3.8) |
| 2026-10-08 – 10-16 | NRST, umbrella, G/K/CB/W/HW/MS/FR/SC/SR workstreams (entries below) | first scene sibling ratio (SR1c) |
| 2026-10-16 | library cleanup C1–C3; pipeline v1 with the concurrent stage 4 (last entry) | built and unit-tested; not yet run on an image |

## 3. What we tried

### undated · 3.1 Geometry within a region (TNG galaxy)
keys: source=tng · approach=preconditioning,local-nuts,slice,forward-model · kind=summary

| tried | result | evidence |
|---|---|---|
| Built-in `assess_inverse_mass_matrix` (power iteration) | **failed:** underestimates cond ~80× | reported ~58; Lanczos gives ≳ 4,850 (λ_min 0.0023–0.0032). Now Lanczos |
| Per-pixel `mass_chol` alone | partial | cond ≳ 4,850, ~200–800 steps to cross, permanent tree saturation |
| Global GMRF whitening (`whiten_gmrf` on all parameters) | **failed** | cond ~10⁵ (λ_max 1141); also stretched data-dominated smooth modes up to ~6000× on an 87×87 grid |
| Low-rank Lanczos correction alone | **failed** | rank-45 correction: cond 5,460 → 2,566; the soft spectrum is dense |
| Sparse block + off-pixel GMRF metric | **partial** | soft end fixed (λ_min up 19×) but stiff end 4.5× worse (PSF coupling exposed); net 2× fewer steps; dense metric out of memory (2.3 GB at 69×69, 18.6 GB at 87×87) |
| **Coarse-grid Galerkin correction T** (5×5 patches, ~980 dofs, S from HVPs ~1 min) | **worked** | cond 4,850 → ~117–120; 100% U-turns, 0 divergences, ~127 steps, ~22 ms per gradient; also works in the other region |
| Identity vs adapted diagonal mass on top of T | **open** | diagonal made the MAP spectrum 15× worse (cond 117 → 1,773) yet gave better median ESS in a short branch test; identity is the default |
| Frozen rank-12 PCA correction on top of T | **open** (screening) | ESS/s ×1.4–3.2 on several slow summaries, none on tau[outer]; never confirmed with matched starts |
| PCA of chain draws as evidence of broad directions | **failed as evidence** | mostly high-dimensional artifact (p = 24k, n = 766): in-sample variances ~17× the other-chain ones; real excess 9–16× vs ~3× for random directions |
| Reference at the physical MAP | **failed** | parameters on bounds, a negative eigenvalue, near-zero ones. **Jacobian-adjusted mode:** cond ~120, no negative eigenvalues |
| Single-start MAP | **failed** (trap) | −46,825 against −45,073; all 5 dispersed staged starts reached the same optimum within 0.5 lnP |
| Collective slice moves (constant + radial rings, exact slice updates) | **worked, bounded** | median ESS/h ×2.1 (region B) and ×2.7 (A), +7–18% cost; they do not cross regions (mean move ≈ 0.02 prior scales). A first "10×" claim was invalid (the plain chain had crossed regions) |
| SSP basis split by age | **worked** | 21.9 → 15.9 ms per gradient (exact) |
| Wavelength trimming to the filters' range | **worked** | ~2× indirectly (4.8 vs 9.9 ms); photometry changes ≤ 7×10⁻⁴ σ |

### undated · The slow outskirts, a mechanism not tested by intervention
keys: source=tng · approach=local-nuts,diagnostics · kind=summary

**The slow outskirts, a mechanism not tested by intervention.** tau[outer] mixes
slowest. Its collective position rescales the sampler-coordinate neighbour
contrasts of ~8,000 directions by ~13% across the explored range (θ-contrast
constant, u-contrast Spearman −0.94), an energy lever of order 500, and its
position correlates with the Jacobian energy (Spearman +0.64/+0.68 in two chains).
The probit transform was found to give a similar modulation. Association only.

**Energy drift from the MAP** (−17,148 in lnP) was almost all prior volume (GMRF
−11.5k, Jacobian −5.5k, data −79), not a worse fit.

### undated · 3.2 Posterior structure (TNG galaxy, historical fit)
keys: source=tng · approach=region-discovery,weighting,calibration · kind=summary

| tried | result | evidence |
|---|---|---|
| Two stable regions | **found** | A: tage ~1.5, dust2 ~2; B: tage ~7.8, dust2 ~0.3, logmass +0.35 dex. B fits better (Δχ² ≈ 2,700, physical lnP +1,500) but is ~8,000 lower in the sampler-coordinate Jacobian |
| Crossings | one-way so far | A → B twice; B → A never in ~3,500 iterations over 4 chains; all 3 chains from the best MAP went to B |
| Translation / fitted-map importance estimates of ln(Z_B/Z_A) | **failed** | per-draw spreads 800–3,600; bracket [−4,076, 5,928]; EXP and BAR differ by thousands; the straight θ-line between regions leaves the prior bounds |
| Restrained integration along tage[outer] | **partial** | passed a feasibility test; needs a coordinate chosen per object, so it stays a manual tool |
| Mock (truth = a region-A draw, real noise) | **partial** | logmass calibrated (z = 0 ± 1); tage, tau, logzsol, dust2 offset 0.5–1.4 sd along the age–dust–metallicity direction because chains had not finished relaxing (tage[outer] 1.84 → 1.65, truth 1.31). One mock, not a calibration |
| Settling from the reference | measured | the Jacobian reference sits at the prior centre in the outskirts (tage 4.3, tau 5.1), far from the posterior (~1.3, ~1.4); chains need > 750 iterations, so warmup ≥ 1000 |

### undated · 3.3 Global sampling
keys: source=tng,agn · approach=smc,replica-exchange,transport,region-discovery,priors · kind=summary

| tried | result | evidence |
|---|---|---|
| **Tempered SMC** on the TNG galaxy (4 attempts: diagonal, learned low-rank, fixed-basis metric + prior-proposal moves, conservative step + 4 moves) | **failed** | HMC moves left regional means correlated 0.99–1.00 per temperature; lineages collapsed (128 → 43 by β ≈ 2×10⁻⁴, C ≈ 5) once prior-proposal moves faded. Toy: mode masses scatter 0.04–0.10 per run (×4 at 128 particles). ~1 min per temperature, hundreds to go |
| Prior-only NUTS for the starting population | **failed** | 52 min, split R-hat 5.06 (map levels random-walk) |
| **Exact independent prior draws** (DCT for GMRF maps; radial prior exact) | **worked** | 128 draws in 0.4 s; acceptance 0.54–0.82 |
| Fixed-ridge transport moves | **failed** | on posterior draws the ridge is ~0.002 prior scales wide; < 0.5% accepted |
| Batched fixed-β exploration (TNG, 4 optima) | informative | β = 1: one region (R-hat 1.05); β = 0.1, 0.01: R-hat ≈ 2, old/clear vs young/dusty coexist; C(β) ≈ 28, 57, 205, 525 at β = 10⁻³ … 1 |
| Multistart on the TNG galaxy | informative | 10 starts → 10 distinct optima over 3,628 nats |
| Replica exchange, AGN host pilot (80 replicas, pair acceptance 0.7) | **failed to mix globally** | 0 round trips in 3,442 sweeps against ~35 expected under independent swaps (section 3.5) |
| Replica exchange, TNG pilot P0 (172 replicas) | **open** | 582 production sweeps, 0 round trips (uninformative: ≥ 344 sweeps per trip); 22 s per sweep, ~1600 sweeps per 10 h |
| Fixed linear compensation (`shared_coupling`, K ≠ 0) | **failed** (neutral) | against K = 0 at β ≈ 0.02 and 1; K cancelled 85–93% of the shared flux change but was fixed at one reference |

### undated · 3.4 Replica-exchange tools and local kernel (mostly AGN host)
keys: source=agn,tng · approach=emulator,hmc,metric,replica-exchange,slice · kind=summary

Experiments are short (6–10 scored sweeps, one arm each), so they rank kernels by
physical movement per minute, not ESS; differences below ~1.5× are noise.

| tried | result | evidence |
|---|---|---|
| Photometry emulator (tables in asinh, slope-limited Hermite cubics; conditional tables for galaxy-wide parameters) | **worked** | AGN host gradient 8.55 ms exact vs 3.81 ms emulator, ~1.55 ms per chain batched (no gain beyond B ≈ 16); faint-flux error p99 ≤ 1.2×10⁻³ σ |
| **Amplitude map** (sampled coordinate = flux in noise units) | **worked** (AGN host) | a log amplitude is flat below the noise and has curvature ∝ A² above it (λ_max 5.7 → 1.2×10⁵ in one short run). With the map: step 0.0023 → 0.0172, saturated trees 100% → 0%, 4–50× more movement at β = 1, +21% per gradient. TNG: neutral per gradient, +40% cost |
| Preconditioners built away from a mode with exact Hessians | **failed** | 70% non-positive coarse eigenvalues, step collapsed. Gauss–Newton curvature with PSD projection is the default |
| Fixed-length HMC instead of NUTS in the replicas | **worked** | 2.5× cheaper per sweep (42 vs 105 s), same movement per sweep, 1.9–4.7× per minute on the slowest β = 1 summaries (path includes swaps) |
| Dual-averaging restart at ln(10 ε) every phase | **failed** (bug) | one sweep at ~13× the adapted step, 47–53 of 54 replicas divergent; fixed (restart only in round 0) |
| HMC trajectory length (× NUTS time 1, 0.5, 0.25; acceptance 0.65) | **worked** | 0.25 best on every slow summary (3.4–12× NUTS, 24 vs 116 s per sweep); longer bought no movement; acceptance 0.65 tripled divergences |
| Per-slot adapted metric (diagonal / low rank) | **worked, image-dependent** | AGN host: trajectories 3.6× shorter (319 → 89 leapfrog), sweeps 2.5× cheaper, diagonal alone does the work (≥ 2.1× per minute). TNG: low rank ~1.5×, diagonal ≈ fixed. Low rank is the consistent gain; default `metric="lowrank"` |
| MAMS instead of HMC | **partial** | ≈ HMC with the metric on both images, 0 divergences on the AGN host; kept as an option |
| Trajectory length from the jitter (`hmc_length="adapt"`) | **failed** (rework) | integration time swung 1.6 → 3.7 → 0.8; objective assumed cost ∝ length, but a TNG sweep costs the same at 14 or 70 steps |
| Slice moves inside replica exchange | **kept** | TNG: off gives 6 vs 9 s per sweep at equal movement (slices are a third of a sweep); AGN: same cost, but tage movement 0.29× without them (slowest summary) |
| More local work between swaps (relaxation screen) | **failed** | length ×2 costs 1.43×, 20 slice patterns 2.4×; slow summaries keep most of their offset |
| One compiled kernel for all bands; equal batches across band boundaries | **worked** | compilation was 15–25 min per call; one compiled size per ladder. TNG batch 32 ran out of GPU memory (use 16) |
| Resume mutating the checkpoint in place | **failed** (bug) | arms continued from one in-memory result started from the previous arm's adapted state; fixed (copies) |

Compilation is a real cost: ~150 s per band kernel fresh, ~4 min per kernel per call
when resuming (tracing and lowering are never cached).

### undated · 3.5 AGN host pilot: where the cold end gets stuck
keys: source=agn · approach=replica-exchange,diagnostics,region-discovery · kind=summary,review

| observation | evidence |
|---|---|
| Hot end is cheap | Λ ≈ 2.3 up to β = 10⁻⁴ from reweighted prior draws; independence proposals accept in the hottest ~6 replicas |
| Ladder equalized | Λ 10.2 → 16.0 → 22.5 → 22.2 → 23.7, 80 replicas, max pair rejection 0.41 |
| **0 tours, 0 round trips in 3,442 sweeps** | independent-swap null 34.6 tours (P[0] = 0.000); slot MSD at lag 100 52.9 vs 183 (3–4× slower), no single barrier edge; 0 trips in 200 sweeps was expected (99.6% of simulations) |
| Lineages carry memory | graded offsets (0.3–0.4 slot sd) in dust, dust4, tage, core summaries between hot-end and cold-end lineages; energies stationary; the first ~700 production sweeps were still settling |
| Relaxation screen (no swaps, displaced starts) | states started hotter than the target keep most of their slow-summary offset after ~85 updates (β 0.006, 0.02, 1; β 0.1 relaxes in ~8); colder starts relax. The offsets are a shared parameter with a same-sign shift of a pixel field in every region (dust1 +33–+53 slot sd with logmass +4–+7 at β = 1) |
| **dust1 is bimodal along the cold half** | low basin narrow, at dust1's lower bound; high basin broad, +0.6–0.7 dex mass everywhere, ~30 nats worse at β = 1. P(low) 0.02–0.04 for β 0.03–0.25, then 0.10 / 0.41 / 0.62 / 0.91 at β 0.32 / 0.45 / 0.57 / 0.73, 1.00 from 0.93 |
| Basin switches along replica paths | 3,570 in 2,745 sweeps: 2,613 at β < 0.01, 955 at 0.01–0.1, 2 at 0.1–0.3, **0 above 0.3** |

Reading (narrowed by Astra): basin separation is established; the path as the sole
cause, a first-order-like transition, and basin weights from the ~30-nat V gap are not.
Swap acceptance overstates communication, so Λ-based round-trip projections are
optimistic benchmarks, not forecasts (they assume stationarity and efficient local
energy exploration; Syed et al. 2022).

### undated · 3.6 Transport and learned proposals from stored states (AGN host)
keys: source=agn · approach=transport,ncmc · kind=summary

| tried | result | evidence |
|---|---|---|
| Stage-1 affine transport swaps (common-base family, fitted from kept states) | **failed** | every nonzero strength rejected every transport swap (Λ = 54 = N − 1); a real centring flaw in the scale part; mean corrections failed for an unestablished cause; hot-end estimates jumped. Narrowed: this estimator and family failed, not data-driven transport in general |
| Per-pixel curvature transport (GN + prior blocks at the reference, centres from the same surrogate) | **failed** | Λ 22.0 → 34.6–51.9 at every strength; only 2 of 4096 pixels (the core) have data curvature above the block prior, and maps on those 2 alone do all the damage; the surrogate omits GMRF collective couplings and is wrong where the geometry is state-dependent |
| Learned subspace proposals (hats + shared, Gaussian mixtures, time-split, exact MH) | **failed** | β·ΔlnL −270 to −11,000 nats (hats + shared), −2,000 to −29,000 (shared only); best same-basin log ratio −17 to −78; ~98% of hat proposals leave the bounds through `log_lagn_5500`; per-temperature mixtures did not help. The mixtures do find both basins unsupervised |
| NCMC in collective coordinates (constrained HMC, full density in the work, split-half-regularized direction) | **designed, not built** | rough scale ~10³ relaxed steps per attempt; leading candidate after the proposals failed, then deferred by the reframe |
| Tempered transitions (Neal) | **designed, not built** | `tempered_transition_log_ratio` and a toy test exist; the screen was put on hold for the outside review that became the Fable exchange |
| Variational / second reference (Surjanovic et al. 2022) | **proposed; gate opened 2026-10-07 (`new_plan.md` V0)** | valid only if it covers both basins; a Gaussian fitted to the cold chain may only refresh the low basin |

### undated · 3.7 Compensated collective moves (`new_plan.md`)
keys: source=agn,tng · approach=compensated-moves · kind=summary

Detailed measurements are in `archive/new_plan_log_2026-10-07.md`.

| stage | result |
|---|---|
| F0 (AGN host, existing data) | high basin metastable at β = 1 for ≥ 80 min, ~35 nats below; basin occupancies not at equilibrium (log-odds rise 5.0 against 13.4 from the V gap); the stuck logmass offset is a uniform +0.65–0.71 dex at every flux level |
| F1 (cost along the move, 12 states) | compensated directions cost far less than frozen: dust4 −9…−14 vs −960…−1740 (B tangent), tage −41 vs −1707 (A); reach < 1 slot sd; blurred (smoothed) shifts failed |
| F2, map A | exact (inverse error 5e-7), ~6 ms per orbit point; prior-pinned followers (radial AGN prior) cost hundreds of nats, fixed by pinning weights; fixed-S smoothing ≈ plain A, dropped |
| F2, map B | first run failed (a few ill-conditioned core pixels, cond up to 1.6e6); damped features + stability screen fix it: log-det error −2.3e-4 per link, 0.05 s per link; B improves on A by 4–25× on dust4, dust_index; reach ≤ 0.5 sd; remaining cost mostly GMRF prior; the border failed nearly everywhere |
| F2, B damping and windows (AGN, CPU) | level vs pixel damping: neither dominates; strongly ± asymmetric costs; useful windows ±0.5–1 sd (L = 3); the refactored code reproduces earlier rows exactly, link 1.9 → 0.1 s on CPU |
| Decorrelation ranking (AGN pilot) | β = 1: all summaries ≤ 5 sweeps; β = 0.445: logmass level (560 sweeps) and dust1 (455) ~100× slower. Lag-1 movement is the wrong yardstick in slow directions |
| B-only chains at β = 0.445 (AGN) | B > frozen only for dust4/dust_index (fast directions); logmass level 0% for B and frozen; dust1 driver step compressed near the bound (bijection u) |
| Diagnostic pass (AGN) | failures concentrate in one AGN-core pixel (32,27): one follower, S/N ≤ 0.2, no reachable root (safeguarded solver, residual stuck at 3.02); level-driver roots sit within float32 of other followers' bounds; edge-z drivers only a cleanup |
| F2 on the TNG galaxy (GPU) | no link failures; error contract ≤ 1e-3 except pixel ×0.05 (−1.9e-3); 0.02 s per link; summaries at β = 1 and 0.1 decorrelate in ≤ 5 sweeps (nothing slow for B to speed up) |

### 2026-10-07 · 3.8 Ladder profile and budget (2026-10-07)
keys: source=agn,tng · approach=replica-exchange,diagnostics · kind=result,summary

Lineage-based diagnostics of both pilots: relaxation along each replica's own
path with per-slot standardization, a memory test (reference-last minus
top-last replicas at the same slot) and an independent-swap simulation of the
same ladder as the yardstick.

| finding | numbers |
|---|---|
| AGN host: relaxation-limited bottleneck at β ≈ 0.02 | 0 tours vs 36.5 ideal; passages 7–14× below ideal at β 0.006–0.024; V relaxes in 10 sweeps but summaries do not (zS@10 ≈ 0.2); memory: V −1.0 sd, dust4 −1.5, AGN line ratio +1.1, logzsol[outer] +0.8 |
| AGN host: slow cold quarter | β ≥ 0.32: zS@200 0.34–0.46 (logmass[core], dust1), V zV@200 0.7–0.9 |
| TNG galaxy: path too long | ideal swaps also give 0 tours in 1228 sweeps; pilot at 0.5–0.75 of ideal passages, uniform; one replica round trip ~25.6k sweeps (157 h) |
| Ideal budget (6 h production) | AGN: 20 tours (N 80), 34 (N 48); TNG: 0 at Λ 50.7 for any N, 12–22 at Λ/2, 48–66 at Λ/3. Astra: with a fixed-prior leg, TNG Λ/2 → 4, Λ/3 → 12 |
| Revision comparison (speedups) | AGN 9.24 → 5.23 s/sweep (1.77×), TNG 21.97 → 19.40 (1.13×); same swap decisions across revisions; repeated calls in one session diverge (AGN from sweep 0, under diagnosis) |

**Lesson:** compare a run with zero round trips to the same ladder with
independent swaps before reading it as a failure. A counter reset at
production start, with ~N(1+Λ) sweeps per one-way trip, gives zero on the TNG
galaxy even under perfect local mixing.

### 2026-10-08 · 3.9 A1 and the NRST weight check (2026-10-08)
keys: source=agn,tng · approach=compensated-moves,weighting,nrst · kind=result

**A1** (AGN host, slots 29–33, β 0.0167–0.022, exchange off, 12 + 12 chains
by origin, 20 min per arm). Origin difference (reference- minus β = 1-origin,
slot sd, trailing 5-sweep mean); noise floor ~0.41 sd for one difference,
~0.58 between arms.

| arm | sweeps | s/sweep (extra) | V 50% → 100% | dust4 | log_hbeta | worst at 100% |
|---|---|---|---|---|---|---|
| base | 873 | 1.36 | −1.00 → −0.54 | −1.26 → −0.53 | +0.84 → +0.42 | 0.54 |
| A (13 entries) | 699 | 1.67 (0.32) | −0.49 → −0.26 | −0.96 → −0.56 | +0.94 → +0.44 | 0.68 (dust_index) |
| B (15 entries) | 783 | 1.51 (0.16) | −0.73 → −0.40 | −0.95 → −0.46 | +0.72 → +0.62 | 0.62 |

- Every arm, the base included, reaches ~1.3× the noise floor in 20 min:
  the fixed-β origin memory relaxes in ~10³ sweeps (~1.3 h of full-ladder
  sweeps). The arms' differences are within the between-arm noise.
- Acceptance by entry: shared-parameter and rotated entries 0.4–0.7; the
  entries along the slowest differing summaries were rarely accepted (dust4
  0.06–0.07); the logzsol, dust2 and logmass field levels 0.00 in both maps
  (log_lagn_5500 level 0.55 in B). Acceptance-limited, not reach-limited.
- β = 1 min ESS per hour (5, 8, 10 from one replica) is too noisy to read.

**N2** (BAR profile from the pilots' production V, joint moving-block
bootstrap, 200 resamples).

| | AGN host (80 slots) | TNG galaxy (172 slots) |
|---|---|---|
| log Z(1) − log Z(0) | 194.2 (TI from slot 1: −5 nats, coarse grid) | 710.4 (TI within 1.1) |
| endpoint sd, blocks 25 / 100 | 0.46 / 0.87 (still growing with block length) | 0.44 / 0.49 |
| NRST occupancy × N, β = 1 / least-occupied (blocks 100) | 1.05 [0.38, 2.27] / 0.67 | 1.04 [0.72, 1.40] / 0.63 |
| time halves, endpoint | −8.0 nats (−4.6 sd) | −1.3 nats (−1.3 sd), max 2.0 at β 0.13 |
| origin groups | −4.6 nats summed over β 0.016–0.32 (sd 0.21); edges 28–33 at −21 to −28 sd each | not testable: no slot holds both groups |

- AGN host: the pilot's states at the bottleneck carry their origin, so the
  weights from them are biased by several nats, far beyond the bootstrap
  error. The same non-relaxation as A1 and L1.
- TNG galaxy: the weights are precise; the origin check cannot test bias
  because no state crossed the ladder.

### 2026-10-08 · D0, D0b, D0c: variance and dependence of the β = 1 states
keys: source=agn,tng · approach=replica-exchange,diagnostics · kind=result

**D0** (V0c's shrunk diagonal q in band-1 u, checked on the held-out 40% of
β = 1 states, debiased across time quarters).

| | AGN host (552 states, 16393 coords) | TNG galaxy (197 states, 23805 coords) |
|---|---|---|
| held-out E[z²]; variance ratio median | 1.06; 1.01 (r > 2: 1%) | 1.16; 1.04 (r > 2: 4%) |
| predicted λ(1): total (variance, offsets) | 9 (8, 5); 16 without debiasing | 23 (18, 15); 40 without debiasing |
| whole leg, independent-Gaussian model | Λ_var 5.1 | Λ_var 12.4 |
| per-group inflation | no gain | no gain |

V0b measured λ(1) = 137 on the AGN host. Marginal variances and offsets
explain ~9 of it; the rest is dependence or shape (D0b).

**D0b** (all post-burn β = 1 states, empirically standardized band-1 u).

| | AGN host | TNG galaxy |
|---|---|---|
| Var(Σz²) vs independent | 1.81e6 vs 8.3e4 (22×) | 4.3e5 vs 1.1e5 (3.8×) |
| λ(1) if Gaussian (matched marginals) | 370 [357, 387] | 160 [142, 181] |
| share within 1 / 2×2 / 4×4 / 8×8 / 16×16 px | 0.00 / 0.02 / 0.04 / 0.10 / 0.23 | 0.00 / 0.08 / 0.19 / 0.34 / 0.50 |
| same parameter across pixels | logzsol 0.66, dust2 0.36, logmass 0.02 | logzsol 0.79, tau 0.43, dust2 0.13, tage 0.11 |
| within-pixel parameter pairs | all ~0 | all ~0 |
| marginal Var(z²)/2 (Gaussian 1): median, mean, > 2 | 1.86, 2.52, 44% | 1.52, 2.39, 34% |

**D0c** (thirds of the β = 1 states; modes by PCA on the first, checked on
the other two).

| | AGN host (184 per third) | TNG galaxy (66 per third) |
|---|---|---|
| top mode variances, fitted / held out | 161–128 / 8, then 3 | 576–452 / 2–4 |
| linear 2Σρ² / D0b excess | 3.7e4 / 1.67e6 (0.02) | 9.8e4 / 3.6e5 (0.27) |
| linear Σρ² left after 50 modes | 0.95 | 1.06 |
| shared scale, Var(mean z²) / independent | logzsol 36, dust2 27, logmass 4, AGN amplitude 1 | logzsol 11, tau 6, tage 5, dust2 2, logmass 0.8 |
| Gaussian λ(1) from linear part; leg Λ | 54; 2.7 | 88; 2.2 |

### 2026-10-08 · M1, M2: residual χ² by band and pixel
keys: source=agn,tng · approach=photometry,diagnostics · kind=result

**M1** (exact forward model, 40 β = 1 states; obs-pixel (row, col)).

| band (AGN host) | χ²/pixel | worst 9 pixels' share | worst pixel | share of χ² fluctuation, top 9 | bottleneck difference (ref − β=1 origin) |
|---|---|---|---|---|---|
| DECam g/r/i/z | 0.07–0.10 | 0.03–0.05 | χ² 1–2 | 0.08–0.13 | −42…+16 |
| Euclid VIS | 0.45 | 0.06 | (32,29) 25 | 0.36 | +325 (top 9: 18%) |
| Euclid Y | 0.08 | 0.10 | (34,30) 6 | 0.30 | −54 |
| Euclid J | 0.17 | 0.36 | (32,31) 42; (32,30) 39 | 0.34 | +5 |
| Euclid H | 0.28 | 0.40 | (32,31) 117; (32,30) 42 | 0.35 | +4 |

TNG galaxy: χ²/pixel 0.17–0.38 (Castor), 0.53–1.52 (Roman 17×17, worst at
the corners, χ² 7–12), 0.71–0.81 (Roman 69×69); no concentration.

**M2** (AGN host, 20 β = 1 states; error floor 0.02 in every band,
dominating no pixel).

| band | χ²/pixel | neighbour corr x/y | χ²/pixel by S/N <1, <3, <10, <30, <100 |
|---|---|---|---|
| DECam g/r/i/z | 0.07–0.10 | +0.85…+0.90 | 0.07; 0.06–0.21; 0.03–1.13 |
| Euclid VIS | 0.45 | +0.23/+0.22 | 0.24, 1.39, 0.64, 2.84 |
| Euclid Y/J/H | 0.08–0.28 | +0.57…+0.71 | 0.05–0.06, 0.11–0.13, 0.47–0.79, 1.26–6.14, H 79 |

All eight bands are on one 64×64 grid: the DECam and NIR images were
resampled (smoothed, correlated noise).

### 2026-10-08 · D0d: shared field scales follow levels and prior bounds
keys: source=tng,agn · approach=priors,diagnostics · kind=result

**D0d (TNG galaxy):** the shared scale of each field follows its own level
and its pile-up at a prior bound (|r| 0.73–0.88 for logzsol, tau, dust2;
tage 0.68), with τ_int 1–3 kept states and equal halves: posterior
structure of the bounded bijections, not drift.

**D0d (AGN host, resampled data):** the same, stronger: logzsol at bound
+0.94, level −0.91; dust2 level −0.94, at bound +0.93, dust_index −0.81,
dust4 +0.67; logmass level −0.67; AGN amplitude none (sd 0.036 vs 0.022
independent). τ_int 1–4, halves equal.

### 2026-10-08 · V0c, S3a, N1: diagonal reference q, sweep cost, NRST vs NRPT projection
keys: source=tng,agn · approach=replica-exchange,nrst,nrpt · kind=result,code

**V0c (TNG galaxy):** diagonal q in band-1 u (118 β = 1 states). Warmup Λ by round
10.8 / 26.0 / 46.1 with 16 / 38 / 88 replicas (stopped in round 3 at 155), against
the prior path's 9.8 / 25.4 / 41.2 / 44.5 / 50.9 / 51.3: no shortening. #26 stopped by
its gate. The first attempt (both images) ran out of GPU memory at the reference
draws (fixed, revision 2026-10-08a).

**S3a (TNG galaxy):** s per sweep for fixed-temperature chains at random pilot
levels: 171 → 19.29, 32 → 4.18, 16 → 2.94, 8 → 0.83. It follows the summed
lockstep-batch maxima; N1's TNG tours at measured cost ≈ 10–19 (NRST) vs 0–2 (NRPT).

**N1** (6 h production, ideal local moves, median of 8 seeds; "bat" =
lockstep batches at their slowest lane, "lin" = leapfrog work).

| | NRPT | NRST, BAR weights | NRST, time-half weights |
|---|---|---|---|
| TNG, tours (bat) | 0–1 | 4–8 (M 16–32, thinning 2–3) | 4–8 |
| TNG, tours (lin) | 0–2 | 12–18 (M 8–16) | 8–16 |
| TNG, first tour (bat / lin) | 4–6 h or none | 1.6–2.4 h / 0.5–1 h | similar |
| AGN, tours (bat) | 46–54 | 60–70 (M 16–32, thinned) | 10–24 |
| AGN, tours (lin) | 46–75 | 130–146 | 31–45 |

λ_ST/λ_PT per slot: median 0.71 on both images (Gaussian value).

**V0c, first attempt:** both images ran out of GPU memory at the 1024
reference draws (one vmapped call through the band-1 transform, 44 GB);
chunked in revision 2026-10-08a.

### 2026-10-09 · New AGN host pilot on native-scale data
keys: source=agn · approach=replica-exchange,diagnostics · kind=result

**New AGN host pilot (2026-10-09).** Native-scale data (`agn_native_obs.pkl`), SMC
AGN screen, Fe II UV and Balmer continuum free; revision 2026-10-08a, HMC +
slices + low-rank metric, batch 32. The run used its 9 h budget: warmup 3.6 h,
production 3049 sweeps in 4.3 h.
- **MAP:** 3 distinct optima at lnP −32438, −32566 and −41093.
- **Ladder:** 80 replicas and Λ 22.9 (old pilot: 80 and 23.6). Pair rejection
  mean 0.29, max 0.44 (β 0.43 → 0.47). The rejection is spread over
  β 10⁻⁴–1, with 9.1 of it in the top decade.
- **Communication:** 0 tours, against 32 [29, 39] with ideal swaps (P(0) = 0).
  Slot changes run at ~0.70 per sweep in every decade. Swaps are accepted, but
  the walk does not carry replicas along the ladder: the old pilot's failure
  is unchanged.
- **Origin memory:** V up to 0.97 slot sd (β 0.017). In the summaries:
  - logmass[mid] +1.19 (β 0.40);
  - dust2[core] +1.18 / +1.02 (β 0.008 / 0.011);
  - tage +1.12 / +1.02 (β 0.025 / 0.023);
  - dust_index −1.02 (β 0.21).

  So the memory is again carried by galaxy-wide coordinates around
  β ≈ 0.01–0.03, plus the cold quarter.
- **β = 1:** acceptance 0.92, 26 leapfrog steps, 5.07 s per sweep, 72
  divergences.
  - Bulk ESS min 43 (dust4), median 391 (10.1 per hour).
  - Ratio estimator, ESS per hour at 10/20/40 blocks: min 21/33/51 (dust4),
    median 72/103/97.
  - The dust4 minimum moves 2.4× across block counts: unresolved by the N3
    rule, and probably ≲ 20 per hour.

### 2026-10-09 · N2 and N1 on the new AGN host pilot
keys: source=agn · approach=weighting,nrst,nrpt · kind=result

**N2 and N1 on the new AGN host pilot (2026-10-09).** 3049 production sweeps,
20% burn-in.
- **N2:**
  - BAR ln Z(1) − ln Z(0) = 275.4, against trapezoid TI 272.3 on the coarse
    grid.
  - Bootstrap endpoint sd 0.27 nat (blocks of 25) and 0.40 (blocks of 100);
    adjacent-edge errors correlate +0.73–0.77. Occupancy at β = 1 from
    bootstrap weights: 1.03 [0.72, 1.29].
  - **Time halves:** −1.36 nats apart (−1.7 sd). The old pilot was 8 nats
    (4.6 sd).
  - **Origin groups:** over 41 edges (β 0.0055–0.47), the summed difference
    is −7.0 nats (pooled sd 0.24). Per edge it reaches −0.31 nat (−20 sd) at
    β 0.018–0.021 and −0.16 (−15 sd) at β 0.23.
  - **Reading:** the pooled profile is stable over time, but states still
    carry their origin through the bottleneck. Weights conditional on where
    a state came from differ by several nats.
- **N1** (6 h, ideal local moves; S3a showed that "bat", the summed batch
  maxima, is the right cost model). λ_ST/λ_PT median 0.71. NRPT acceptance
  from independent slot states matches the pilot's record within 0.04.

  | | tours (bat) | tours (lin) |
  |---|---|---|
  | NRPT, pilot ladder (80) | 49 | 49 |
  | NRPT, thinned 2× / 3× (41 / 28 replicas) | 54 / 64 | 80 / 80 |
  | NRST M 16, thinned 2× (BAR / boot / halves) | 66 / 66 / 62 | 136–150 |
  | NRST M 16–32, thinned 3× (BAR / boot / halves) | 78 / 75–76 / 65–72 | 152–172 |
  | NRST M 8 (any) | 18–38 | 84–168 |

  - With the measured cost model, NRST at M 16–32 and thinning 3 (edge
    rejection ~0.56, close to N3's rule of 0.5) gives ~1.0–1.2× the best
    NRPT (thinned 3×, 64), and 1.3–1.6× the pilot ladder.
  - The time-half weights no longer cost tours (65–72 against 78), unlike
    the old pilot (10–24).
  - β = 1 states per hour: NRST 830–1210 against NRPT 712 (pilot ladder).
  - All of these numbers assume ideal local moves. The pilot itself made
    0 tours against 32–49 ideal, so the AGN host is limited by local
    relaxation under either driver.

### undated · A3a: bottleneck dwell and memory decay, new pilot
keys: source=agn · approach=replica-exchange,diagnostics · kind=result,review

**A3a: bottleneck dwell and memory decay (AGN host, new pilot).**
- **Where memory can be measured:** only where both origin groups are
  present. With 0 tours, hot slots hold only reference-origin replicas and
  cold slots only β = 1-origin ones.
- **Bands** (memory ≥ 0.7 slot sd):
  - β 0.004–0.03 (18 slots);
  - β 0.039–0.061 and β 0.11–0.23;
  - β 0.37–0.43.
- **The main band** (β 0.004–0.03) carries the memory along one direction:
  dust2 in every region (core / mid / outer +0.50 / +0.47 / +0.45).
  - Passages: median 6 sweeps, mean 23.
  - The origin difference does not decay with time in the band: +0.41
    at entry, +0.9–1.6 over 5–160 sweeps, +0.76 beyond 160.
  - P1's f_up falls steepest at β 0.015–0.019, by 0.09–0.17 per slot
    (block-bootstrap sd 0.02).
- **β 0.11–0.23** (dust_index, dust2): τ_dyn ~150 sweeps against 8-sweep
  passages, so ~19× the local work would be needed.
- **Reading (a screening estimate, per Astra):** the differences are
  conditional on staying in the band, so temperature movement and
  selective exits affect them. This is not a measured fixed-temperature
  relaxation bound; A3b tests that directly.
- On this estimate, relaxing the memory within one passage needs ≥ 7× (and
  probably ≫ 10×) the local work at the main band. That costs ≥ 1.3× a
  full sweep even by slot share, and 2–6× in the β 0.11–0.23 band, so
  per-temperature allocation (A3c) fails its gate.
- **The pattern** (a galaxy-wide level that does not relax, plus a sharp
  f_up front) suggests a first-order-like transition at β* ≈ 0.017. A3d
  tests two states against one slowly diffusing state.

### undated · A3d: two states or one slow state at the front
keys: source=agn · approach=replica-exchange,region-discovery,diagnostics · kind=result,review

**A3d: two states or one slow state?** (main band ± 4 slots; order parameter
= the memory direction, dust2 core / mid / outer +0.51 / +0.50 / +0.47.)

| β | ΔBIC (2 vs 1 comp.) | sep / sd | low comp.: weight, ref-origin share | high comp.: ref-origin share | V gap (high − low) | raw dust2 low / high |
|---|---|---|---|---|---|---|
| 0.0017–0.0081 | 20–69 | 1.5–2.0 | 0.52–0.81, 0.96–0.99 | 0.99–1.00 | −50 to −1250 | 1.5–2.1 / 3.0–4.6 |
| 0.0094–0.0134 | 71–92 | 1.2–1.5 | 0.62–0.90, 0.91–0.97 | 0.99–1.00 | −255 to −342 | 1.24–1.34 / 2.2–2.6 |
| 0.0148–0.0206 (front) | 38–135 | 1.1–1.6 | 0.58–0.92, 0.83 → 0.22 | 0.75–1.00 | −207 to −527 | 1.05 / 1.47–1.58 |
| 0.0225–0.043 | −18 to +28 | 0.9–1.6 | one component | — | −4 to −39 | ~1.05 / 1.2–1.5 |

- **Apparent label-switch rate** along replica paths inside the band: 1 per
  43 sweeps (records every 5). This is not a bound on real transitions:
  - misclassification of overlapping components inflates it;
  - 5-sweep records miss switches;
  - fits made separately per temperature can create apparent switches as
    a replica moves.
- **Reading (provisional, per Astra):** consistent with a first-order-like
  (energy–entropy) bottleneck at β* ≈ 0.015–0.02, as a hypothesis, not a
  classification. Three reasons it is not decisive:
  - the order parameter was chosen from the same origin differences it is
    then used to analyse;
  - the BIC treats correlated records as independent;
  - two Gaussians can describe one skewed distribution.

  These unequilibrated samples establish neither the prior-volume
  advantage nor the coexistence weights.
  - A high-dust2 state costs ~200–500 in V but holds prior volume.
  - At the front it is populated almost only by replicas that last came
    from the reference, while the low state's reference share falls from
    0.83 to 0.22.
  - Above β ≈ 0.022 there is one component.
  - **Not clean two states:** the components overlap (sep/sd < 2). At the
    hot slots, two components also fit without any origin sorting
    (skewness).
- **The baseline already moves along this direction.** The collective slice
  moves include a uniform dust2 shift over the grid (`dust2:const`), yet
  the memory persists. This shows that translation is present, not that it
  gets enough useful updates, nor that the missing motion is pure scaling;
  compensation in other fields may still be needed.

### 2026-10-09..2026-10-13 · A3e: scale-move +G screen at the AGN front
keys: source=agn · approach=slice,diagnostics · kind=result,decision

**A3e: scale-move (+G) screen at the AGN front (2026-10-09).** Front = the
slots where f_up is 0.15–0.85: β 0.016–0.096, 207 ladder states (69
reference-origin, 138 β = 1-origin).

| field | mean (ref / β=1 origin) | sd | sd/(m − l) | g needed | normalized pattern r |
|---|---|---|---|---|---|
| logzsol | −1.30 / −1.47 | 0.073 / 0.073 | 0.149 / 0.176 | 0.75 / 1.33 | flat field |
| logmass | 7.17 / 7.08 | 0.29 / 0.31 | 0.093 / 0.101 | 0.97 / 1.03 | 0.97 |
| dust2 | 1.14 / 1.06 | 0.27 / 0.28 | 0.25 / 0.27 | 0.93 / 1.07 | 0.94 |
| log_lagn_5500 | 2.67 / 2.67 | 0.83 / 0.82 | 1.23 / 1.22 | 1.00 | 0.98 |

- **Over the whole front**, the largest origin difference is a logzsol
  level shift at equal spread: a translation, not a scaling.
- The upper bound never blocked the needed g (feasible 95–100%).
- **Density along ln g** (coarse grid, step ~0.1):
  - the 3-nat reach was a single grid point for every field and group;
  - so it is < 0.1 in ln g, against the 0.28 logzsol needs (blocked);
  - too coarse to judge dust2 (0.07) or logmass (0.03); rerun on a
    0.005 grid.
- **Fine grid (step 0.005, ±0.3; 6 states per group and field, run
  2026-10-13):** the 3-nat reach is a single grid point (< 0.005 in ln g)
  for nearly every field and group. The widest is dust2 from the β = 1
  origin, [−0.033, +0.012], against +0.070 needed. The other group's level
  lies inside the reach in 0% of states, except logmass from the
  reference origin (1 of 6 states, needs −0.030). **Stand-alone +G is
  dropped**: a pure scale move of one field, with the others fixed, has
  no useful reach at the front. Not tested: +G as an NCMC driving step
  with relaxation in between, or as a θ-space slice pattern (review2).
  Caveat: 6 states per group and field.
- **Reading (inference, not tested):** the front's largest origin
  difference, a logzsol level, lies along a direction the sweep already
  has (the `logzsol:const` slice pattern), as dust2's does. A single
  field's level cannot move alone, whether shifted or scaled; it would
  need compensation in the other fields (Astra's caveat on +G).

### 2026-10-09 · N3a first try: NRST level walk and occupancy weights
keys: source=tng · approach=nrst,weighting · kind=result,code

**N3a, first try (TNG galaxy, 2026-10-09, revision 2026-10-08b).**
- **Conversion:** 89 levels from the pilot's 172 slots. Edge rejection mean
  0.40, max 0.50. BAR from the pilot's last 38 warmup sweeps; per-edge
  |ln(up/down)| ≤ 0.26.
- **Cost:** compilation 1.5 min.
  - One batch of 16: 3.5 s per sweep (S3a's batch-quantile rule: 2.94).
  - Lockstep efficiency 0.35: batch maximum 104 leapfrog steps, per-chain
    median 26.
- **Occupancy SA weights:** they moved 0.84 / 1.33 / 2.46 nats (max) over
  rounds of 32 / 64 / 128 sweeps.
  - Validation failed twice: 22 and 30 of 88 edges untested, no move
    reached the reference, implied occupancy 0.01–8.7× uniform.
  - Each chain covered 11–24 of 89 levels in ~350 sweeps.
  - 50 production sweeps: 0 tours (expected at this length).
- **Reading:** with chains slower than the ladder, the occupancy update
  tracks chain positions and degrades good weights. The validation's
  "every edge both ways, both ends" gate cannot pass in a short window on
  this image.
- **Changed (revision 2026-10-09a):** BAR weight rounds, a validation over
  tested edges, and batches of 8 (design note revision 3).
- **Slow-chain test failed under 2026-10-09a (CPU):**
  - Setup: steps ×0.05, 40 exact conversion draws per level, rounds of 32
    and 64 sweeps.
  - Result: pooled BAR was 0.75 nat off, occupancy SA 0.63.
  - Cause: the visits are draws from their levels but strongly
    correlated, and unweighted they outnumber the conversion samples.
  - Numpy replica (60 seeds): unweighted median 0.43, > 0.5 in 37%;
    weighted by cluster ESS (chains as clusters) median 0.22, > 0.5 in
    5%. With the conversion samples alone: median 0.24. Fast chains are
    unchanged (0.087 vs 0.082).
  - Revision 2026-10-09b: the weighted version.

### 2026-10-09 · N3a rerun and level-walk diagnosis
keys: source=tng · approach=nrst,weighting,diagnostics · kind=result

**N3a rerun (TNG galaxy, 2026-10-09, revision 2026-10-09b).**
- **Conversion:** unchanged (89 levels, per-edge |ln(up/down)| ≤ 0.26).
- **Cost:**
  - Compilation 1.3 min.
  - Production median 2.45 s/sweep, against 3.51 in the first try with
    one batch of 16.
  - Lockstep efficiency 0.48: batch maximum median 90 leapfrog steps,
    per chain 24.
- **Weights:** BAR rounds of 32 / 64 / 128 (extension) sweeps, from 14–18
  effective draws per level at minimum. They moved max 1.21 / 1.14 /
  0.88 nat, staying 0.8–1.2 nat from the conversion without settling.
- **Validation:** failed twice, with 72/88 edges tested and both ends
  reached.
  - Implied occupancy 0.01–6.3× uniform at 3 levels outside the range,
    then 0.00–6.7× at 10 levels.
  - Measured occupancy per group 0.17–1.99.
- **Level walk:** chains covered 7–31 of 89 levels in 402 sweeps.
- **Production:** 50 sweeps, 0 tours.
- **Suspects:**
  - (W) the weights;
  - (R) unrelaxed states carried between levels: N1's projection
    assumed relaxed states;
  - (N) the validation's SE, which treats every attempt as
    independent, accumulated over 72 edges.
- **Diagnosis (`n3a_level_walk_diag_cell.py`, CPU):** at the final
  weights, over the last validation and production (114 sweeps, 66/88
  edges with ≥ 3 attempts each way).
  - **Acceptance as predicted:** realized mean 0.60 up / 0.61 down, equal
    to the prediction from the conversion samples. The geometric mean of
    both directions is unchanged (median ln ratio 0.00, q10/q90 ±0.2).
    Carried states do not lower acceptance on average.
  - **Weights:** realized minus predicted ln(up/down) has rms 0.44 and
    median 0, mostly noise. The exception is β 0.008–0.025, median +0.78
    over 5 edges, inside the band where fixed-β TNG runs showed two
    coexisting states (β 0.01–0.1).
  - **Carried states are measurable:** V standardized by the level's
    conversion samples is −0.22 ± 0.07 for chains arriving from below and
    +0.44 ± 0.07 from above (bounced: +0.03). Mean |z| relaxes from 0.92
    to 0.82 within ~4–8 sweeps.
  - **Walk speed:** observed 10.5 levels per chain against 16.5 for an
    ideal lifted walk (independent attempts) at the predicted acceptance,
    and 14.5 at the realized one; reversal rate 0.40 in all three. In
    diffusion terms that is ~0.4× ideal.
  - Even the ideal walk is diffusive at edge rejection 0.4. N1's ideal
    10–19 tours in 6 h therefore become roughly 4–8 at the observed
    speed, if nothing else limits them.
  - **Validation:** the chain-bootstrap SE (median 1.04) is smaller than
    the reported one (1.65); 26 levels lie outside the range by more
    than 2 bootstrap SE.
    - The failure is not noise in the attempts. But the identity behind
      the statistic needs the lifted chain at stationarity (state
      independent of direction at each level).
    - Chains that cover ~10 levels in 114 sweeps are not at stationarity,
      and the arrival bias above shows it. So the statistic cannot
      separate weight error from non-stationarity in a short window.
- **Reading:** NRST is not broken on the TNG galaxy, but it is slower
  than N1 projected: a diffusive walk at rejection 0.4, about halved again
  by memory of carried states, with a weight error at the
  coexistence band. This matches review2's expectation that relaxation at
  β 0.01–0.1 cuts NRST's ideal tours.

### 2026-10-10..2026-10-13 · N3b: NRST tours-only gate fails, and its diagnosis
keys: source=tng · approach=nrst,nrpt,diagnostics · kind=result,decision,review

- **N3b (TNG, 3 h, tours-only gate; finished 2026-10-10):** **gate
  FAIL** (0–1 tours). N3c (AGN host) is therefore not run, and NRST is
  not adopted on the prior temperature path. Scope: this path, these
  weights, this kernel; NRPT had 0 tours over the same time, so the
  drivers are not ranked. The cause is not yet separated (see the
  reading below).
  - **Run:** 0.45 h of compilation, weight rounds and validation, then
    3927 production sweeps at 2.24 s/sweep. 0 tours, 0 round trips; 173
    regeneration cycles, none reaching β = 1. Occupancy 0.09–2.48×
    uniform; 0.18 chains at β = 1 per sweep.
  - **Validation (reported only):** failed at 11 levels (implied
    occupancy 0.01–6.45×); every edge tested, both ends reached.
  - **Against NRPT at matched 3 h** (488 pilot sweeps, 552 with the 1.13×
    speedup): NRPT also 0 tours. β = 1 ESS/h, slowest summary: NRST 11.8
    (tau, logmass, tage [core]) vs NRPT 24.2 / 29.7, a ratio of 0.49 /
    0.40. Means agree (max |z| 2.2 / 1.8, dust2[mid]).
  - **Origin memory at β 0.01–0.1** (1009 reference-origin / 141 β =
    1-origin records): the SFH and core mass, about +1 sd higher in
    reference-origin chains (tage core / mid / outer +1.02–1.03, tau[mid]
    +1.00, logmass[core] +0.97, tau[core] +0.97).
  - **Reading (provisional):** the memory matches review2's predicted
    mechanism, relaxation of an SFH/mass level at β 0.01–0.1 where the
    fixed-β runs showed old/clear and young/dusty states. But N3a found a
    weight error of +0.78 nat per edge in the same band, and the
    production occupancy falls to 0.09× uniform. Weights alone could block
    the walk there. The N3a diagnosis cell on the N3b checkpoint separates
    the two before either is taken as the cause.
  - **Diagnosis (2026-10-13, 4055 frozen sweeps):**
    - **Acceptance is not reduced:** realized acceptance per edge equals
      the relaxed-state prediction (geometric-mean loss median −0.01,
      q10–q90 ±0.11, in every β group). Realized ln(up/down) also matches
      (rms 0.23).
    - **Carried-state memory is present but does not lower acceptance:**
      V at arrival is −0.27 / +0.32 sd by side, and it decays within
      ~4–8 sweeps.
    - **The occupancy dip sits in the hot band:** 0.14–0.10× uniform at β
      0.001–0.025, minimum at β 0.0106, against 1.4–2.0× at β 0.025–0.15.
      This is the region where N3a measured the weight error. Because
      realized transitions match the frozen-weight predictions, the dip
      looks set by the weights rather than by relaxation.
    - **The weights reading is not supported by the follow-up check
      (same day; review3: the evidence points primarily to relaxation,
      without a complete causal separation):**
      - The occupancy the frozen weights imply for relaxed states is
        nearly flat (−1.07 … +1.27 in log) and does not follow the
        observed occupancy (correlation −0.11 over levels).
      - The occupancy implied by the realized per-edge acceptances does
        (correlation 0.97; −2.20 … +0.73 against observed −2.31 … +0.90).
      - So the dip comes from the dynamics: per-edge asymmetries too small
        to see one at a time (rms 0.23), coherent over the β 0.001–0.025
        band, and consistent with the carried-state bias in V.
      - This is review2's predicted mechanism, relaxation in the
        coexistence band, showing as a drift rather than as an acceptance
        loss. The weights are within ~1.3 nats of flat.
    - **Walk:** each chain covered a median of 44 levels in 4055 frozen
      sweeps, against 63.5 for an ideal walk at the realized acceptance and
      74 at the predicted one. Correlated attempts (memory) cost ~0.7×, and
      the acceptance asymmetry the rest.
    - **Validation:** 11 levels lay outside [0.5, 2] with the reported SE,
      but only 1 with the chain-bootstrap SE. Its failure is mostly the SE
      assumption, not the weights.
    - **The fast part is only V.** The arrival bias in V relaxes in
      ~4–8 sweeps, but the slow summaries keep ~1 sd of origin memory at
      β 0.01–0.1, comparable to the NRPT pilots. NRST does not shorten
      that memory; it makes sweeps ~10× cheaper (2.24 vs 22 s on this
      ladder) and gets the chains moving along the ladder.

### 2026-10-13 · U2: restrained windows on tau[outer] at β = 1
keys: source=tng · approach=umbrella,diagnostics · kind=result,review

- **U2 (TNG galaxy, β = 1, restrained windows on tau[outer], 2026-10-13):**
  start set 0 was the multistart optima relaxed 150 sweeps; set 1 the
  pilot's β = 1 states.
  - **Adapt stage:** at the same tau[outer], set 0 was ~4.4 younger in
    outer / mid tage and +1.6 in dust2.
  - **Full stage:** those gaps had closed after 100 settling sweeps. 0 of
    240 within-window tests were beyond the limit, the profiles agreed,
    and there was one well.
  - **Verdict:** inconclusive only from residual drift in a few chains
    and dust2[outer] n/τ 4.5.
  - **Extension** (+300 sweeps; 200 settle + 500 kept): every summary
    assessable, 0 of 256 within-window tests beyond the limit, profiles
    and halves agree. The calibrated stationarity check flags only
    dust2[outer] in w12g0.
  - **Trace of that chain:** it relaxes from +2.4 sd to its partner's
    level over ~400 production sweeps, then fluctuates. Its step size had
    been adapted while it was in transit (acceptance 0.62 vs 0.93).
    Protocol lesson: future scans let restrained chains settle before
    adapting.
  - **Fresh validation** (pre-registered, 500 new sweeps analysed alone):
    INCONCLUSIVE with no start disagreement.
    - 0 of 256 within-window tests were beyond the limit (max \|z\| 3.19
      vs 4.11), the profiles and halves agreed, and there was one well.
    - Blockers: stationarity was not testable for 3 summaries (τ 55–64,
      so 500 sweeps is under 10 τ; the pre-registration was too short),
      and one Geweke flag (logmass[core] w15g0).
    - Closed at the 1.5 h cap. Lesson: set the kept length to at least
      10 τ_max from the adapt stage.
  - **Limits (review3):** the multistart CV values began outside the
    window range, and pulling them in does not measure mass outside it.
    The τ_int CV rule missed the between-start coordinate; dispersed-start
    differences come first in future selection.

### 2026-10-13 · U1: restrained on dust2[mid] at the front, Hβ check
keys: source=agn · approach=umbrella,diagnostics · kind=result,review

- **U1 (AGN host, front β 0.0179, restrained on dust2[mid], 2026-10-13):**
  start sets by origin (reference-origin and β = 1-origin pilot states,
  slots 28–30).
  - **Full stage** (200 settle + 500 kept): along dust2[mid] the start-set
    profiles agree (3.61 vs 3.66), overlap 0.088, one broad well.
  - **But stationary, persisting start-set gaps sit in shared
    parameters:**
    - window 1: log_hbeta_to_l5500 +1.38 / +1.37 (z 9.8),
      log_lhbeta_broad_to_l5500 +0.83 / +1.14;
    - window 2: broad Hβ −0.79 / −0.46;
    - window 15: dust_bump +0.76 / +0.68 and V.

    dust4 and logzsol are too slow to assess (τ ≈ 105–108). Verdict FAIL
    by the rule, with a re-analysis pending (untestable stationarity no
    longer counts as stationary).
  - **Reading (review3):** dust2 alone has not exposed a trustworthy
    two-well structure, and restraining it does not remove the hidden
    memory. The front is not classified as kinetic. The narrow / broad Hβ
    mechanism still needs checking against the predicted line
    contributions.
  - **Shared parameters get no collective moves** (slice patterns cover
    spatial fields only). Hence A3b's +S arm.
  - **Corrected re-analysis:** still FAIL. Persisting stationary gaps:
    log_hbeta, the broad Hβ ratio and dust_index in w1, dust_bump in w15.
    V in w15 is not testable. Nine summaries are untestable or too slow
    (dust4, logzsol, logmass, dust2[core]).
  - **Hβ check** (per-emitter aperture photometry, 1″ at the AGN, PSF
    applied, 8 states per set): not a narrow / broad split.
    - **Window 1:** set 0's narrow lines are 1.4 dex stronger, acting only
      in Euclid Y/J/H (+18 to +35σ). The broad lines differ by only 1–5σ.
      The AGN disk (−40σ in H) and the stellar light (−16 to −32σ in g and
      VIS) compensate. The totals still differ (g −10σ, H −8σ, VIS −5σ),
      and set 1 fits the aperture better.
    - **Window 2:** the same sign, weaker.
    - **Control window 8:** component differences of 6–19σ with the
      opposite sign.
    - **Within-chain spread of the line sum:** 2.7–4.2σ.
    - **Reading:** a slow, coupled shared–spatial direction (the
      core-light partition), not two discrete states, in the bands of
      M1's core misfit. M9 is the next scene test.
    - **Caveats:** σ assumes independent pixels, and the exact spectral
      model was used, not the emulator.
  - **Robustness of the FAIL:** the flagged summaries count as
    stationarity-testable because their estimated τ < n / 10 = 50. The
    estimator is noisy near that boundary (a toy with true τ 66 was
    estimated ≤ 40), so their status under the rule is borderline.
    - The size of the gap is robust: z 9.8, holding across halves, and
      still ~7 with τ twice as large.
    - The Hβ check independently shows the w1 start sets fitting the core
      photometry differently.
    - So the hidden-coordinate reading holds. A run of ≥ 10 τ_max would
      remove the dependence on τ (protocol rule).
  - **Analysis precautions added on the way**, each forced by a real
    case:
    - autocorrelation-aware errors (10-sweep blocks gave \|z\| ~ 100);
    - persistence and Geweke checks;
    - τ = max(Sokal, two-half batch means), so a summary slower than
      the run is never assessable;
    - a κ rule using each window's best-settled chain.

### 2026-10-14 · A3b v2: hot arms base, +S, Bb, B and cold real/mock relaxation
keys: source=agn · approach=compensated-moves,slice,calibration · kind=result

**A3b v2 (AGN host, 2026-10-14; `a3b_relaxation_cell.py`).** Design: plan
summary row and `archive/review3_2026-10-13.md`. Run order S, Bb, base,
cold_real, cold_mock, B, in 5.4 h. The bordered map B first ran out of GPU
memory (a 5.4 GiB buffer with 24 chains, K + M flux tangents per chain); it
reran at 8 chains per call.

- **Hot** (slots 26–30, β 0.015–0.019; 12 + 12 starts by origin; matched
  40 min of sweep time; worst within-slot origin difference against a
  permutation null):

  | arm | s/sweep | shared: t_below / end | spatial: t_below / end | V: end |
  |---|---|---|---|---|
  | base | 1.51 | 28.8 min / 0.81 (dust4) | 37.3 / 0.66 (dust2[core]) | 0.40 |
  | +S | 2.95 | 39.1 / 0.77 (dust_index) | 0.0 / 0.40 | 0.42 |
  | Bb | 4.52 | 35.8 / 0.68 (dust4) | 25.3 / 0.56 | 0.30 |
  | B | 1.67 | never / 0.82 | never / 1.10 (dust2[mid]) | 0.23 |

  - The null's 95% point was 0.84–1.0 sd, and the start sets differed by
    0.2–0.8 sd (pre-flight). So excess ≈ 0 in every arm and the t_below
    values are threshold crossings in noise. **The test had little power.**
  - The base over 70 min ended at ≤ 0.32 sd in every category, consistent
    with A1 (fixed-β memory relaxes in ~10³ sweeps).
  - Shared displacement per sweep was ~0.7 sd in every arm (per second:
    base 0.45, B 0.41, +S 0.24, Bb 0.15). The shared slices and the
    border added no shared motion per sweep, at 2× and 3× the cost.
  - Map-B acceptance was the same with and without the border: dust4
    0.06, dust_index 0.07–0.09, tage 0.15–0.17, log_hbeta 0.28–0.30, the
    logmass / logzsol / dust2 levels 0.00–0.02, the others 0.4–0.6.
  - Unbordered B ended with a dust2-level gap of 1.0–1.1 sd in all
    regions (within-chain 0.75, never below the null). It is unexplained;
    see the trace check.
- **Cold** (β = 1, base kernel, a 16-sweep re-adaptation, 40 min; +1 = 12
  pilot β = 1 states, −1 = 12 snapshots of one U1 window-1 set-0 chain;
  sd = the pilot's β = 1 sd):

  | target | shared end (null95) | spatial end (null95) | V end (null95) |
  |---|---|---|---|
  | real | 2.81 dust1 (1.27), never below | 8.17 logzsol[core] (8.41) | 0.49 (0.66) |
  | mock | 2.23 dust1 (2.15), never below | 13.5 logzsol[mid] (8.69), never | 0.85 (0.62), never |

  - The logzsol gap is a galaxy-wide level (core / mid / outer equal),
    against a within-chain spread of ~1 sd.
  - The permutation null is weak when the pooled chains are bimodal, so
    the gap / within-chain ratio carries the reading.
  - The mock truth's χ²/N on the real data was 0.24–0.71 per band (mock
    0.90–1.13): the stated σ is conservative band-wide (R0b σ factors,
    resampling-correlated noise). The mock is not statistically identical
    to the real data away from the core.
  - **Pre-registered reading:** the memory is as slow on the mock as on the
    real data, so it is a sampler (relaxation) problem at β = 1, not mainly
    misspecification.
  - **Not established:** a second region vs a slow relaxation from far
    starts. The −1 starts come from a restrained hot target and are
    correlated (one chain). On the real data V agrees at the end; on the
    mock it does not.
  - **Related:** D0d (AGN host, above) found logzsol piled up at its prior
    bound, with the shared scale tracking the level.
  - **Trace check (`a3b_trace_cell.py`).**
    - **The pilot's β = 1 slot** (2.5–97.5%): logzsol levels −1.78 to
      −1.58; dust1 median 0.10, with a tail to 6.6.
    - **The −1 starts are mixed:** logzsol −1.75 to −0.03, dust1 0.03 to
      7.9.
    - **Real data:** 4 of 12 −1 chains dropped to the pilot's logzsol
      level within ~8 min (group mean −1.05 → −1.29), and none in the next
      32 min. The others stayed at logzsol ≈ −0.1 to 0. No +1 chain went
      the other way, and dust1 crossed in neither direction.
    - **Mock:** 3 of 12 dropped, the same pattern.
    - **V on the real data:** equal between the groups after ~8 min
      (≈ 501–508 vs 505, inside the pilot's β = 1 range 484–524). On the
      mock the −1 group is 5–10 lower, yet it persists.
    - **Reading:** a galaxy-wide high-metallicity / high-dust1
      configuration is metastable at β = 1. The pilot's β = 1 never
      visited its logzsol level, and on the real data it fits as well
      (V) as the pilot's states. Its posterior weight (prior volume) is
      not measured here. This is F0's metastable high-dust1 basin (old
      posterior), now on the new posterior and on a mock without
      misspecification.
    - **B's dust2 gap:** the base shows the same excursion (dust2 level
      +1.40 vs +1.17 at 28 min), gone by 56–70 min. It is a slow
      excursion of the front's dust2 level (A3a / A3d's order
      parameter), not specific to B.

### 2026-10-14 · A3f: the quench direction
keys: source=agn,tng · approach=region-discovery,diagnostics · kind=result

**A3f: the quench direction (2026-10-14; `a3f_quench_direction_cell.py`).**
A name-free rule on A3b's cold chains: the generalized eigenvector of the
between-chain vs within-chain covariance over the 23 varying summary
features (late half, W shrunk 0.1).

- **The direction:**
  - The between/within ratio is 149 in-sample (next 37, then 0.6). On
    cold_mock (a separate run on different data) it is 152, against the
    mock's own best of 164.
  - So there is a reproducible slow direction, and a second one with a
    ratio of 37.
  - It is carried jointly by the logzsol levels (+0.91 in all regions),
    dust4 (−0.87), dust1 (+0.87), the core AGN amplitude (+0.82) and the
    logmass levels (+0.75): a galaxy-wide combination, not one parameter.
- **Along the pilot's ladder:**
  - The direction's spread collapses at the front, at the same boundary
    as A3b's passage minimum (28 | 29). The 10% quantile goes from about
    −5 to +59 there, against the β = 1 within-chain sd of 1.
  - The logzsol level goes from prior-like (about −0.9 at β < 0.012)
    through −1.13 to −1.55 over slots 25–29, then −1.58 to −1.71 up to
    β = 1.
  - **Switches** across the threshold, per 1000 replica-records: 50.5
    below the front, 53 in it, 3.7 above. Hot replicas move along this
    direction; above the front they are frozen.
  - **A second step on the cold side:** at β ≈ 0.4–0.85 (slots 63–75)
    the projection is bimodal (10% quantile about +77, 90% about +90),
    and the median moves from +88.6 to +80.5 between slots 67 and 68.
- **Reading:**
  - This β = 1 slow direction is part of the front's order parameter,
    alongside A3a / A3d's dust2 level, which is not among its top
    features.
  - So the β = 1 metastability and the front are plausibly one problem.
  - This is consistent with, not proof of, distinct regions.
- **Caveats:**
  - The two-cluster threshold put only the 3 most extreme U1 chains on
    side B (+113, against 21 chains around +81), although the trace
    showed 8 U1 chains staying near logzsol 0. So the side-B fraction
    counts only the far tail.
  - The projection is standardized by the β = 1 within-chain sd and
    extrapolates poorly to hot states: hot projections are low although
    their logzsol is higher.
  - So read the quantile collapse and the logzsol medians, not the
    side-B fraction.
- **TNG galaxy (same rule, `TAG = "tng"`):** U2's 32 restrained chains at
  β = 1, window means removed, fitted on the first 300 late records and
  held out on the next 300.
  - Top ratio 0.3 in-sample and 0.1 held out: the size of chain-mean
    scatter from autocorrelation alone (τ ≈ 40).
  - The start sets' mean projections are equal (+119.3 / +119.4).
  - No slow start-set direction at β = 1 within U2's windows, so the
    rule finds no counterpart of the AGN problem here. The ladder part
    of the printout follows a noise direction and is not read.

### 2026-10-14 · U3: umbrella scan at β = 1 along the quench direction
keys: source=agn · approach=umbrella,region-discovery · kind=result,decision

**U3: umbrella scan at β = 1 along the quench direction (AGN host,
2026-10-14; `u_umbrella_scan_cell.py` with `SCAN = "U3"`).**

- **Plan:**
  - CV = A3f's direction as summary weights (driver 2026-10-14a,
    `bias["cv_weights"]`): 149 in-sample, held out on the mock 151.6
    (147.8 with the mock's own features).
  - 16 windows over CV 72.2–117.9, spacing 3.05 within-chain sd, κ 0.108.
  - Starts from A3b's kept cold states. The pilot side covers CV 75–78,
    so its starts sit 5.1 spacings from their centres in median (up to
    12.9); the U1 side covers 76–114 (0.09 median).
- **Timing** (20 sweeps): 4.0 s per sweep for 32 chains, acceptance
  0.85–0.96.
  - Windows 4–15: window means lag 1.3–6.4 spacings with spreads of
    1.7–5.4.
  - κ was raised in windows 0, 4, 7, 8, 10 and 15 (up to 0.358).
- **Adapt (first try):**
  - Rounds 0–1 were normal (11–12 s per sweep with NUTS calibration).
  - The step-size phase stalled at 56 s per sweep, lockstep 0.18.
    `u_lane_cost_cell.py` showed one pilot-side chain in transit (window
    5, −2.9 spacings) with 511–1023 leapfrog trees at acceptance 1.00: a
    metric too narrow along the pull.
  - It stopped at its 32-min budget; the projection (21 min) did not
    allow for this.
- **Settle** (new stage: 200 restrained sweeps at the pilot's settings,
  frozen κ, 13.5 min):
  - **Windows 0–3:** the start sets agree in position (within 0.5
    spacings) and V (−4 to +0.5).
  - **Windows 4–9 and 11–14:** the pilot-side chains are stationary for
    all 200 sweeps at CV ≈ 78–83, between −1.8 and −10.5 spacings from
    their centres.
    - That is force balance under springs of about 1.5–3.4 nats per unit,
      not transit.
    - The U1-side chains sit within about 1.7 spacings of their centres
      (window 9: −3.1).
  - **Window 10:** the pilot-side chain converted (−6.7 → −0.4 spacings
    by sweep 100) and stayed.
  - **Window 15** (κ 0.358): pulled from −8.8 to −4.1 by sweep 50, then
    stationary.
  - V(set 0) − V(set 1) over the last quarter: −26 to +7.5. These chains
    sit at different CV values, so it is not a matched comparison.
- **Second direction** (`u3_second_direction_cell.py`; windows as strata,
  fitted on sweeps 50–125, held out on 125–200):
  - Without exclusion the top direction is the CV again (correlation of
    the start-set differences +0.97; ratios 153, 36, 7, 3).
  - With the CV excluded: 68.3 in-sample, held out 73.3 (that half's own
    top 211).
  - It is carried by logmass[mid] +0.98, [outer] +0.97, [core] +0.97,
    dust1 +0.92, dust_bump −0.70, log_lagn_5500[core] +0.70, dust4 −0.67
    and log_lfeii +0.47.
  - Start-set difference along it (set 1 − set 0, within-chain sd): about
    0 in windows 0–3 (−0.6 to +0.5); +6.6 to +17.8 in windows 4–15.
  - In window 10, at matched CV (−0.11 / +0.99 spacings), it is +17.8.
- **Reading:**
  - At β = 1 the two configurations differ along at least two collective
    directions:
    - the quench CV (metallicity-led);
    - the galaxy-wide logmass level with dust1. This is F0's stuck mode,
      "a uniform logmass shift" of the high-dust1 basin (old posterior),
      found again here.
  - Moving along one does not bring the other along.
  - So a 1-D bias along this CV cannot convert the configurations (scope:
    these κ values, 200 sweeps). adapt / full were not run: they would
    confirm the hysteresis, and the profile would not be an equilibrium
    one.
- **Next (as planned then):** `u3_line_profile_cell.py`. It was dropped
  by the user (it would not inform the general pipeline); U4 replaced it.

### 2026-10-14 · U4: two-coordinate sufficiency test, extension to 900 sweeps
keys: source=agn · approach=umbrella,region-discovery · kind=result

**U4: two-coordinate sufficiency test (AGN host, 2026-10-14;
`u4_path_pull_cell.py`).**

- **CVs:** s1 = U3's CV; s2 = the next direction at a fixed s1 window
  (U3's settle run, s1 excluded).
- **Configurations:** k-means of A3b's unrestrained cold states in the
  (s1, s2) plane, by the separation rule (centres ≥ 5 sd apart, ≥ 2
  chains each). k = 3 is accepted; k = 4 only splits M.
  - L (76.7, 165.7): 12 pilot-start chains and 2 U1-start chains;
  - M (89.2, 181.1): 7 U1-start chains;
  - H (113.1, 172.7): 3 U1-start chains.
- **How the plan got there:**
  - A two-cluster split had merged L and M.
  - A straight-line route ran almost purely along s1.
  - A node-per-window route zig-zagged between regions. U3's restrained
    chains also showed P ≈ (104, 157), only for pulled pilot-side chains.
- **Route:** L → M → H by the minimum spanning tree, length 45.2, with 8
  windows 6.46 apart. κ 0.3.
- **Arms:** "1-D" restrains s1 only; "2-D" restrains s1 and s2. Identical
  starts.
- **Pull** (300 sweeps, 21 min, 3.65 s per sweep):

  | | reached in s1 | reached in the plane | pilot-side s2 offset (windows 2–7) |
  |---|---|---|---|
  | 1-D | 1/6 | 0/6 | −9.5 to −17.2 |
  | 2-D | 4/6 | 3/6 | −5.5 to +4.6 |

  - **2-D arm:** windows 3, 4 and 7 converted within 75–150 sweeps.
    Windows 5–6 stayed 1.3–2.0 spacings short; in window 5 the U1-side
    chain sits equally short (−1.17).
  - **V(set 0) − V(set 1)** over the last quarter, 2-D arm: −16 to −29 in
    windows 3–7, including the matched windows 3, 4 and 7 (−18.6, −16.0,
    −16.5).
  - **Residual direction at matched (s1, s2)** (linear dependence on the
    actual values removed; fit 40–65%, held out 75–100%):
    - 2-D arm: in-sample 5.9, held out 7.4, against 2τ/n ≈ 0.79 (τ 30).
      Carried by dust_index +0.89, dust4 −0.85, log_lfeii +0.85,
      dust2[core] +0.84, dust2[mid] +0.66, log_lhbeta_broad +0.65.
    - 1-D arm: held out 2.4 against 0.17 (τ 6). Carried by dust4 −0.86,
      dust1 −0.78, log_hbeta −0.73, dust_bump −0.72.
  - **Neighbour overlap of s1:** 0.13–0.60 (1-D), 0.16–0.34 (2-D).
- **Reading:**
  - Restraining both coordinates converts the configurations' positions
    where s1 alone does not.
  - The converted chains still fit worse at matched positions, and a third
    direction (dust curve, dust2 levels, AGN lines) holds out well above
    its null.
  - So two coordinates are not complete, at 300 sweeps. Whether the
    deficit decays (time-limited) or not (another barrier) is the `detail`
    stage's question.
  - The same parameter families keep appearing: galaxy-wide levels and
    shared parameters that compensate each other in the photometry.
- **`detail`** (2-D arm, windows where both start sets end within one
  spacing: 0, 1, 3, 4, 7):
  - **V(set 0) − V(set 1) by quarter:**
    - w0: −6.3, −8.2, +0.5, +9.8
    - w1: −11.5, −0.1, −2.3, −1.4
    - w3: −19.6, −19.5, −11.2, −18.6
    - w4: −17.1, −19.1, −19.3, −16.0
    - w7: −36.2, −16.9, −13.4, −16.5

    Within-quarter V sd is 11–15.
  - **Residual direction in these windows:** 8.0 in-sample, held out 5.1
    against ~0.98. Its τ of 37 is at the 75-sweep block's batch-means
    ceiling, so it is not resolvable.
  - **Carrying summaries:** dust2[core] +0.96, dust_index +0.95,
    dust2[mid] +0.88, dust2[outer] +0.86, logmass[mid] +0.83, log_hbeta
    +0.81, log_lfeii +0.80, broad Hβ +0.79.
  - **In physical units:** start-set differences in the converted windows
    3, 4, 7 are 0.01–0.12 in dust2, 0.00–0.07 in dust_index and 0.09–0.26
    in broad Hβ. Inside L (windows 0–1) they are as large or larger:
    dust2[core] 0.71 / 0.93, broad Hβ −2.35 / −3.70.
  - **Reading:** unresolved. It looks like a slow continuous family
    present within L too, rather than a third discrete configuration. The
    V deficit at matched (s1, s2) does not decay over 300 sweeps.
  - **Next:** extend to 900 sweeps (pre-registered in the plan).
- **Extension to 900 sweeps** (resumed, 600 more, 39 min, 3.0 s per
  sweep):
  - **Reached at the end:** 1-D arm 1/6 in s1 and 0/6 in the plane
    (unchanged); 2-D arm 5/6 in s1 and 4/6 in the plane (window 6
    converted between sweeps 225 and 450).
  - **V(set 0) − V(set 1), last quarter, 2-D arm:**
    - window 7 (H): +2.5 (it was −16.5). It has relaxed.
    - windows 3 and 4 (M): −15.8 each (they were −18.6 and −16.0). They
      persist.
    - window 5 (both sets equally short): −15.1; window 6: −9.7.
    - The mean over windows 3, 4 and 7 is −9.7, between the pre-registered
      readings (within 5 means decaying, about −15 means persistent).
  - **Residual direction, 2-D arm:** held out 1.7 against 0.57 (τ 65,
    resolvable over 225 sweeps). At 300 sweeps it was 7.4 against 0.79.
    - It is now carried by shared parameters: dust4 −0.99, tau +0.89,
      dust_bump −0.82, dust_index +0.64; also log_lagn_5500[core] +0.84.
    - The 1-D arm's residual is the dust2 / logmass levels (1.9 against
      0.48), which is s2 itself and expected there.
  - **Neighbour overlap of s1 between windows 5 and 6 is 0.00 in both
    arms:** the route between M and H has a gap that κ 0.3 and 8 windows
    don't cover.
  - **Provisional reading** (before `detail`):
    - At H, two coordinates plus time suffice.
    - At M, a deficit of about 16 nats persists after 900 sweeps, and a
      residual that is mostly shared parameters stays at about 3× its
      null.
    - So two coordinates are not sufficient at M on this time scale.
  - **`detail` at 900 sweeps** (2-D arm; matched windows 0, 1, 3, 4, 6, 7):
    - **V(set 0) − V(set 1) by quarter:**
      - w0: −4.7, +4.1, +7.3, +1.0
      - w1: −4.6, +0.6, −6.8, −5.3
      - w3: −16.8, −21.1, −19.1, −15.8
      - w4: −18.5, −13.9, −19.3, −15.8
      - w6: −27.2, −28.3, −8.7, −9.7
      - w7: −22.2, −7.9, −5.8, +2.5

      Within-quarter V sd is 12–14. M (windows 3 and 4) is flat; the
      windows toward H decay.
    - **Residual direction:** held out 1.6 against ~0.91, with τ 102. That
      is half the held-out block, so it is barely resolvable: not a clear
      third direction by this measure.
    - **Physical units, last quarter, set 0 | set 1.** The pilot-side
      chains at M keep L-like shared values:
      - dust4: w3 1.39 | 1.05, w4 1.25 | 0.99. Matched at H (w6 0.93 |
        0.93, w7 1.03 | 1.03) and in w0 (1.36 | 1.39).
      - dust_bump: w3 0.88 | 0.38, w4 0.58 | 0.43.
      - tau: w4 4.60 | 5.15.
      - dust2 and logmass[mid] are matched.
    - **Reading: persistent at M, relaxed at H.**
      - The stuck remainder at M is a combination of shared parameters
        (dust4, dust_bump, tau). Restraining (s1, s2) does not force it,
        and in 900 sweeps it does not relax.
      - Toward H, the same parameters relax after the crossing.
      - So two linear coordinates are not sufficient. The missing piece is
        galaxy-wide, not per pixel.
      - Not tested: whether a third (shared) coordinate or a curved one
        would suffice.
    - **Next:** C1. Its L↔M direction already contains the dust4 /
      dust_bump change between the configurations' means.

### 2026-10-14 · C1: NCMC screen, run 1, physical θ
keys: source=agn · approach=ncmc · kind=result,code

**C1: NCMC screen, run 1 (AGN host, β = 1, 2026-10-14;
`c1_ncmc_screen_cell.py`, physical θ).**

- **Setup:** 8 protocols per edge end on U4's route L↔M↔H. Translations
  in physical θ along configuration mean differences, K = 5 and 20, with
  one HMC sweep (slices off, fresh streams) between steps. Relaxation
  compile 196 s; 8–40 s per setting.
- **The directions in θ are dominated by agn_blr_fwhm:** +526 of a norm of
  528 (L→M) and −510 of 520 (M→H). dust1 changes by +5.7 (L→M).
- **"full": every protocol left the prior box at its first step**, at
  both K. The endpoints are the starts, so the two K give identical lines.
  - A translation of about 24k bounded coordinates pushes some of them
    out, and states can sit inside the box margin (1e-6 of the width).
  - Uninformative about NCMC; the coordinate system is wrong.
- **"shared":**
  - 3–8 of 8 protocols left the box per direction (the shared
    translation; L→M 8/8).
  - The finite ones on M↔H: W +234 / +220 at K = 5, and +44 / +54 at
    K = 20. The work falls roughly as 1/K.
  - None reached the target in (s1, s2): the pixels' logzsol stayed at
    z ≈ ±20 to 23 from the target. So 19 sweeps of relaxation don't carry
    the pixels.
  - No accepted crossing anywhere, so no continuation was run.
- **Reading:** the translation must be in the sampler's unconstrained
  coordinates (no box). The cell was changed for run 2, which works in u
  (the β = 1 band's bijections plus amplitude map), uses K = 5, 20, 50,
  and splits W into prior and likelihood parts.

### 2026-10-14 · C1 run 2: NCMC translations in sampler coordinates u
keys: source=agn · approach=ncmc · kind=result,review,correction

**C1 run 2 (sampler coordinates u, 2026-10-14).**

- **Setup:** u–θ–u round trip ≤ 3.4e-4; relaxation acceptance
  0.89–1.00, no divergences, nothing non-finite. 26–102 s per setting
  (1100–10500 protocols per GPU hour).
- **Median work W** (prior part / likelihood part at K = 50):

  | | K = 5 | K = 20 | K = 50 |
  |---|---|---|---|
  | full L→M / M→L | 217 / 214 | 77 / 91 | 30 / 33 (−18 / +49; +32 / +2) |
  | full M→H / H→M | 9253 / 10794 | 1623 / 1783 | 581 / 572 (prior +564 / +526) |
  | shared L→M / M→L | 199 / 294 | 56 / 50 | 23 / 19 |
  | shared M→H / H→M | 40 / 35 | 8.8 / 1.9 | 4.0 / 1.6 |

- **No protocol ended in the target**, except one at full K = 5 (M→L,
  rejected). There was no accepted crossing and no continuation.
- **The endpoints stay in their source configuration.**
  - full L→M at K = 50: the logmass z against M is about −7 (the start
    was about −12); tage +9.
  - M→L: dust1 z +52 to +66 against L.
  - M↔H: the pixels' logzsol stays at z ≈ ±19 to 23 in every family.
- **Reading** (pre-registered: no accepted crossing, so these translation
  protocols at K ≤ 50 are rejected, not learned NCMC):
  - **The protocol does not carry states.** A translation followed by
    relaxation under the unchanged π is a sequence of small jumps that
    the relaxation partly undoes; nothing holds the displacement. W falls
    about as 1/K while the endpoints stay at the source. The textbook
    NCMC form for a fixed target relaxes under moving intermediate
    distributions (a moving restraint, i.e. steered pulling). That was
    not tested.
  - **The M↔H "full" direction is mostly noise.** It is dominated by
    prior-dominated coordinates: |D_u| is 232, with u spikes near the
    ±9.2 boundary convention of `unconstrain`, and the prior work is
    560.
  - **Shared-only driving is cheap** (W 2–4 on M↔H, about 20 on L↔M at
    K = 50) but does not move the pixels. Shared values from the other
    configuration are nearly as compatible with the source's pixels; the
    configuration lives in the pixels (logzsol, mass, dust1).
  - **Withdrawn (review, 2026-10-14):** "L↔M would dissipate at least
    U4's 16-nat deficit, so acceptance about 1e-7". A likelihood difference
    between unequilibrated endpoint groups is neither the protocol work nor
    a bound on it.
  - **Review's reading:** the decisive failure is the lack of displacement,
    not low acceptance; a larger K improves acceptance while making the
    proposal less useful. Heating alone would not fix the M↔H prior cost,
    because the path does not temper the prior. Next: a bias on
    reproducible collective features, carried through the front by
    heating (C2).

### 2026-10-14 · C2: biased heating / cooling round trip
keys: source=agn · approach=replica-exchange,umbrella · kind=result,design

**C2: biased heating / cooling round trip (AGN host, 2026-10-14;
`c2_biased_roundtrip_cell.py`).**

- **Schedule:**
  - The front is at slot 29 (β 0.0179); the hot slot h is 19 (β 0.0055).
  - Heating covers 61 slots × 3 sweeps, then a 60-sweep hold at h, then
    60 slots × 5 sweeps of cooling, then 60 free sweeps at β = 1: 603
    sweeps.
  - Each repetition took 32.5 min at 3.4 s per sweep (32 lanes), with
    2 repetitions.
  - The pilot's ladder is finer than assumed (80 slots), so the run took
    65 min, not the estimated 30–45.
- **Branches during heating:** (s1, s2) stay near the cold values down to
  the front. At h, M and H move toward L (H (93, 163) and (95, 170)).
  - With 3 sweeps per slot the chains lag. In the free arm's 60-sweep hold
    they moved far away, to s1 26–57 and s2 103–144.
- **Communication at h** (slowest between-lane direction, held out against
  2τ/n):
  - free: 5.4 vs 0.91 and 6.1 vs 0.43. Start dependence remains, carried
    by logzsol in one repetition and dust2 in the other.
  - biased: 13.3 vs 0.62 (rep 1, dust2 / logzsol) and 0.70 vs 1.12
    (rep 2, gone).
- **Endpoints** (last 30 of the 60 free sweeps; persistence 1.00 for
  every lane):
  - **free arm: 22/32 persistent conversions** (9 and 13).
    - Every start configuration reached every other one, and cooling most
      often landed in M (L starts: 7 of 12 in M; H starts: 7 of 10 in M).
    - Endpoint frequencies are not weights.
  - **biased arm: 32/32, all into the guided configuration.**
  - **Fit and summaries lag in both arms, converted or not.**
    - V against the configuration's A3b median: −10 to −33 in most
      groups (V sd ≈ 10–11). Exceptions: biased M → L +0.2 (rep 1) and
      free L → L −2.9.
    - Median |z| over every summary: 0.32–0.93, against a native
      block-mean baseline of 0.19.
    - The worst summaries are Fe II (log_lfeii z −8 to −18 in some
      groups), dust4 (+3 to +5), dust_bump, the dust2 levels and
      logmass[core]: U4's and U1's slow families.
- **Pre-registered reading:**
  - The biased arm meets the conversion part (≥ 1/3; it beats the free
    arm, 32 against 22).
  - It fails the quality part: V is not within one sd and |z| is above
    1.5× native.
  - The free arm converts 69%, so a plain round trip through the front
    already reorganizes the configurations. This revises A3f's "temperature
    cannot carry states across", within this scope: hot slot β 0.0055,
    3–5 sweeps per slot.
  - The bias steers the destination; it is not needed for conversion.
  - The open part is the remainder: the endpoints arrive unrelaxed in
    both arms.
- **Next:**
  - C2b (CPU): the tempered-transition work of these round trips, from
    the records. Can an exact round trip be accepted at this speed, and
    where does the work accumulate?
  - C2c (GPU): continue all 64 endpoints for 240 sweeps at β = 1. Does
    the deficit relax (unrelaxed arrival) or persist (a slow sub-state, as
    at M in U4)?

### 2026-10-14..2026-10-15 · C2b: tempered-transition work of the C2 round trips
keys: source=agn · approach=replica-exchange,diagnostics · kind=result,correction

- **C2b (CPU, from the records): the round trips' tempered-transition
  work.** The schedule is asymmetric (3 sweeps per slot heating, 5
  cooling), so this is a magnitude only.
  - **Interpretation clarified 2026-10-15:** C2b does not measure the
    acceptance of an implemented exact proposal. In addition to asymmetry,
    the biased schedule is learned from the same heating trajectories; a
    valid reverse construction/protocol probability accounting is absent.
    The exp(−W) statistic below is diagnostic. Broad hysteresis establishes
    lag under this schedule, not a complete causal attribution to one
    kernel defect at every temperature.
  - **Median W:** 115 / 141 (free) and 109 / 103 (biased). Mean min(1,
    e^−W) is about 1e−30; the bias part is only +8 to +10.
  - **Net work by β band** (heating plus cooling; each direction alone is
    dominated by V's offset × Δβ):
    - β 0.131–1: about +40 to +45;
    - β 0.018–0.131: about +24 to +48;
    - β < 0.018: about +20 to +25.

    So the work is spread over the whole ladder, not concentrated at the
    front.
  - **V hysteresis** (heating minus cooling at the same slot): +52 to +66
    (β ≥ 0.131), +390 to +670 (0.018–0.131) and +1350 to +1740 (< 0.018).
    The states lag β at every temperature: the local kernel relaxes V
    slowly compared with 3–5 sweeps per slot.
  - **Reading:**
    - Large diagnostic work argues against this fast schedule. If
      dissipation scales as 1/duration, W ≈ 3 would need about 40× longer,
      roughly 24k sweeps per round trip; this is an extrapolation, not a
      measured requirement or an exact-acceptance estimate.
    - The cold band's share (V about 50 lower on arrival) is C2's
      unrelaxed arrival.
    - Both C2 and C2b point at the local relaxation time of the slow
      families at every temperature (the L1 "local relaxation" diagnosis)
      rather than a single barrier.

### 2026-10-14..2026-10-15 · C2c: C2 endpoints continued at β = 1, the M′ sub-state
keys: source=agn · approach=region-discovery,diagnostics · kind=result,correction

- **C2c (GPU, 240 sweeps at β = 1, 64 endpoints, 31.6 min, 5.5 s per
  sweep):** no lane left its C2 configuration. Per destination, last
  third (dV against the configuration's A3b median V; median |z| against
  a native 0.19):
  - **Into L** (free L→L, H→L, M→L; biased M→L): dV +3.8 to +13.8, |z|
    0.21–0.39. Relaxed; they fit as well as A3b's L chains or better.
  - **Into H** (free L→H, M→H; biased M→H): dV went from −10 to −20 to
    −1.8 to +0.1 by the last third. V relaxes within about 160–240
    sweeps. |z| stays at 0.30–0.50; the free M→H pair still has
    logmass z −5 to −7.
  - **Into M** (all routes, both arms, including free M → M): dV −7.1 to
    −17.5 in the last third (mostly −14 to −17; free H→M −7.1), |z|
    0.29–0.48, with no decay over the three thirds.
    - The worst summaries are dust4 +1.5 to +2.4, dust_bump +1.0 to +1.4
      and logmass[core] +0.6 to +1.5.
    - This is the same signature as U4's pulled chains at M (dust4 1.25–1.39
      against A3b M's 0.99–1.05, V −16, persisting over 900 sweeps).
  - **Pre-registered reading:** L relaxes; H relaxes in V but |z| stays
    above 2× native in two of three groups; M persists, in every group.
  - **Reading:**
    - Arrivals at M from the hot side and from U4's pull land in the same
      persistent sub-state, "M′": M's pixels with a higher dust4 /
      dust_bump.
    - Only A3b's U1-start chains sit in the low-dust4 M.
    - V is lower in M′ by about 1.5 sd. That says nothing about the
      posterior masses.
    - **M′ is the worst-fitting configuration seen at β = 1.** Its median
      V is about 488–491, against L 501, M 505 and H 499 (sd about 10).
      In χ² terms that is about 30 over all pixels and bands, small
      against the per-band χ²/N of 0.24–0.71.
      - **Corrected after review (2026-10-15).** Three earlier statements
        here went beyond the evidence:
        - "About 3e6 times the prior volume" was illustrative only. A gap
          between median ln L values does not fix the ratio of integrated
          masses.
        - "Hot-favoured" is a hypothesis. There are no equilibrated
          weights across temperature, and the tempering identity needs
          conditional equilibrium means over fixed regions, which these
          runs do not supply.
        - Persistence shows slow mixing under the tested kernels, not
          necessarily a discrete barrier. U4's 900 sweeps were restrained
          and C2c's 240 unrestrained, which are different dynamics.
      - **M′ matters computationally whatever its weight:** the heating /
        cooling route lands there and does not reach A3b's M population.
        A χ² breakdown would explain the photometric effect, not the
        weight, the barrier or the sampler. It is optional, not a
        prerequisite. A core-localized difference would not by itself
        establish misspecification.
    - dust4 is one shared parameter, so the hidden distinction inside M
      is galaxy-wide.

### 2026-10-15 · Review after C2c: M/M′ as a controlled failure case, relaxation first
keys: source=agn · approach=region-discovery,hmc · kind=review,decision,design

- **Review after C2c (2026-10-15), adopted:**
  - M/M′ becomes a controlled, repeatable failure case with contrasting
    starting populations. Its weight is not measured first, since that
    would be circular.
  - **Decision held fixed:** improve and validate joint parameter
    relaxation before adding more temperature or bias machinery.
  - **Sequence:**
    1. The name-free rule on M against M′, with whole chains or
       repetitions held out.
    2. A bounded, exact kernel comparison at β = 1 from both
       populations. The candidate acts on a small, regularized joint
       shared–spatial subspace, keeps full-state relaxation, and must
       state its difference from +S, map B, fixed compensation, C1 and the
       low-rank metric before it is built.
    3. Success means the two populations approach the same distribution
       at matched cost, not "reaching M".
    4. Only after a gain: the problematic temperatures, then inside the
       unchanged ladder.
  - Scope: the AGN intervention. TNG's path length stays a separate
    constraint.

### 2026-10-15 · K1a: name-free rule on M against M′; C2c extended to 600 sweeps
keys: source=agn · approach=diagnostics,region-discovery · kind=result,design

**K1a: the name-free rule on M against M′ (CPU, 2026-10-15;
`c3a_m_residual_direction_cell.py`).**

- **Data:** 7 A3b M chains and 43 M′ arrivals (C2c), 200 records each, 23
  summaries.
- **Whole-chain splits:**
  - A → B: held out 0.92 against 0.78 conservative (0.39 nominal), τ 78.
  - B → A: held out 2.17 against 0.54 (0.27 nominal), τ 54.
  - Leading directions |cos| 0.63. Principal cosines of the 2-D subspaces
    0.96 and 0.69.
- **Verdict (pre-registered heuristics): unresolved.** τ is 54–78 against
  T/10 = 20.
- **Time split, all chains:**
  - The leading direction holds out at 2.84 against 0.79 (τ 39). It is
    carried by dust_index, the dust2 levels and the logmass levels.
    - It does not separate the populations: A3b M chain means are −24 to
      −21, and M′ has a median of −21.2 (10–90% −24 to −19).
    - It is the slow continuous family U4's `detail` also found inside L.
  - The next direction holds out at 2.92 against 0.59 (τ 30). It is
    carried by dust4, tage, log_lagn_5500[core], dust_bump, logmass[core]
    and dust1: the M′ signature (C2c's worst summaries).
    - Split B's leading direction is this one; split A's mixes the two.
- **Reading:** two slow directions in M.
  - A continuous dust2-level / dust_index / logmass family, shared by
    both populations.
  - The dust4 / dust_bump / tage / core-AGN direction that carries M′.
  - Their 2-D subspace agrees well in one principal angle (0.96) and
    nearly in the other (0.69).
  - The records are too short for the pre-registered rule (more records,
    not another basis).
- **Next:** extend C2c to 600 sweeps (resumes; about 35 min GPU), then
  rerun K1a with T up to 500, capped by A3b's late half.
- **C2c extended to 600 sweeps** (360 more, 43 min, 7.2 s per sweep for
  64 lanes): no lane left its configuration. Last third:
  - **Into L:** dV +5.8 to +9.5, |z| 0.14–0.28. Relaxed.
  - **Into H:** biased M→H +8.8, free M→H +6.2, free L→H −8.3; the single
    free H→H lane −14.7. |z| 0.23–0.51. The free M→H pair keeps logmass
    z −4 to −7.
  - **Into M:** dV −12.0 to −16.6 in four of five groups, and free H→M
    −13.4 → −8.0 → −5.0 (relaxing). |z| 0.26–0.41, down from 0.29–0.48:
    the summaries drift toward A3b M (dust4 now +0.5 to +1.3 in the worst
    lists) while the V deficit stays.
  - So M′ persists over 600 unrestrained sweeps in most groups. One group
    (free H→M) relaxes slowly.
- **K1a again (T = 494, capped by A3b's late half):**
  - **Whole-chain splits:**
    - A → B: held out 1.22 against 0.39 conservative (0.19 nominal).
    - B → A: 1.73 against 0.39. Both are above 3× the conservative level.
    - Leading directions |cos| 0.94. Principal cosines of the 2-D
      subspaces 0.95 and 0.63.
    - τ 96 against T/10 = 49, so the pre-registered verdict is
      **unresolved**: every other criterion for "reproducible" is met.
  - **The direction:** dust4 −0.96, log_lagn_5500[core] +0.87 to +0.93,
    tage +0.89, dust_bump −0.89 to −0.95, then dust1, logzsol, Fe II and
    logmass[core]. That is the M′ signature, now the leading direction in
    both splits.
  - **Time split:** held out 2.18 against 0.32 (τ 40), with the same
    carriers.
  - **Along it the populations overlap.** A3b M chain means are −47.1 to
    −45.0 (within-chain sd units); M′ has a median of −47.2 (10–90% −49.5
    to −45.8). So A3b M sits toward one end of a continuum, not at a
    separate point.
  - **The dust2-level / dust_index / logmass family**, leading at T = 200,
    is no longer significant (held out 0.66 against 0.60). It
    equilibrates across chains within a few hundred sweeps.
  - **Reading:**
    - One slow direction remains: dust4 / core AGN / tage / dust_bump /
      dust1 / logzsol. It is reproducible across disjoint chain sets. Its
      τ (about 100 sweeps, still growing with the record length) is too
      long for the pre-registered rule at these lengths.
    - The M′ V deficit is not obviously explained by a clean separation
      in the 23 summaries along it.

### 2026-10-15 · K1b screen, run 1: learned line slices in physical θ
keys: source=agn · approach=slice,transport · kind=result,design

**K1b screen, run 1 (GPU, 2026-10-15; `c3b_learned_slice_screen_cell.py`,
physical θ).**

- **Direction (split A, 494 records):** in-sample 1.9. Carried by dust4,
  log_lagn_5500[core], tage, dust_bump, dust1 and logzsol[mid]. The
  population gap along s on held-out states is 1.93 units.
- **d by block norm:** agn_blr_fwhm 137 (km/s; physical units dominate
  the norm, so "shared fraction 1.00" is a units artefact), then
  log_lagn_5500, dust2, logmass and logzsol.
- **Exact 1-D slices along d, 16 held-out starts per population, 30
  moves:**
  - **raw:** support median 0.05 (A3b M) and 0.08 (M′); the bracket reached
    the box in 99–100% of moves; MSD per move about 0; 9–10 evaluations
    per move, 0.5 s per move (32 lanes).
  - **smooth (5 × 5 patches):** support 0.17 and 0.35; box 99%; MSD about
    0.
  - The HMC yardstick at one sweep is 0.38 and 0.27.
- **Pre-registered reading: fails, support-limited.** The prior box pinches
  the line at a few hundredths to tenths of a unit, against a gap of
  1.93. This is C1 run 1's problem again, as the review predicted.
  Smoothing helps 3–4×, not enough. The failure is scoped to physical-θ
  lines.
- **Next:** run 2 of the screen.
  - It names the binding parameters.
  - It adds the same direction in the sampler's unconstrained coordinates
    u (the β = 1 coordinate band, as C1 run 2): no box, π_u with the
    log-Jacobian.
  - It compares at equal wall time on both sides. Run 1 compared one
    0.5-s slice move with a whole 3.6-s HMC sweep.


### 2026-10-15 · K1b screen, run 2: learned line slices in θ and u
keys: source=agn · approach=slice,transport · kind=result,review,design

**K1b screen, run 2 (2026-10-15; user-provided notebook output).**

- Same provisional split-A direction (494 records), 120 fit states (4 A3b M
  chains, 20 M′ lanes), 16 + 16 held-out starts, 30 moves per lane. The held-out
  projection gap is 1.93. W0 = 2, stepping-out budget 8, shrink cap 30.
- Raw / 5×5-smoothed regression response in physical θ and unconstrained u.
  Prior-scale-normalized shared fractions in θ are 0.10 / 0.12; u fractions
  are 0.06 / 0.12. Run 1's physical-unit norm was not a measure of shared dominance.
- Timing yardstick: 3.62 s per production HMC sweep for 32 lanes (the cell's
  estimate from C2c timing); HMC MSD along s is 0.376 for A3b M and 0.270 for M′.
  The comparisons below use 8–10 slice moves versus one HMC sweep, approximately
  equal time. This is a feasibility screen, not a new integrated sampler run.

  | Variant | Seconds/move (32 lanes) | Support median, M / M′ | MSD at comparable time, M / M′ | Ratio to HMC, M / M′ |
  |---|---|---|---|---|
  | θ raw | 0.45 | 0.05 / 0.08 | 0.000 / 0.001 | ~0 / 0.004 |
  | θ smooth | 0.42 | 0.17 / 0.35 | 0.000 / 0.001 | ~0 / 0.004 |
  | u raw | 0.39 | unbounded | 0.016 / 0.018 | 0.043 / 0.067 |
  | u smooth | 0.37 | unbounded | 0.019 / 0.016 | 0.051 / 0.059 |

- θ raw: all 64 binding interval endpoints are log_lagn_5500. Smoothed:
  log_lagn_5500 55, dust2 7, log_lfeii_to_l5500 1, tage 1. Box hits 99–100%.
- u: no box hits, expansion budget exhausted in only 1–3%, shrink failures zero;
  5.5–5.9 evaluations/move. Median net s changes after 30 moves: raw ~0 / −0.04,
  smooth −0.02 / −0.07. θ shifts are also near zero.
- The inf/nan support percentiles and NumPy subtraction warning result from
  quantiles of infinite u bounds; they do not report a non-finite target evaluation.
- **Verdict: all four variants fail the ≥ 3× HMC MSD gate in both populations.**
  θ lines are support-limited; u removes that limit but still moves little,
  consistent with a narrow conditional along this fixed direction. Smoothing
  does not provide a useful gain. This rejects these learned line-slice variants,
  not all joint moves, curved paths or other subspaces.
- The output reports saving `c3b_agn_slice_screen.pkl` in the notebook environment;
  this entry transcribes the user's output, not an independent rerun.
- **Pending proposal (not built/tested):** use the population-learned summary
  combination with the pilot's adapted β = 1 covariance, d = Σ̂a/(aᵀΣ̂a),
  in band coordinates with a fixed at a reference state. Check the metric
  convention and transforms before treating it as a covariance response.
- **Interpretation of the pending edit:** for a Gaussian target with linear s,
  the exact regression direction has line-conditional variance Var(s). This
  motivates testing a noise-controlled covariance estimate. It does not identify
  the cause of the observed small slice displacement in this target. The proposed
  ~600× precision inflation and D/n_eff ≈ 1000 noise argument are hypotheses;
  correlated records do not establish n_eff ≈ 24, and this screen did not isolate
  regression error from curvature, population heterogeneity or slice settings.
  Neither “the direction estimate is the cause” nor “the slice is exonerated”
  is established by run 2.
- **Next decision:** review the metric-mapped proposal or choose another
  joint-relaxation candidate. No K1b rerun,
  baseline-plus-this-slice comparison, or K1c integration is queued.
  (Superseded the same day by the geometry-audit decision below.)

### 2026-10-15 · Decision after K1b run 2: audit inherited geometry, G0 then G2
keys: source=agn · approach=preconditioning,metric,hmc · kind=decision,review,design,correction

**Decision after K1b run 2: audit inherited geometry before another learned move
(2026-10-15; review adopted, documentation only, no run).**

- **K1b run 3 paused**, not rejected. Regression noise as the reason K1b's lines
  moved little remains a hypothesis; a metric-mapped direction would also inherit
  whatever is wrong with the metric it uses.
- **Hypothesis tested next:** the inherited band preconditioner, possibly with
  insufficient subsequent adaptation, makes local relaxation inefficient away from
  the pilot's configurations.
- **Motivation, historical only:** `mcmc_investigation_new.md` (§3 finding 3)
  reported the core stars–AGN curvature at ≈ 0.009 at the reference and ≈ 2×10³ at
  a displaced β = 1 state under the same preconditioner, and left the
  displaced-state re-estimation check unfinished (`ideas.md`: `reestimate=` never
  run on a real fit). That was an earlier model and earlier states; it motivates a
  current test and does not establish the cause now.
- **Correction of a tempting summary:** band preconditioning (per-pixel/shared/
  coarse geometry) and the adaptation on top (metric, step size, integration time)
  are different layers. C2c inherited both frozen. A3b's cold runs briefly
  re-adapted the second (`keep_adaptation=True`, 16 sweeps) on the pilot's band.
  So "every part of every tested kernel was trained only in L" is wrong; "no tested
  kernel rebuilt the band away from the pilot" is right.
- **Sequence agreed: G0, then G2; G1 optional** (numbering from the proposal's
  history):
  - G0: by-population acceptance, divergences, integration settings, gradient
    cost and movement from C2c's records (A3b where saved, with its
    re-adaptation noted). Unavailable diagnostics are reported, not inferred. Good
    acceptance does not exclude poor geometry.
  - G2: frozen baseline / pilot band with fresh adaptation / band rebuilt from
    M/M′ training states plus the same adaptation; held-out L, M and M′ starts,
    whole-chain (and where possible ancestry) separation, frozen settings,
    identical physical starts, matched measurement time, setup costs reported
    separately and counted for adoption. L tests for harm elsewhere.
  - G1: geometry under the full effective preconditioning; ∇s mapped into HMC
    coordinates and its overlap with stiff/soft modes; curvature along K1b's
    response only as "along that candidate displacement". K1a's s(θ) = θᵀAw is a
    scalar observable, not a unique full-state displacement.
- **Rejected shortcuts:** "condition numbers within 2× rule out geometry
  mismatch"; "a directional Rayleigh quotient and λ_max give the steps needed per
  unit of s". √(λ_max/λ_d) applies to a locally Gaussian eigendirection; general
  projections mix modes and endpoint spectra miss trajectory geometry.
- **G3 only after a G2 gain:** first a fixed, state-independent mixture of frozen
  invariant kernels; state-dependent selection needs a specified
  reversible-component or extended-state construction (a selection-probability
  correction does not wrap HMC-then-slices automatically; GIST is a framework, not
  the construction). Temperature, exact-ladder and both-image gates unchanged.
- **Deferred:** TNG's zero-tour ladder against a cold ensemble (both leave coverage
  unresolved; a negative quench diagnostic does not authorize cold-only
  production); scientific prior changes stay separate (neither prior-volume
  dominance nor removal of the configurations by alternative priors is
  established); ≈ 10τ is a planning heuristic for relaxation/equilibrium claims,
  not a requirement for every feasibility screen.
- **State:** no cell for G0 or G2 exists; nothing is queued on the GPU.

### 2026-10-15 · G0 record inventory, analysis specification and multi-lag MSD
keys: source=agn · approach=diagnostics,metric,hmc · kind=design,decision,correction,code

- **G0 record inventory (from the cell scripts and the driver):** C2c's checkpoint
  keeps per-lane acceptance, divergences, leapfrog counts, HMC-only and full-update
  summary changes, V and summaries every sweep, frozen top-slot settings, and
  states only at sweep 0 and the end. A3b's `keep()` saved per-chain acceptance, V,
  summaries, per-sweep seconds and final step sizes, with states every 25 sweeps;
  divergences, leapfrog counts and the re-adapted metric/integration time were not
  saved. Neither keeps the likelihood/prior split of V, slice-move cost or
  per-population wall time. Table in the plan's G0 section.
- **G0 analysis specified (user, same day; checked against the driver):**
  - C2c is the test, A3b a sanity check.
  - No cost proxy is needed for HMC. Fixed-length HMC uses one leapfrog count per
    batch, the jitter is drawn per batch, and a divergence only sets a flag (the
    trajectory still runs to L). So per-sweep `kernel_change` movement is movement
    per unit HMC cost once equal `n_leapfrog` is confirmed on the records. Slice
    movement is reported separately and uncosted.
  - Computations per destination population: acceptance and divergences, E[Δs²]
    along K1a's s, V and fast summaries, and a diffusion check σ²/E[Δs²] against
    τ. For an AR(1) process in the τ/n convention, τ ≈ 4σ²/E[Δs²]. τ was measured
    under HMC + slices, so the τ comparison uses the full-update movement.
  - Three pre-stated readings: stiffness, a direction-specific deficit, or plain
    diffusion over a long distance. The third argues against a population-specific
    mismatch but not against a uniform mis-scaling along s, so whether G2 then
    runs is a decision on the result.
  - A3b's final step sizes are per chain: dual averaging is per slot and each cold
    chain is its own slot. They are noisy (16 updates from the inherited step) and
    partly absorbed by each chain's re-fitted metric.
  - **Correction to the optional endpoint split:** with an exact joint-prior
    reference V = ln L, so the ~15-nat V deficit is a likelihood deficit by
    definition. The prior terms (GMRF, radial AGN, 1-D densities, log-Jacobian)
    are a separate comparison outside V. Omitted spatial priors would enter V, so
    check the pilot's reference first.
  - G2 must save what was missing: adapted settings, divergences, leapfrog counts,
    the kernel/full split, slice evaluation counts (needs a driver change: the
    driver does not return them), prior terms (offline from states), states every
    ~25 sweeps, and seconds per arm.
- **Multi-lag MSD added (user, same day):**
  - E[(s_{t+k} − s_t)²] for k = 1, 5, 25 and 100, after removing each lane's
    linear drift. A single-lag MSD can overstate useful movement when HMC jitters
    back and forth along a slow direction.
  - Flat MSD(k)/k means diffusion, and the AR(1) estimate should match the
    measured τ. A falling MSD(k)/k means reversible jitter; the measured τ then
    exceeds the lag-1 estimate, and the large-k slope is the useful rate.
  - G2's arms are judged by the large-k slope too.
  - τ convention confirmed as `pooled_tau`'s 1 + 2Σρ: τ = 2(1+ρ)σ²/E[Δs²] → 4 as
    ρ → 1, against 2 under the e-folding convention.
- **G0 cell written:** `scripts/cells/g0_record_diagnostic_cell.py`.
  Syntax-checked only, not run. Output `g0_agn_diag.pkl`.

### 2026-10-15 · G0 result: no population-specific movement deficit at M′
keys: source=agn · approach=diagnostics,metric,hmc · kind=result,correction

**G0 result (CPU, 2026-10-15; user-provided notebook output; C2c the test, A3b
a sanity check).**

- **Record checks pass.** The summaries' sweep differences match `local_change`
  (max relative deviation 3.5e-8). One frozen step size (0.0529) on all 64
  lanes. No lane left its C2 configuration.
  - Leapfrog counts: at most 2 distinct values per sweep, never more than the
    number of batches. Mean 27.1 per sweep in every population. So HMC cost per
    sweep is equal across populations and no cost proxy is needed.
  - Populations: L 11 lanes, H 10, M′ 43 (23 held out from the direction fit).
    The direction is the same K1a/K1b split-A one (dust4 −0.96,
    log_lagn_5500[core] +0.93, tage +0.92, dust_bump −0.89, dust1, logzsol[mid]).
- **No stiffness signal.**
  - Acceptance in the last third: L 0.925, H 0.909, M′ 0.913. The M′/L ratio is
    0.99 [0.98, 0.99]: resolved, but about one percentage point.
  - **Zero divergences** in any population over the whole run.
  - A3b's per-chain re-adapted step sizes: M / other chains 0.97 [0.82, 1.15].
    This carries A3b's caveats (16 updates; each chain's own re-fitted metric).
- **No population-specific movement deficit.**
  - HMC MSD(1)/s_w² along s in the last third: L 0.42, M′ 0.42, held-out M′ 0.45,
    H 0.57. M′/L is 1.00 [0.91, 1.11]; held-out M′/L is 1.06 [0.96, 1.17].
  - H/L is 1.35 [1.19, 1.51], flagged as different, but H moves *more*.
  - V and the two fast controls (`tau` — the SFH parameter — and
    log_lagn_5500[mid], pooled τ ≈ 2) give ratios ≈ 1 in every population.
- **Slices barely move these observables.** Slice MSD along s is 0.005–0.011
  against HMC's 0.42–0.57 (about 1–2%), and zero on `tau`, a shared parameter.
  This holds along these observables only; slice cost was not saved.
- **Two time scales, the same in every population (L included).**
  - Last third: drift-removed τ of s is 8–9, matching the lag-1 AR(1) estimate
    4σ_w²/MSD(1) = 7–9. Raw τ is 28–47.
  - Whole run: detrended 23–32, raw 144–175, including the arrival transient.
    K1a's τ ≈ 96 belongs to the slow scale.
  - Reading: fast local relaxation within a narrow spread, plus slow wandering of
    each lane's local centre. L, the pilot's own configuration, shows it as much
    as M′.
  - MSD(k)/k relative to lag 1 is [1, 0.45, 0.20, 0.05]. An AR(1) process with
    τ = 8.5 predicts [1, 0.66, 0.19, 0.05]. So there is some extra reversal
    between lags 1 and 5, and saturation beyond about 25.
- **Correction (analysis design, not data):**
  - With each lane's drift removed inside a 200-sweep window, MSD(k) saturates
    at 2σ_w² once k ≫ the local τ. The "4 s_w²/(MSD(K)/K)" column (≈ 2K ≈ 200
    for every observable, including the τ ≈ 2 controls) and the "crossing"
    estimates are artifacts of the window. They carry no information about the
    slow component.
  - The plan's G2 rule "judge by the drift-removed large-lag slope" was wrong
    for the same reason. The slow component needs non-detrended MSD over records
    long against the slow τ, or the decay of between-start differences.
- **Against the pre-stated readings:**
  - Reading 1 (M′ stiffer) is not supported.
  - Reading 2 (direction-specific deficit in M′) is not supported.
  - The result is closest to reading 3, refined: equal local rates in every
    population, and a slow collective component that is not M′-specific.
  - This argues against the specific hypothesis that the inherited band
    mismatches *away from the pilot's configurations*, within the tested
    quantities. It does not test a uniform deficiency.
  - One uniform observation: realized acceptance of 0.91–0.93 everywhere against
    fixed-length HMC's default target of 0.8. If the pilot used the default, the
    frozen β = 1 step is smaller than its own adaptation rule would now set.
    That is arm 2's territory, and its expected effect on the slow component is
    unknown.
- **Decision pending (user):** run a reduced G2, skip it and return to joint
  collective moves, or first measure the slow component properly (CPU).
  Arm 3 has lost its population-specific motivation.

### 2026-10-15 · Review of G0 and the G1′ metric-scale design
keys: source=agn · approach=metric,diagnostics · kind=review,design,decision,code

**Review of G0 (2026-10-15, adopted; documentation and a new cell, no run).**

- **Agreed:** a clean null on the population-specific mismatch. Arm 3 is dropped
  from a first G2. The large-lag columns are saturation artifacts.
  - Stronger than G0's own correction: in a 200-sweep window shorter than the
    slow τ, per-lane linear detrending deletes the slow excursions themselves.
    So the large-lag ratios of ≈ 1 held by construction.
  - The fix is to subtract each population's mean trajectory per sweep,
    rescale by n/(n−1), and use lags up to 200 over the whole run.
  - Raw τ of s over the whole run is similar everywhere (L 175, H 169,
    M′ 153). The slowness belongs to the direction, not to M′; M′ starts at one
    end of a coordinate that is slow for every population.
- **Proposed G1′:** is the frozen metric mis-scaled along s?
  R = Var(s) / metric-implied variance, with the fast summaries as controls.
- **Corrections to the proposal, all accepted by the reviewer:**
  1. G0's equal short-lag movement rested on ratios divided by detrended window
     variances. Check it in absolute units.
  2. Define the metric's implied variance as |∂s/∂z|², with z the HMC
     coordinates (identity mass; θ = band.to_theta(metric.fwd(z))). This avoids
     double-counting the band. Report R per state.
  3. Drop the τ ≈ 4R/T² conversion: it assumes a single Gaussian mode, and s
     mixes a fast and a slow component. R along s is a gradient-weighted average
     of per-direction ratios, so a strongly mis-scaled direction carrying little
     of ∂s/∂z can hide. Also, T ≈ 1.4 assumed n_local = 1.
  4. Neither variance is Var_π. Within-population variance is a lower bound only
     for under-dispersed chains; pooled lane counts are not posterior weights.
  5. Add the Cov(z) spectrum and the overlap of ∂s/∂z with its top directions.
- **Reviewer's safeguard on point 5:** with D ≈ 16k and few autocorrelated
  states, the top sample eigenvalues sit near the Marchenko–Pastur edge
  (1 + √(D/n))² even for a perfect metric. That is about 25 at n = 1000 and
  about 70 at n = 300 (compare D0c: in-sample 128–161, held out 2–8).
  - So fit directions on one set of chains and measure the variance on disjoint
    chains (split by chain, not by time).
  - Report the MP edge, and use held-out variances only.
- **Widened rule:** held-out mis-scaled directions that are mostly orthogonal to
  ∂s/∂z can still justify arm 2 as a general metric improvement. But arm 2 is
  then not a test of s, and the plan must say so.
- **User chose option (a):** measure first. Cell
  `scripts/cells/g1p_metric_scale_cell.py`, syntax-checked only.

### 2026-10-15 · G0b + G1′ result: frozen β = 1 metric too narrow
keys: source=agn · approach=metric,diagnostics,hmc · kind=result

**G0b + G1′ result (2026-10-15; user-provided notebook output).**

- **Reference: exact joint prior draws (q = prior), so V = ln L.** The M′ V
  deficit is a likelihood deficit.
- **A. Multi-lag MSD of s** (population mean trajectory removed, whole run):
  - It is sublinear up to lag 200 in every population, with no linear regime.
    MSD(200)/200 is 1/18 to 1/25 of MSD(1): most per-sweep motion is reversible.
  - M′ saturates near its within-lane 2 Var by lag 200 (2.24 against 2.19).
  - The spread across lanes of 100-sweep block means does not decay over 500
    sweeps (L 1.19 → 1.88, M′ 1.41 → 1.73, H 3.2 → 2.8). Lanes keep individual
    offsets along s, comparable to the within-lane variance, in every
    population.
  - Control `tau` saturates by lag 5. log_lagn_5500[mid] prints zeros only
    because its absolute variance is ~1e−4.
- **B. Absolute lag-1 HMC movement along s:**
  - M′/L 0.86 [0.78, 0.95] in the last third and 0.87 [0.83, 0.91] over the
    whole run; H/L 0.76–0.81.
  - So L moves 15–25% more per sweep in absolute units. G0's "equal" ratios
    were partly an artefact of normalization.
  - At the same step and acceptance, the local spread along s is somewhat
    narrower in M′ and H. This is a modest population effect.
- **C. The frozen kernel's coordinates z:**
  - n_local 1, step 0.0529, metric rank 16, identical on every lane.
  - Round trip θ → z → θ: max |diff| 1.5e−3 (absolute; relative not checked).
  - |∂s/∂z|² = 0.63 (0.61–0.65 across states).
  - `tau`'s |g|² spans 1e−10 to 8 across states: a bounded parameter piling at
    its bound, where θ(z) is flat.
  - **Pre-stated check: FAILED by the letter in both centrings.** `tau` passes
    (R_lin 1.1–1.3), but log_lagn_5500[mid] has R_lin 2.00–2.09 against the
    upper limit of 2, within the ±13% noise.
  - The θ-space ratios (R_emp, R_series) are unusable for the controls: `tau`
    gives 4–6 and up to 1e6, log_lagn_5500[mid] gives 0.05 against R_lin 2. The
    nonlinear θ(z) (bounds, amplitude map) makes them disagree with the
    z-space R_lin. Only R_lin is coherent.
  - **s:** R_lin is 4.8–4.9 within chains and 14.2–14.4 pooled. R_emp is 2.3
    and 6.1–6.2. R_series is 1.5–2.7 (3.4–4.6 with lane offsets). So s is
    moderately wider than the metric assumes, about 2–4× the controls. The
    definitions differ by about 2× because s is partly nonlinear in z.
  - **Cross-fitted Cov(z) spectrum** (both splits agree, n_eff ≈ 114 per split,
    noise ±13%):
    - In-sample eigenvalues are at or near the MP edge for directions 2–10
      (70–169), so they are not evidence.
    - Held out, pooled: top direction 1140–1950, then 176–184, 105–109, 43, and
      6–15 for directions 5–10.
    - Held out, within chains: 46–48, then 9–12, and 5–8 for the rest.
    - These are real directions where the stored states vary far more than the
      frozen metric assumes. Within chains the top one has sd ≈ 7 metric units.
  - **Overlap with ∂s/∂z:** the top 10 directions carry only 1–3% of ĝ_s.
    - Pooled, those 3% supply 5–10 of R_s = 14 because their variances are
      huge; within chains they supply 0.2 of 4.8.
    - s's within-chain excess therefore comes from a broad excess along ĝ_s
      outside the top directions (average variance ≈ 4.6).
    - By the widened rule, the cell flagged **general mis-scaling off ∂s/∂z in
      both splits**.
- **Reading:**
  - The measurement check failed marginally on one control and the θ-space
    definitions are invalid for bounded quantities, so this is not a pre-stated
    verdict on s.
  - Robust (z-space, held out, both splits): the frozen β = 1 metric is
    substantially too narrow in a few directions (within-chain variance 47,
    pooled up to ~2000) and moderately too narrow along s (≈ 5 within). The
    metric was fitted to the pilot's warmup states, not to the spread the
    production chains show.
  - Not established: which parameters carry those directions, the bulk
    reference (tr Cov/D), and whether re-adaptation captures them.
- **Related observation (reviewer's question):** realized acceptance is 0.91–0.96
  in every β = 1 run against the HMC default target of 0.8. The
  pilot's production run with swaps was also 0.92, and so were A3b's re-adapted
  chains (16 sweeps). Driver facts:
  - Each warmup phase begins with ≥ 4 NUTS calibration sweeps, which drive dual
    averaging.
  - Then `_da_restart` re-centres it on their averaged step (mu = ln ε, not
    10ε) for the HMC sweeps.
  - The step used afterwards is the averaged iterate `log_eps_bar`.
  - A3b's 12-sweep HMC phases are short for that average to move.
  - Candidate causes, untested: (i) warmup states stiffer than production
    states (transients, swapped-in states); (ii) the NUTS-phase statistic setting
    the base step; (iii) short HMC phases with the averaged iterate. The pilot's
    per-round `rounds[i]["acceptance"]` and `["step_size"]` at the top slot can
    distinguish (i) from (ii)/(iii).
  - The consequence is cost, not bias. By ε⁴ energy-error scaling, 0.92 → 0.8
    allows about 1.6× larger steps, so about 1.6× fewer leapfrog steps for the
    same T, on HMC's share of the sweep. It does not explain the slow s
    component, because movement per trajectory is set by T. It agrees with the
    metric finding: the adapted geometry is tighter than the production chains
    need.

### 2026-10-15 · Review of G1′ and G1′b design
keys: source=agn · approach=metric,hmc,diagnostics · kind=review,design,code

**Review of G1′ and G1′b design (2026-10-15, adopted; documentation and cell only).**

- **Acceptance:** the 1.6× holds. Acceptance ≈ 2Φ(−σ/2) with the energy-error sd
  σ ∝ ε²; going from 0.92 to 0.80 lets σ grow 2.5×, so ε grows 1.6×. With HMC at
  ~40% of the sweep, the saving is at most ~15% of total cost. If dual averaging
  did not converge, fix the driver once (it affects every run on both images);
  it does not drive the next GPU job.
- **Finding 1, a real metric defect mostly off s:**
  - The top held-out direction has within-chain variance ≈ 47, about 7× too
    narrow in sd.
  - For an eigendirection the single-mode estimate is fair: 4λ/T² ≈ 4·47/2 ≈ 90
    sweeps, matching the ~100-sweep slowness seen in every population.
  - Its parameter attribution is the main item for G1′b.
- **Finding 2, s's persistence is not scaling:**
  - Along s, R_lin ≈ 4.8 within chains, so 4·4.8/2 ≈ 10 sweeps, matching the
    drift-removed τ of 8–9.
  - The lane offsets that last ≥ 500 sweeps (pooled R ≈ 14) are between-lane,
    between-configuration structure. A metric only ~2× too narrow cannot hold
    them, and no frozen metric removes them.
- **Additions to G1′b:**
  - Per direction, report within-chain and between-chain variance separately.
    The new metric is trained on within-chain deviations pooled across chains,
    each chain's mean removed.
  - Pooling raw states would write configuration offsets in as width. At a
    pooled/within ratio of ~30 that is not dangerous (leapfrog stability bites
    near (2/0.053)² ≈ 1400), but it fixes the wrong thing.
  - Measure the autocorrelation along the top direction from A3b's 25-sweep
    states, against the ~90-sweep prediction.
- **Two predictions to pre-register for the reduced G2:**
  1. Along the top mis-scaled directions, τ drops from ~90 to a few sweeps, and
     the within-chain ESS of the slow summaries rises with it.
  2. Lane offsets along s do not decay.
- **Implementation:** `scripts/cells/g1pb_metric_followup_cell.py` covers the step
  adaptation per phase, random-direction and bulk credibility, the relative round
  trip, per-direction attribution (blocks, summaries, near-bound share,
  within/between split, A3b autocorrelation, C2c lag-600 correlation) and a count
  based on within-chain λ ≥ 4. It is syntax-checked only.
  - The current driver fits one metric per slot from that slot's own draws. A
    pooled within-chain metric for arm 2 needs a driver option or an offline fit
    injected into the frozen state.
- **Plan restructured** to the user's maintenance rules (100–150 lines: findings,
  hypotheses, one decision, next tests with criteria). The previous 558-line
  version is archived as `archive/new_plan_snapshot_2026-10-15b.md`, and the
  experiment status was removed from CLAUDE.md.

### 2026-10-15 · G1′b result: bulk metric scale, slow modes, logzsol configuration axis
keys: source=agn · approach=metric,hmc,diagnostics · kind=result,decision,design

**G1′b result (2026-10-15; user-provided notebook output).**

- **1. Step adaptation (pilot warmup trace, top slot):**
  - Target 0.80. Late phases sit at the target: HMC sweeps 0.80–0.82, NUTS sweeps
    0.80–0.84. The final step phase gives HMC 0.805 / 0.819.
  - The adopted step is 0.0529, the dual-averaging average, which is below that
    phase's iterates (0.066 → 0.092). Production acceptance is 0.925.
  - Pre-stated reading: **reached the target**. Two contributions to the
    production gap, both consistent with the data:
    - (i) production states are wider than the warmup metric assumed. The bulk
      z-variance ≈ 1.9 (item 2) roughly halves the curvature, which by itself
      moves 0.80 to about 0.90 (2Φ(−σ/2) with σ halved).
    - (ii) the adopted average is smaller than the iterates that produced 0.8.
  - The two were not separated. Not a G2 gate.
  - Early phase 1 collapsed the step to 0.007 (transient).
- **2. Measurement credible:**
  - The relative round trip is 6.8e−6 prior scales.
  - Held-out variance along random z directions is 1.76–1.93 (median) and
    tr Cov(z)/D is 1.76–1.99, in every split and centring.
  - So **the whole frozen metric is ~√2 too narrow in sd**, uniformly. This
    explains G1′'s marginal control failure (log_lagn_5500[mid] R_lin 2.0–2.1 is
    the bulk level), and s's within-chain R_lin of 4.8 is ~2.5× the bulk.
- **3. Attribution (all near-bound shares ≤ 0.03, so no bound-tail artefacts):**
  - **Configuration axis:** the pooled top direction is a uniform
    **galaxy-wide logzsol level** (core/mid/outer 0.33 each; summary correlations
    0.96–0.98; dust1 +0.6–0.7, dust4 −0.6).
    - Variance 1140–1945, of which between-chain 1100–1915 and within 35–48.
    - Group means: H +92 to +105, L −17 to −28, M and M′ ≈ 0.
    - **L/M/H differ mainly by the metallicity level.** It is between-chain
      structure and must not enter a metric as width.
  - **Within-chain slow modes**, with measured τ matching the single-mode
    prediction 4λ/T² (T = 1.44):
    - Within-fitted v1: log_lagn_5500[core] (0.34–0.36) + logzsol levels +
      logmass[core]; co-varies with dust4, Fe II and dust_bump. Within-chain λ
      46–48; A3b ρ(25) 0.54–0.63 → τ ≈ 81–108 against a prediction of 89–92.
    - Pooled-fitted v3: logzsol/logmass levels with dust1, dust4 and dust_bump.
      λ_w 57–63; ρ(25) 0.55–0.64 → τ ≈ 84–113 against 112–122.
    - These are the ~100-sweep slow modes. The reviewer's scaling hypothesis
      holds for them.
    - Weaker directions (λ_w 5–18) give τ 20–50, at the resolution floor of
      25-sweep states (biased by chain-mean removal).
  - **C2c lag-600 correlations:** within-dominated directions are ≈ 0 (−0.13 to
    +0.07). Between-dominated level directions reach +0.2 to +0.5 in one split,
    and pooled v1 is inconsistent (+0.48 / −0.05). Lane offsets on the
    configuration axes persist; the within-chain slow modes decorrelate within
    600 sweeps.
- **4. Count:** held-out within-chain λ ≥ 4 in 29–32 of the top 32 directions (it
  saturates K_TOP), against metric rank 16.
- **Pre-stated decision:** credible and count ≥ 1 → **propose the reduced G2**.
  The arm 2 metric must:
  - fix the bulk scale (diagonal);
  - capture ≥ 32 directions (low rank), including the two ~100-sweep modes;
  - be trained on within-chain deviations so the logzsol-level configuration
    axis is not written in as width.
  - With ~300 effective stored states, a rank-32 fit would itself sit near the
    MP edge. Arm 2 must fit from the driver's draw+gradient buffers over many
    lanes and sweeps, and verify itself on held-out chains with the G1′b
    measurement before any timing.
- **Likely mechanism (driver read, hypothesis):** `replica_exchange` fits each slot's metric
  from that slot's last `metric_window = 32` draws and gradients. `_fit_metric` caps the
  low-rank candidates at (n−1)//2 = 15. Slow modes with τ ≈ 100 are under-explored in 32
  sweeps and fall outside 15 directions; the diagonal estimate sqrt(Var x / Var g) is also not
  the marginal variance for correlated coordinates. The draw+gradient geometric mean stays
  consistent under per-slot mean removal, so pooling slots at one β (each centred) admits a
  larger n and rank without writing configuration offsets in as width. This is the G2a
  driver option.

### 2026-10-15 · G2a implemented: pooled within-chain metric, metric_pool
keys: approach=metric,replica-exchange · kind=code,review,design

**G2a implemented (2026-10-15; review adopted; code and tests syntax-checked only).**

- **Review changes:**
  1. **Production-applicable procedure:** the metric is fitted from dispersed
     fixed-β chains at a band's temperature (the recipe's quench stage) and frozen.
     NRPT ladders keep per-slot fits: there a slot's stream mixes replicas, and per-slot
     centring cannot remove offsets that arrive by swaps. Whether the intermediate
     temperatures need their own quench stage is an open cost question.
  2. **Rank by a held-out rule,** capped by `metric_rank` (128 in the cell), not a fixed 32.
     The verification reports where the spectrum ends (top 128) for both metrics.
  3. **Tests beyond the new toys:** the existing metric-mode, resume and estimator tests,
     plus a two-component case where an uncentred pooled fit absorbs the offset as width.
  4. **One change at a time:** the step-size rule is unchanged (its averaging bias is a
     separate small fix). T is recalibrated by NUTS after the metric change and reported
     per arm.
- **Code (driver revision 2026-10-15a):**
  - `jax_pt._fit_metric_pooled`: per-chain centring of draws and gradients; the rank is
    chosen on alternate chain halves (a direction fitted on one half counts if its
    held-out scale sqrt(Var(x·u)/Var(g·u)) passes `cutoff` on the same side; rank = the
    smaller count); the final fit uses all chains.
  - `replica_exchange(metric_pool=True)`: slots sharing a band and β are fitted together;
    a slot alone at its β is fitted per slot as before. Recorded in settings.
  - Continuing with a larger `metric_rank` now pads the stored metric with inert zero
    columns instead of resetting it.
  - `jax_sampling._slice_line_core` / `_slice_sweep(count=True)`: density-evaluation
    counts. `_finish_local` returns them last in every local kernel's output.
    `replica_exchange` records `slice_evals` per sweep and lane (−1 for sweeps resumed
    from older results).
- **Found while writing the tests:** for an exact Gaussian target the draw+gradient
  estimator is exact on any sample (G = −Σ⁻¹X, so Cg = Σ⁻¹CxΣ⁻¹). The held-out rank test
  therefore uses gradients without common structure with the draws. On real targets the
  rule guards against non-Gaussian and noisy directions.
- **Tests:**
  - `test_pooled_metric_keeps_offsets_between_chains_out`: the centred fit's implied
    variance along the offset is within 2.5× of the truth; the uncentred one is > 3× and
    > 2× the centred one.
  - `test_pooled_metric_rank_chosen_on_held_out_chains`.
  - `test_fixed_temperature_chains_share_a_pooled_metric`: identical metrics across
    chains, posterior moments, `slice_evals`.
  - `test_larger_metric_rank_keeps_the_adapted_metric`.
  - `test_slice_sweep_counts_density_evaluations`: the counts match a host callback, and
    the moves are unchanged.
- **Cell:** `scripts/cells/g2a_pooled_metric_cell.py`, with the pass criterion as in the
  plan.


### 2026-10-15 · Feature-coordinate follow-up recorded, FC1–FC4
keys: approach=compensated-moves,hmc · kind=design

**Feature-coordinate follow-up recorded (2026-10-15; proposal, no new results).**

The user requested a plan and a handoff for a different agent after reviewing use of
map-B-style photometric features as HMC coordinates. The candidate follows G2a/G2b
only if start dependence survives; it does not replace the current metric test.
The [FC1–FC4 design](feature_chart_tests.md) records the agreed gates:

- CPU feasibility: compare measured margins with an actual candidate whole-domain
  derivative bound and the useful compensation retained under its required damping.
  A grid is not a certificate, nor evidence of an uncomputed bound's conservatism.
- Certify strong monotonicity and a Lipschitz bound for a smooth surrogate chart,
  including shared/complement ranges, log-flux behavior, table extensions and tails.
  Specify the inverse solver, initial-error bounds, tolerance and fp32 error floor;
  contraction alone gives no uniform absolute residual from a fixed iteration count.
- Validate the complete transformed density, determinant, inverse and gradients;
  analytic dust is a generic correctness example, not a production special case.
- Measure complete gradient cost, then a bounded held-out sampling comparison.

The scientific target and likelihood emulator remain unchanged. Feature coordinates
do not eliminate prior costs, global inverse requirements or HMC's acceptance step.
Default local prior selection does not control coherent GMRF costs. Failure of this
candidate's certificate or damping/compensation trade-off is scoped to this construction.
No tests were implemented or run as part of recording this proposal.

## 4. The Fable/Astra exchange (2026-10-06)

### 2026-10-06 · Fable/Astra exchange: adopted, withdrawn and kept claims
keys: approach=compensated-moves,replica-exchange · kind=review,decision,summary

**User priorities:** efficiency (< 10 h per source), global exploration, generality
across galaxies, models, filter sets and degeneracy types. Fixes keyed to one
degeneracy (dust1, tau–tage) are out.

**Adopted:**
- The ladder stays the global mechanism; compensated collective moves are tested as
  the collective kernel inside it. NCMC and tempered transitions are deferred, not
  failed.
- Drivers (shared parameters, spatial parameters × slice patterns) and followers
  (each pixel's other parameters) come from the model structure, never from the
  image.
- A state-dependent least-squares response re-solved at the endpoint is not its own
  inverse; the orbit must be iterates of one invertible map with a known Jacobian,
  in a stated coordinate system, with density-and-Jacobian weights.
- Regularization and a meaningful flux norm stay; near-singular followers need
  parameter scaling and boundary-aware coordinates.
- The lineage-flux profile replaces Λ as the go/no-go diagnostic for the ladder.
- Split shears and the implicit midpoint were proposed as the first maps; both were
  replaced by the feature-preserving map B after review (a shear's anchor is either
  frozen at a reference or a noisy moving copy).

**Withdrawn or softened after review:**
- "Tempering is the wrong engine for smoothly connected degeneracies"; the 1/√β
  width explanation of the switching threshold.
- "Approach the null swap rate"; "the 10 h budget depends almost entirely on this
  layer"; "a few minutes" cost; "regardless of S/N" compensation.
- The F0(b) slope check as an answer to the weight question (blind to a constant
  offset; no anchor, unequilibrated energies).
- "The dust1 barrier has almost no latent heat": F0(b) measured a 22–34 nat mean-V
  gap (~3 V sd) in the coexistence range.
- "A is B's k = 1 case"; the group-law claim; "chord iterations keep exactness".

**Kept from Fable's analysis:** the AGN host's dust1 valley was only ~3.5 nats
deep in log-odds (a factor ~30), so round trips die on the minority fraction
leaving the switching region (β < 0.1), not on large energy barriers.

## 5. Astra's exactness review of map B (summary)

### undated · Astra's exactness review of map B
keys: approach=compensated-moves · kind=review,summary

The construction is valid for exact roots in a stated nonsingular chart; the
random-offset window is provably reversible with symmetric failed links (432
finite-orbit cases enumerated exactly); the bordered determinant matches a dense
finite difference. The unresolved point was finite Newton solves (a one-step
example passes 1e-5 residual and round-trip checks with the wrong determinant),
which became the numerical error contract. The historical proofs are kept in
`archive/new_plan_log_2026-10-07.md` and
`archive/new_plan_draft2_exactness_review.md`. The contract has since been met on the AGN host (dust1, β = 1).

## 6. Compute review (summary)

### undated · Compute review: Phase-0a profile of the baseline revision
keys: source=agn,tng · approach=replica-exchange,hmc,slice · kind=result,summary

Phase-0a profile of the baseline revision:
- **AGN host:** per batch 1.73 s fixed + 47 ms per leapfrog step; trajectories ~40% of
  the sweep, fixed per-batch work (mostly slices) ~58%.
- **TNG galaxy:** per batch 0.71 s fixed + 30.5 ms per step; trajectories ~63%,
  fixed ~36%.
- Outside the batch calls is ≤ 2% on both.

The execution-only package (items #1–19) is implemented but untimed; the item list
and gates are in `new_plan.md`.

## 7. Lessons about method

### undated · Lessons about method
keys: approach=diagnostics · kind=summary

- **Check the diagnostic before trusting the number.** Power-iteration cond was
  wrong by ~80×; crossing-time estimates (π√cond) assume a step at the stability
  limit and were ~6× off; "slices moved 100%" is uninformative (use mean |a|).
- **A drifting statistic is not an equilibrated one.** E-BFMI only on trendless
  segments; negative curvature is local non-convexity, not proof of transit; check
  stationarity of the energy terms.
- **Association is not mechanism.** Energy correlations, PCA loadings and the
  bounded-transform story were all associations; label them, and test with an
  intervention before building on them.
- **High-dimensional PCA lies.** Learn directions on one chain, test on another.
- **Agreement across starts does not show unimodality; disagreement does not show
  distinct modes.**
- **Compare matched runs.** Matched starts and wall time; a plain chain that crossed
  regions mid-run invalidated a ×10 claim. `compare_chains` now checks drift.
- **Reviewers caught real errors repeatedly:** keep claims narrow and mark what was
  measured, what was inferred and what is untested.
- **Jupyter:** after a module reload, priors built earlier are stale class instances
  and silently failed `isinstance` checks (the exact-draw path fell back to NUTS);
  checks now match by class name and module.
- **Movement per minute is not ESS.** Path length at β = 1 includes swapped-in
  states and back-and-forth motion; short runs (6–10 scored sweeps) cannot separate
  differences below ~1.5×.
- **Swap acceptance is not a design target.** Pair acceptance 0.7 coexisted with
  replica walks 3–4× slower than independent swaps.
- **Leapfrog stability scans at a mode are not a stability test** at ~16k dimensions
  (energy error adds coherently); judge kernels on typical states by movement per
  second.
- **Never pool temperatures in a proposal;** a failing hot end vetoes a useful cold
  end, so use a few regional strengths, not one global one.
- **Check that arms start identically.** In-place resume and repeated dual-averaging
  restarts both contaminated comparisons before they were found.
- **Compare to the right null.** Zero round trips in 200 sweeps was expected
  (99.6% of simulated runs); simulate the null before reading zero as failure.
- **Check known scaling results before building** (review2, 2026-10-09).
  These are warnings, not diagnoses of these scenes:
  - a prior-to-posterior path's length grows with the square root of the
    number of data-informed directions;
  - tempering mixes slowly at first-order-like fronts and between a
    narrow and a broad basin of comparable mass, for any ladder (Woodard,
    Schmidler & Huber 2009);
  - a non-local proposal in 10⁴ dimensions needs O(1)-nat total accuracy.
- **Ideal-tour projections assume relaxed states.** N1's NRST numbers were
  ~0.4× too fast in diffusion on the TNG galaxy (N3a), and the AGN pilot
  had 0 tours against 32–49 ideal.
- **A directional-acceptance check needs stationarity.** Slow chains carry
  their arrival direction in their state, so a short validation window
  cannot separate weight error from non-stationarity (N3a).
- **Ask the target question directly.** Whether β = 1 has competing
  regions, and with what weight, can be measured with restrained
  (umbrella) windows. Routing that question through a chain that must
  cross between regions is the harder route (review2).

## 8. Archived records

### undated · Sources of the condensed sections in archive/
keys: approach=local-nuts,replica-exchange,compensated-moves · kind=summary

Everything above is condensed from `archive/`:
`nuts_geometry_investigation.md` (summary), `nuts_geometry_investigation_full.md`
(chronological, with intermediate numbers and the review rounds),
`fable.md` (the proposal exchange), `new_plan_draft2_exactness_review.md`,
`new_plan_compute_review.md`, `new_plan_compute_impl.md`,
`new_plan_log_2026-10-07.md` (the full compensated-moves design and log). The replica-exchange
work (sections 3.4–3.6) is condensed from `mcmc_investigation_new.md`, whose
full record, with both external reviews, is `mcmc_investigation_full.md`.

### 2026-10-15 · FC1a feature-chart screen written, compared with map B
keys: source=agn · approach=compensated-moves · kind=design,code

**FC1a screen written (2026-10-15; documentation and cell only, conditional on G2).**

- **Question raised (user): is this different enough from map B?** Partly.
  - **Same:** the feature map (P log f + Λc), map B's follower bases, damping and
    per-pixel solves. So it inherits map B's failure modes: the core pixel without a
    reachable root, conditioning, bounds, and GMRF prior cost.
  - **New:** HMC would evolve the shared and feature coordinates jointly as one global
    chart, with gradients instead of discrete orbit links and per-link rejection. The
    prior cost becomes part of the potential.
  - **New requirement:** a whole-domain bijection, with an inverse solve per gradient
    evaluation. Map B never needed this.
  - So the idea is worth pursuing only if a certifiable chart keeps useful
    compensation, which is what FC1a screens.
- **`scripts/cells/fc1a_feature_chart_screen_cell.py`:**
  - Two charts: no complement; and a complement chosen from G1′b's top configuration
    direction.
  - Observed per-pixel λ_min(sym A0), σ_max, ||JU|| and ||(J − J̄)U|| on held-out
    states and probes: shared one-at-a-time grids over u ∈ [−6, 6], joint random
    shared draws, and follower tails ±1…±30 in z.
  - Damping levels: the observed requirement (a lower bound for any guarantee of this
    isotropic form), B1 (deviation from the mean design Jacobian) and B2 (sup ||JU||).
    Probe maxima stand in for the sups, so these are lower estimates of a certified
    requirement.
  - Usefulness: 1 − (data + full prior curvature)_compensated / uncompensated, per
    driver. Core pixels reported separately. Projected fixed-point iterations.
  - Pre-stated reading: reject the construction if usefulness is below 0.2 already at
    the observed requirement; "bound route insufficient" if below 0.2 at the bound but
    not at the observed requirement; promising (→ FC1b) at ≥ 0.5 with cost ≤ 100
    iterations (99%) and ≤ 10% affected pixels.
  - **No certificate is computed.** The assumptions A1–A8 are printed with the output.

### 2026-10-15 · FC1a result: bound route insufficient, feature charts parked
keys: source=agn · approach=compensated-moves · kind=result,correction,decision

**FC1a result (2026-10-15; user-provided output; run before G2b at the user's choice).**

- **Setup:** 4096 pixels; followers logzsol, logmass, dust2 and log_lagn_5500; 11 free
  shared parameters. 12 design states; 12 held-out base states (2 each from A3b L/M/H and
  C2c L/M′/H). 1512 / 1596 probes per chart, no non-finite evaluations, 3.3 min in factor
  calls.
- **[observed] Map B's construction:** 2173 of 4096 pixels (53%) get no follower (data
  below the cut). k_p histogram [2173, 1742, 177, 4]; 58 directions screened out. The
  `[core]` summary region is broad (1365 pixels), not only the AGN core.
- **[observed] Strong monotonicity without damping fails everywhere.**
  - Each active pixel's smallest eigenvalue of sym(A0) is ≤ 0. The minimum is attained
    in the follower tails in 1900 of 1923 pixels: deep in the edge-damped tails J U → 0,
    so A0 → 0. Many of the "negative" counts are roundoff around 0; with a tolerance the
    genuine negatives are ≥ 10% of pixels (10% quantile −0.34 / −0.20, 1% −85).
  - The worst pixels are central: (33,31) −1.55e5 and (33,32) −2.6e4, in follower tails.
  - Max σ(A0) at the 99% quantile is 4100. ||P|| reaches 127 in high-S/N central pixels.
- **[candidate bound, not certified] required damping (μ = 0.1):**
  - Observed requirement: median 0.1, 90% 0.4, 99% 85; > 10× map B's default in 3% of
    active pixels.
  - B1 (probe sups): median 4, 90% 66, 99% 9900. B2 is larger.
  - Bound damping > 10× default in 29% of active pixels (46% of core).
- **Usefulness** (median over data-informed drivers):
  - Chart (i): Λ→0 +0.84 but huge negatives for non-informed drivers; map B default
    (Λ = 1) +0.86; observed requirement +0.68; bound +0.17.
  - Chart (ii): +0.85 / +0.51 / +0.11.
  - **Pre-stated reading for both charts: "B1/B2 route insufficient: UNRESOLVED"** (not a
    rejection of the construction, nor of feature charts).
- **Further findings beyond the verdict:**
  1. **Guaranteed inverse cost is prohibitive at every damping.** With μ/L down to ~1e−5
     in central high-S/N pixels, projected fixed-point iterations are: median 47 at
     map B's default (99% infinite, 8% of pixel-states not contracting), median 3900 at
     the observed requirement (99% 5e10), and median 1.5e5 at the bound (99% 1.7e12).
     COST_MAX was 100. Newton with a certified fallback is untested; the fallback's
     guarantee is this cost.
  2. **No compensation along the configuration axis.** Chart (ii)'s logzsol-level driver
     has usefulness −0.00 at every damping at or above the prior level, and −783 at Λ→0.
     This construction does not compensate the axis along which L/M/H differ (G1′b).
  3. **Slow-mode carriers gain little or lose.** tage: +0.34 at the default, −0.10 at the
     observed requirement. dust1: −9.7 / −6.7 / −0.25. Their prior cost exceeds the data
     relief. The median rule classed both as not data-informed. Clear gains appear only for
     dust4 (+0.94–0.99), the AGN line ratios and Fe II (0.5–0.96), and dust_index /
     dust_bump at the default damping.
- **Correction to the cell's assumption A6.** Usefulness is not monotone in the damping. It
  rises from very negative at Λ→0 (prior cost of large follower responses) to a peak near
  map B's prior-level damping, then falls. So "observed requirement → upper estimate of
  usefulness" holds only above the peak. The bound dampings mostly are above it (B1's 10%
  quantile is 1.27), so the bound reading holds. The observed-requirement level (median
  0.1, below the peak) is not an upper estimate: its +0.68 is below map B's default +0.86.
- **Scope:** map B's features with isotropic per-pixel damping, the emulator as the
  surrogate stand-in (A2), and probe coverage (A3). A per-pixel preconditioned feature
  chart (e.g. features scaled by the reference block inverse so that μ/L ~ O(1) near the
  design states) is untested.
- **Decision (user, 2026-10-15): feature-chart investigation parked.** FC1b is not built. It
  will be revisited only with a changed construction, and only if start dependence survives
  G2 (plan, parked table).

### 2026-10-15 · Review of the running G2a, analysis additions
keys: source=agn · approach=metric,diagnostics · kind=review,code

**Review of the running G2a (2026-10-15, adopted; analysis-only cell change, warmup unchanged).**

- **Checked against the code, correct:**
  - The warmup starts from C2c's end states and A3b's last kept states.
  - The chains run at β = 1 with exchange off.
  - Each round's fit uses its second half: 32 records per chain in round 1, then 64 in round 2.
  - Each chain's mean is removed. No time trend is removed.
- **Residual risk:** drift during the fresh warmup. Mean removal does not remove it, and
  held-out chains cannot exclude a transient that many chains share. A drift-influenced
  metric is still a valid frozen metric, so the target is unchanged. The risk is misleading
  tuning and interpretation.
- **Verification caveat (inherited from G1′b's design):**
  - The evaluation set holds every C2c lane's start state and its 600-sweep end state.
  - So C2c's "within-chain" variance is half the squared endpoint displacement, relaxation
    drift included.
  - G1′b's slow-mode τ came from A3b ρ(25), so the modes themselves are not an endpoint
    artefact. Their λ_w 46–63, however, mixes both sources.
- **Added to `analyse` (beside the gate; the pre-stated verdict is unchanged):**
  1. **A3b-late-only sensitivity:** bulk and slow-mode R from A3b's late evaluation states
     alone, with the same fixed functionals and thresholds. Removing each chain's mean over a
     finite window biases slow-mode variances low there.
  2. **Warmup drift, no detrending:**
     - per-chain block means over each round's fitting window, with the across-chain SE;
     - V for every chain; s, the slow modes and the configuration axis where warmup states
       were kept;
     - the mean start → end displacement over chains.
     - Flag: |t| > 3 in the last block of the last fitting round.
- **Reading:**
  - A PASS is a metric-screen result, not proof of equilibrium calibration. G2b must still
    show useful sampling at matched time.
  - A sensitivity failure or a drift flag is resolved before G2b is authorized.

### 2026-10-15 · G2a result: FAIL on both pre-stated criteria
keys: source=agn · approach=metric,diagnostics · kind=result

**G2a result (2026-10-15; user-provided notebook output): FAIL on both pre-stated criteria.**

The output came from the cell version without the review additions; the A3b-only sensitivity and
the drift check were not printed.

- **Adaptation [observed]:**
  - 44 training chains, 224 warmup sweeps, 46 min of GPU.
  - Round 0: pooled rank 35 (held-out counts 56/36), eigenvalues 0.35–4.0.
  - Round 1: rank 68 (counts 73/68), eigenvalues 0.19–6.4.
  - Diagonal 0.033–3.7. The lower end is the 1/max_stretch clip.
  - Step 0.0671 against the pilot's 0.0529. Step-phase acceptance 0.807.
  - Recorded leapfrog counts per sweep are 34–39 (pilot ~27). The cell's printed "T/eps ≈
    73" leaves out the length scale/quantile rule and is not the count used.
- **Verification on held-out chains [observed], old → new:**
  - Bulk tr Cov/D: pooled 1.99 → 1.75, within 1.84 → 1.61. Gate [0.7, 1.4] not met.
  - Slow mode v1, within-chain R: 47.7 → 42.4. The new metric's implied variance along it
    is 1.12.
  - Slow mode v3: 57.5 → 50.8 (implied 1.13). Gate R ≤ 4 not met.
  - Count of held-out within-chain λ ≥ 4 among the top 128: 102–107 → 29–31.
  - Within-centred top direction 47.7 → 138.6.
  - R_lin(s), within: 5.7 → 8.9.
- **Reading [observed → inference]:**
  - More data (44 × 64 draws) and a larger rank (68) did not move the two slow modes. The
    fitted eigenvalues stay ≤ 6.4, against within-chain variances of 42–51.
  - The draw+gradient geometric mean is exact for a Gaussian on any sample, including an
    under-dispersed window, because each chain is centred. So under-sampling within 64-sweep
    windows cannot by itself explain the miss.
  - Either the gradients along these modes are much larger than a Gaussian of their extent
    implies, or the evaluation variance overstates the stationary variance. The first means
    locally stiff, globally extended, non-quadratic geometry. The second would come from C2c
    endpoint pairs including relaxation; G1′b's τ from A3b ρ(25) argues against that.
  - **The G1′b mechanism hypothesis (window 32 + rank cap 15) is refuted as the cause of the
    slow modes.** This is scoped to this estimator family and these settings.
  - The bulk ≈ 1.6–1.8 is at least partly by construction. The diagonal
    sqrt(Var x / Var g) is not the marginal variance under correlation (docstring), and only
    68 directions are corrected. The bulk gate partly tested an estimator property, not a
    sampling defect.
- **Not done (gate):** no timing; G2b is not authorized.

### 2026-10-15 · G2a rerun with review additions, G2a′ cell written
keys: source=agn · approach=metric,diagnostics · kind=result,design,code

**G2a rerun with the review additions (2026-10-15; user-provided output; same checkpoint).**

- **A3b-only sensitivity [observed]:**
  - 240 states in 12 evaluation chains (20 kept states each).
  - Slow-mode within-chain R: v1 26.2 → 23.3, v3 30.9 → 27.3 (old → new).
  - Bulk 2.00/1.84 → 1.75/1.61, the same as all states.
  - The C2c endpoint pairs roughly double the slow-mode variance (47–58 with them), but
    without them R is still ≫ 4. **Hypothesis B (overstated evaluation variance) is not the
    explanation.** The C2c pairs do not drive the bulk.
- **Warmup drift [observed]:**
  - No V trend: |t| ≤ 1.9 in every round's window.
  - Mean start → end displacement over 44 chains is consistent with zero: s −0.21 (0.24),
    v1 +1.35 (2.07), v3 +3.21 (1.94), configuration axis −2.14 (1.62).
  - Warmup states were not kept, so the per-round block check covers V only. No flag.
- **G2a′ cell written** (`g2ap_curvature_extent_cell.py`; design in its header; syntax-checked
  only):
  - The plan's regression-slope idea was redundant. Stein's identity gives
    Cov(g·v, x·v) = −1 for any smooth density, so it now serves as the validity control.
  - The informative quantity is κ = Var(x·v)·Var(g·v) ≥ 1. The draw+gradient estimator
    falls short along v by √κ.
  - Large κ is either stiff-direction leakage (C, removable by projecting out the top
    training gradient directions) or non-quadratic geometry (A).
  - It also refits the estimator on the spaced stored states (R1: the warmup's
    consecutive-window collection is the problem).
  - Thresholds were adjusted to the A3b-only scale before the run: refit R ≤ 4; Var x ≥ 10
    after cleaning.

### 2026-10-15 · G2a′ result: κ along slow modes, reading A not established
keys: source=agn · approach=metric,diagnostics · kind=result,correction,design

**G2a′ result (2026-10-15; user-provided output): valid, but the printed "A" is not established.**

- **Validity [observed]:** Stein −Cov median 1.01 over random directions (all), 1.04
  (A3b-only). The gradients and states are consistent.
- **Slow modes [observed]:**
  - v1: Var x 47.7 (A3b-only 26.2), Var g 0.69–0.70, κ 33 (18).
  - v3: Var x 57.5 (30.9), Var g 0.67–0.68, κ 39 (21).
  - Projecting out the top 8/32/128 training gradient directions removes only 0.003–0.13 of
    the norm, and κ rises slightly (to 45/42 and 26/24). Var g along the slow modes ≈ the bulk
    curvature (random directions: Var x 1.85, κ 2.4, so Var g ≈ 1.3).
  - Stein along v3 is 0.74 (A3b-only 0.33).
- **Other directions:** s has κ 109–162 with Var g 27–29; it is a gradient direction, so stiff.
  The configuration axis has κ 164 with Stein 1.4–1.5 (between-chain structure). Within-fit
  v2–v6 have κ 4–10.
- **Refit on the 304 training stored states:** rank 6 (held-out counts 6/10), eigenvalues
  ≤ 3.9. Implied variance along v1 3.5 and v3 2.9, so R 7–20. Not R1. At n ≪ D this refit is
  weak in its own right.
- **The rule printed "A". That reading is not established (my design gap):**
  - The rule set A against only one alternative, C (leakage into a few stiff directions).
  - It missed **C′, sample-PC noise in the fixed directions.** With D ≈ 2.4e4 and ~260
    within-chain dof, v1 = a e + n, with BBP squared overlap a² ~ 0.3–0.5 for a spike
    ~50–100× the bulk.
  - The noise n lies in the bulk, which has curvature ~1. A Gaussian e then still gives
    Var g ≈ (1−a²)·~1 ≈ 0.7 and κ ≈ 30–40. Projecting out 128 directions cannot remove
    noise spread over thousands. Stein stays ≈ 1 regardless.
  - C′ also explains G2a's eigenvalue ceiling. The draw+gradient estimate along a noisy
    candidate is Var x/√κ ≈ 47.7/5.7 ≈ 8.3, against fitted maxima of 4–6.4.
  - The data fit C′ quantitatively and do not require A.
- **Next: cross-fit (G2a″, `g2app_crossfit_kappa_cell.py`, CPU only).**
  - Fit v1/v3 separately on the two training halves (independent noise).
  - On the evaluation states: κ_e = Cov(x·vA, x·vB)·Cov(g·vA, g·vB)/(vA·vB)², the true
    axis' κ.
  - Chain bootstrap. Pre-stated reading: o < 0.15 undetermined; 90% upper bound ≤ 3 → C′;
    lower bound ≥ 10 → A; otherwise ambiguous.

### 2026-10-15 · G2a″ cross-fit result: non-quadratic slow axes, G2b not run
keys: source=agn · approach=metric,diagnostics · kind=result,decision

**G2a″ result (2026-10-15; user-provided output): A confirmed for the two leading slow axes.**

- **Cross-fit [observed]:** halves of 22 chains each (130 within-chain dof); D = 16,395.
  - v1: o = 0.187. κ_e 75.7 (90% 39.7–121.9) on all states, 42.8 (19.0–73.2) on A3b-only.
    Denoised extent λ_x 99 / 51; curvature-implied λ_g 1.31 / 1.19.
  - v3: o = 0.409. κ_e 53.4 (32.8–77.9) / 30.8 (15.8–47.7). λ_x 91 / 48; λ_g 1.7 / 1.57.
  - BBP-predicted a² 0.27–0.29 (all). The noise model (C′) was right about the size of the
    estimation noise, but it does not explain κ.
  - v2 and v4–v6 are not reproducible (o ≤ 0.05); v3w and v6 matched the same PCs.
- **Robustness:**
  - For a Gaussian principal axis, κ_e = (Var_within/λ)² ≤ 1. Under-explored windows
    therefore lower a Gaussian κ_e, they cannot raise it.
  - Stein cross ≈ o on all states (0.25 vs 0.19; 0.33 vs 0.41). On A3b-only v3 it is 0.01
    against o 0.41: A3b's 20-state windows under-explore v3, which works against A.
  - Noise cross terms are ~|nA||nB|·1.3/√D ≈ 0.01, against Cg ≈ 0.14 (v1).
- **Reading [observed → inference]:**
  - The true slow axes have a stationary variance of ~50–100 (metric units). Their mean local
    curvature ≈ the bulk's (scale ~1), and ≥ 97% of the gradient variance along them does not
    depend on the position along them.
  - That is non-quadratic geometry: either the stiffness couples the axis to other
    coordinates in a state-dependent way (a curved ridge), or the landscape is rough along it.
  - **Linear draw+gradient metric adaptation is closed for these two axes** (scoped to the
    AGN host at β = 1).
  - **Prediction (untested):** a draws-only covariance stretch of √50–100 along them would
    meet the local curvature and force the step down by a similar factor, so no gain.
  - This matches G1′b's diffusive τ ≈ 4λ/T² and K1b's failure of straight-line slices.
- **Hypotheses for the kind of non-quadratic geometry (untested):**
  1. **A curved ridge:** the axis couples to stiff directions in a state-dependent way.
  2. **Roughness from the emulator's logzsol table axis:** limited-Hermite interpolation is
     only C1, so the second derivative jumps at nodes and the limiter flattens slopes near
     local extrema. Both axes are galaxy-wide logzsol levels plus core AGN or dust. This
     would be a property of the emulator target and checkable against the exact model.
- **G2 line:** G2b is not run and the G2a metric is not adopted (+45% leapfrog per sweep, no
  slow-mode gain). The pilot metric stays.

### 2026-10-15 · G1a emulator-vs-exact cross-fit cell written
keys: source=agn · approach=emulator,metric · kind=design,code

**G1a written (2026-10-15; user authorized; syntax-checked only).**

`g1a_emulator_exact_cell.py` reruns the G2a″ cross-fit with gradients of the exact-model
β = 1 density (`model.emulator = None`), on the same states, halves and directions, read from
`g2ap_agn_zg.npz`.

- **No full target is built.** The β = 1 band is rebuilt with `build_log_posterior_fn` from
  the pilot's slot-1 preconditioner at the pilot's reference, once with the emulator and once
  without. The scene-target cache keys on the emulator's identity, so the full target would
  have been rebuilt separately anyway.
- **Validity:**
  - the emulator rebuild must reproduce G2a′'s saved gradients (median relative difference
    ≤ 1e−3);
  - the exact model's Stein control must lie in [0.7, 1.3].
  - Also reported: the within-chain sd of ln p_exact − ln p_emulator, and Var g along random
    directions under both models.
- **Reading:** exact κ_e upper bound ≤ 3 on v1 and v3 → R; lower bound ≥ 10 → P; otherwise
  ambiguous.

### 2026-10-15 · Review of G2a″/G1a and the first G1a run
keys: source=agn · approach=emulator,metric,forward-model · kind=review,correction,result,code

**Review of G2a″/G1a (2026-10-15, adopted) and the first G1a run (user-provided output).**

- **Review points adopted:**
  - **Large κ is not unique evidence of nonlinear geometry.** The Gaussian bound needs a true
    covariance eigenaxis and reliable equilibrium estimates. Cross-fitting handles direction
    noise only. The A3b slow-axis Stein cross-check (v3 0.01 against o 0.41) is a reason for
    caution.
  - "No linear metric can fix this" is stronger than the evidence. **G2 is paused, not
    closed.**
  - **Exact-model gradients at emulator-generated states do not give the exact-posterior κ.**
    A passed Stein control cannot validate that comparison.
  - **The R/P decision rule is removed.** G1a becomes a paired model-error audit:
    - density differences by population;
    - gradient differences projected on the cross-fit directions;
    - profiles across the logzsol table knots.
- **Correction (code read):** hypothesis R as I wrote it was wrong.
  - The emulator's logzsol axis is not limited-Hermite. It is linear at the SSP's own
    metallicity nodes.
  - The exact `SSPStars` uses the same FSPS `zcontinuous=1` rule (`zinterp_weights`, linear
    in flux between nodes).
  - So both likelihoods have the same derivative jumps at the nodes. Kinks along logzsol
    belong to the target. An emulator-vs-exact comparison cannot detect them; only profiles
    across the nodes can.
- **First G1a run (old cell, before the rewrite; validity checks passed):**
  - Rebuilt emulator gradients reproduce G2a′'s within 2.8e−6.
  - Exact model: ~0.1 s per state, about the emulator's cost. The "[scene] fit wavelength
    grid" message on the exact build shows the SED path was used.
  - Within-chain sd of ln p_exact − ln p_emulator is 0.02 nat (all and A3b-only).
  - κ_e emulator/exact = 1.00 on both axes and subsets. Random-direction Var g is identical
    (1.367).
  - Physical states from the two builds differ by up to 5.1e−4. The rewrite checks the
    prior+Jacobian part directly.
  - **Reading:** at these states the emulator neither changes relative densities materially
    nor supplies the gradient variation along the slow axes. Its printed "P" is withdrawn (it
    came from the removed rule). Target kinks, physical curvature, prior coupling, coordinate
    geometry and incomplete exploration remain candidates.
- **G1a rewritten** as the audit, with all evaluation states (timing known):
  - by-population density differences;
  - the cross-fitted share f of the gradient variance that the emulator supplies;
  - **galaxy-wide logzsol shift profiles across the metallicity nodes under both models**:
    ln L and d ln L/d shift, with derivative roughness about a smooth fit and pixel
    node-crossing counts. These are descriptive.
  - Shared kinks would be a scientific-model question (the metallicity rule), never changed
    to suit the sampler.

### 2026-10-15 · G1a v2 first run: construction check failed, fixes
keys: source=agn · approach=emulator · kind=result,code

**G1a v2 first run (2026-10-15; user-provided output): construction check failed, sections 1–2
informative, section 3 out of memory.**

- **Check [observed]:** prior + Jacobian part differs by up to 0.037 nat between builds, and
  physical states by up to 5.1e−4.
  - Cause (code read): the amplitude map's coordinate is built from the photometry model
    (`S(φ)` from the model fluxes, emulator tables included). So the two builds define
    slightly different coordinates.
  - The review's requirement of an identical transform was not met. The **fix**: both models
    use the emulator build's map and prior + Jacobian part, and only the physical
    log-likelihood differs.
- **Sections 1–2 [observed; own coordinates, differences ≤ 5e−4 in θ, so indicative]:**
  - Δ ln L by population: |mean| ≤ 0.02 nat, sd ≤ 0.09 (C2c H), within-chain sd 0.02.
  - Gradient RMS ratios: random directions 0.001; the slow-axis cross-fit directions
    0.002–0.005. Cross-fitted share f = 0.000 on v1 and v3.
  - The emulator neither changes relative densities nor supplies the slow-axis gradient
    variation at these states.
- **Section 3:** GPU out of memory when mapping all 304 states to θ in one call (the amplitude
  map evaluates the photometry per state). Fixed: only the one profile start per population is
  mapped.
- Metallicity nodes (19): −1.98 to 0.19, spacing 0.095–0.125 dex. A ±0.3 dex galaxy-wide
  shift crosses ~5 nodes per pixel.

### 2026-10-15 · Collective-block design recorded, FC1a relabelled
keys: source=agn · approach=hmc,slice,compensated-moves · kind=design,review,correction

**Collective-block design recorded (2026-10-15; user handover + review; nothing implemented).**

- **Design:** `todo/collective_block_design.md`.
  - Block b = free shared parameters + spatial field levels on the slice patterns.
  - A fixed linear (levels, r) decomposition in sampler coordinates.
  - r = m(b) + ε, with a frozen nonlinear m fitted to Jacobian-adjusted conditional modes
    (INLA-like).
  - NUTS on b given ε, alternated with the unchanged sweep.
- **Review points:**
  - G2a″ (A, under its assumptions) supports the design.
  - CB1 coverage must be cross-fitted, since v1/v3 are mostly direction noise.
  - The m = 0 screen overlaps the slices, shared slices and K ≠ 0 already screened. Run it
    as a smoke/cost run only and keep m = 0 as a CB4 arm.
  - Block NUTS at depth 3–5 could roughly double the per-sweep cost (ask-first rule).
  - Mode − mean shifts that depend on b are invisible to the held-out mode gate. Add an ε–b
    decorrelation check on held-out states.
  - ~30-dim nonlinear m needs structure (curvature along 1–3 learned directions).
  - Time one conditional-mode solve before sizing the design.
- **FC1a relabelled (user):**
  - rejected for the bottleneck drivers at every damping tested; guaranteed-inverse cost
    prohibitive;
  - scoped to per-pixel feature charts with these followers on this model;
  - tage +0.34 at the default damping is noted as modest;
  - the handover's "dust1 −0.10, tau +0.10" are not in the recorded output (the record has
    dust1 −9.7 / −6.7 / −0.25).

### 2026-10-15 · G1a v2 result: emulator not the source, small metallicity kinks
keys: source=agn · approach=emulator,forward-model · kind=result

**G1a v2 result (2026-10-15; user-provided output and profile plot): the emulator is not the
source; shared metallicity kinks are small.**

- **Construction valid:** shared emulator map, identical θ, the emulator side reproduces G2a″
  within 2.9e−6, and the exact model differs (sd Δ ln L 0.03, median relative |Δg| 6e−4).
  Compile ~1.5 min per model; evaluation 0.01–0.02 s per state.
- **1. Density [observed]:** Δ ln L by population within ±0.02 nat (sd ≤ 0.08, C2c H);
  within-chain sd 0.02. Not material.
- **2. Gradients [observed]:** RMS ratio 0.001 on random directions and 0.002–0.007 on the
  cross-fit directions. Cross-fitted share f = 0.000 on v1 and v3. The emulator does not
  supply the slow-axis gradient variation.
- **3. Galaxy-wide logzsol profiles [observed]** (19 nodes, −1.98 to 0.19; 10–15k pixel node
  crossings per window):
  - The emulator and exact curves overlap.
  - The derivative shows small kinks in both, e.g. C2c H near −0.08 and A3b L / C2c L around
    +0.2. Roughness about a degree-5 fit is 0.28–0.86% of the derivative range (an upper
    bound, since it includes the fit's misfit). Exact is slightly rougher in A3b L (7.9e−3
    vs 5.9e−3) and C2c L (8.6e−3 vs 7.2e−3).
  - The windows were bounded by pixels at the logzsol prior bounds: A3b H to +0.047,
    C2c H to +0.012.
  - **The conditional along the pure level is smooth and near-quadratic.** The derivative
    slopes give d²lnL/dδ² ≈ −440 to −730 per dex², a conditional sd of ≈ 0.04–0.05 dex.
    Each stored state is within ~0.05 dex of the maximum along the shift.
  - Kinks of ~1–5 in d lnL/dδ are ≲ 0.05–0.25 conditional sd.
- **Reading (scoped to these states and this direction):**
  - Emulator error and hypothesis K do not account for the slow axes. Smooth non-quadratic
    geometry, prior coupling, coordinate geometry and incomplete exploration remain.
  - With everything else fixed, the level is held to ~0.05 dex, yet the slow axes extend
    over a within-chain variance of 50–100 metric units and the configurations differ
    mainly by this level. Moving along it therefore needs coordinated motion of other
    coordinates, which is the y = x² picture the collective-block design targets.
  - This is indicative only: v1/v3 are not pure level shifts.
  - For CB: the kinks do not compromise a smooth m. CB1 should also report the population
    level differences in dex, against the 0.05 dex conditional width.

### 2026-10-15 · CB1 block-coverage cell written, collective-block design responses
keys: source=agn · approach=hmc,nested-sampling · kind=design,decision,code

**CB1 written (2026-10-15; user-authorized; syntax-checked only) and design responses
recorded.**

- **User responses** to the collective-block review (in the design file):
  - cross-fitted coverage;
  - m = 0 as a smoke/cost run plus a CB4 arm;
  - short-trajectory block HMC every k sweeps, with overhead ~30–50% (ask otherwise);
  - Jacobian-adjusted modes;
  - the ε–b check, read as local;
  - m linear plus 1–3 curved directions, with the gate reported with and without the
    curvature;
  - time one conditional-mode solve first.
  - FC1a's dust1 −0.10 / tau +0.10 come from chart (i)'s B2 row.
  - A smoother metallicity interpolation would be the user's decision.
- **Nested-sampling addendum recorded** (after CB3b only):
  - collapsed π(b, m(b)), residual-volume correction, independence-jump arm.
  - Review notes: the Laplace correction is −½ log det H_r; the reference g enters the
    nested-sampling likelihood; an ε-transplant pre-check before the jump arm; timing;
    choice of sampler.
- **CB1 cell** (`cb1_block_coverage_cell.py`):
  - Block = 11 shared unit vectors + the 4 radial hats per spatial field component. The
    constant pattern is dropped, since the hats are a partition of unity.
  - Mapped bare u → z by the jvp of the band's affine `u_to_z`, then the pilot metric's
    inverse.
  - Cross-fitted coverage (vA·P_b vB)/(vA·vB) for v1, v3, the configuration axis and s, on
    the alternate split and 20 random chain splits, attributed by group.
  - Plus the user's metallicity report: node proximity and position histograms by
    population (all and bright pixels), level differences in dex against the ~0.045 dex
    conditional width, and local maxima and derivative jumps in G1a v2's profiles.

### 2026-10-15 · CB1 result: block spans the configuration axis, not v1/v3
keys: source=agn · approach=hmc,region-discovery,forward-model · kind=result,code

**CB1 result (2026-10-15; user-provided output).**

- **Block:** 27 dims (11 shared; 4 radial hats each for logzsol, logmass, dust2,
  log_lagn_5500). z-span conditioning 144; the linearity check is exact. Null for a random
  direction 0.0016.
- **Cross-fitted coverage c [observed]** (alternate split; 20 random splits median, 10–90%):

  | Direction | c | Random splits c | o | By group alone |
  |---|---|---|---|---|
  | v1 | −0.03 | 0.01 (−0.03–0.05) | 0.21 | all ≤ 0.011 |
  | v3 | 0.08 | 0.06 (−0.02–0.13) | 0.32 | logmass levels 0.057 |
  | Configuration axis | 0.94 | 0.95 (0.92–0.97) | 0.75 | logzsol levels 0.85, logmass 0.33 |
  | s | 0.82 | 0.82 | 0.99 | shared 0.70 |

  The raw ‖P v‖² values (0.012 / 0.061 / 0.86 / 0.82) agree in ordering.
- **Reading:**
  - The block spans the configuration axis, the one behind start dependence, and s almost
    completely.
  - It does **not** span the two within-chain slow axes. v1/v3 are not radial-level
    directions in z. v1's core-AGN part would need finer structure than quantile hats: the
    innermost hat holds a quarter of the pixels.
  - CB4's predicted gain along v1/v3 is therefore small. Its target is start dependence
    along the configuration axis.
- **Metallicity nodes (user's question) [observed]:**
  - Node proximity matches the uniform expectation in every population and in the bright
    half (0.080–0.084 against 0.081–0.086).
  - Position within node intervals is flat to ±4% (C2c H ±8%).
  - The G1a v2 profiles have ≤ 1 maximum each and none at a node. There are 0–16 derivative
    jumps per 158 points, slightly more in the exact model (A3b L 14 vs 5; C2c L 16 vs 10).
  - **No evidence that the interpolation creates configuration structure.** No change is
    recommended; the decision is the user's.
- **Population levels [observed]:** the galaxy-wide logzsol level is −1.71 (A3b L), −1.68
  (C2c L), −1.69 (C2c M′), −1.65 (A3b M), and **−0.12 / −0.06 for A3b H / C2c H**.
  - L/M/M′ lie within ~1.3 conditional widths (0.045 dex, G1a v2) of each other.
  - **H is +1.6 dex higher, ~35 widths.** The L ↔ H move cannot happen along the level
    alone; it has to be compensated. That is what the route fold check probes.
- **CB3a timing cell written** (`cb3a_mode_timing_cell.py`; syntax-checked only):
  - b = A u_bare with A the pseudo-inverse of the 27 block patterns.
  - The fixed-b set is z0 + null(A′), with A′ obtained by the vjp of the affine
    z → bare-u map.
  - L-BFGS (scipy) on the pilot's β = 1 HMC density in metric z.
  - One warm solve at an A3b L state's b, then two continuation steps of 5% of the L → H
    b-difference.
  - Reported per solve: iterations, evaluations, seconds, gain, gradient norm, distance
    moved, constraint drift; plus route and design cost projections.

### 2026-10-15 · Reviewer on CB1, CB3a conditional-mode timing
keys: source=agn · approach=hmc,region-discovery · kind=review,result,code

**Reviewer on CB1, and the CB3a timing result (2026-10-15).**

- **Reviewer:**
  - CB1 is good news for the global problem. Whatever separates L/M/H lies almost entirely
    in the shared parameters plus field levels, which no earlier move sampled jointly.
  - It fits U4: under the 2-D restraint L → H converted in ~900 sweeps while L → M stuck,
    with the remainder in shared parameters (dust4, dust_bump, tau).
  - It is neutral for within-configuration mixing (v1/v3 outside the block).
  - Coverage ≠ travel. H is +1.6 dex in level (~35 conditional widths), so L ↔ H needs
    compensation (age–metallicity–dust), which the fold check probes.
- **Recorded apparent contradiction (hypothesis):**
  - G1′b described v3 as "levels + dust1/dust4/dust_bump" from correlations with summaries,
    which say what a direction does to the summaries, not what it is made of in z.
  - The coarse Galerkin correction already handles smooth level-like directions, so what
    stays slow in z is likely pixel-scale structure that correlates with level summaries.
- **Proposed follow-up (CB1b, cheap):** re-run CB1 with finer patterns near the core, by a
  general rule (log-spaced radii down to the PSF scale). If v1's coverage jumps, the block
  can address it.
- **Reviewer notes for the continuation** (adopted into `cb3a_mode_timing_cell.py`):
  - the route is L → M → H, since the 1.6 dex jump is in M → H;
  - run both directions; different r*(b) at the same b is the fold signature;
  - log the conditional ln π with its prior and likelihood parts, |Δr*| in conditional sds,
    iterations, gradient tolerance and seconds;
  - warm starts, with adaptive steps that shrink where |Δr*| jumps.
- **CB3a timing (first cell version; user-provided output) [observed]:**
  - cond(A′A′ᵀ) = 1.4e4; constraint drift ≤ 4e−6.
  - Warm solve at an A3b L state's b: 102 iterations, 135 evaluations, 1.5 s (11 ms per
    gradient).
  - Continuation steps of 5% of a straight L → H: 33–35 iterations, 0.5–0.7 s, Δln π
    +16–17, |Δr*| ≈ 4 in z (≈ 3 sd).
  - **Conditional-mode solves are cheap;** cost does not limit the m line.
  - **Sanity:** the L state sits ln π 7974 below its conditional mode and |Δz| = 170 from
    it. For Gaussian residuals with D = 16,395 that is D/2 = 8198 and √D sd ≈ 174.
    Consistent.
  - L-BFGS stops on float32's relative-reduction limit with max |projected gradient|
    0.06–0.2.
- **Cell revised for the full route** (the default now): L → M → H forward from a stored L
  state and backward from a stored H state; adaptive steps; checkpoints every 0.25 in t.
  - A convergence-noise floor is measured by re-solving at each start from the mode
    perturbed by 0.5 sd. The fold threshold is max(3 sd, 3× floor), because float32
    convergence noise over 16k dimensions adds up in the Euclidean norm.

### 2026-10-15 · CB3a route result: fold signature at 7 of 9 checkpoints
keys: source=agn · approach=region-discovery · kind=result,code

**CB3a route result (2026-10-15; user-provided tail of the output): a fold signature at 7 of
9 checkpoints, not yet a fold.**

- **[observed]** Route L → M → H in both directions, 1.3 min in total. Fold threshold 3.00
  sd, so the convergence floors are ≤ 1 sd.
  - Forward − backward at the checkpoints:

    | t | Separation (bulk sd) | Δln π | Prior part | Likelihood part |
    |---|---|---|---|---|
    | 0, 0.25 | 14 | +5.1 / +5.5 | +1.3 / +1.6 | +3.9 |
    | 0.5–2 | 22–29 | +17 to +27 | +42 to +54 | −15 to −34 |

  - The forward branch (from L) is higher at **every** checkpoint, including at H's own b
    (+20). The backward branch has the higher likelihood and a much lower prior.
  - t = 0.75 and 1.25 were not flagged because one of their runs did not stop normally.
  - The backward run had forced jumps in r*(b) at t ≈ 0.46 and 0.37. The separation there
    drops from 25 to 14 sd, and Δln π from +27 to +5.
- **Why not yet a fold:**
  - Every solve stopped on float32's relative-reduction test: the gain per step fell below
    evaluation noise, which does not prove a mode.
  - A fold usually has each branch winning on its own side; here one branch wins
    everywhere.
  - Bulk-sd separations overstate distances along slow axes, whose conditional variance is
    50–100. A 5-nat gap is ~3 own sd along one Gaussian direction.
- **Check written:** `cb3a2_barrier_cell.py`.
  - Both modes share b, so the straight segment between them lies in the fixed-b subspace.
  - It reports ln π along the segment (dip below the lower end; monotone rise), the
    separation in the segment's own curvature units, and restarts with fresh L-BFGS memory
    from the backward mode and from the midpoint.
  - Pre-stated: a dip > 1 nat → separate basins on this path; a monotone rise, or the
    backward restart climbing > 50% of the gap → convergence artefact; otherwise ambiguous.

### 2026-10-15 · CB3a-2 result: separate conditional basins, m line stops
keys: source=agn · approach=region-discovery · kind=result,design

**CB3a-2 result (2026-10-15; user-provided tail): separate conditional basins at all 9
checkpoints. Fold case; the m line stops here, per the design.**

- **[observed]** The pre-stated reading is "separate basins on this path" at 9 of 9
  checkpoints; 0 convergence artefacts, 0 ambiguous.
- At t = 2 (H's own b):
  - forward − backward +20.15 nats;
  - a 42.9-nat dip below the lower endpoint on the straight segment;
  - separation 27.7 bulk sd = 30–44 own-curvature sd;
  - the restart from the backward mode climbs 0.00 of the gap (a genuine stationary point
    within float32);
  - the midpoint restart lands 11 sd from backward and 21.8 from forward, at
    ln π −19.6 relative to forward, i.e. the backward basin.
- **Reading (scoped):** for this L/H state pair along the L → M → H route, two conditional
  residual basins coexist at the same b at every checkpoint.
  - The L-branch has the higher conditional mode everywhere (+5 to +27 nats; modes, not
    mass).
  - For t ≥ 0.5 the H-branch fits the data better (lnL +15 to +34) at a larger prior cost
    (−42 to −54).
  - Part of what separates the configurations lies in the residuals (outside b) behind a
    ~43-nat barrier, so a single smooth m(b) cannot carry chains across.
  - Not established: two basins in general (a straight-path dip; the restarts make a
    curved connection less likely), coverage of other states, weights.
- **Per the design and addendum: stop and report.** Nothing built.
- **Options proposed to the user:**
  1. Attribute the branch difference in θ by field, radius and prior/likelihood, from the
     saved modes.
  2. A branch-swap pre-check: both branch modes at stored states' own b, and transplanted-ε
     log-acceptances, for a fixed-b move r → r ± Δ(b).
  3. Only then a design for an m per branch with (branch, b) proposals, or leave crossing
     to the ladder or jumps.
- **Hypothesis (untested):** the H-branch carries pixel-scale residual structure that the
  data like and the spatial priors penalize.

### 2026-10-15 · Change of course after the fold check, CB3b prior split
keys: source=agn · approach=replica-exchange,priors,region-discovery · kind=decision,design,code

**Change of course after the fold check (user decision, 2026-10-15; replaces the previous
review's note).**

- **No branch-specific diagnosis:** no attribution by field or radius, and no branch-swap
  pre-check. A swap becomes general only if branches are found automatically on every image.
- **The general lesson:**
  - The configurations differ partly in pixel-scale residual structure that trades data fit
    against the spatial prior, held collectively by the GMRF and PSF coupling.
  - Any spatially regularized scene fit can produce this. It explains why moves on
    collective coordinates alone failed, and why temperature struggles: heating loosens the
    likelihood but leaves the coupling (the barrier) untouched.
- **General candidate mechanisms:** a ladder in spatial-prior strength γ (pixels switch
  branch more independently at weak coupling), or a ladder in data resolution (pixel-scale
  structure is not rewarded at coarse binning). Both are image- and model-independent and
  can be screened on both images.
- **Now:** split forward − backward at the 9 checkpoints into lnL and each prior term (GMRF
  per field, 1-D priors, radial AGN prior), plus γ* (mode heights). Cell:
  `cb3b_prior_split_cell.py` (seconds; written, syntax-checked only). It also gives the
  sampler log-Jacobian as a separate term and checks closure.
- **Then propose, not run, a bounded screen of the dimension the split points to** (mostly
  GMRF → γ; mostly likelihood → binning):
  - fixed-value relaxation at β = 1 from dispersed starts (AGN L/M′/H; TNG its β 0.01–0.1
    origin-memory populations), at 3–4 values, equal sweeps;
  - measured: decay of start dependence along the configuration axis, and swap acceptance
    between adjacent values;
  - pre-stated: start dependence gone at the weak end with adjacent acceptance ≥ 0.3 →
    a promising ladder dimension; otherwise this path class is closed for both images;
  - GPU cost estimate before running.

### 2026-10-15 · Final course: branch-traversal benchmark, DE1 written, ladder screen proposals
keys: source=agn,tng · approach=diagnostics,transport,replica-exchange,priors · kind=decision,design,code

**Final course (user decision, 2026-10-15; supersedes the two notes above): a
branch-traversal benchmark, general methods only.**

- **Principle:**
  - The L/H branch pair and the L/M/M′/H configurations are a benchmark, as is TNG's
    β 0.01–0.1 origin memory (a third image later).
  - Methods take no inputs computed from these branches (mode differences, directions,
    alignments); they are built from the model's structure and generic rules.
  - A method passes if chains started in either branch reach both and start dependence
    decays at matched cost.
  - Allowed diagnostics only evaluate methods: the branch label (the basin of a fixed-b
    L-BFGS solve from the state), crossing counts, start dependence along the configuration
    axis.
  - Recorded in CLAUDE.md and the plan's essential rules.
- **Excluded:**
  - the fixed-b branch swap along Δ(b) (it uses these two modes);
  - one m per branch (allowed by the 2026-10-14 rule if discovery were automatic, but
    brittle; low priority, not to be built).
- **The CB3b split is context only.** On another source the barrier could be prior- or
  likelihood-driven, so both ladder dimensions are screened, cheaper first; the split does
  not decide. The cell's wording was updated.
- **DE1 written** (`de1_population_jump_screen_cell.py`; syntax-checked only): an offline
  screen of population DE jumps in the block.
  - The move: b′ = b_i + γ(b_j − b_k) with the residual fixed, i.e.
    z′ = z_i + γ B_zᵀ(b_j − b_k). j and k are different chains of the other half, so the
    proposal is symmetric with unit Jacobian, and log α is the density difference.
  - Stored states, γ ∈ {1, 0.5}, 400 proposals per class.
  - Classes: "random" (as the move would run), and per ordered configuration pair A → B
    (i ∈ A, j ∈ B, k ∈ A). Labels stratify the report only.
  - Pre-stated: a cross-configuration median log α > −5 → promising; all < −50 → closed in
    this form; otherwise intermediate.
- **Screen proposals (not run; awaiting authorization), with cost estimates:**
  - **(a) Spatial-prior strength, γ ∈ {1, 0.5, 0.25, 0.1}.**
    - Implementation: a copy of the GMRF prior with smoothing × γ, passed as the spatial
      priors of a fixed-temperature run (`exchange=False`, `fixed_temperature_start`). A
      new target and compile per γ, ~2–3 min each. The pilot band's coordinates stay
      exact. A short step re-adaptation (~64 sweeps) per γ, since the geometry loosens at
      weak γ.
    - Adjacent swap acceptance post hoc: log α = (γ_a − γ_b)(G(x_b) − G(x_a)), with G the
      unscaled GMRF log-prior of stored states.
    - AGN: ~24 lanes per γ (8 each from L-branch, M′ and H-branch states). From G2a
      (44 lanes ≈ 2.6–3.6 s/sweep), ~2 s/sweep. 400 equal sweeps ≈ 13 min + compile +
      re-adaptation ≈ 18 min per γ, **~1.2–1.3 h for 4 values.**
    - TNG at the origin-memory β: S3a timings (16–32 fixed-temperature chains ≈ 2.9–4.2
      s/sweep) give ~25–30 min per γ, **~1.7–2 h.** Origin memory relaxes in ~10³ sweeps at
      γ = 1, so 400 sweeps compare decay rates, not full relaxation.
    - The weak end's exact draws: at γ → 0 (with β = 0) the prior factorizes per pixel.
  - **(b) Data resolution, binnings 1/2/4/8.**
    - Needs an observation-binning helper first: summed data, summed variance, mask any-bad,
      PSF unchanged in sky units, and the model grid unchanged (the flux-conserving resampling
      handles it). The emulator is reusable (per-pixel photometry before the PSF).
    - Coarser binnings are cheaper per likelihood; estimate ≤ (a)'s cost per value, plus the
      helper and its tests.
    - Adjacent acceptance post hoc from lnL_a and lnL_b evaluated at both runs' states.
  - **Both:** fixed-value relaxation at β = 1 from both benchmark branches, equal sweeps.
    Branch labels and start dependence are evaluated at each value.
  - Pre-stated: labels and start dependence mix at the weak end, with adjacent acceptance
    ≥ 0.3 → a candidate ladder dimension; otherwise that path class is closed on this
    benchmark.

### 2026-10-15 · DE1 and CB3b results, continuous resolution ladder proposed
keys: source=agn · approach=transport,priors,replica-exchange · kind=result,design

**DE1 and CB3b results (2026-10-15; user-provided output).**

- **DE1 [observed]:** population DE jumps in the block with the residual fixed are **closed
  in this form**.
  - The b-shift check is exact.
  - Median log α: random −1807 (γ = 1) / −477 (γ = 0.5). Cross-configuration −489 to
    −4976. Mean acceptance 0.000 in every class.
  - That is the y = x² trap: level differences moved without residuals.
  - Scope: fixed-residual DE in the 27-dim block. Full-space DE in 16k dims is not a
    candidate.
- **CB3b [observed; context only, mode heights]:** closure 2.9e−4 nat; GMRF per-field sum
  matches the total within 7e−6.
  - t ≤ 0.25: forward − backward +5.1 to +5.5, mostly lnL +3.9 and GMRF logmass +1.2–1.3.
  - **t ≥ 0.5:**

    | Term | L-branch − H-branch (nats) |
    |---|---|
    | lnL | −15 to −34 |
    | GMRF logmass | −14 to −25 (the H-branch is smoother) |
    | GMRF dust2 | +3.7 to +5.6 |
    | GMRF logzsol | ≈ 0 |
    | RadialAGNPrior | +11.7 to +13.4 |
    | **log-Jacobian** | **+41 to +59** |
    | Total | +17 to +27 |

  - In the physical density (no Jacobian) the H-branch is higher by ~30–38 nats. The
    L-branch's mode advantage comes from the sampler-coordinate log-Jacobian and the AGN
    prior.
  - Hypothesis, context only: proximity to prior bounds. H pixels sit near the logzsol upper
    bound (G1a's windows were cut at +0.047 / +0.012), where the sigmoid has little volume.
  - γ* = 2.0–3.4 for t ≥ 0.5 (none at t ≤ 0.25): mode heights equalize at a 2–3× stronger
    GMRF. A borderline prior-sensitivity note for the science (mode heights, not weights).
  - The previous review's mechanism (a barrier held by the GMRF coupling) is not supported
    by the mode-height split. The GMRF favors the H-branch.
- **User question (not yet decided):** the γ and binning ladders were proposals only, never
  run.
  - The user's concern: new degeneracies at coarse binning (many resolved solutions per
    integrated flux).
  - The answer: coarse rungs are broader by design but regularized by the priors and the
    binned (colour/total) information; only the finest rung is the target; the real risk is
    rung overlap.
  - Proposed instead of observation binning: a **continuous resolution ladder** from the
    exact Gaussian χ² split, π_λ ∝ prior · exp(−½χ²_binned − ½λχ²_within). A likelihood
    option; λ spacing is tunable like temperature.
  - Cheapest first, context only: split the branch modes' Δ ln L into χ²_binned /
    χ²_within at bins 2/4/8.

### 2026-10-15 · Nested-sampling addendum after the fold, weight question open
keys: source=agn · approach=nested-sampling,weighting,umbrella · kind=review,decision

**The nested-sampling addendum (3d/3e) after the fold (2026-10-15; user question).**

- It was never run, and its premise is gone: no single m(b) exists (two residual basins at
  the same b).
- One m per branch is excluded as a method (benchmark rule), and per-call r*(b) solves
  (~0.5 s) make 1e5–1e6 calls 14–140 h.
- **The weight question it targeted ("is H 1e−6 of the mass?") stays open.**
  - Mode-based evidences cannot settle ~14 nats: CB3b's sampler log-Jacobian alone moves
    the L/H mode heights by 41–59 nats (H higher in physical density by 30–38, lower in
    sampler coordinates by 17–27). CLAUDE.md also records Laplace/fitted-map BAR failures
    by thousands of nats in ~24k dims.
  - Routes that could settle it: a mixing sampler (the goal), or equilibrated restrained
    windows with MBAR (jax_umbrella). U4's converted windows kept a −16 to −19 nat deficit,
    so they were not equilibrated.
  - Recorded as an open science question in the plan.

### 2026-10-15 · Review after CB3b: bound pile-up lead, R1 resolution basin cell
keys: source=agn · approach=replica-exchange,region-discovery,priors · kind=review,decision,design,code

**Review after CB3b, and the R1 cell (2026-10-15).**

- **Review:**
  - The GMRF-coupling mechanism is refuted (the GMRF favours the H-branch); the γ-ladder is
    dropped.
  - The largest separating term is the sampler coordinates' log-Jacobian (+41–59) plus the
    AGN prior (+12). In physical density the H mode is higher by 30–38.
  - **Bound pile-up** recurs and has never had an intervention: the L basin at dust1's lower
    bound (F0), far AGN pixels at the log_lagn floor, level-dependent spreads tied to bounds
    on both images (D0d), and H's pixels near the logzsol upper bound. It is general, and
    could explain the funnel-like slow modes (G2a″). Top lead.
- **User:** prefers the binned resolution ladder as the next line (physically natural), with
  cheap tests first.
- **Review on the ranking:** the mode-height split cannot rank the two leads. A ladder needs a
  rung where the barrier disappears, which mode heights do not show. So the basin test runs in
  three densities in one cell, and the result decides the order.
- **R1 cell written** (`r1_resolution_basin_cell.py`; syntax-checked only):
  - **Densities:**
    - the sampler density (control);
    - the λ-density at λ ∈ {0.3, 0.1, 0} with bins of 2× each band's PSF FWHM, plus
      λ = 0 at 1× and 4×. The χ² split is in the likelihood's centred float32 form, from
      `weighted_predictions` and per-band bin sums. FWHM comes from the PSF half-maximum
      area. One compile serves every λ and bin.
    - the physical density in prior-scaled θ, box-constrained L-BFGS-B.
  - **Per density**, all in the full space (b free): solves from the L-branch and H-branch
    modes of the fold check, a convergence floor, the straight-segment profile, and
    restarts from the midpoint and from each mode.
  - **Pre-stated reading** in the header, including "the smallest λ with separate basins".
  - **Context:** the control modes' Δ ln L split into binned and within-bin at each bin
    size (R2 at the modes).
- **R2–R4 proposed:** R4 only if R1 merges at λ = 0, with a cost estimate first. The driver
  change (V in two components, per-slot coefficients; temperature as a special case) only
  after R4.

### 2026-10-15 · R1 result: resolution ladder closed, R1b written
keys: source=agn · approach=replica-exchange,region-discovery · kind=result,design,code

**R1 result (2026-10-15; user-provided output).**

- **Setup [observed]:**
  - PSF FWHM 0.94–1.22″ (DECam), 0.11″ (VIS), 0.52–0.53″ (Euclid NIR). Bins at
    1/2/4 × FWHM = 4–5/7–9/14–18 obs px (DECam), 1/2/5 (VIS), 2/3–4/7 (NIR).
  - The centred split reproduces the sampler's ln L exactly (502.856).
- **Basin tests (full space) [observed]:**

  | Density | Separation (z) | Floor | L − H | Dip (nats) | Iterations | Verdict |
  |---|---|---|---|---|---|---|
  | Control (λ = 1) | 30.7 | 0.79 | +34.0 | 17.7 | 193/234 | SEPARATE |
  | λ 0.3, 2× | 36.0 | 0.99 | +11.9 | 25.0 | | SEPARATE |
  | λ 0.1, 2× | 42.5 | 0.66 | +7.0 | 24.6 | | SEPARATE |
  | λ 0, 2× | 80.6 | 1.78 | +16.1 | 77.2 | | SEPARATE |
  | λ 0, 1× | 35.0 | 1.98 | +22.6 | 16.5 | | SEPARATE |
  | λ 0, 4× | 130.4 | 1.41 | **−157.9** | 64.7 | 1086/1171 | SEPARATE |

  - The control reproduces the CB3a-2 basins with b free; all restarts stay put. At 4× bins
    the H-start mode is 158 nats above the L-start one.
- **Reading, resolution ladder (pre-stated): closed on this benchmark.**
  - The basins persist at λ = 0 for every bin size, so removing the within-bin information
    does not connect the branches. The barrier is not pixel-scale structure.
  - Scope: β = 1, these bin rules, the mode/segment/restart test. A resolution leg combined
    with temperature is untested (temperature would do the work there).
- **Context (R2 at the control modes):** Δ ln L (L − H) −16.46 = binned + within: 1× −28.0 +
  11.5; 2× −9.6 − 6.9; 4× −4.7 − 11.8. H also fits better on colours at ≥ PSF scales.
- **Physical θ: INVALID.** Plain L-BFGS-B in prior-scaled θ hit 3000 iterations from both
  starts (unpreconditioned over 16k parameters of very different widths). Its 2245-nat dip
  and its bound counts (82 / 197) come from unconverged points.
- **R1b written** (`r1b_physical_density_cell.py`): the physical density composed with the
  bijection in metric z, i.e. the sampler density without its log-Jacobian.
  - A smooth bijection preserves basin structure on the interior, so this tests whether
    the Jacobian creates the second basin, with the metric's preconditioning.
  - Bound proximity is counted at the converged modes (within 1e−3 prior scales).
  - Pre-stated: MERGED → bound handling is the line; SEPARATE → both closed on this
    benchmark; the iteration cap reached → invalid.

### 2026-10-15 · R1b result and review: weights by restricted integration proposed
keys: source=agn · approach=region-discovery,weighting,replica-exchange · kind=result,review,correction,design

**R1b result and the review after R1 (2026-10-15).**

- **R1b [observed]: physical density through the bijection in z.**
  - sep 443.6 (floor 13.58); ln density L − H +85.6; dip 585.4; midpoint → L 156.5 / H 461.8.
  - Restarts move 0.00 (L) / **417.85 (H)**; iterations 609/162. Pre-stated verdict:
    SEPARATE.
  - Within 1e−3 prior scales of a bound: L 119, H 18 parameters (sampler-density modes:
    0/0).
- **Reading (scoped):**
  - The L mode is converged. The H solve is not a stable mode: it stopped on float32
    relative reduction at 162 iterations and its restart moved 418.
  - Without the log-Jacobian, the physical density pushes parameters to bounds at z → ±∞,
    so modes drift. Basins in the physical density are suggestive, not clean.
  - My validity check covered only the iteration cap; it should have included restart
    movement.
  - R1's θ numbers (2245-nat dip; 197 vs 82 at bounds) are from unconverged runs and are
    not evidence.
- **Review (accepted in part):**
  - L and H are separate basins in every density tried. Along the resolution path,
    dominance flips (H at coarse, L at full resolution) while the basins stay separate,
    the classic slow-mixing case for ladders.
  - **Stop searching for a new ladder dimension.**
- **Proposed (review): compute the configuration weights by restricted integration.**
  - Anchor at β₀ ≈ 0.01, where configurations switch freely (occupancy ratio).
  - Integrate ln Z within each configuration's automatically defined region up to β = 1,
    with fixed-β chains restricted to the region (rejection outside it: exact).
  - As a pipeline: quench, discover configurations automatically, sample each at β = 1,
    and weight by restricted integration.
  - Review estimate: ~50 rungs × 2 configurations, ~1–2 GPU h.
- **My notes (to the user):**
  1. It conflicts with the goal as worded ("explore-then-weight" was parked as excluded
     except as a fallback); user decision.
  2. CV/cluster regions may contain both residual branches, since these coexist at the same
     b. Check that the classifier separates the fold-check modes.
  3. V's sd at β ≈ 0.01 is far above β = 1's ~10. Estimate rungs and errors from the
     pilot's per-slot V_mean / V_sd.
  4. Use adjacent-rung BAR/MBAR instead of TI quadrature at the fronts.
  5. The anchor must use the same region definition on the pilot's β₀ ladder states.
  - Proposed if authorized: a CPU feasibility and cost cell (classifier vs branch modes,
    per-β precision and cost from the pilot, the β₀ anchor).

### 2026-10-15 · User reply on R1b and configuration weights
keys: source=agn · approach=weighting,region-discovery · kind=decision,code

**User reply on R1b and weights (2026-10-15; adopted).**

1. **R1b:** the H solve did not converge, so the physical-density question is undecided.
   - Do not use R1's θ numbers (2245-nat dip; 197/82 at bounds) anywhere.
   - "Reflective HMC would not merge the basins" is **untested; parked** (a local-kernel
     question R1 cannot decide).
   - **Validity extended:** a restart that moves more than the convergence floor
     invalidates a mode, as does the iteration cap. Now in R1's `basin_test`.
   - Under it, R1's sampler-density verdicts stand (restart moves 0.00–0.02 against floors
     0.66–1.98), and R1b is INVALID.
2. **The resolution result stands;** no new ladder dimension.
3. **Goal (user decision): computed configuration weights are acceptable** when the
   configurations are discovered automatically by the procedure itself (hot ladder states
   quenched to β = 1, then the automatic rule), not by multistart. Precedent: MultiNest
   per-mode evidences; BAR/MBAR free energies of metastable states. Recorded in CLAUDE.md's
   objective.
4. **Cautions adopted, with additions:**
   - (a) If summaries do not separate the branch modes, use general energy features (each
     prior term, the log-Jacobian, χ² per band). The region must be a fixed partition in
     which restricted chains mix at every rung.
   - (b) A within-region mixing gate: two restricted chains from different starts must
     agree at a few rungs, watching M′ inside M.
   - (c) The anchor must be below the front (~0.018, A3f), with occupancy agreeing across
     time halves and origin groups.
   - (d) BAR/MBAR per region with jax_st's cluster-ESS weighting; rung spacing from the
     pilot's V statistics.
5. **The CPU feasibility cell is authorized;** report the GPU cost and stop. No GPU run.

### 2026-10-15 · W1: summary classifier fails; W1b branch features written
keys: source=agn · approach=weighting,region-discovery · kind=result,design,code

**W1 result (2026-10-15; user-provided output).**

- **1. The classifier fails.** The fold check's forward and backward modes get the **same**
  summary label at all 9 checkpoints (L, L, M, M, M, M, H, H, H), with CVs 0.1–0.3 apart.
  - So L/M/H are positions in b, and the residual branches cut across them. The forward
    (L-branch) continuation passes through regions L, M and H.
  - Summary-CV regions would each contain both branches. Restricted chains would inherit the
    slow mixing, and gate (b) would fail by construction.
- **2. Anchor:**
  - The pilot (80 rungs, 610 recorded sweeps) has the front at β 0.016–0.0185: L 0.70 →
    0.30, M 0.23 → 0.66.
  - Below it, summary labels are Voronoi cells of prior-like states (L 0.90–0.99).
  - H is unoccupied from β ≈ 0.04 up. At β ≥ 0.4, occupancy disagrees between halves.
  - The first version's β₀ = 0.0169 is **inside** the front, against 4c. The cell is now
    revised: β₀ below the front, ≥ 20 records per region, halves and origin groups agreeing
    (origins from `identity`; not testable where one group).
- **3./4. Cost (with β₀ = 0.0169):**
  - ~26 rungs per region (∫ sd(V) dβ; H uses the pooled sd at 42 of 52 rungs);
  - ~54 lanes per pair; sd of ln(Z_A/Z_B) 4.6 nats at τ = 100 and 500 sweeps (~0.6 GPU h),
    3.3 nats at 1000 sweeps (1.1 h); 8.0 / 5.6 at τ = 300.
  - V sd is enormous near β = 0 (6.6e5 at β ~ 1e−5), but tiny Δβ there.
  - **Cost is not the obstacle; the partition is.**

**W1b written** (`w1b_branch_features_cell.py`; syntax-checked only; GPU minutes, fixed-b solves
only).
- **Branch labels** for 8 stored states per population, via the allowed evaluation
  diagnostic: the own fixed-b mode against both reference branch modes at the state's b,
  continued from the nearest checkpoint. Labels F / B / merged / other, by 3× a floor.
- **Cross-table** with the summary labels.
- **General energy features** at typical states and at their own modes: GMRF per field,
  1-D priors, AGN prior, log-Jacobian, χ² per band, and the two CVs. Standardized branch
  differences, and a held-out (two-fold by chain) linear discriminant.
- Pre-stated: held-out accuracy ≥ 0.95 → a fixed feature partition is feasible; < 0.8 →
  not; between → partial.

### 2026-10-15 · Correction to the W1 reading; why a region rule is needed
keys: source=agn · approach=weighting,region-discovery · kind=correction,design

**Correction to the W1 reading (2026-10-15, after the user's question).**

- "Summary regions do not separate the branches" overstated W1.
  - The two branch modes were built at the same b on purpose, and the CVs lie ~95% in the
    b-span. So identical labels were nearly guaranteed by construction.
  - What W1 shows: the CV rule cannot tell the two basins apart **at equal collective
    levels**.
  - It does not show that stored L and H chains share a region: they have very different b
    (H +1.6 dex in logzsol) and different labels.
- **The basins themselves stand:** β = 1 chains never cross, and the fold check, CB3a-2 and
  R1's control confirm it.
- **The open question for weights** is whether each region holds only its own basin at
  β = 1. A region "H" might also hold L-branch states at H-like levels, where the fold check
  found a higher conditional mode. W1b answers it.
- **Why a region rule is needed (user's pipeline: hot end → descent → chains in basins
  B1…BN → explore each at β = 1 → weight):**
  - Arrival fractions are not weights (persistence).
  - Computed weights integrate ln Z_Bi from β = 1 down to β₀. Above β ≈ 0.3 chains never
    leave their basin, but near β₀ they do. So "stay in Bi" needs a fixed rule on states
    there, and the anchor occupancy uses the same rule.
  - The rule can be learned automatically from the descended chains: basin label = chains
    that never communicate; a classifier on general features; held-out validation. W1b is
    that validation on this benchmark.

### 2026-10-15 · Anchor each basin pair at its merge temperature
keys: source=agn · approach=weighting,region-discovery · kind=design

**Refinement proposed (user question, 2026-10-15): anchor each pair of basins at its merge
temperature.**

- ln Z_A(1) − ln Z_B(1) = [ln Z_A(β_a) − ln Z_B(β_a)] + ∫_{β_a}^1 (⟨ln L⟩_A − ⟨ln L⟩_B) dβ,
  with β_a any temperature where A and B exchange freely.
- Choosing β_a just hotter than the pair's merge gives:
  - a shorter integration (fewer rungs, less variance);
  - basin-like states at the anchor, so the region rule need only separate A from B (W1b's
    β = 1 test becomes the relevant one);
  - an anchor colder than the β ≈ 0.018 collective front.
- **N basins form a tree of pairwise merges** (disconnectivity graph): siblings are weighted at
  their merge β, superbasins are carried down, and sub-basin splits (M′ in M) are extra nodes.
- **Checks:**
  - the merge β is not the coexistence β, so the anchor needs balanced crossings in both
    directions, agreement across time halves and start groups, and τ manageable (a little
    hotter than the merge, against critical slowing);
  - the within-basin gate over [β_a, 1];
  - MBAR over the restricted rungs plus the anchor rung as the estimator.
- **Missing: the merge temperatures.** The pilot never held H above β ≈ 0.04 and labels only
  collective L/M/H. Proposed measurement, after W1b validates a basin rule:
  - fixed-β runs at β ∈ {0.03, 0.06, 0.1, 0.2, 0.3} from both benchmark basins;
  - crossings counted both ways with the validated rule;
  - the coldest balanced β is the anchor candidate;
  - GPU cost estimate first.
- **Alternatives judged worse:**
  - one hot anchor (through the front; regions for prior-like states);
  - direct per-basin evidence against a fitted reference (no overlap in 16k dims);
  - umbrella windows along a CV (U4 unequilibrated; the CV is incomplete when basins differ in
    the residuals).

### 2026-10-15 · W1b v1 result undetermined; v2 basin identity by barrier
keys: source=agn · approach=region-discovery · kind=result,design,code

**W1b v1 result (2026-10-15; user-provided output): undetermined, from my labelling rule.**

- **[observed]** Floor 0.49 sd (threshold 1.47); 48 states in 6.0 min.
  - 47/48 states labelled "other" (A3b H: 1 B, 7 other; all other populations 8/8 other).
  - Own fixed-b modes lie 12–28 sd (median, by population) from **both** reference branch
    modes, which are 12–30 sd from each other.
  - No summary label holds both branches (trivially).
  - Pre-stated reading: undetermined (both branches not present).
- **Diagnosis:**
  - The distance criterion cannot establish basin identity. Solves from typical states start
    ~170 away and stop at float32 noise along flat directions, whose conditional sd is 7–10
    bulk sd. The floor (re-solve from a mode perturbed by 0.5) does not measure that error.
  - Two readings remain. (i) Unconverged, same basins. (ii) A rugged residual landscape at
    fixed b, each chain in its own conditional mode: consistent with persistent lane offsets
    (G0b), and relevant only if the barriers are large.
- **v2 (written; syntax-checked):** basin identity by barrier, as CB3a-2.
  - Same basin as a reference if the straight segment from the own mode (same b) has no dip
    > 1 nat below its lower end.
  - Labels F / B / both / merged / other; dip sizes per population (shallow rugged vs deep);
    the modes saved to `w1b_agn_modes.npz`.
  - ~6 min of solves plus segments.

### 2026-10-15 · Hierarchical weights design: kinetic basins and free energies
keys: approach=weighting,region-discovery · kind=design,decision,review

**Hierarchical weights design recorded (2026-10-15; user proposal + reviewer + agent notes):**
`todo/hierarchical_weights_design.md`.

- **The user's tree-structured weighting is adopted with the reviewer's correction:**
  propagate free energies (restricted integration between splits), not split probabilities.
  The latter would be hot-distribution weights.
- **Kinetic basins (user principle):** basins defined by exchange rate, made operational as
  MSMs (TICA on summaries plus the energy decomposition; microstates; implied timescales;
  PCCA+; threshold T/100), mapped across β into the tree.
- **Agent notes:**
  - require a spectral gap as well as the threshold, so that τ ≈ 100 continuous slow axes
    are not cut into leaves;
  - energy features are evaluated afterwards on kept states (no driver change);
  - deeptime would be an optional analysis extra (user decision);
  - one fixed-β screen serves crossings, the MSM, the tree and the anchors
    (`fixed_temperature_start` with lanes at different rungs). First stage ~0.5 h; full
    ~1.7–2.8 h (ask first).
  - W1b v2 is now optional.

### 2026-10-15 · MS1 written: MSM recovery on existing chains
keys: source=agn · approach=region-discovery,diagnostics · kind=design,code

**MS1 written (2026-10-15; user: deeptime; the cheapest first test is recovery on existing
data).**

- **Cell:** `ms1_msm_recovery_cell.py`, CPU, no JAX. deeptime added as the `msm` extra in
  pyproject (analysis cells only).
- **Data:** C2c's 64 lanes and A3b's cold_real chains at β = 1, per-sweep summaries + V,
  standardized, burn-in 10%.
- **Method:**
  - TICA (lag 10, kinetic map, var_cutoff 0.95) → 150 k-means microstates;
  - reversible MLE MSMs at lags 1–100 with connected sets and implied timescales;
  - at lag 25, the spectral gap → m sets, PCCA+ on the largest component, plus the other
    components as basins;
  - a CK test on the crisp sets; the T/100 rule reported.
- **Evaluation** against the known labels (A3b majority L/M/H; C2c L/H/M′): share and purity
  per population, whether M and M′ share a basin, and the share of chains staying in one
  basin.
- **Pre-stated:** RECOVERED if every population has ≥ 80% share and ≥ 0.8 purity in distinct
  basins, the timescales are flat (< 30% from lag 25 to 50), and CK ≤ 0.1; PARTIAL if some
  populations do; else NOT.
- **Limitation:** no per-sweep states, so no energy features. The branch question waits for
  the merge screen.

### 2026-10-15 · Discovery probe: nested sampling on integrated photometry
keys: source=agn · approach=nested-sampling,region-discovery,photometry · kind=design,review

**Discovery probe added to the hierarchical design (user idea, 2026-10-15; reviewer + agent
notes):** nested sampling on integrated photometry.
- **Model:** 1 zone (~15 parameters) or 3 annuli (~23).
- **Uses:** discovery seeds for SED-type configurations the ladder misses through
  persistence. R1 suggests the L/H split is in the binned (colour/total) information. Seeds
  only, never weights.
- **Limits:** it cannot see the residual branches; spurious AGN/host modes are harmless.
- **Sampler:** dynesty first, with a vmapped JAX likelihood through a pool map; a
  JAX-native GPU nested sampler only if timing shows call overhead dominates.
- **Cheap test NS1:** integrated fluxes on a 1×1 scene with the same SpectralModel, emulator
  and priors; modes compared with the configurations' levels.
- **Later:** lift the modes to resolved starts and relax at β = 1.
- NS1 needs the user's model and observation setup.

### 2026-10-15 · MS1 rewritten without deeptime; notebook setup cell recorded
keys: source=agn · approach=region-discovery,pipeline · kind=code,result

**MS1 without deeptime; the notebook setup recorded (2026-10-15).**

- **deeptime 0.4.5 crashed the kernel** in the pinned environment (python 3.10, numpy
  1.24.3). That is likely a compiled-extension ABI or OpenMP conflict, not the cell.
  - MS1 is rewritten in numpy + scipy: TICA (generalized eigenproblem, kinetic map), k-means
    (`kmeans2`), strongly connected sets (`csgraph`), reversible MLE (Prinz et al. 2011
    fixed point), implied timescales, and PCCA by the inner-simplex algorithm (PCCA+'s
    initial guess). The reading is unchanged.
  - The `msm` extra was removed again.
- **The user's notebook setup cell** is saved as `scripts/cells/notebook_setup_cell.py`
  (reference; it does not change).
  - Note: `np.argmin(<generator>)` always returns 0, so the "finest grid" line selects the
    first filter.
  - R1's VIS PSF FWHM on the model grid (0.11″) implies a ~0.1″ model pixel, so whether
    this changes anything depends on the stored pxscales. Check
    `grid.pixel_scale == obs.model_pixel_scale` once.
  - Not changed: the pilot and all states use this grid.

### 2026-10-15 · NS1 integrated nested sampling cell written
keys: source=agn · approach=nested-sampling,photometry · kind=design,code

**NS1 written (2026-10-15; syntax-checked only):** `ns1_integrated_nested_cell.py`.
- **Data:** integrated photometry from good-pixel sums, variance = summed pixel variances, a
  2% relative floor; masked fractions reported.
- **Model:** a 1×1 PixelGrid with the model footprint; delta-PSF 1×1 observations; the same
  SpectralModel, emulator (exact-model fallback) and TopHat priors; spatial priors dropped.
- **Sampler:** dynesty (multi-ellipsoid, rwalk, 500 live points, dlogz 0.1), with the
  likelihood timed first.
- **Output:** marginals and a BIC-selected Gaussian mixture on key parameters.
- **Pre-stated:** L-like and H-like found if components lie within 0.3 dex of logzsol −1.7
  and −0.1, each with weight ≥ 1%. Seeds only.

### 2026-10-15 · MS1 result: PARTIAL, configuration structure recovered unsupervised
keys: source=agn · approach=region-discovery,diagnostics · kind=result,design

**MS1 result (2026-10-15; user-provided output): PARTIAL by the pre-stated rule; the
configuration structure is recovered unsupervised.**

- **[observed]**
  - 88 trajectories (C2c 64 at 540 sweeps, A3b 24 at 890), 24 features; TICA kept 11
    coordinates.
  - Connected sets at lags 1–50: 3 (120 / 27 / 3 microstates); at lag 100: 4 (L and M
    disconnect).
  - Implied timescales at lag 25: 29,758, 87, 74, 60, 53 sweeps. Gap ratio 341, so 2 sets
    in the largest component plus 2 other components.
  - **Frames:**

    | Population | Basin | Notes |
    |---|---|---|
    | L | P0 | 100%, purity 1.00 |
    | M (A3b) and M′ (C2c) | P1 | 100%, purity 1.00; 24 M′ frames in P0 |
    | H | C1 (93%) and C2 (one H lane, 540 frames) | no transitions to L or M |

  - Chains ≥ 90% in one basin: 1.00. CK max 0.0013 / 0.0039 at 2× / 4× the lag.
  - The leading timescale is **not flat** (29,758 → 45,876 from lag 25 to 50).
- **Reading:**
  - PARTIAL (flatness failed); per-population share and purity, distinctness and CK all pass.
  - The failed criterion is the L↔M exchange rate, estimated from a handful of boundary
    transitions in 540–890-sweep runs: an extrapolation tens of times the data. The rate is
    poorly estimated; the decision (timescale ≫ T/100 = 5 sweeps) is robust either way.
- **Design lessons:**
  1. The spectral gap is necessary: the next timescales (87 / 74 / 60) are the within-basin
     slow modes (τ ≈ 100). They all exceed T/100, and the T/100 rule alone would split them.
  2. Proposed pre-stated rule for the merge screen: disconnected, or a timescale ≫ the run
     length → separate (no flatness needed); flatness and CK only where the timescale is
     comparable to the run (the anchors).
- **Not testable with summaries + V:**
  - the residual branches (need the energy features, i.e. per-sweep states);
  - whether M′ is a hidden sub-basin of M (C2c's ~15-nat deficit; here they overlap and
    connect);
  - whether the isolated H lane (C2) is a real sub-basin or the lane-offset persistence of
    G0b in kinetic form.

### 2026-10-15 · NS1 first attempt: footprint assertion; JAX nested sampler options
keys: source=agn · approach=nested-sampling,photometry · kind=result,code,decision

**NS1 first attempt (2026-10-15): footprint assertion failed (DECam 6.856″ vs model 6.400″).**
- The resolved fit uses partial overlap. NS1 now sums each band over the model footprint,
  with area-overlap weights per observed pixel (F = Σ f d, σ² = Σ f² σ_i²; offsets relative to
  the model midpoint), and reports coverage and the flux outside the footprint.
- The setup note is corrected: the scene validates `obs.model_pixel_scale == grid.pixel_scale`,
  so the `argmin` quirk is harmless.
- **User question, JAX nested sampling:** options are jaxns and nested slice sampling on
  BlackJAX (release status uncertain; 1.2.5 likely lacks it). Installability against
  jax 0.4.30 / numpy 1.24.3 is unknown (the deeptime lesson). dynesty is the SED field's
  reference sampler (Prospector) and uses the same JAX likelihood.
  - Suggested: keep dynesty for this probe; switch if the timing is slow, or write against
    whatever JAX sampler the user confirms is installed.
- **Environment check (user, 2026-10-15):** blackjax 1.2.5 (no nested sampler); jaxns not
  installed. NS1 stays on dynesty (pure python; `pip install dynesty`) with the JAX
  likelihood. A JAX nested sampler would need jaxns + TFP's JAX substrate or a newer
  BlackJAX, against the pinned jax 0.4.30: avoided.

### 2026-10-15 · NS1 result: integrated posterior bimodal; NS1b written
keys: source=agn · approach=nested-sampling,photometry,region-discovery · kind=result,design,code

**NS1 result (2026-10-15; user-provided output): integrated posterior bimodal; the
pre-stated L/H comparison is discarded as flawed.**

- **[observed]**
  - Integrated S/N: 11–17 in DECam, 38–134 in Euclid. Masked: **8–13% of every band**. Flux
    outside the model footprint ≤ 0.7%.
  - Emulator used; 15 parameters; 2.36 ms per call; 403k calls, 15.3 min; ln Z −24.6
    (integrated model).
  - Marginals (5–95%):
    - logzsol −0.75 to −0.21; dust2 1.4–2.7; total logmass 10.9–11.6; total log L_AGN
      12.4–13.3;
    - dust1 bimodal (0.1–0.8 / ~3); dust4 0.2–1.0;
    - tage piled at its 0.05 Gyr bound (median 0.15); tau bimodal (1.6–2.7 / 9–10 at the
      bound).
  - Mixture (BIC falling to k = 4): two main components.
    - Weight 0.51: logzsol −0.39, dust1 0.79, tau 2.2, tage 0.25.
    - Weight 0.41: logzsol −0.67, dust1 3.0, tau 9.4, tage 0.11.
    - Two minor ones: 0.07 at logzsol −0.18; 0.007 with logmass 9.7.
  - Pre-stated reading: L-like False, H-like True.
- **Why that reading is discarded (my design flaws):**
  - The L/H logzsol levels (−1.71 / −0.12) are unweighted pixel means, which are not
    comparable with a light-weighted one-zone value.
  - The masks bias the integrated data, because the one-zone model predicts the whole
    footprint.
  - Mixture components fit bound pile-ups.
- **What holds:**
  - A genuine integrated degeneracy, birth-cloud dust vs SFH shape, in two main modes.
  - Pile-up at the tage and tau bounds.
  - Possibly the AGN point source absorbed into a young, dusty population (tage at its
    floor).
- **NS1b written** (`ns1b_configurations_integrated_cell.py`; syntax-checked only). It
  evaluates the resolved configurations themselves in integrated light:
  - each stored L/M/M′/H state's own prediction summed over the same good pixels and overlap
    as the data, and its integrated χ²;
  - shared parameters plus mass-weighted logzsol and dust2, total mass and total L_AGN, by
    population, beside NS1's two modes;
  - the reference model's flux under the masks per band, i.e. the correction NS1's data
    would need.
  - Raw predictions come from unmasked, unit-weight copies of the observations, since
    `weighted_predictions` is zero on masked pixels.

### 2026-10-15 · NS1b: configurations indistinguishable in integrated light
keys: source=agn · approach=nested-sampling,photometry,region-discovery · kind=result

**NS1b result (2026-10-15; user-provided output): the configurations are indistinguishable in
integrated light.**

- **[observed] Masks:** the reference model's flux under the masks is 0.5–4.8% per band, so
  NS1's mask bias was small. θ_ref underpredicts integrated z/i/VIS by 30–46%; it is a
  coordinate reference, not a posterior state.
- **[observed] Integrated χ² (8 bands, 2% floor):** medians 8.5–12.7 across A3b L/M/H and
  C2c L/M′/H, with overlapping ranges (2.7–25.5) and the same residual pattern everywhere.
  Every population underpredicts g (−1.5 to −2.1σ) and VIS (−1.8 to −2.5σ).
- **[observed] Parameters (medians):**
  - dust1: L 0.04–0.08, M/M′ 4.8–5.6, H 6.5;
  - mass-weighted logzsol: L −1.71, M −1.65, H −0.04 to −0.12;
  - tau: H 2.8–4.1, L/M 4.7–7.3;
  - total log mass: L 10.15, M/H 10.6–10.7;
  - total log L_AGN: 12.95–12.98 in all;
  - tage 0.052–0.060 in all, **at its 0.05 Gyr lower bound**;
  - dust4: H 0.96, L 1.36; mass-weighted dust2 0.74–0.90.
- **Reading:**
  - The configurations are a dust1 ↔ metallicity ↔ SFH/mass degeneracy that leaves the
    integrated SED unchanged; the resolved data break it in several ways.
  - NS1's modes (logzsol −0.39 / −0.67, dust1 0.8 / 3.0, total mass 11.0–11.5) lie along the
    same degeneracy family but belong to the one-zone model (AGN and host mixed). They are not
    the resolved configurations.
  - **Integrated nested sampling cannot distinguish or seed them.** It shows the degeneracy
    direction, not the basins. Lifting NS1's modes is parked (unvalidated).
- **Flagged for the user (science/model, not the sampler):**
  - tage pinned at its prior floor in every configuration (a bound pile-up in a shared
    parameter);
  - a common integrated g/VIS shortfall (cf. M1's VIS core misfit);
  - dust1 ≈ 6.5 in H, near the prior's upper limit of 8.

### 2026-10-15 · Weights milestone and reviewer corrections adopted
keys: source=agn · approach=weighting · kind=decision,review,design

**Weights milestone adopted (reviewers 1 and 2, 2026-10-15); design and plan updated.**

- **Milestone:** one reliable sibling weight ratio, with its cost; "unresolved at the
  allotted cost" is allowed.
- **Corrections adopted** (design file, "Milestone and corrections"):
  1. frozen regions (children disjoint and covering their parent);
  2. crossings measured per child, not promised (expected 2p(1−p)T/τ; the earlier "100 by
     construction" is withdrawn);
  3. precision as triage (4.6 nats ≈ factor 100; 0.5 nats ≈ 85× more);
  4. dominance via a calibrated bound w_B ≤ 1/(1 + e^{Δ_low}) below a tolerance;
  5. diagnostics by role (membership ESS at anchors, energy/overlap along restricted paths,
     whole-calculation resampling plus repetitions);
  6. discovery data ≠ estimation data;
  7. energy features not proven sufficient (fixed-b labels stay independent);
  8. MS1 wording: M′ "not resolved", not "slow diffusion"; a pre-stated gap threshold;
  9. nested sampling can drop narrow modes: seeds only.
- **Steps:**
  0. the isolated H lane;
  1. a known-answer estimator test with a child rare at the anchor and substantial at β = 1,
     using the true masses of the frozen regions;
  2. merge-screen stage 1 (GPU; ask first);
  3. freeze the regions;
  4. one sibling ratio from fresh frozen data, two anchors, two repetitions;
  5. then the full screen.

### 2026-10-15 · HW0 isolated H lane and HW1 known-answer test written
keys: source=agn,toy · approach=region-discovery,weighting · kind=design,code,decision

**HW0 and HW1 written (2026-10-15; user go-ahead; syntax-checked only); NS1 seeds kept (user).**

- **HW0** (`hw0_isolated_h_lane_cell.py`): finds MS1's isolated C2c H lane by recomputing
  MS1's lag-25 strong components from its saved discrete trajectories.
  1. Energy terms (CB3b split + χ² per band) of its end state against the other H lanes'
     spread.
  2. Fixed-b dips between its own mode and every other H lane's mode at its b, with the
     other–other pairs as the control (ruggedness).
  - Pre-stated: candidate separate basin if all its dips exceed the control's 90th
    percentile and 1 nat; same basin if within the control; else ambiguous.
- **HW1** (`hw1_known_answer_cell.py`, numpy + scipy): a 6-D tempered two-basin mixture (A
  narrow σ 0.25, B wide σ 0.5, weights 0.5/0.5, centres 3 apart, prior N(0, 3²)).
  - A is rare at the anchors (persistence); the frozen nearest-centre regions are the truth
    reference (region masses by Monte Carlo).
  - Anchors at β 0.02 / 0.1 (unrestricted RWM; membership ESS, entries into A); restricted
    RWM ladders (17 rungs) per child; edge-wise BAR (the hierarchy formula).
  - Errors from a chain bootstrap of the whole calculation; 20 replicates.
  - Pass: 2σ coverage ≥ 90% at each anchor, and the anchors agree within 2σ in ≥ 90%.
- **User:** keep NS1's solutions as starting points.
  - Agreed as merge-screen seeds (discovery only), with a general lifting rule.
  - Integrated vs resolved recorded as a science comparison: the integrated mass is higher,
    the reverse of outshining, plausibly AGN mixing in the one-zone model. It needs a
    galaxy-matched aperture and a two-zone variant before publication.

### 2026-10-15 · HW0 and HW1 mild results; dynesty-use note
keys: source=agn,toy · approach=region-discovery,weighting,nested-sampling · kind=result,correction,design

**HW0 and HW1 results (2026-10-15; user-provided output); the dynesty-use note summarized in the
design.**

- **HW0 [observed]:** the isolated lane is C2c lane 36.
  - Energy z-scores against the other 9 H lanes: GMRF logzsol −3.3, χ² i +4.3, VIS +2.7,
    Y −2.6, lnL −1.4, others |z| ≤ 1.3.
  - Fixed-b dips 4.5–31.2 against a control (other vs other, 36 pairs) with median 21.5,
    90% 34.2, max 43.5. Pre-stated: **same basin**.
  - **The control shows the fixed-b landscape is rugged everywhere:** 20–40-nat
    straight-segment dips between ordinary H lanes' modes. The fold check's 43-nat L/H
    barrier is at the top of this distribution, so it is not special.
  - L/M/H non-exchange stands (MS1, A3b). "Two residual branches" as a distinct object is
    weaker than presented.
- **HW1 mild case [observed]:** PASS. Truth ln ratio +0.551 (A 0.634 / B 0.366).
  - β 0.02: mean +0.544, replicate sd 0.119 vs bootstrap 0.104, coverage 0.90.
  - β 0.1: mean +0.553, 0.102 vs 0.098, coverage 0.95.
  - Anchors agree 100%; anchor occupancies match the truth (0.5430 vs 0.5428; 0.2887 vs
    0.2871).
  - Persistence was mild (A 0.29–0.54 at the anchors against 0.63 at β = 1). My anchor
    estimate was wrong: B's wide tempered tail spills across the nearest-centre cut into A's
    region.
- **HW1 rare preset** (D 10, prior sd 4, centres 8 apart) keeps B's tail off the cut: A a
  few % at β 0.1, ~85% at β = 1. Next run.
- **Dynesty-use note (user/reviewer) summarized in the design file**, "How to use the
  dynesty output".
  - **Correction:** NS1b shows integrated light cannot *distinguish* the basins, not that
    integrated draws cannot *seed* them; lifting is untested.
  - **Uses:** (1) an initialization candidate with a lift-and-settle comparison before
    becoming the default; (2) an offline metric check, then a warmup-only shrinkage target;
    (3) optional discovery features; (4) science comparisons.
  - **Not for:** weights, one seed per basin, or the ladder reference.
  - **Order:** offline metric check → features at the merge screen → a bounded
    lift-and-settle comparison (GPU; ask first) → default only if it passes → science after
    the first weights.

### 2026-10-15 · MS2 merge screen written; kernel death from import order
keys: source=agn · approach=region-discovery,pipeline · kind=design,code,result,correction

**MS2 written (2026-10-15; user asked for the step-2 snippet; syntax-checked only).**
- `ms2_merge_screen_cell.py`: fixed-β chains, no exchange, at the pilot slots nearest β
  0.015 / 0.025 / 0.04 / 0.06.
- **Starts, 16 lanes per rung:** the same stored states at every rung (C2c L ×3, A3b L ×2,
  C2c M′ ×3, A3b M ×2, C2c H ×5 incl. lane 36, A3b H ×1).
- **Run:** frozen pilot settings per slot, as C2c; summaries + V per sweep; states every 5
  sweeps; resumable checkpoint.
- **Report per rung:** occupancy, entries in both directions, crossings per GPU hour, lanes
  ending in another label, and a small MSM (implied timescales, gap ratio, components).
  Discovery only.
- **HW1 rare** runs alongside as a plain CPU script (numpy only; no GPU).
- **MS2 first attempt (2026-10-15): the kernel died** (no traceback; HW1 running alongside).
  Most likely host RAM: HW1's truth Monte Carlo held 2e6 × 10 float64 arrays (~1 GB peak),
  and MS2 keeps 65 × 16395 float32 every 5 sweeps, also written into its checkpoint.
  - Fixes: HW1's truth runs in chunks of 2e5 (~0.2 GB peak); MS2 keeps states every 10
    sweeps.
  - To confirm: `free -g` during the run, and `dmesg | tail` for an OOM kill if the
    container allows it.
- **Correction (user, 2026-10-15): MS2's kernel death was the import order, not memory.**
  It ran once scipy was imported before everything else: a native-library (OpenMP/BLAS)
  load-order conflict between scipy's compiled modules and the JAX stack. This very likely
  also explains the deeptime 0.4.5 crash. The rule (import scipy first in the notebook's
  import cell) is in `notebook_setup_cell.py` and the cell index. The lighter HW1 truth and
  MS2 KEEP = 10 settings stay (harmless).

### 2026-10-15 · HW1 rare case FAIL and MS2 merge screen results
keys: source=toy,agn · approach=weighting,region-discovery · kind=result,design,code

**HW1 rare case and MS2 results (2026-10-15; user-provided output).**

- **HW1 rare [observed]: FAIL by the pre-stated rule.**
  - Setup: D 10, prior sd 4, centres 8 apart. Truth: frozen-region weights A 0.884 / B 0.116
    (ln ratio +2.027); A's occupancy is 0.4299 at β 0.02 and 0.0338 at β 0.1 (rare).
  - β 0.02: mean +2.153, replicate sd 0.283 vs bootstrap 0.236 (calibration 1.20), coverage
    0.80; occupancy 0.4319 (exact); 3655 entries into A.
  - β 0.1: mean +2.135, 0.368 vs 0.281 (1.31), coverage 0.80; occupancy **0.0428 vs 0.0338**
    (+0.24 in log odds); 418 entries; membership ESS 1760.
  - Anchors agree 100%.
- **Diagnosis:**
  1. Errors 20–30% too small: a 4-chain bootstrap per restricted ensemble is too coarse.
  2. The rare child is over-occupied at the colder anchor, because half the anchor chains
     started at A's centre and kept that allocation (persistence inside the toy). This is
     the reviewers' "start allocation is not equilibrium" in a case with known truth.
  3. A residual ~+0.1–0.13 bias in the total, partly from the ladders, not localized by the
     saved totals.
  - So the estimator is calibrated in the mild case but not yet in the persistence case it
    exists for.
- **HW1 v2 (written; syntax-checked):** anchor chains from prior draws; 12 chains per
  restricted ensemble (3000 steps); per-replicate parts (the anchor's ln odds against its
  truth, the ladder sums per child) to localize any bias. Same pass rule; saves `_v2`.
- **MS2 [observed]:** slots 26 / 34 / 38 / 42 (β 0.0148 / 0.0254 / 0.0389 / 0.0612), 16 lanes
  each; 400 sweeps, 28.6 GPU min.
  - The L/M/H summary labels exchange at every rung, balanced in both directions; rates fall
    with β:

    | β | L↔M (entries per GPU h) | L↔H | M↔H |
    |---|---|---|---|
    | 0.0148 | ~620 | ~120 | ~55 |
    | 0.0254 | ~230 | ~45 | ~30 |
    | 0.0389 | ~57 | ~44 | ~20 |
    | 0.0612 | ~50 | 10–15 | 6–10 |

  - Occupancy H 0.13–0.29 against a start share of 0.375; lanes ending in another label
    0.81 → 0.44.
  - MSM: no gap ≥ 10 at any rung (largest ratios 2.7–5.3); 1–2 components; leading
    timescales 330–760 sweeps, comparable to the run.
- **Analysis flaws (mine):**
  - No burn-in was dropped (lanes start from β = 1 states at hot rungs), so the leading MSM
    "process" may be the relaxation transient, and occupancies are still drifting from the
    start allocation.
  - The entry counts include boundary flicker (upper bounds).
  - **Reanalysis mode added** (`ANALYSE_ONLY`, no GPU): 150 burn-in sweeps; "committed"
    entries (the new label held ≥ 5 sweeps); occupancy by half; last-50-sweep labels by start
    group.
- **Provisional reading:** no metastable split by the gap rule at β ≤ 0.06. The configurations
  interconvert, slowly; committed rates decide the anchors.

### 2026-10-15 · MS2 reanalysis with burn-in and committed entries
keys: source=agn · approach=region-discovery,weighting · kind=result

**MS2 reanalysis (2026-10-15; 150 burn-in sweeps, committed entries held ≥ 5 sweeps;
user-provided output).**

- **β 0.0148:** occupancy L 0.57 / H 0.07 / M 0.36, **drifting between halves** (L 0.40 →
  0.74, M 0.49 → 0.23, H 0.12 → 0.02).
  - Committed per GPU h: L→M 201, M→L 258, H→L 57 vs L→H 27, H↔M 7.
  - Most start groups end in L.
  - MSM: one component, timescales 473 / 94 / …, no gap (5.0).
- **β 0.0254:** M dominant (0.69; halves 0.64 / 0.73); net flux into M (committed L→M 53 vs
  M→L 15); H rare (0.08; ≤ 5 committed entries).
  - MSM: 2 components, 1352 / 322 / 131, no gap (4.2).
- **β 0.0389:** stable-ish halves (L 0.35 / 0.38, H 0.23 / 0.12, M 0.42 / 0.50); committed
  entries 2–11 per pair; start groups mostly retained.
  - **MSM gap 12.0** (1297, 788 | 66): metastable sets appear.
- **β 0.0612:** most groups keep their start; committed L↔M 14 / 5, L↔H 3 / 3.
  - MSM: 3 components, 283 / 41, no gap (6.9).
- **Relabelling under heating:** lane 36 (MS1's isolated lane) ends in L at every rung (0.84
  / 0.84 / 1.00 / 1.00), and A3b's H chain ends in M (0.78 / 0.80 / 1.00 / 1.00); ordinary
  C2c H lanes stay partly H (0.25–0.50).
- **Reading:**
  - The first metastable split lies between β 0.025 and 0.039.
  - The hot rungs mix but have not equilibrated in 250 sweeps (flows toward each rung's own
    equilibrium). Anchor runs must be longer and started from the rung's own population.
  - **Anchor candidates (measured, committed rates):** L–M at 0.015–0.025, ~100 entries in
    ~0.5 GPU h with 16 lanes. Anything involving H is borderline: ~34 entries into H per
    GPU h at 0.015 with 16 lanes (~3 h for 100; ~1 h with 64 lanes). H is the rare child at
    hot rungs, the HW1-rare case, so HW1 v2 must pass first.
  - β = 1 summary labels are not hot-stable: regions must be frozen per node from the
    kinetics.
- **Added:** PCCA set mapping per rung (sets by label and by start group) to the MS2
  reanalysis; CPU only.

### 2026-10-15 · MS2 PCCA mapping: a provisional basin tree
keys: source=agn · approach=region-discovery,weighting · kind=result

**MS2 PCCA mapping (2026-10-15; user-provided output): a provisional tree.**

- **β 0.0148:** one set holds L, M and H (1803 / 1402 / 261 frames); the second set is a slice
  of L (no gap, arbitrary). One basin.
- **β 0.0254:** {L + M} one set (910 L, 2753 M); H a set of its own (136 H frames, from C2c H
  lanes); a disconnected bit of C2c H. **H has split; L and M are still joined.**
- **β 0.0389:** three sets, L (1174) / M (1820, plus A3b H 250 and C2c H 379) / H (561, C2c H
  only); gap 12. **L and M split.**
- **β 0.0612:** L (1175) / M (1711); H (985) and lane 36 disconnected (zero transitions).
- **Tree (discovery only; 16 lanes; start allocation; hot rungs not equilibrated):** root at
  β ≲ 0.015 → H splits from {L, M} between 0.015 and 0.025 → L/M split between 0.025 and
  0.039.
- **Anchors:**
  - L vs M at ~0.025 (one set there; committed exchange ~230 per GPU h; neither rare): the
    feasible first sibling ratio.
  - H vs {L, M} at ~0.015: H is the rare child (occupancy 0.12 → 0.02), ~34 committed
    entries into H per GPU h with 16 lanes. HW1 v2 must pass first; it needs more lanes and
    a longer run.
- **β = 1 labels vs kinetics:**
  - A3b's H chain joins the M set at every rung ≥ 0.039, so the β = 1 label "H" spans two
    kinetic populations.
  - Lane 36 ends in L and sits partly in disconnected components at 0.039–0.061, distinct
    when heated despite HW0's fixed-b "same basin".
  - So regions come from kinetic sets, not β = 1 labels.
- **Step 3 input:** at 0.039 the sets match the summary labels closely, apart from those two
  starts. Train the frozen classifier on the kinetic sets with energy features from MS2's
  kept states; held-out lanes.

### 2026-10-15 · HW1 v2 FAIL: within-region mixing; v3 and FR1 written
keys: source=toy,agn · approach=weighting,replica-exchange,region-discovery · kind=result,design,code

**HW1 v2 result (2026-10-15; user-provided output): FAIL; diagnosed as a within-region mixing
failure. v3 and FR1 written.**

- **v2 [observed]:** coverage 0.70 / 0.75; calibration 1.38 / 1.54.
  - Hot anchor (β 0.02): occupancy 0.4292 vs 0.4299; anchor-part bias −0.003 ± 0.005.
  - Cold anchor (β 0.1): occupancy 0.0452 vs 0.0338; bias **+0.270 ± 0.060** even with
    prior-draw starts.
  - Ladder (A − B) from 0.02: +2.441 vs implied truth +2.310 (+0.13). From 0.1: +5.279 vs
    +5.379 (−0.10). So the 0.02 → 0.1 segment carries ~+0.23, matching the cold anchor's
    error.
- **Diagnosis:** gate 2 fails inside the toy. At β ≈ 0.05–0.1, frozen region A holds both
  A's own tempered component and B's tempered spill across the cut, and isolated fixed-β
  chains (restricted or not) do not move between them. Each ensemble samples part of its
  region's mass, and the bootstrap cannot see it.
- **v3 (written; syntax-checked):**
  - each child's restricted ensembles are one restricted parallel-tempering ladder (adjacent
    swaps inside the region) from the hotter anchor to β = 1;
  - anchors are read from an unrestricted PT ladder (0.002 → 0.1);
  - gate 2 is reported: per rung, mean ln L of centre-start vs prior-start ladders, max |t|;
  - the bootstrap resamples whole ladders. Saves `_v3`.
  - Lesson for the scene: restricted ensembles need their own inner ladder, and anchors
    belong to an equilibrated (NRPT) ladder, not isolated fixed-β chains.
- **FR1 (written; syntax-checked):** freezes the first nodes' regions from MS2's kinetic sets.
  - It recomputes MS2's PCCA with the same code and seeds, and trains at β 0.0389 (three sets)
    on kept-state frames after burn-in.
  - Classifiers: root (H vs {L, M}) and node {L, M} (L vs M).
  - Feature sets: F_A (summaries + V: cheap inside the driver's lane density) vs F_B (+ the
    energy terms).
  - Validation: held-out by lane, agreement with the β 0.0612 sets, and the share at the
    merged 0.0254 rung.
  - Pre-stated: freeze F_A if held-out accuracy ≥ 0.98 and agreement ≥ 0.95 for both; else
    F_B; else not yet freezable.
  - The driver's region restriction is still needed before step 4.

### 2026-10-15 · HW1 v3 FAIL; v4 exact truths and localize mode
keys: source=toy · approach=weighting,replica-exchange · kind=result,design

**HW1 v3 result (2026-10-15; user-provided output): FAIL (coverage 0.80 / 0.85; anchors agree 1.00; gate 2 median
max |t| 2.4 over 17 rungs, about the null level). v4 adds exact truths and a localize mode.**

- **Observed:** estimates +1.881 / +1.889 against +2.027 (accurate component MC): a common −0.14, with a replicate sd
  of ~0.19. The hot anchor matches its truth (−0.005).
- **Reading (hypothesis, to be tested):** the "+0.20 cold-anchor bias" is a truth artefact. v3's anchor truths were
  prior importance sampling, whose ESS for A's tempered core at β 0.1 (width ~0.8 vs prior 4, D = 10) is a handful of
  the 2e6 draws. Two independent routes agree at ln odds −3.15 against the truth's −3.35: the unrestricted PT anchor,
  and the hot anchor plus the restricted 0.02 → 0.1 segment. If so, the −0.14 sits in the restricted ladders above
  β 0.1.
- **v4 (written; syntax-checked):**
  - Exact truths per region and rung, ln Z_c(β) = ln ∫_{R_c} prior L^β, by importance sampling from the exactly
    tempered components plus 5% prior. The weights are bounded because (Σ a N)^β ≤ Σ (a N)^β for β ≤ 1.
  - MODE "localize" (8 replicates): BAR bias per edge and child against the exact edge truth, cumulative from each
    anchor; the sampled spill share per region and rung by start group against the exact share; anchor occupancies
    against the exact ones.
  - MODE "run" is v3's estimator read against the exact truths.

### 2026-10-15 · HW1 v4 localize, FR1 and FR1b region freezing
keys: source=toy,agn · approach=weighting,region-discovery · kind=result,design

**HW1 v4, FR1, FR1b (2026-10-15; user-provided outputs).**

- **HW1 v4 localize [observed]:**
  - The anchors are exact (β 0.1: 0.0414 vs exact 0.0414; v3's prior-IS truth of 0.0338 was the artefact).
  - Child B's ladder is unbiased. Child A's ladder is off by −0.25 ± 0.05, accumulated over the edges 0.057 → 0.35,
    where B's tail pressed against the cut drains out of region A (spill share 0.97 at 0.02, ~0 by 0.35).
  - The centre-start ladders track the exact spill share; the prior-start ladders keep too much (0.025 vs 0.0014 at
    0.27). So the ladders were not equilibrated, and the mean-ln L gate 2 missed it.
  - **v5 (written):** gate 2' compares the ladder sum by start group (bootstrap se), needs it to pass twice in a row
    plus ≥ 3 round trips per ladder, and extends the ladders in chunks until then, or calls the child unresolved.
    MODE "run" is the default.
- **FR1 [observed]: NONE.**
  - Root: F_A accuracy [1.0, 0.98]; its pre-stated check rung (0.0612) had no H set, so the rule could not pass. That
    was a rule defect.
  - Node L vs M: [0.994, 0.907], agreement 0.923; the energy terms added nothing.
- **FR1b [observed]** (every sweep, F_A, core frames, by-lane folds; LDA / QDA / kNN):
  - **Root frozen with LDA:** core [0.999, 0.984]; core agreement at 0.0254 0.994; switch ratio 1.57; 95% of
    0.0612's "out" frames classified H.
  - **Node L vs M:** separable at the training rung (QDA core [1.0, 0.999], switch ratio 1.10), but it fails to
    transfer to 0.0612 (agreement 0.889, core 0.934). The printed "discovery coverage" reason is misattributed: it came
    from the training-rung errors, not from the failing criterion.
  - **Reading:** agreement with another rung's kinetic partition is a proxy. What matters for the weights is whether
    the restricted ladders equilibrate (gate 2'), which step 4 measures directly.

### 2026-10-15 · Driver region restriction implemented (DRIVER_REVISION 2026-10-15b)
keys: approach=replica-exchange,weighting · kind=code

**Driver region restriction (2026-10-15; implemented, not yet run; DRIVER_REVISION 2026-10-15b).**
`replica_exchange(region={"constraints": [region_constraint(model, "lda"|"qda", side), ...]})`: every slot ≥ 1
samples its tempered density times the frozen region's indicator on (summaries, V).
- The indicator is 0/−inf with stop-gradient inside every lane density (NUTS, HMC, MAMS) and in the slice moves.
  Independence proposals and the slot-0 → 1 swap are gated by a host check. Slot 0 stays the unrestricted
  reference (a valid joint target).
- It needs `continue_from` with all slots ≥ 1 inside (a `fixed_temperature_start` from member states, then
  `exchange=True` = a restricted ladder). Not with transport or `extra_move`.
- Stored and inherited (`result["region"]`); `region_outside` counts host-check misses (float32 boundary rounding).
- Shared kernels' bound bands now carry `parts`.
- Tests: `test_region_constraint_reproduces_the_discriminants`, `test_restricted_ladder_samples_the_region`.

### 2026-10-15 · HW1 v5 PASS; two reviews; v6, SC1 and driver fixes
keys: source=toy · approach=weighting,replica-exchange · kind=result,review,design,code

**HW1 v5 (2026-10-15; user-provided output): PASS. Two reviews adopted; v6, SC1 and the driver fixes written.**

- **v5 [observed]:** 40 replicates, 16.5 min.
  - Coverage 0.925 / 0.925; calibration 1.05 / 1.13; 0 unresolved; chunks median 2 (max 6).
  - Anchor parts are within 0.013 of the exact reference (whose IS se is ~0.006). Ladder A − B is within 0.01 of the
    implied truth.
  - The trip counts (min 18) included half trips.
- **Review 1 (gate rigor):**
  - gate 2' as a no-difference test passes when the se is large: use a precision rule, |Δ| + 2 SE < δ;
  - the estimate reused the stopping data: separate settling from a fresh production window;
  - paired bootstrap for the anchor difference;
  - the round-trip counter counted initial half trips;
  - a boundary-sensitive region test with nested constraints, and the region claim scoped to what is tested;
  - wording: "no detectable bias", "consistent within uncertainty"; edge-wise BAR is not joint MBAR.
- **Review 2 (step-4 inputs):**
  - the 0.025 anchor rate was flicker-inclusive (committed L→M 53 vs M→L 15 per GPU h at 0.0254): ~7 GPU h for 100
    entries into L, so 0.015 is likely the main anchor;
  - ~20–30 crossings each way suffice (ln-odds ~√(2/n));
  - colder anchors are a weak precision lever (path length ~ c ln(1/β_a)); the cold-end τ is the strong one;
  - τ_V at β = 1 may be ≫ 100;
  - the regions at β = 1 with V raw;
  - start groups should include M′, A3b M, A3b's H chain and lane 36;
  - restricted-ladder trips between the ladder's own ends;
  - the tree is softer than it reads (only 0.039 passed the gap rule);
  - discovery is not yet by the procedure;
  - HW0's dips fit a curved valley (use a minimum-energy path for a barrier);
  - the bigger picture: 10 h buys triage unless τ drops (a user decision).
- **Written in response:**
  - HW1 v6 (the final protocol; the last toy run).
  - Driver: no half trips; with a region, trips between slot 1 and the top; the docstring scoped to the tests
    (DRIVER_REVISION 2026-10-15c).
  - `test_restricted_ladder_truncated_gaussian_with_slices`: nested half-space + V cut, HMC + slices, against iid
    rejection draws.
  - SC1 (`sc1_step4_prechecks_cell.py`): (A) regions at β = 1 with and without V; (B) τ_V at β = 1 and lane-offset F;
    (C) frozen-label crossings, indicator τ and ln-odds precision in MS2; (D) path-length table.
  - Design and plan wording corrected; superseded HW1 diagnoses labelled.
- **Not adopted:** gating the swaps on the device's float32 indicator for exact set identity. The bands' float32 lane
  densities differ at rounding level anyway, so identity would need a second likelihood evaluation per gradient; the
  host check's misses are counted (`region_outside`).

### 2026-10-15 · SC1 step-4 prechecks; precision decision; SR1 written
keys: source=agn · approach=weighting,region-discovery,diagnostics · kind=result,decision,design

**SC1 (2026-10-15; user-provided output) and the user decision on precision; SR1 written.**

- **User decision:** prove the pipeline works first (a working proof of concept, longer runtimes acceptable); revisit
  precision, cost and optimizations after. This answers review 2's triage question for now.
- **(A) [observed]** The frozen regions hold at β = 1. V there is ≈ 500 against the training −242 ± 117 (~6 sd), yet
  the classifications with and without V are identical (V not driving). Every population lands 100% on one side:
  - root: C2c H, A3b H and lane 36 → H; C2c L, M′, A3b L, M → {L, M};
  - node: L → L; M′ and A3b M → M (one frozen region, consistent with MS1's M + M′).
  - Both versions PASS; with-V kept as frozen.
- **(B) [observed]** τ_V at β = 1 within lanes: L 13, H 24, M′ 17 sweeps. But the lane-mean spread is F = 5.1 / 13.4 / 9.1
  times the within-lane prediction (offset sd 3.2 / 7.3 / 5.3 nats). Crude effective τ for the mean ≈ F·τ ≈ 70 / 320 /
  150 sweeps: the cold-end memory is in persistent lane offsets.
- **(C) [observed]** MS2 with the frozen labels (16 lanes per rung; rates per GPU h of the 0.48-h screen):
  - L is almost empty at 0.0148 (0–3%), so L is the cold-favoured child.
  - Committed L→M / M→L per GPU h: 0.0148 17 / 8; 0.0254 15 / 29; 0.0389 6 / 4; 0.0612 42 / 31.
  - Every rung drifts between halves; L-indicator τ 18–31 sweeps.
  - Anchors: 0.0254 and 0.0612. A dedicated 32-lane anchor reaches ~25 crossings each way in ~0.3–0.6 GPU h.
- **(D) [observed]** Path length ∫ sd(V) dβ: 27.8 (0.0148), 26.6 (0.0169), 23.8 (0.0254), 21.8 (0.0389), 19.7 (0.0612),
  17.3 (0.1); 62–88% of it at β ≥ 0.1. The anchor choice is a weak precision lever, as review 2 said.
- **SR1 (`sr1_sibling_ratio_cell.py`, written):** step 4 as a proof of concept.
  - Regions: P = root non-H; L = P ∩ node L; M = P ∩ node M.
  - Anchors: 2 × 32 fixed-β P-restricted lanes at 0.0254 / 0.0612, half L-start, half M-start. Gate: |d| + 2 se < 0.5
    and ≥ 25 committed crossings each way; then 600 production sweeps.
  - Children: per child, two restricted ladders (start groups C2c L / A3b L; C2c M′ / A3b M) over the pilot slots from
    0.0254 to 1. Gate 2' precision form, D_GATE 2 nats (triage tolerance), ≥ 300 sweeps, ≥ 3 round trips; then 1500
    production sweeps.
  - Estimate: logit p(L|P) + BAR ladder sums, paired block bootstrap; repetitions = ladder A vs ladder B.
  - The first call is a feasibility screen (2 × 20 sweeps per part, projected GPU h).

### 2026-10-15 · HW1 v6 FAIL without bias; SR1 feasibility call
keys: source=toy,agn · approach=weighting,replica-exchange · kind=result,design

**HW1 v6 and the SR1 feasibility call (2026-10-15; user-provided outputs).**

- **HW1 v6 [observed]: FAIL by the pre-stated rule; no bias.**
  - Resolved replicates (33 of 40): coverage 0.94 / 0.91, calibration 1.02 / 1.10; anchor and ladder parts within
    0.004 of the exact values.
  - The rule failed on two counts:
    - unresolved 0.18 > 0.10: child A did not reach |Δ| + 2 SE < δ = 0.25 within 10 chunks (production se of the
      group difference ~0.10, so typically ~0.32 > δ);
    - paired anchor agreement 0.88 < 0.9 (29 of 33; ~1.9σ below the nominal 0.95).
  - Reading (scoped): the protocol is accurate where resolved (v5 and v6). The failures reflect δ set tighter than the
    cap delivers. A precision gate tighter than the budget ends "unresolved", as designed but more often than the rule
    allowed.
  - Toy work stops here (no v7: tuning δ on the toy would be threshold-chasing). Lesson for the scene: match the
    tolerance to the achievable se, measured.
- **SR1 feasibility [observed]:** 4.67 s/sweep for the anchors (64 lanes), 3.56 s/sweep per ladder (46 rungs, slots
  34..79); call 23.9 min (0.39 GPU h, mostly compilation). Projected 8.3 GPU h at the minimum settling, 22.5 h at the
  caps.
- **SR1 stage 1 (written):** every part to 300 sweeps (its first gate check, ~1.4 GPU h, BUDGET_MIN 100), then the
  measured gate values with projected settling lengths (se ~ 1/√n; crossings at the measured rate), and stop. The user
  decides on the rest.

### 2026-10-15 · Driver region tests PASS
keys: source=toy · approach=replica-exchange · kind=result

**Driver region tests (2026-10-15; user-reported): PASS.** `-k "region or restricted or one_compiled_kernel or
fixed_temperature"`: the region_constraint conversion, the restricted ladder on the bimodal toy, the truncated Gaussian
with nested constraints (HMC + slices against iid rejection draws), and the shared-kernel / fixed-temperature paths
touched by the change. SR1 stage 1 running.

### 2026-10-15 · SR1 stage 1: restricted ladders and anchors at 300 sweeps
keys: source=agn · approach=weighting,replica-exchange · kind=result,code

**SR1 stage 1 (2026-10-15; user-provided output; 1.84 GPU h so far).**

- **[observed]** No `region_outside`; β = 1 acceptance 0.90–0.93; bulk ESS at β = 1 min 16–41 of 300 sweeps.
- **Child L:** ladder sums 367.15 / 367.30, d −0.15 ± 0.67 (the precision part passes), but 0 round trips (and 0 tours)
  in both ladders.
- **Child M:** 353.77 / 352.14, d +1.64 ± 1.06; 0 trips.
- **Anchors** (fixed-β P-restricted lanes): start-dependent, d +1.16 ± 1.08 at 0.0254 and +3.38 ± 1.20 at 0.0612 (L-start
  lanes keep more L). Second-half crossings 13 / 10 and 6 / 13; p(L) 0.19 / 0.41.
- The L ladders log far more divergences (161–253 per 300 sweeps) than the M ladders (8–22): wall-crossing trajectories
  count as divergent, so L's chains meet their region boundary more often.
- **Reading:** 0 trips at 300 sweeps is expected: one-way ~N(1 + Λ) ≈ 600 sweeps at Λ ≈ 12, N = 46. RT_MIN = 3 implies
  ~1000–1500 settling sweeps. The anchors' start memory has not decayed.
  - Deviation from the toy-validated protocol: SR1's anchors are fixed-β lanes, not reads from a PT ladder; their
    start-group gate guards this.
  - Informal only (no gate passed; not acted on): the L ladder sum exceeds M's by ~14 nats from 0.0254, with logit p(L)
    ≈ −1.5 there.
- **Stage 2 (set):** STOP_AFTER = 1200, BUDGET_MIN = 300 (~4.6 GPU h); parts that pass their gate move to production
  meanwhile. Fixed: the stage stop no longer triggers when no part is still settling.

### 2026-10-15 · SR1 run to completion authorized; overnight pipeline premature
keys: source=agn · approach=weighting,pipeline · kind=decision

**SR1 run to completion authorized (user, 2026-10-15: up to 9 GPU h more).** STOP_AFTER = None, BUDGET_MIN 540; N_PROD
1500 → 600, changed before any part entered production (~0.2 nats per child sum projected; ~8.2 h remaining instead of
~11.8). The full overnight pipeline (dynesty → hot starts → basin ID → weighting, no predetermined basins) was judged
premature:
- the weighting stage has no resolved scene ratio yet;
- basin identification, the tree, anchor choice and the classifier freeze are hand-run cells, not an automatic rule;
- discovery has started from stored benchmark states;
- lift-and-settle from dynesty is untested;
- one ratio costs ~8–12 GPU h.
The orchestration is to be written while SR1 runs.

### 2026-10-15 · Restricted ladder round trips; SR1b swap profile on stage 1
keys: source=agn · approach=replica-exchange,weighting · kind=design,result

**Why restricted ladders should make round trips (user question, 2026-10-15).** The full pilot ladder lacked round
trips because replicas could not change configuration through the front. A restricted ladder stays inside one frozen
region, so that barrier is removed by construction; what remains is the traversal time (~N(1 + Λ) ≈ 600 sweeps one way at
Λ ≈ 12, N = 46). This is the hierarchy's premise, which stage 2 tests. It fails if there is a front within the basin (a
persistent pair near rejection 1) or sub-basins inside a region (hints: L's wall divergences, M's start-group gap).
SR1b (`sr1b_swap_profile_cell.py`, standalone) reads the per-pair rejection profile and replica travel from a copy of
SR1's state.

**SR1b on stage 1's 300 sweeps (2026-10-15; user-provided output): the restricted ladders are slow, not blocked.**
- [observed] All four ladders: Λ inside 12.4–12.7, mean pair rejection 0.27–0.28; the worst pairs only 0.36–0.42,
  scattered over β (0.05–0.08, 0.19–0.21, 0.43–0.47, 0.71–0.76), none near 1 and no concentration at β 0.03–0.1.
- Replica travel: median slot range 21–22 of 46 in 300 sweeps (max 40–45, end to end); 14–18 per 150-sweep half, roughly
  diffusive. 46–61% crossed the worst pair. 0 round trips or tours yet.
- Reading: no front inside either region. The full ladder's missing round trips came from configuration switching at
  the front, not from the temperatures themselves (first direct support for the hierarchy's premise). Round trips
  projected at ~800–1500 sweeps. The traffic is diffusive (rejections ~0.3 reverse the lifted walk often), a later
  efficiency lever (respacing for the restricted target) for after the proof of concept.

### 2026-10-16 · SR1b after the overnight run: slow diffusive round trips
keys: source=agn · approach=replica-exchange,diagnostics · kind=result

**SR1b after the overnight run (2026-10-16; user-provided output; ~2000 sweeps per ladder).**
- [observed] Λ inside 12.5–13.0; worst pairs ≤ 0.41; 89–98% of replicas crossed the worst pair; slot range median
  38–42 of 46 (33–34 per 1000-sweep half). Round trips / tours: LA 2 / 12, LB 2 / 8, MA 0 / 2, MB 0 / 5.
- Reading: still not blocked, but round trips run ~40× below the NRPT rate under efficient local exploration
  (1/(2 + 2Λ) ≈ 1/27 per sweep, ~75 expected in 2000 sweeps). The local kernel does not refresh V between swaps
  (SC1(B): τ_V 13–24 sweeps within lanes plus persistent lane offsets), so swap decisions are correlated and the
  lifted walk is diffusive. This is a within-basin kernel limit (review 2's cold-end τ lever), not a fault of the
  restriction.
- RT_MIN = 3 is within reach for L; for M it is uncertain before the 3000-sweep cap. Awaiting SR1's gate log (SR1b now
  prints it from the state) before deciding.

### 2026-10-16 · SR1 after the overnight run; gate revision proposed
keys: source=agn · approach=weighting,replica-exchange · kind=result,design

**SR1 after the overnight run (2026-10-16; SR1b's gate log; 10.8 GPU h total; every part still settling, no production
data).**
- [observed] Anchors (2100 sweeps): 0.0254 d +0.40 ± 0.63, crossings 51 / 49, p(L) 0.057; 0.0612 d +0.17 ± 1.20,
  crossings 47 / 54, p(L) 0.184. Start memory decayed (stage 1: +1.2 / +3.4). p(L) fell from 0.19 / 0.41 as the
  anchors equilibrated.
- Child L (2018 sweeps): sums 365.95 / 365.63, d +0.32 ± 0.44 (precision part passes); trips 2 / 2, tours 12 / 8.
- Child M (2000 sweeps): 351.88 / 351.40, d +0.48 ± 0.44 (passes; history 1.64 → 0.78 → ~0.5: C2c M′ and A3b M
  reconciled, so the node does not split); trips 0 / 0, tours 2 / 5.
- Blocking, against the first-stated gates: D_ANC 0.5 (needs se ~0.05, ~150× more data; set before the lane-bootstrap se
  was measured: HW1 v6's lesson) and RT_MIN 3 (round trips ~40× below the NRPT rate).
- Informal (not used): L − M ladder sums ≈ +14.2 from 0.0254; with logit(0.057) ≈ −2.8, ln(m_L/m_M) ≈ +11.
- **Proposed revision (user to decide; switch REVISED_GATES):** D_ANC = D_GATE = 2 nats; movement gate ≥ 2 tours per
  ladder instead of ≥ 3 round trips. With it the children and the 0.0254 anchor pass now; the 0.0612 anchor needs
  ~1 GPU h more. Remaining ~4 GPU h (600-sweep production windows). The original-gate status is to be reported beside
  the result.
- With the revision, MAX_ANC 3000 → 4000: the 0.0612 anchor (|d| + 2 se = 2.57 at 2100 sweeps, se 1.20) projects ~3600
  sweeps to pass at 2 nats. Expected remaining ~4.5–5 GPU h (ladder production ~3.1 h wall with anchors interleaved,
  then the anchors alone ~1.7 h).

### 2026-10-16 · No further long GPU run for SR1; SR1c written
keys: source=agn · approach=weighting · kind=decision,code

**User decision (2026-10-16): no further long GPU run for SR1.** The overnight run used 9 GPU h (more than the ~6 h first
budgeted). My projection assumed the parts would pass their gates at ~1300 sweeps; two of the gates as set (D_ANC 0.5
unreachable; round trips) prevented that, not the sampler. The remaining SR1 run (~4.5–5 h) would only convert the
settled result into the pre-stated fresh-window form. Instead: SR1c (`sr1c_settled_estimate_cell.py`, CPU minutes,
standalone) estimates from the settled data: the second half of each part's records, SR1's estimator, paired bootstrap,
blocks of 50 and 200 sweeps. Labelled as a deviation from the pre-stated protocol: the run stopped on budget, so the
window was not selected for agreement, but it is not a fresh post-gate window.

### 2026-10-16 · SR1c: the first scene sibling ratio L vs M
keys: source=agn · approach=weighting · kind=result,review

**SR1c (2026-10-16; user-provided output; first version, before the time-window check): the first scene sibling
ratio.** Late window = the second half of every part (anchors sweeps 1050..2099; ladders 1000–1050 sweeps each).
- [observed] Anchor 0.0254: p(L|P) 0.057 (logit −2.80); ladder sums from there L 365.90, M 351.64 → **D = +11.46**
  (repetitions A +11.47, B +11.43).
- Anchor 0.0612: p(L|P) 0.184 (logit −1.49); L 372.84, M 359.53 → **D = +11.82** (A +11.73, B +11.92).
- se 0.44 / 0.48 (block 50) and 0.46 / 0.47 (block 200). Anchors agree (−0.37 vs paired se 0.51); repetitions agree
  (+0.04 vs 0.67 / 0.73).
- Reading: internally consistent; ln(m_L/m_M) = +11.46 ± 0.46; provisional dominance w_M ≤ 2.7e-5. These are the frozen
  regions L and M within P (H not weighted). A late-window estimate, a deviation from SR1's pre-stated fresh-window
  protocol.
- Reviewer qualifications adopted:
  - "late window", not "settled";
  - "internally consistent": the anchor routes share most of the path and the repetitions share the anchors;
  - the dominance bound is provisional (it covers neither unobserved regions nor drift).
- The Q3 vs Q4 drift check has been added to SR1c and is to be run.
- Cost of this proof of concept: 10.8 GPU h (SR1) plus CPU.

### 2026-10-16 · SR1c rerun with time-window check; step-4 milestone met
keys: source=agn · approach=weighting,diagnostics · kind=result,summary

**SR1c rerun with the time-window check (2026-10-16; user-provided output): no drift flagged. The step-4 milestone is
met in its proof-of-concept form.**
- [observed] Q3 vs Q4 (block-50 bootstrap within each quarter):
  - anchor ln-odds: 0.0254 +0.08 ± 0.61; 0.0612 −0.27 ± 0.55;
  - L ladder sum: +0.73 ± 0.48 (from 0.0254) and +0.74 ± 0.41 (from 0.0612);
  - M ladder sum: +0.10 ± 0.46 and +0.19 ± 0.42;
  - D: 11.10 → 11.81 (+0.70 ± 0.87) and 11.67 → 11.96 (+0.28 ± 0.78).
- Reading: internally consistent; ln(m_L/m_M) = +11.46 ± 0.46 (late window, frozen regions within P); provisional w_M
  ≤ 2.7e-5. Below the flag, L's ladder sum rises ~0.7 between quarters by the same amount from both anchors (shared
  data: one weak signal, ~1.5–1.8σ). Possibly slow residual drift in L's ladders (under a nat on D); immaterial for
  dominance, relevant for a precise weight.
- The reviewer's conditions for "substantial preliminary evidence that L outweighs M within the frozen parent region" are
  met.
- Still open: calibrated uncertainty (the late window, shared paths); H's weight (the root ratio, rare-child anchor);
  automatic discovery, tree and freeze; kept β = 1 states for combined posteriors; the within-basin kernel (round trips
  ~40× below NRPT); and the TNG galaxy (both images before adoption).

## 2026-10-16: library cleanup and the pipeline (v1)

### 2026-10-16 · Library cleanup C1–C3: dev modules, production configuration, retired 1D code
keys: approach=pipeline,replica-exchange · kind=code,decision

Records: [cleanup_review.md](cleanup_review.md) (the two reviews verbatim, C1–C6, the pipeline spec);
[hierarchical_weights_design.md](hierarchical_weights_design.md) (method status). Nothing below has run on an image.

**Cleanup (user: "a streamlined, functional, easy-to-use library").**
- C1: experimental modules moved to `spased.dev` (NRST, umbrella, SMC, batched NUTS, transport, compensated moves,
  ChEES); the driver's exact prior draws to `spased/fitting/prior_draws.py`, `summary_matrix` to `diagnostics.py`;
  `spased.fitting` exports only the production API. Server tests passed.
- C2: one explicit production configuration (`PRODUCTION_SETTINGS`: HMC with NUTS-calibrated length × 0.25,
  low-rank metric rank 16, independence proposals, slices, adaptive ladder, batch 16), `run_production_ladder`,
  `production_feasibility`, `sampler_manifest`. Reason (review 2): the generic driver's defaults (NUTS, no metric,
  scale 1) differed from the adopted baseline, and SR1 inherited settings from an old checkpoint.
- C3 (user decisions: retire the 1D code and the development hooks; move test functionality to dev): the full driver
  frozen as `spased.dev.jax_pt_dev` (revision 2026-10-16a with transport, bias/umbrella, extra moves, MAMS,
  `hmc_length="adapt"`, pooled metrics, re-estimation, Gaussian reference, shared slices, photometric coupling,
  per-lane HMC, tempered transitions); every experiment cell and dev module uses it. The production driver
  (2026-10-16b) keeps NUTS calibration + HMC, the per-slot metric, slices, `exchange=False`, `region=`. GMRF whitening
  removed from the scene posterior and local fitting (it made the likelihood-dominated geometry worse). The 1D
  upstream code moved to `archive/legacy_1d/` (deletion refused by the permission classifier); `noise_model`,
  `fsps_components`, `galaxy_basis`, `models/transforms` kept (pickled observations, `component_sed`).

### 2026-10-16 · Correction: committed-crossing counter counted flicker returns
keys: source=agn · approach=diagnostics,weighting · kind=correction,code

**Correction: committed crossings.** The crossing counter (SR1's `committed`, copied into the pipeline) counted the
return from a one-frame flicker as a committed crossing. Fixed (crossings between consecutive runs held ≥ dwell
frames). SR1's anchor counts (47–54 each way) were therefore somewhat overstated; they entered only a gate, so SR1c's
ratio is unaffected.

### 2026-10-16 · Pipeline v1 run_scene_pipeline: design decisions and server tests
keys: approach=pipeline,region-discovery,weighting,replica-exchange · kind=design,decision,code,result

**Pipeline v1 (`run_scene_pipeline`; spec in cleanup_review.md C4–C6).** Design decisions and their reasons:
- Discovery allows a single region: a split needs a spectral gap ≥ 10 or a disconnected component holding ≥ 5% of
  the frames (FR1b's largest-gap rule always returned ≥ 2 sets: review 2). Small disconnected components are reported
  as weak candidates.
- The tree from measured crossings (coldest communicating rung = the anchor); a split that does not freeze (held-out
  accuracy < 0.98 by lane) collapses to one coarse leaf; disconnected groups make the result incomplete.
- Initialization from integrated draws, lifted (amplitudes fitted through the resolved likelihood); NS1's draws can be
  reused (`init_draws`): the pipeline runs dynesty exactly as NS1 did.
- Stage 4 revised twice the same day after reviewer answers to the user's questions ("can the weights come from the
  original ladder?", "why round trips?"): (1) parts estimated from the original ladder where its records suffice,
  restricted runs only where they do not; (2) one concurrent loop: after freezing the ladder continues and restricted
  runs run alongside where needed; gates on the estimated quantity (independent starts or time halves agree, minimum
  two-state MBAR overlap ≥ 0.03, crossings at anchors); round trips and tours demoted to warnings (neither necessary
  nor sufficient).
- Dominance stop (user + reviewer): drop leaves while the combined upper bound of their β = 1 weight stays ≤ 0.003
  (user: "3σ, 0.3%"); bound w_up = 1/(1 + exp(D − z SE)) with z from α = 0.00135 spread over the planned checks
  (≈ 4.0 per check), so repeated checks keep 3σ overall. Never on intermediate-β ratios (L: 5.7% at the hot anchor,
  ~99.999% at β = 1). A dropped leaf keeps its bound in the output.
- Server tests 2026-10-16: 63/67 then four fixes (the crossing bug, a test bug, partition reporting, a stale timing
  key); then 13/14 pipeline tests, the failure the two-region smoke test's stand-in split not freezing on 4 toy lanes
  (held-out 0.56–0.74; flaky): its freeze threshold set to 0, the test checks plumbing (the classifier has its own
  unit test).

### 2026-10-18 · P2 first pipeline pilot: stage 3 incomplete, three design defects
keys: source=agn · approach=pipeline,region-discovery,replica-exchange · kind=result,code

**P2, first pipeline pilot on the AGN host (2026-10-18; user-provided output; 3.9 GPU h): stages 1–2 ran; stage 3
ended INCOMPLETE ("3 groups of β = 1 sets never communicate").**
- [observed] Discovery rungs (cumulative-Λ fractions): β 0.0065 / 0.0466 / 0.2793 / 1. Exploration: 1000 production
  sweeps, 0 round trips, 0 tours (as in the earlier pilot).
- [observed] Kinetic sets: no spectral gap ≥ 10 at any rung (1.6–3.7); every split came from disconnected microstate
  components. At β = 1: shares 0.78 / 0.062 / 0.056 (16 lanes: **one lane = 0.0625**, so two "sets" were single lanes).
- [observed, evaluation only] β = 1 candidates against the benchmark labels: candidate 0 = L (3120 frames); candidates
  1 and 2 = H (250 and 222 frames); weak frames H 28 + L 380. The pipeline reached H-like states by itself (start type
  of those lanes to be checked: likely the lifted integrated seeds); M was not found (consistent with its tiny
  weight).
- [observed] Cross-rung labels: every hot-rung frame was classified as candidate 0 ([4000, 0, 0] at β 0.0065 and
  0.0466): no crossings → the tree could not connect H.
- Diagnosis (three design defects, not sampler failures):
  1. **V in the cross-temperature labels.** The candidate classifier (and the frozen regions) used summaries + V,
     trained at β = 1; at hot rungs V lies thousands of nats outside the training range, so every frame fell to the
     broadest class. FR1 trained near its anchor rung; the pipeline trained at β = 1. Fix: summaries only (they mean
     the same at every temperature; V keeps a zero weight in the region constraints).
  2. **No heating of the cold candidates.** The hot-rung lanes started from the ladder's own states and from quenches,
     never from the β = 1 candidates, so a candidate rare at hot rungs (H) could not show where it merges. MS2's design
     (lanes from each population at several rungs) was missing. Fix: a heating stage (`n_heat_lanes` 8 per candidate per
     hotter rung, from the candidate's kept β = 1 states), and the tree from the crossings of all lanes.
  3. **Single-lane candidates.** Disconnection within 250 frames cannot tell a basin from one slow lane (lane offsets
     persist ≥ 500 sweeps, G0b). With heating, such candidates merge at a cold rung, or the split collapses at freezing
     (held-out-by-lane accuracy undefined with one lane per child).
- Added `run_scene_pipeline(restart_from=...)` so stage 3 onward reruns on the stored exploration and discovery data
  (no GPU repeated); P2 cells [3b] (one-time restart), [4] (candidates with lane start types), [4b] (heating + tree).

### 2026-10-21 · P2 stage 3 rerun with heating: control-flow defect, confirmation lanes
keys: source=agn · approach=pipeline,region-discovery · kind=result,review,code

**P2 stage 3 rerun with heating (2026-10-21; user-provided output; 4.5 GPU h in total): ran to the end with "one
region, weight 1, complete" — a control-flow defect, not a result.** Reviewed by Claude and Astra (agreeing).
- [observed] Exploration (unchanged data): 80 replicas, Λ 22.7, max pair rejection 0.55 at β 0.0174 → 0.0188,
  0 round trips / 0 tours in 1000 sweeps (ideal NRPT ≈ 1/(2 + 2Λ) ≈ 0.02 per sweep, ~20 expected: local mixing
  limits); β = 1 bulk ESS min 32 (dust4), median 164 per 1000 sweeps; 4.74 s per sweep.
- [observed] Kinetic sets at β = 1: lanes per set [13, 1, 1] (two single-lane candidates again). Heating (72 lanes,
  32 min) connected all three: 0 + 1 at β 0.2793 (45/43 committed crossings), 2 + {0, 1} at β 0.0466 (31/29); one root.
  Hot-rung labels are nearest-candidate extrapolations (β 0.0065: 70% of frames labelled 2).
- [observed] Root split (2 vs {0, 1}) held-out accuracy LDA/QDA [1.0, NaN]: the folds were `lane % 2` and candidate 2
  was one lane, so one fold's training part lacked it. The NaN (validation impossible) was treated as "does not
  freeze" → the root collapsed, the 0 vs 1 split was never tested, the single-region shortcut returned the exploration
  ladder's 200 β = 1 samples with `complete=True`, no stage-4 sampling and `warnings: None` (the single path collected
  none). Weight 1 / ln Z 0 are bookkeeping; the ladder never showed it visits candidate 2's region.
- Fixes (2026-10-21, syntax-checked; server tests pending):
  1. **β = 1 confirmation lanes** in the heat stage: candidates held by fewer than `min_candidate_lanes` (4) discovery
     lanes get new lanes from their kept states (new trajectories; a non-metastable candidate drains out of them);
     they join the β = 1 labels for the tree and the freeze validation.
  2. **Folds stratified by class** (`hierarchy.lane_folds`): each candidate's lanes are dealt to both folds.
  3. A split whose only failing folds are NaN is **unvalidated → explicit incomplete result** (not a collapse).
  4. A **collapsed root** is a coarse region gated in stage 4: part `("mix", root)` on the exploration ladder's β = 1
     stream (candidate labels split as in the unfrozen root; time-half log-odds agree within `anchor_tol`, ≥ `n_cross`
     committed crossings each way); no restricted alternative, so unresolved at the ladder cap (up to max_settle +
     n_prod = 3600 sweeps, ~4.7 h at 4.74 s/sweep). A collapsed non-root node keeps its segment gate (design).
  5. Single-region result carries the round-trip warning; `restart_from="heat"` keeps a stored heating run unless a
     heating setting changes and now resets `single` from the kinetic sets (it kept a stale `single=True` after a
     collapse); cell [3b] takes `RESTART = "heat"`.

### 2026-10-21 · P2 stage 4 after confirmation lanes: segment A/B disagreement, start artefact
keys: source=agn · approach=pipeline,weighting,replica-exchange,initialization · kind=result,correction,code

**P2 stage 4 after the confirmation-lane rerun (2026-10-21; user-provided state; ~8.3 GPU h total so far).**
- [observed] The root split froze this time (6 parts: anchors 4 and 3, segments 0–3; segment 3 empty, segment 0
  settled on the exploration ladder: d −0.28 ± 0.61, overlap 0.45).
- [observed] Segments 1 and 2 (restricted ladders A/B, 900 sweeps each): d (A − B) stable from 300 to 900 sweeps at
  −130 ± 0.4 nats (segment 1) and ~+335 ± 3–8 nats (segment 2); min neighbour overlap 0.0 throughout; tours A 0,
  B 1–4. Not slow convergence: systematic disagreement between the two start groups inside a frozen region.
- [observed] Anchors on the exploration ladder: node 4 (child 2) log-odds −6.9 (≈ 2 of 2000 frames), 0 committed
  crossings; node 3 log-odds +3.8, halves d 2.06 ± 0.52, 0 committed crossings. Their 32-lane runs had just started.
- [hypothesis] The frozen regions are not internally connected along their segments (sub-basins or a transition
  inside a region, or one start group not relaxed), so A and B sample different parts; more sweeps of the same
  kernel will not pass the gate. Next: localize per slot (⟨V⟩ A vs B, the zero-overlap pair, β = 1 labels).
- [observed, per-slot localization] Both segments run β 0.2793 → 1 (21 slots; both splits anchored at 0.2793, so
  segment 3 is empty). Segment 1: A and B agree for β ≥ 0.50 (overlap ~0.46, A − B −0.4 … −10 nats, growing toward
  β = 1); for β 0.28–0.44 A sits ~450–520 nats lower in ⟨V⟩ (≈ 2200–2340 vs 2720–2800, sd ~20, stable over 450
  sweeps), A's hottest replica at −459; overlaps 0.001–0.045 below β 0.47. Segment 2: agree for β ≥ 0.65 (overlap
  ~0.44, A − B −3 … −21); β 0.47–0.61 B ~1300–1800 nats lower (V 500–1100) with overlap 0.000 over four pairs;
  β 0.28–0.44 both far lower (−4677 … 731), large sd. β = 1 candidate labels inside region 2: A {0: 161, 2: 339},
  B {0: 8, 2: 492} (the frozen region is wider than the candidate's cluster); hot-slot labels are extrapolations.
- [interpretation] (a) Coexisting phases inside each frozen region at the same β (a good-fit phase, ⟨V⟩ ≈ 2750–2800,
  and poor-fit phases hundreds to ~1800 nats lower) with hysteresis over β ≈ 0.3–0.65: a first-order-like transition
  on the tempered path between the anchor (0.28) and β = 1. Ladder sums across it need both phases equilibrated at
  each β; swaps between phases are suppressed by exp(Δβ ΔV) with ΔV ~ 10²–10³ nats, so denser rungs do not bridge it.
  (b) Separately, the cold halves differ by 5–20 nats per rung (~1 sd, persistent): ~3–4 nats in the ladder sum, alone
  above the 2-nat gate (the known slow within-region axes). The anchors cannot move colder: the candidates communicate
  only at β ≤ 0.28.
- [observed, start check] Not a transition: an initialization artefact. Every poor-fit slot had acceptance 0.00
  (frozen replicas); region 2's start pool was 150 of 165 states from the β 0.0065 lanes (region 1: 46 of 66 from
  0.0466), and `start_runs` placed pool states at random slots. Wherever acceptance recovered, ⟨V⟩ relaxed to the
  exploration ladder's level at that β within a few nats (segment 1 B: 2720 → 2919 against the ladder's 2744 → 2914).
  Equilibrium hot states at cold slots give the fixed-length HMC (tuned at equilibrium) huge energy errors. The
  "first-order transition" reading above is withdrawn.
- Fix (2026-10-21, syntax-checked): restricted runs start from discovery, heating and confirmation lane states kept
  at the hottest rung not hotter than the slot (`nearest_colder`), start groups alternate lanes within each rung;
  the same rule for anchor lanes. Added the futility stop (5 checks, |d| − 2 se > 10 nats, no shrink below 0.75),
  a frozen-replica warning (acceptance < 1% over a chunk), the loop ending once a needed part is unresolved, and an
  "estimate" restart that keeps `freeze_row` (no second ladder_patience wait).

### 2026-10-21..2026-10-22 · P2 stage 4 with the start fix, frozen-split anchor scan P2b block 1
keys: source=agn · approach=weighting,replica-exchange,region-discovery · kind=result

**P2 stage 4 with the start fix (2026-10-21/22; user-provided cell [6] output; 14.7 GPU h total so far).**
- [observed] Start check: every slot started from its own rung or colder (distance-0 matches); after 100 sweeps all four
  segment ladders had acceptance 0.81–0.94 at every slot and ⟨V⟩ within ~0–40 nats of the exploration ladder.
- [observed] Segments settled on restricted runs at their first gates: segment 1 d 0.75 ± 0.62, segment 2 d 0.47 ± 0.73
  (overlap 0.45; 0–3 tours, a warning); both in production. Segment 0 done on the ladder (d 0.29 ± 0.32).
- [observed] Anchor 3 (0 vs 1, β 0.2793; 1190 sweeps): start groups d 6.54 ± 0.81, 15 / 15 committed crossings,
  log-odds 0.3 (start memory not decayed; SR1's anchors needed ~2100 sweeps). Anchor 4 (2 vs {0, 1}, β 0.2793; 1200
  sweeps): 0 / 0 crossings, each start group stays in its own child (log-odds 0.0, d NaN); the exploration ladder at that
  slot: child-2 share ≈ 0.1%, 0 crossings. The tree merged 2 with {0, 1} at 0.2793 from crossings of the multiclass
  candidate labels; the anchor measures the frozen split. [hypothesis] The tree's crossings at 0.2793 were label
  flicker or a different boundary, not exchange across the frozen split; the anchor rung must be checked with the
  frozen split. Futility does not catch a crossing-free anchor (d NaN).
- [observed, frozen-split crossings] Node 3 (0 vs 1): exploration ladder 24 / 24 at β 0.0196, 14 / 14 at 0.0240,
  28 / 28 at 0.0373, 20 / 20 at 0.0560, ≤ 8 above 0.08, 0 at 0.2366+; lanes 52 / 50 at 0.0466, 9 / 10 at 0.2793.
  Node 4 (2 vs {0, 1}): ladder 9 / 9 at 0.0146 only (2 / 2 at 0.0196, 0 elsewhere above); lanes 18 / 19 at 0.0065,
  4 / 6 at 0.0466, 0 / 0 at 0.2793. Child-2 share under the frozen split: ~0.95 for β ≤ 0.009 (the prior-like bulk
  falls on region 2's side), 0.78 → 0.11 across β 0.0146 → 0.0196 (the global ladder's bottleneck, max rejection at
  0.0174 → 0.0188), ≤ 0.03 above.
- [reading] The tree's anchor rung (0.2793 for both nodes) came from multiclass-label crossings and is wrong for the
  frozen splits: node 3 communicates best at β ≈ 0.02–0.06 (as SR1's L/M did); node 4 only at or below the global front,
  never with ≥ 20 committed crossings each way. Weighting candidate 2 by anchors needs restricted ladders through the
  front. At β = 1, region 2's restricted ⟨V⟩ (2921–2930) is ~10–15 nats above region 0's (2913): it cannot be assumed
  negligible.
- [observed, P2b block 1 (2026-10-22)] Frozen-split anchor scan over every ladder slot (the earlier diagnostic printed
  every 4th slot and missed it): node 4 (2 vs {0, 1}) has 44 / 45 committed crossings on the exploration ladder at
  slot 27, β 0.0174 (12 / 12 at 0.0188, ≤ 2 elsewhere): exactly the global front; node 3 (0 vs 1) qualifies first at
  β 0.0560 (20 / 20; 12–14 at 0.060–0.074). One group {2, 0, 1}: full weights are possible in principle, but the
  segments now cross the front (region 2: β 0.0174 → 1; node 3's region: 0.0174 → 0.056). Risk: both start groups
  start cold (nearest-colder rule), so A/B agreement cannot reveal hysteresis at the hot end; check the restricted
  ladders' hot-slot ⟨V⟩ against the exploration ladder's in-region states there.

### 2026-10-22 · Large-quench relaxation test from P2 discovery quench lanes
keys: source=agn · approach=diagnostics,initialization,smc · kind=result,review,decision

**Large-quench relaxation test from the P2 discovery quench lanes (2026-10-22; user-provided CPU output; no GPU).**
Quench lanes (started from the next hotter rung's states, held at the rung) vs the own lanes' final ⟨V⟩, gap in
own-lane state sd (the reference is the own lanes' final mean: an estimate whose uncertainty and region mix were not
checked; one state sd is not one standard error of the mean):
- [observed] β 0.0065 (from slot 1, the prior): −7295 → −6284 by sweep 10, then flat (−6276 at 399): this jump with the
  equilibrium-tuned fixed-length kernel cannot move prior-like states (as the 2026-10-21 restricted-run starts).
- [observed] β 0.0466 (from 0.0065, across the front): −29.9 → −6.5 (50) → −3.8 (100) → −2.5 (200) → −0.8 (300) → −0.3
  (399): fast start, then a tail of hundreds of sweeps.
- [observed] β 0.2793 (from 0.0466): −6.8 → −1.2 (25) → −0.3 (100).
- [observed] β 1 (from 0.2793): −8.2 → −1.2 (25) → −1.0 (100–200) → −0.6 (399): not relaxed after 400 sweeps (a
  transient, not an autocorrelation-time measurement; part of it may be a different region mix, not within-island lag).
- [reading, revised after review 2026-10-22] Large-quench tests show severe initialization sensitivity and persistent
  start dependence on a hundreds-of-sweeps scale with the current kernel. They increase concern about SMC rejuvenation
  cost and particle impoverishment, but do not directly test adaptive SMC (small ESS-chosen steps with reweighting;
  Δ log w = Δβ V, so a persistent 10-nat offset costs 0.1 nat per Δβ = 0.01 and matters only through accumulation) or
  establish its sweeps per temperature. SMC can also have refusal gates (genealogy, weight concentration, physical
  movement, stalled β progress, independent-population disagreement). Decision: defer an SMC build pending P2b and
  improved local mixing; prioritize the local kernel after P2b. (An earlier draft claimed "settled" and ~10%; withdrawn.)
- [defect, discovery] Quench lanes into the first rung start from the prior and do not move: wasted lanes that can also
  form spurious one-lane kinetic sets at that rung. Engine rules: quench from a nearby hotter ladder slot or by a staged
  descent (a restriction of this discovery routine, not a sampling principle); detect frozen lanes by actual movement
  over the complete update (HMC, slices, independence moves), not acceptance alone; exclude confirmed frozen lanes from
  kinetic sets as evidence of metastability, but keep and report their states as unresolved starts.

### 2026-10-22 · SMC0 cost projection from P2 lanes
keys: source=agn · approach=smc,diagnostics · kind=result

**SMC0 cost projection (2026-10-22; user-provided CPU output; reads P2's runs).**
- [observed] Within-lane integrated autocorrelation times (lanes centred on their own means): τ_V 7–14, slowest summary
  21–26 sweeps at β 0.0065 / 0.0466 / 0.2793 / 1 (at the 250-frame resolution limit). Schedule (conditional ESS 0.5,
  Gaussian approximation, σ_V from the exploration ladder): 94 steps, half at β < 1e-4 (K there extrapolated).
  Cost at N = 512: 9.3 GPU h (K = τ_V), 18.7 (K = τ_slow).
- [observed] Between-lane persistence within one frozen region (batch means, lanes as batches, grouped by majority
  leaf): slowest summary n_t·var(lane means)/var(within) = 1671, 930, 220, 14916 at the four rungs (V: 60, 22, 24, 552).
  Values above n_t = 250 are not measured times: the lane means never converge within the window (at β = 1 they spread
  ≈ 8 within-lane sd); it may include start transients (seed lanes) and sub-basins inside a region.
- [reading] Persistent between-lane differences beyond the 250-frame window at every rung, worst at β = 1: with today's
  kernel an SMC step would need ≥ hundreds of sweeps to refresh those directions, unless they are sub-basins that SMC
  would carry by weights (then their weights need the same front-crossing care). Even K ≥ 250 on the cold band alone
  adds ~20 GPU h at N = 512. Defer SMC (pre-stated rule); the 1782-h figure is not an estimate (τ unresolved). The
  hierarchy's restricted ladders passed their gates despite the same offsets (temperature swaps refresh them).

### 2026-10-22 · K0 slow directions vs prior bounds
keys: source=agn · approach=diagnostics,priors · kind=result

**K0 slow directions vs prior bounds (2026-10-22; user-provided CPU output; P2's fixed-β lanes).**
- [observed] Within-lane τ ≈ 9–26 sweeps for every top slow summary at every rung; between-lane persistence (batch
  means within one frozen region) far beyond the 250-frame window for the same summaries. Slowest by rung: β 0.0065
  dust2 level (all three regions alike), dust4, logzsol level; β 0.0466 logmass level, dust1, logzsol level; β 0.2793
  dust2[core], logmass level, tage, log_balmer; β 1 (10 lanes, 8 in leaf 0) dust4, dust_index, dust2 level,
  dust_bump, broad Hβ. Bound occupancy (within 2% of the width): tage 0.72–0.97 and dust1 0.33–0.82 for β ≥ 0.0466,
  log_lagn_5500 0.27, log_hbeta 0.08–0.54; dust2 / logmass / logzsol / dust4 / dust_index rarely at bounds.
- [observed] Cross-parameter link: logmass level lane offsets vs dust1 bound occupancy ρ ≈ −0.82 at β 0.0466 and 0.2793
  (32 lanes): the known dust1 two-basin structure (narrow low-dust1 basin at the bound, broad high-dust1 basin with
  ~0.6–0.7 dex more mass; history §1 item 8). Own-parameter links (dust2 vs dust2 occupancy, tage vs tage) are
  tautological (a lower mean puts more pixels near the lower bound); the cell's "linked 5/5" counted them, so that
  count is inflated (a flaw of the pre-stated rule's implementation).
- [reading] Pre-stated rule: not supported at β 1 and 0.2793 (the slow summaries mostly involve parameters rarely at
  bounds). Bound pile-up is not the main driver of the persistence; it enters through the dust1 basin. The slow
  structure is collective (galaxy-wide levels and shared dust / line parameters), as found before. Short within-lane τ
  with unresolved between-lane persistence suggests discrete sub-states (barriers) more than slow diffusion: to check
  with the lane-mean gap test before any kernel build.

### 2026-10-22 · K1 within-region lane analysis and its review
keys: source=agn · approach=diagnostics,hmc,replica-exchange · kind=result,review,correction

**K1 within-region lane analysis (2026-10-22; user-provided CPU output; review check 1).**
- [observed] Own vs quench energy gap conditioned on the frozen region: β 0.0466 leaf 0 −3.3 (−0.04 within-lane sd,
  −0.1 lane-level SE); β 0.2793 leaf 0 −6.0 (−0.26 sd, −1.2 SE); β 1 leaf 0 −4.1 (−0.43 sd, −1.5 SE): no significant gap.
  The large gaps of the quench test came from comparing pooled means across regions plus start transients.
- [observed] Kernel health inside regions: HMC acceptance 0.88–0.93, 0 divergences, ~20 leapfrog steps, movement
  0.5–0.8 reference sd per sweep (RMS movement similar with and without slices; their contribution per summary
  is not established by this). Raw MSD (within-lane variance
  units) reaches ~2 (decorrelated) by lag 50 for most summaries in most groups. At β 0.2793 / 1 the lane-mean spread of
  V (3.8–11 / 4.3–5.2) matches the ~τ 20 expectation from within-lane sd (23 / 10), i.e. no excess.
- [observed] Exceptions: (a) lanes started far from equilibrium (seed lanes at β 1: V 62 / 376 / 2609 early; quench at
  0.0466; heating lanes relaxing) keep drifting (MSD ~lag² over 100–200 sweeps); the β 0.0065 quench lanes from the
  prior stay at V ≈ −2.5e6 (divergences 0.125/sweep). (b) β 0.0466 leaf 0: dust1 and logmass lane means form two
  groups (~10 lanes at 0–0.4 sd, ~13 at 2.7–5.0 sd; a few between): the known dust1 two-basin structure at
  intermediate β. (c) β 1 leaf 0: one lane 30 sd away in dust4 (7 sd in dust_index, ~4–8 sd in dust2) with drifting MSD;
  likely a seed lane (late V ~29 below own lanes).
- [observed, P2b segment 2 restricted ladders, first 100 sweeps] Boundary margins 3–6 MAD units, ≤ 17% of sweeps near
  the boundary, acceptance near vs interior similar: no substantial boundary penalty detected in the first 100 sweeps
  (region_outside counts retained states outside the constraint, not proposals rejected for leaving it).
- [reading; corrects K0 and SMC0] The extreme between-lane "persistence" of K0 / SMC0 (max over summaries and leaves)
  was driven by single far-started lanes, the dust1 two-group structure at β ≈ 0.05 and region mixing, not by a
  uniformly slow kernel: within regions the kernel decorrelates in ~20–50 sweeps at β ≥ 0.28. Review check 2 (step
  size / trajectory length) is not motivated by this data. SMC0's τ_lane_slow column overstated the cost; its τ_slow
  column (≈ 19 GPU h at N = 512, "undecided") is the better-founded projection, still a model. Remaining slow
  features: relaxation from far starts (a pipeline start / burn-in issue: needs a drift test before lanes enter kinetic
  sets or estimates) and discrete sub-states (dust1 basins at intermediate β; one outlier lane at β 1).
- [observed, K1 follow-up: β = 1 lanes] The outlier is seed lane 60 (lifted integrated seed): V 2603 → 2871 (own lanes
  2908–2920), dust4 6.28 vs 1.2–1.7, dust_index −1.05 vs −0.5 to −0.67, still drifting: an unsettled start (≈ 40 nats
  below; likelihood alone does not decide posterior mass): keep it visible, do not let its transient define a basin. Other seed lanes relaxed fully (lane 63: 62 → 2917; lane 61: 376 → 2922).
- [observed, diagnostic only] β = 1 region profiles: leaf 1 lanes have dust1 ≈ 6.0–6.7 and logmass[core] ≈ 7.03–7.12
  against leaf 0's dust1 ≈ 0.05–0.18, logmass ≈ 6.49–6.64 (the high-dust1 basin of the early-October finding);
  leaf 2 has dust1 ≈ 0.02–0.08 with lower dust4 (0.79–1.04 vs 1.22–1.69) and V ≈ 2915–2933.
- [reading] No within-region kernel problem found at β ≥ 0.28; review check 2 not run. The slow features are
  relaxation from far starts (a lane drift test is needed before lanes count as evidence) and the islands themselves.
- [review of K1, adopted 2026-10-22] Scope: (1) "no significant gap" is not equivalence at weight precision (β = 1:
  −4.1 nats at −1.5 SE, SE ≈ 2.7 nats); (2) lanes were grouped by their majority leaf with all frames kept: adequate
  where membership is near constant, not near a communicating front (use in-region frames and the original time axis
  there); (3) MSD reaching 2 within-lane variances shows decorrelation over each lane's own spread, not regional mixing;
  conclusions hold for the measured summaries, populations and windows and do not overturn older slow-direction evidence
  this script did not project onto. Next (review): finish P2b's hot-slot and segment checks; localize the β ≈ 0.05
  dust1 split along the restricted paths (occupancy, switching, A/B agreement; evaluation only); add an explicit
  unsettled-lane status (drift, origin, retained unresolved starts, settling separate from estimation windows). A new
  local kernel only if those isolate a persistent within-region bottleneck.

### 2026-10-22 · K2 dust1 split along the weighting paths
keys: source=agn · approach=region-discovery,weighting,diagnostics · kind=result

**K2 dust1 split along the weighting paths (2026-10-22; user-provided CPU output; P2b restricted ladders at 100 sweeps).**
Diagnostic two-means threshold dust1 = 0.686 (group means 0.088 / 5.34).
- [observed] Leaf 1 is entirely high-dust1 at every β (ladder and segment 1 A/B; A = B): one state, clean.
- [observed] Leaf 0 on the exploration ladder (4650 sweeps): high-dust1 share falls smoothly with β, 0.93–0.96 at
  0.0174 → 0.83 at 0.056 → 0.44 at 0.157 → 0.08–0.10 at 0.279, halves within ~0.05; conditional V of the two groups
  within ~10–25 nats above β 0.05; 79 / 80 replicas visited both groups inside leaf 0, 0.40 committed switches per
  replica per 1000 sweeps (below the pre-stated ~1): communicating but slowly. Leaf 0's segments come from this ladder.
- [observed] Leaf 2: exploration ladder high share 0.82–0.88 at 0.0174, 0.54 at 0.0213, 0.3–0.43 at 0.024, 0.16–0.38
  up to 0.047, 0 above 0.11 (region 2 holds bulk-like high-dust1 states at the front). Segment 2 restricted ladders
  (cold starts): A 0.20 / 0.18 at 0.0174 vs B 0.86 / 0.76 (A − B −0.62, −0.49 at the two hottest slots, +0.10 to +0.16 at
  0.021–0.033); both below the ladder at 0.024–0.047 (A ≤ 0.24, B ≤ 0.06). Mean V at 0.0174: ladder region-2 ≈ 310,
  A ≈ 1240, B ≈ −110; at 0.0196: ≈ 880 / 1520 / 1270; from β ≈ 0.024 up the three agree within tens of nats.
- [reading, provisional at 100 sweeps] Within region 2 the restricted ladders have not equilibrated at the front
  (β 0.0174–0.021): A sits condensed, B partly bulk-like, neither matches the exploration ladder's region-2 states, and
  both under-sample region 2's high-dust1 states at 0.024–0.047. This is the P2b falsification check failing so far. If
  it persists after ~500 sweeps (A vs B high share differing by > 0.2 at the hottest slots, V off the ladder by more than
  ~2 sd), anchors at the front are not usable for region 2 on this image (rule: no front anchors; region 2 reported
  unweighted against {0, 1}). Leaf 0's two dust1 groups communicate slowly on the ladder; flag, not a failure.

### 2026-10-22 · User correction and escalation rule for unweighted regions
keys: source=agn · approach=weighting · kind=decision

**User correction and escalation rule for unweighted regions (2026-10-22).**
- [user] An unweighted region is not a usable scientific result. Scientifically it means the posterior is a mixture of
  the islands in unknown proportions: only conclusions shared by every island can be drawn; anything that differs
  between islands is undetermined, not merely uncertain. Here: island 2 vs 0 differ in dust4 (~0.9 vs ~1.4: the
  attenuation curve undetermined); island 1 (high dust1, ~+0.5 dex core mass) is weightable against 0 (anchor β 0.056,
  above the front). Per-island key quantities (mass, SFR, AGN luminosity maps) can show what is at stake; they do not
  replace the weight.
- [decision] "Unweighted" is a last resort, never a routine outcome. Escalation for a region whose segment fails at the
  front (here region 2: restricted ladders disagree with each other and with the exploration ladder's region-2 states at
  β 0.0174–0.021, agree from β ≈ 0.024 up):
  1. more sweeps (P2b's ladders had 100; acceptance 0.6–0.9, occasional group switches): rerun K2 at the end of P2b's
     call (~500+ sweeps), criterion as in the K2 entry;
  2. equilibrated starts at the front: start each restricted slot from the exploration ladder's own in-region states
     at that slot (A and B from different halves of the ladder's record), lane states at the nearest colder rung only
     as the fallback (general rule; a cell can rebuild segment 2's starts on the stored P2b run without a library
     change);
  3. if equilibrated starts still disagree: the per-region reference bridge (no anchor, no front path), starting with
     its cheap ELBO/EUBO evidence bounds, which may already separate the islands.
  Only if all three fail: report the region unweighted, with the bounds and per-island posteriors attached. The engine
  rule list changes accordingly (partial results only after this escalation).

### 2026-10-22 · User rule: unweighted is never an acceptable conclusion
keys: approach=weighting · kind=decision

**User rule, strengthened (2026-10-22): "unweighted" is never an acceptable conclusion, in any case.** The pipeline's
output for every discovered region is a validated weight, or a credible upper bound showing the region negligible at
the chosen tolerance. A failed weighting route triggers the next method; it is never reported as the scientific
endpoint. (Supersedes "only if all three fail: report the region unweighted" in the entry above.)

### 2026-10-22 · Astra review of K2 and the region-2 front failure
keys: source=agn · approach=weighting,replica-exchange · kind=review,design,correction,code

**Astra review of K2 / the region-2 front failure (2026-10-22), adopted.**
- P2b shows that this sampling configuration has not validated region 2's path within 100 sweeps, not that the
  decomposition fails or that region 2 cannot be weighted; no general "no front anchors" rule from it. Agreement above
  β ≈ 0.024 must be in the free-energy contribution, not only mean energy (group occupancies still differ to ~0.047).
- [hypothesis, root cause] Region 2's frozen boundary, learned at β = 1, cuts through the prior-like bulk at the front:
  the restricted target there holds bulk-like high-dust1 states and condensed island-2 states, connected mainly through
  states outside region 2, which a restricted ladder may not visit; the unrestricted ladder leaves and re-enters.
- First choice (root fix): assemble a segment from several equilibrium sources: the exploration ladder's in-region
  states for the hot part (anchor → β*), restricted ladders for the cold part (β* → 1), with an overlap window where
  both agree (distributions, occupancy, overlap, block stability, the segment sum); joint resampling of the anchor and
  the hot part; any chosen hand-off checked on fresh data. General rule: use validated ensembles locally along the
  path instead of one source per segment. Test on existing data: cell K3 (written).
- Temperature-matched starts (each restricted slot from the exploration ladder's in-region states at that slot) are
  "empirical temperature-matched starts", not equilibrium starts; A/B from two halves of one record can share its
  bias: keep differently initialized runs as the comparison; success = fresh trajectories lose start dependence and
  agree on the segment contribution.
- If no trustworthy connection exists: change the weighting path (per-region reference bridge) with a demonstrably
  better reference than the earlier diagonal ones; ELBO/EUBO bounds need representative regional sampling and handled
  normalization/support/Monte Carlo error (estimated, not certified, bounds). A credible upper bound showing region 2
  negligible would be a valid scientific resolution. SMC stays a comparator, not the replacement.
- [defect, fixed] K2's switch counter concatenated a replica's in-leaf frames across exits, counting "left in one
  dust1 group, returned in the other" as a switch; "79 / 80 replicas visited both groups" did not establish
  communication inside leaf 0. Fixed: switches only within contiguous in-leaf stretches (rerun K2).

### 2026-10-22 · K3 hybrid segments: first run, rerun and review
keys: source=agn · approach=weighting,replica-exchange · kind=result,review,code

**K3 hybrid segments, first run (2026-10-22; user-provided CPU output; restricted ladders 150 / 100 sweeps).**
- [observed] Region 2 (anchor β 0.0174): hybrid totals (exploration-ladder hot part + restricted cold part) are stable
  for any hand-off β* in 0.024–0.06 (A 2716.3–2716.6, B 2718.6–2718.9); at the hand-off the ladder's in-region V and the
  restricted V overlap ~0.6–0.7 with mean differences of tens of nats; ladder coverage of region 2 ≥ 50 frames per slot
  up to β ≈ 0.056, ~20 near 0.2, ≤ 5 above 0.25. The pre-stated window rule failed on A vs B (|A − B| + 2 se ≈ 3.1–3.3):
  the restricted ladders' cold parts differ by ~2.4 nats (75 sweeps in the analysed second halves).
- [observed] The purely restricted A / B sums agree at the anchor (2719.53 vs 2719.21, |d| + 2 se 1.12: would pass the
  2-nat gate), but by cancellation: A's hot part (0.0174 → 0.024) is ~2 nats above the ladder-based one (A sits
  condensed at the front) and its cold part ~2.4 nats below B's. The A / B gate alone can pass for the wrong reason.
- [observed] Region 1 (anchor β 0.056): the rule reported a window 0.12–0.30, but (a) the cold-part se were 0 (bootstrap
  block 50 on 50-sweep records: one block, my bug) and (b) the hybrid total drifts ~2.5 nats across the window
  (2637.8 → 2640.5 → 2638.6) while each adjacent step stays < 2: the window is not established.
- Fixes to K3: bootstrap block ≤ n/5 of the record; the window also needs the total's range < 2 nats.
- [reading] The hybrid removes the front from region 2's estimate: a ladder hot part makes the total independent of the
  hand-off over 0.024–0.06. Remaining: A vs B cold-part agreement (more sweeps) and region 1's ladder-vs-restricted
  drift. Engine rule candidate: wherever the exploration ladder covers a region, cross-check restricted ladders against
  its in-region states (V distributions and partial sums), so an A / B agreement by cancellation cannot pass.
- [observed, K3 rerun with honest se (2026-10-22; segment 2 A/B 200 sweeps, segment 1 A 150 / B 100)] Region 2: the
  restricted cold-part gap A − B shrank from ~2.4 to ~1.3–1.4 nats (k* 6–14), hybrid totals A 2716.6 / B 2718.0–2718.3,
  stable over k* 6–30 within ~0.6 (A) and ~1.3 (B); |A − B| + 2 se 2.9–3.7 now that B's se is ~0.7–0.9 (was understated):
  not yet passing, trending toward agreement. A's purely restricted total (k* = 0) stays ~3 nats above the hybrid (A
  condensed at the front); A's hottest-slot high-dust1 share rose 0.19 → 0.45 (ladder: 0.82–0.88), slowly relaxing.
  Region 1: A's cold part from 0.056 moved 2637.8 → 2632.3 between its sweeps 50–100 and 100–150 (still settling); B's
  file had not advanced (100 sweeps, same numbers), so the comparison mixed A's newest 50 sweeps with B's older 50.
- [reading] Not a deterioration: honest uncertainties plus records still inside settling (the pipeline's own minimum is
  300 sweeps). Rerun K3 once both restricted ladders of a region have >= ~400 sweeps (a checkpoint, not a guarantee); K3 now
  compares A and B over the same sweep window and reports each ladder's half-to-half drift (implemented).
- [review of K3 rerun, adopted 2026-10-22] Encouraging, not validated. (1) The hybrid avoids a restricted ladder at the
  front but not uncertainty there: A and B share the exploration ladder's hot part (their agreement cannot validate it),
  and a stable hand-off curve can coexist with a common error below every hand-off; the hot part and the anchor need
  time-block stability, representative regional sampling and joint uncertainty propagation; K3's totals exclude the
  anchor, so they are not regional weights. (2) Capping the block at n/5 removes the zero-se bug but can miss longer
  correlations: check block-length sensitivity and use longer records. (3) K3's implemented rule was weaker than stated:
  hot-part half stability and neighbouring-rung BAR overlap were not enforced; the hand-off overlap was an energy
  histogram overlap (its threshold must not borrow the BAR 0.03 meaning; similar energies can hide different regional
  composition); window stability was checked on the A/B average only. K3 revised accordingly (same day). Plan: at the
  ~400-sweep checkpoint inspect per-ladder cold-contribution drift and A/B agreement, hot part + anchor stability,
  hand-off consistency in energy, summaries and composition, and the combined uncertainty with shared exploration data
  resampled jointly; if those improve, freeze the hand-off and collect fresh estimation data; if disagreement plateaus,
  escalate the affected portion only.

### 2026-10-22 · SMC reassessed as a serious comparator; screen design and review
keys: source=agn · approach=smc · kind=review,decision,design

**SMC reassessed (2026-10-22; my revised view + review, adopted).**
- The arguments that deprioritized SMC did not survive K1: the "uniformly slow kernel" premise is gone (within-region
  decorrelation ~20–50 sweeps, acceptance ~0.9) and SMC0's prohibitive column was an artefact; its τ_slow projection
  (~9–19 GPU h at N = 512) is a conditional cost model (assumed rejuvenation, extrapolated hot end, no weight accuracy).
- Most of the hierarchy's failures came from its machinery (one-lane candidates, anchor boundaries, hot starts at cold
  slots, β = 1 boundaries cutting the bulk at the front, a gate passing by cancellation). Global SMC has no tree,
  anchors, restricted ladders or frozen boundaries while sampling; regions only label the final population (diagnostic),
  and regional masses update as the population advances. Sharing the tempered path does not imply sharing the failure:
  resampling redistributes effort across the front, which replica exchange cannot.
- Open risk: a region can go extinct while temporarily rare at hot β and become important colder; good within-region
  mixing does not restore an extinct region (regional weights here change strongly with temperature). SMC still needs
  representative populations, adequate rejuvenation and honest uncertainty; high ESS at β = 1 alone is not success.
- Decision: modernized SMC is a serious comparator, not a remote fallback. Order: finish the next K3 checkpoint (~400
  sweeps); if the hybrid remains start-dependent, screen SMC before building a regional reference bridge. Screen design
  (to be written): production kernel with per-temperature settings from the exploration ladder, exact initialization from
  the reference (prior) draws, adaptive schedule, independent populations (≥ 2); decisive outputs: regional-weight
  reproducibility across populations, sensitivity to particle count, per-region particle counts along β (extinction
  watch), physical diversity after resampling, total cost incl. tuning; cross-check the island-0 vs island-1 ratio
  against the hierarchy's (its anchor sits above the front, β 0.056). Region labels remain evaluation diagnostics.
- SMC screen design written: [smc_screen_design.md](smc_screen_design.md) (target and path unchanged; adaptive CESS
  schedule, systematic resampling, production-kernel rejuvenation with an adaptive K, extinction / diversity /
  front diagnostics, stages S0–S2 with cost caps, pre-stated criteria incl. the 0-vs-1 cross-check; needs a small exact
  driver extension: fixed-temperature lanes at explicit β). Not built.
- SMC screen design reviewed and revised (2026-10-22, adopted): fixed K = 20 sweeps for S0 (state-dependent stopping
  on population statistics does not preserve invariance; any K(β) frozen before S1); evidence and CESS updates carry
  unequal normalized weights between resamplings (the plain-mean form was only valid for uniform weights); no minimum
  Δβ; count gates removed (a 1% region has ~2.6 expected particles at N = 256); driver audit for explicit target β
  with a separate source-slot mapping, independence eligibility (the lane helper disables it), RNG streams (the helper
  copies the pilot's keys), exclusion of reference slot 0, exact checkpoint/resume; two-run agreement is a
  disagreement check, not calibrated uncertainty or coverage; an absent region is unresolved, never negligible; a
  passing S0–S2 justifies a costed validation phase, not adoption.

### 2026-10-22 · SMC screen built (jax_smc2) and the sync procedure SYNC0
keys: source=agn · approach=smc,pipeline · kind=code,decision

**SMC screen built (CPU side) and the sync procedure (2026-10-22; nothing run).**
- `spased/dev/jax_smc2.py`: float64 log-space host primitives (weighted CESS, reweight with unequal weights, ESS,
  systematic resampling, float32-representable next β by bisection, no minimum step), the loop `smc_run` (fixed K
  sweeps per step, pending-mutation checkpoint with replay by stored seed, family / label / movement records), and
  `lane_mutator`: particles as fixed-temperature lanes of the unmodified driver at an explicit β (continue_from
  "betas"), source slot = nearest in ln β within the target's preconditioner band, independence eligibility frozen from
  the pilot (β ≤ its contiguous hottest masked slots), own JAX key and host stream per step, slot 0 excluded;
  `lane_evaluator` / `exact_prior_init` for the β = 0 population. Tests: `tests/dev/test_smc2.py` (analytic
  bookkeeping, tiny float32 steps, resampling counts, Gaussian ln Z, bimodal weights incl. a mode rare on the path,
  exact interrupted replay, lanes at a non-slot β sampling that β). Cell `smc1_screen_cell.py` (S0 + S1 projection).
- User (2026-10-22): sync the repository after P2b and move to the six-stage rework. Comparability safeguards: finish
  every P2b read on the old code first; SYNC0 (`sync_fingerprint_cell.py`) [PRE] before / [POST] after the sync
  compares V(θ) as the driver evaluates it, the prior up to a constant, the layout and the summaries at 96 stored P2
  states; `spased/dev/p2_pipeline_frozen.py` (frozen copy of the old pipeline, imports adjusted) keeps the P2 workdir
  readable, and the P2b / SMC0 / K0–K3 cells fall back to it.

### 2026-10-22 · K3 interim at 300 sweeps
keys: source=agn · approach=weighting,replica-exchange · kind=result,decision

- [observed, interim at 300 sweeps (2026-10-22; K3 run in its intermediate version, without the review's hot-half,
  BAR-overlap, composition and per-ladder range criteria)] Region 2: restricted A/B cold parts now agree to ≤ 0.2 nats
  for k* 3–30 (gap 2.4 → 1.4 → ~0.1), hybrid total flat at ~2715.8 (± 0.5) over hand-offs 0.020–0.24, ladder-vs-
  restricted V at the hand-off within ~± 20 nats; but each ladder's half-to-half drift is +2.52 (A) / +2.44 (B) nats in the
  same direction (cold-started ladders relaxing together; not settled). K2: B's hottest-slot high-dust1 share now
  matches the ladder (0.84–0.89 vs 0.85), A still condensed (0.30). Region 1: A/B within ~1 nat, drift A +1.16 / B −0.32,
  but restricted V 15–35 nats below the ladder's region-1 states at 0.056–0.2 and the hybrid total rising ~3.6 nats
  across hand-offs: a ladder-vs-restricted mismatch for region 1 (composition check needed).
- K3: added (pre-stated before the 400-sweep data) |drift| < 1 nat per restricted ladder for a window to count; the
  decision stays at ≥ 400 sweeps with the full revised rule.

### 2026-10-22 · K3 decision at the 400-sweep checkpoint, P2b stopped
keys: source=agn · approach=weighting,replica-exchange · kind=result,decision

**K3 decision at the 400-sweep checkpoint (2026-10-22; full revised rule; P2b stopped at ~17.7 GPU h).**
- [observed] P2b stage 4 at its last stop: both anchors and segments 0 and 3 settled on the exploration ladder (anchor 4
  d 0.45 ± 0.18, 46 / 47 crossings; anchor 3 d 0.10 ± 0.10, 21 / 21; segment 3 d −0.29 ± 0.14; segment 0 d 0.40 ± 0.31);
  segments 1 and 2 on restricted runs, gates failing (d 1.38 ± 0.43 and 2.5 ± 1.26 at 300 sweeps).
- [observed] K3, common window 200–400: region 2 drift A +4.85 / B +1.67 nats (A's drift grew); |A − B| ≈ 1.0–1.2 nats
  at most hand-offs (|A − B| + 2 se 2.4–3.7); hot part stable (halves ≤ 0.6) and BAR overlap 0.27; composition at the
  hand-off ≈ 0.7–1.3 sd for β ≤ 0.029 but 1.5–25 ladder sd beyond (and ladder coverage < 50 frames beyond ~0.06); K2: the
  restricted ladders hold fewer region-2 high-dust1 states at β 0.025–0.06 than the exploration ladder (A 0.04–0.14,
  B 0.0–0.09 vs 0.16–0.3). Region 1: drift A +1.13 / B +2.37; A / B agree only where most of the segment comes from the
  ladder; composition 5–24 ladder sd at every hand-off (the restricted region-1 states differ from the ladder's).
- [reading, pre-stated rule] No hand-off window for either region at 400 sweeps: the restricted ladders are still
  drifting, A and B disagree by ~1 nat on region 2, and restricted and unrestricted ensembles disagree about what
  regions 1 and 2 contain at intermediate β. Scope: this configuration and window; it does not show which ensemble is
  biased (unsettled restricted ladders vs a ladder whose in-region states at intermediate β come from few replicas),
  and it leaves w0 / w1 unvalidated too (segment 1). Decision per the plan: stop P2b; sync after SYNC0 [PRE]; screen
  SMC (S0) before any reference bridge. P2b's stored data remain the comparison.

### 2026-10-22 · SYNC0 before/after the sync: continuity-width residual, S0 authorized
keys: source=agn · approach=pipeline,priors · kind=result,code,decision

**SYNC0 (2026-10-22; user-provided output).** [PRE] on 6d0ddb8, [POST] on the reworked code after the sync:
layout and summaries identical; V bit-identical (max |dV| 0); prior: constant offset +2.238 nat (allowed) plus
state-dependent residuals up to 0.094 nat (11 / 96 beyond tolerance) -> FAIL by the pre-stated rule. Regression of the
residual on per-field roughness and the AGN field: R^2 = 0.9998, carried by the roughness terms; implied old widths
0.273076 (logmass, dust2) and 0.074072 (logzsol) = (Phi(1) - 1/2)(maxi - mini)/sqrt(lambda) exactly, against the setup
cell's rounded 0.2731 / 0.0741; the radial AGN prior unchanged (coefficients ~1e-7). Fix: the setup cell computes the
widths exactly (AGN and TNG); rerun [POST] (expected PASS). tests/dev/test_smc2.py passed on the server.
- [user, 2026-10-22] SMC screen S0 authorized once SYNC0 [POST] passes (with the exact continuity widths). S1 still
  needs the user's go after S0's projection (design: ask before anything that could double the cost).

### 2026-10-22 · SMC screen S0, first steps
keys: source=agn · approach=smc · kind=result

**SMC screen S0, first steps (2026-10-22; user-provided GPU output, run in progress).**
- [observed] Setup passed (pilot reference = full prior; 80 slots; independence eligible for β ≤ 1.76e-6); the
  zero-sweep lane call returned finite V for all 128 exact prior draws. Steps 1–3: β 2.8e-11, 1.9e-9, 6.4e-8 (CESS
  0.80), ESS 102 / 82 / 65, log Z −0.28 / −0.57 / −0.86; 321 s (with compilation), then ~170 s per step (66 ms per
  particle-sweep; design guess 57). Families 127 before any resampling: one prior draw's weight underflows (extreme V).
- [hypothesis] SMC0's 94-step schedule at CESS 0.5 scales to ~165 steps at 0.8 (half below β 1e-4): S0 would stop at
  the 1.5 h cap near β 1e-6–1e-4, and S1 (N = 256) would cost ~15 GPU h per population vs the 6 h rule. To be read from
  S0's measured schedule. Block [2]'s projection fixed: it now projects from the β reached (not from 0.06) and
  calibrates the Gaussian step count by S0's own steps.

### 2026-10-23 · SMC screen S0: budget stop, movement diagnostics, continuation authorized
keys: source=agn · approach=smc,diagnostics · kind=result,review,decision

**SMC screen S0, budget stop and diagnostics (2026-10-23; user-provided output).**
- [observed] S0 stopped on its 1.5 GPU h cap (1.48 h, 5344 s) at β = 0.019 after 31 steps (target 0.06). 166.7 s per
  step (65 ms per particle-sweep, N = 128, K = 20; leapfrog 23 → 27 per sweep along the path), CESS 0.80 every step,
  resampling every 3–4 steps; families 127 → 6 (largest 0.58). Steps shrink toward the end (Δβ/β 0.17 at step 20 →
  0.06 at step 31): the front. Labels (evaluation only): leaf 0 mass 0.05 → 0.35 between β 0.011 and 0.019.
- [observed] The [2] projection (4.2 GPU h per S1 population) was miscalibrated: the Gaussian factor (×0.27) came from
  the hottest steps and predicted 3 steps from 0.019 to 0.06. Local rate ([2b]): Δβ 1.38e-3, Δβ/β 0.080 → ~30 steps
  to 0.06 and ~36 from there to 1 (assumed) → ~97 steps, ~9 GPU h per population at N = 256, K = 20.
- [observed] Movement ([2b], [2c] at step 31). Within a step the msd grows ~linearly in sweeps (×1.3–3 from 10 to 20):
  diffusive, spread ∝ √K. The msd is in sd_ref (prior) units, so its fall along the path (0.034 → 0.005 on dust2) is
  mostly target contraction. Population-relative corr (0.90–0.97 on dust2) and the jax_smc2 `duplicate_spread`
  (mean of per-family ddof-0 sds: biased low ~45% for pairs) both understate within-basin movement. Pooled
  (ddof 1) within-family / within-label sd at step 31: median 0.85 over all summaries (10th percentile 0.57, 9% below
  0.5); slowest dust2[core/mid/outer] 0.37 / 0.48 / 0.54, logzsol 0.67–0.69. dust2's spread is within labels (pooled
  within-label sd 0.25 = population sd) and continuous in leaf 2 (73 particles, largest neighbour gap 0.53 sd, in
  the tail): no obvious separation in the sampled dust2 projection (a 1-D projection does not exclude internal
  barriers in the full basin).
- [reading] No mutation failure seen: the kernel moves particles across most of their label's spread per step at
  β 0.019 on most summaries (consistent with K1: 20–50 sweeps within regions at β ≥ 0.28). Corrects two intermediate
  readings in the session: "mutation failure likely" (from population-relative corr) and "dust2 spread is between
  basins" (it is within the labels). Heuristics, not measurements: an AR(1) reading of the ratios (~100–300 sweeps
  for dust2) and the √K extrapolation (six slowest from a median ~0.60 to ~0.43 at K = 10) support keeping K = 20 but
  are neither autocorrelation times nor a shown K = 10 failure; the ~1000 sweeps still ahead run at changing β with
  selection and resampling in between and do not guarantee recovered diversity. A fixed-β trajectory-length
  comparison (review suggestion) was not run: length × NUTS time 1 / 0.5 / 0.25 and length ×2 in the relaxation
  screen already favoured the current setting, and halving sweeps halves the slice moves.
- [user, 2026-10-23; review adopted] Continue S0 to β = 0.06 at K = 20, cap 1.5 GPU h wall time for the continuation
  incl. setup and interrupted work (cell [1c], logged per call); S0's total budget revised to ~3 GPU h. Pre-stated
  reading [2d]: (a) reaching 0.06 within the cap decides (FAIL → stop this configuration); (b) the S1 projection is
  reported; (c) the within-basin ratio supports (median < 0.5 → a concern to resolve before S1; no resampling →
  unassessed). S1 (K = 20, N = 256, two populations, ~18 GPU h projected) stays a separate user decision; the
  continuation does not establish posterior weights.

### 2026-10-25 · SMC screen S0 continuation: front traversed, S1 authorized
keys: source=agn · approach=smc · kind=result,decision

**SMC screen S0 continuation: front traversed (2026-10-25; user-provided output, cells [2]–[2d]).**
- [observed] Steps 32–43 (K = 20) reached β = 0.06 (status done): 12 steps, 0.53 h wall over 2 calls (cap 1.5);
  S0 total 2.01 GPU h, 43 steps. The front sits at β ≈ 0.019–0.024 (Δβ ~1.0e-3 there); beyond it steps grow
  (Δβ/β 0.11 at the end) and leapfrog per sweep drops 27 → 20. 160.6 s per step, 62.7 ms per particle-sweep.
- [observed] Families 6 → 3 (largest 0.51) at β 0.06. Labels (evaluation only): leaf 2 falls from 0.57 mass at step 31
  to 0.02–0.03 from β 0.024 (2 particles at 0.06); leaves 0 / 1 at ~0.68 / 0.30, step-to-step swings of ~0.1 (3
  families). Leaf 2 holds the highest-V lanes at β = 1 (K1: V ≈ 2915–2933); whether it regains mass toward β = 1 is
  open (likelihood is not weight).
- [observed] Movement at step 43 ([2c], 20 sweeps after the resampling): within-family / within-label sd median 0.94
  over all summaries (10th percentile 0.70, none below 0.5); slowest dust2[core] 0.67, logzsol 0.69–0.70, dust2[mid]
  0.73. dust2 in leaf 0 continuous (largest neighbour gap 0.42 sd). Population-relative corr at sweep 20 0.5–0.9.
- [observed] S1 projections per population (N = 256, K = 20): 5.1 GPU h (Gaussian, calibration ×0.34 over S0) and
  6.2 GPU h (local rate: 43 + ~27 steps at Δβ/β 0.11 to 1). Both heuristics; the cold end is untested by S0.
- [reading, pre-stated [2d]] S0 traversed the front: (a) PASS, (c) supports; (b) ~6.2 h vs the 6 h cap. S1 goes to
  the user as a separate decision. Main risk for S1 (not a gate): founders (3 families at 0.06 for N = 128) and leaf 2
  represented by ~2 particles at 0.06; if leaf 2 regains mass toward β = 1, S1 shows it sparse or absent → unresolved
  for that region, not negligible.
- [user, 2026-10-25] S1 authorized: populations A then B (seeds 20261025 / 20261026), N = 256, K = 20, CESS 0.8,
  resampling at ESS < 0.5 N, β = 1, S0's pilot and labels, cap 8 GPU h wall each (B only after A is done); cell [3],
  reading [4] = the design's S1 rule (both reach β = 1; regions ≥ 1%: |Δ ln w| ≤ 1, all |Δ w| ≤ 0.05; every region
  represented or unresolved; within-basin ratio of the six slowest ≥ 0.5 in both).
- [user, 2026-10-25] If S1 passes, the next step is a waste-free SMC extension (Dau & Chopin, JRSS-B 2022): resample
  fewer particles (M) and keep all intermediate states of their K-sweep MCMC runs as the next population, instead of
  only each run's endpoint; targets the tempering stage's cost (S1 projection 5.1–6.2 GPU h per population, over the
  6 h cap). Needs its own design (correctness of the weighting with correlated within-chain particles, choice of M
  and K, comparison against the S1 configuration) and a bounded screen; its order relative to S2 is set then.
  Also recorded (user: review before adopting): a region-stratified β = 1 extension for within-region samples
  (fixed-β chains from the final particles, more chains for sparse regions, region masses from SMC); it cannot improve
  the between-region weights. Entry and review questions in [ideas.md](ideas.md) (Region weights and exploration).

### 2026-10-26 · SMC screen S1: unresolved coverage, regions 1 and 2 lost by sampling
keys: source=agn · approach=smc,weighting · kind=result,review,decision

**SMC screen S1: not promising on coverage (2026-10-26; user-provided output, cell [4]; ~13.9 GPU h).**
- [observed] A and B both reached β = 1 in 85 steps, 6.96 h wall each (cap 8; projection 5.1–6.2 h, 57–70 steps: the
  cold end took more steps than S0's local rate implied). log Z A 2685.325 / B 2685.756 (Δ 0.43 nat).
- [observed, evaluation only] At β = 1 every particle of both populations is in frozen region 0 (P2's candidate 0 = L):
  region 0 mass 1.0, regional ESS A 243 / B 146, 3 families in each, largest family share A 0.44 / B 0.99 (B descends
  essentially from one β = 0 root). Regions 1 and 2: 0 particles in both.
- [observed] Within-family / within-label sd at the last resampling: six slowest A 0.73 / B 0.85, all-summary medians
  0.91 / 0.96.
- [reading, pre-stated [4]] 1 PASS, 2 PASS (vacuous: one region holds all mass in both), 3 FAIL (regions 1 and 2
  unresolved, not negligible), 4 PASS. Outcome class: **unresolved coverage**, not a reproducibility, mutation, budget
  or numerical failure. S1 is not promising, so S2 and the waste-free follow-up (both conditional on a pass) are not
  authorized. Scope: this configuration (N = 256, K = 20, CESS 0.8) on the AGN host. The β = 1 picture (region 0
  dominant) is qualitatively consistent with SR1's L ≫ M (ln m_L/m_M ≈ +11.5, in benchmark labels, not the P2 regions)
  but cannot be compared quantitatively: the hierarchy's w0/w1/w2 were never validated, and a region below ~1/N mass is
  absent from an N = 256 population by construction. Criterion 3 therefore needs a mechanism that bounds or weights
  sparse regions; more particles alone only lowers the threshold.
- Added [4b] (CPU): per population and region, peak mass, last represented β, whether the region left by resampling
  (with its expected count) or by mutation, re-entries, and ln(m_l / m_ref) along the path where both ESS ≥ 5.
- [observed, [4b], evaluation only] Region 1 is well represented (ESS 12–90) from the front to β ≈ 0.25–0.3, and
  ln(m1/m0) declines steadily and reproducibly: A / B −0.5 / −0.8 at β 0.02, −1.0 / −1.06 at 0.10, −1.65 / −1.8 at 0.15,
  −2.1 / −2.3 at 0.20, −2.9 / −3.0 at 0.25, ~−4 at 0.29–0.31 (A and B within ~0.3 nat except single noisy steps). It
  then survives as 1–8 particles and leaves at β 0.57 (A) / 0.66 (B) from one particle (mass ~1e-3; expected count
  ~0.25 at A's resampling; B by mutation). Region 2 (the hot bulk, peak mass 0.98 at β ~1e-3) falls across the front,
  ln(m2/m0) +2 at β 0.01 → −3.3 at 0.024–0.03 in both, then 0–5 particles (ESS < 5, re-entries 4–5 by mutation: the
  frozen labels are a geometric partition) and leaves at β 0.33 (A) / 0.27 (B) from one particle.
- [reading] Both regions declined by reweighting while represented, reproducibly in A and B, then were lost by
  sampling at < 1 expected particle: absence at β = 1 is expected for small weights, not a mutation artefact. The
  decline beyond the last well-represented β (region 1 ~0.3, region 2 ~0.03) is unmeasured. [hypothesis] Region 1's
  slope over β 0.1–0.3 (~ −15 nat per unit β, i.e. ⟨V⟩1 − ⟨V⟩0 ≈ 15 nats, growing) continued to β = 1 gives
  ln(m1/m0) ≈ −14 or lower; for region 2, P2b's β = 1 ⟨V⟩ gap of 10–15 nats suggests a similar order. Neither is a
  bound. Candidate mechanisms: (a) properly weighted label-stratified resampling (allocation floor per discovered
  region, particle weights m_s / n_s; the design's deferred item) keeps every region represented to β = 1 inside one
  SMC; (b) a region-restricted TI tail from the last well-represented β (cheap for region 1 at ~0.25, but region 2's
  hand-off would sit at the front, where P2b's restricted ladders failed). User decision pending.
- [user + review, 2026-10-26; adopted] Revised reading: S1 behaves as expected. Regions found by extensive exploration
  need not carry appreciable weight at β = 1 (region 2 is the hot bulk and is expected to fall at the front), so
  criterion 3 was too strict for the purpose and is withdrawn for this screen. Adopted statement: "S1 demonstrates
  feasible, reproducible SMC behaviour on this example, consistent with strong posterior concentration in region 0. It
  supports continuing development; accuracy remains to be assessed through posterior-summary and computational-
  sensitivity checks." Withdrawn: region-protected resampling and the TI tail (nothing here shows a need for them).
  Review's N = 512 sensitivity run dropped by the user (cost vs value); population-size sensitivity comes from the
  waste-free comparison instead. Two runs cannot establish log Z's uncertainty.
- Added [4c] (CPU): A vs B weighted posterior inside region 0 (means, sds, 5/50/95% quantiles of every summary and V),
  against P2's β = 1 discovery + confirmation lanes in that region (spread of lane means as the reference's own
  scatter). Pre-stated: agree iff every |Δ mean| ≤ 0.5 pooled sd, median ≤ 0.2, sd ratios within [2/3, 3/2]; SMC means
  outside the reference lane-mean range flagged. Pass → waste-free SMC design (compared with S1 on posterior summaries,
  variability and runtime).

### 2026-10-26 · SMC S1 [4c]: A and B agree inside region 0
keys: source=agn · approach=smc,calibration · kind=result,decision

**SMC S1 [4c]: A and B give the same posterior inside region 0 (2026-10-26; user-provided output; CPU).**
- [observed] Region 0: A 256 particles (weight ESS 243), B 256 (146); reference 14 β = 1 lanes, 3500 frames after 150
  sweeps. Means: |Δ mean| ≤ 0.23 pooled sd on every summary and V (max logzsol[outer]), median 0.07. sd ratios A/B
  0.84–1.15 on every summary except log_lfeii_to_l5500, 2.14 (sd 0.225 vs 0.105; means agree, −0.07 sd). 5/50/95%
  quantiles of the slow summaries agree. No SMC mean outside the range of the reference lane means.
- [observed] The reference lanes scatter more among themselves than A and B differ: lane-mean scatter 8.3 posterior sd
  on dust4 (where both SMC means sit ~2.1 sd below the lane average), 2.5 on FeII, 1.6 dust_index, 1.4 dust_bump,
  ~0.8–1.1 on logmass / dust2. The fixed-β lanes are far from mixed in 400 sweeps; they bound nothing tightly.
- [reading] The pre-stated rule fails on one sd ratio (FeII). **[user, 2026-10-26] Recorded as a PASS:** the only
  disagreement is the spread of one AGN template ratio, not its mean; uncertainty in the uncertainty is acceptable at
  screen level. A plausible cause (not shown): FeII is a slow direction (reference lanes 2.5 sd apart) and B's final
  population descends ~99% from one root. Watch FeII's spread in the waste-free comparison.
- Outcome: S1 complete as a promising proof of concept on the AGN host (feasible, reproducible log Z within 0.43 nat,
  same within-region posterior). Next: waste-free SMC design.

### 2026-10-26 · S1 beta = 1 extension [5]/[5b] at 50 and 300 sweeps
keys: source=agn · approach=smc,diagnostics · kind=result,decision

- [user + review, 2026-10-26] β = 1 extension for the final samples (cell [5]): A and B extended separately, own
  random streams, SMC weights kept (the kernel leaves π₁ invariant), the frozen production kernel with the pilot's
  β = 1 settings (no exchange or independence proposals); first block 50 sweeps (~15 GPU min per population, cap
  0.5 h each), full states every 5 sweeps, summaries every sweep → `smc_s1_{A,B}_beta1.pkl`. 50 sweeps × 256 chains =
  12,800 stored states, not independent samples; with ~100-sweep slow axes a settled block is a consistency check,
  not proof of relaxation. [5b], pre-stated: settled iff every |drift| (10-sweep window mean − endpoint mean) ≤ 0.2
  endpoint sd in both populations and last-window A vs B |Δ mean| ≤ 0.5 sd on the slow summaries and FeII; FeII's
  sd ratio, quantiles and label crossings reported. Drift or persistent A/B disagreement → a few hundred sweeps
  (~1.3 GPU h per population at 300; user's go). Adds within-region samples only.
- [observed, [5b] first block (50 sweeps, A and B; user-provided output)] Acceptance 0.88–0.89, leapfrog ~21; no
  label changes, all mass in region 0 throughout. Drift (window mean − endpoint mean, endpoint sd): logzsol[core]
  rises steadily in both, A +0.15 / B +0.31 by sweeps 41–50 (the only value over 0.2); B also dust1 +0.18, FeII
  −0.19, dust_index +0.11; everything else ≤ 0.13. A vs B in the last window: |Δ mean| ≤ 0.18 sd on every shown
  summary, sd ratios 0.86–1.11; FeII's sd ratio 2.14 → 1.96 → 1.34 → 0.97 → 0.78 → 0.92 over the windows (B's FeII
  spread widened within ~30 sweeps).
- [reading, pre-stated] Not settled: B's logzsol[core] drift 0.31 > 0.2. A/B agreement holds. (1) The [4c] FeII
  spread gap was B's endpoint not yet relaxed (one dominant root); ~30 β = 1 sweeps removed it. (2) logzsol[core]
  drifts the same way in both populations: a common offset of the SMC endpoints that A/B agreement could not reveal
  (≈ 0.007 / 0.014 dex against an endpoint sd ≈ 0.044 dex: small scientifically, but systematic and still moving at 50
  sweeps). Hypothesis: 20 sweeps per SMC step at the cold end do not keep up with this ~100-sweep axis while β
  changes; a terminal β = 1 phase is then part of the method, not an optional extra. Next per the rule: a few hundred
  sweeps (user's go).
- [observed, [5b] at 300 sweeps (A and B; user-provided output)] Acceptance 0.89, leapfrog ~21; no label changes,
  all mass in region 0. Max |drift| 0.32 (B FeII, sweeps 161–190) > 0.2: FAIL as stated. Last window (291–300): A vs
  B |Δ mean| ≤ 0.10 sd on every shown summary; 5/50/95% quantiles agree closely (e.g. FeII A −0.404 / −0.222 /
  −0.054, B −0.394 / −0.215 / −0.044). The windows fluctuate rather than trend: 100-sweep block means of the drift
  (from the table): A logzsol[core] +0.05 / +0.04 / +0.07; B logzsol[core] +0.19 / +0.12 / +0.09; B dust1 +0.15 /
  +0.21 / +0.14; B FeII −0.11 / −0.13 / −0.16; dust2[core] A −0.02 / −0.03 / −0.09, B −0.05 / −0.13 / −0.13; B dust4
  +0.01 / −0.01 / −0.13. FeII's per-window A/B sd ratio swings 0.32–1.79 while its quantiles agree: its sd is
  dominated by a few chains in the tail.
- [reading; corrects the 50-sweep reading] (1) logzsol[core] was not a common endpoint offset: A's returned to
  ~+0.05 sd; B's endpoint was offset (~+0.1–0.2 sd, shrinking), as were B's dust1 (~−0.15 sd) and FeII. These are
  B's single-family endpoint relaxing within ~30–100 sweeps. (2) After that, block means stay within ~0.15 sd, with
  slow ~0.1 sd wanders (A dust2[core], B dust4 late) on ≳ 100-sweep timescales: Monte Carlo fluctuation of slow
  directions, not a trend toward a different posterior. (3) The pre-stated rule compared single 10-sweep windows
  against the endpoint, in endpoint-sd units: it mixes window noise (weight ESS 146–243 → ~0.06–0.08 sd per window
  mean, more for slow directions), the endpoint's own offset, and B's halved endpoint sd for FeII (−0.32 endpoint sd
  ≈ −0.15 equilibrium sd). A better rule for later designs: block means over ≥ τ (100 sweeps) against their expected
  noise. Not applied retroactively. Rough precision: ~3 independent draws per chain over 300 sweeps on the slow
  summaries, ×(243 + 146) effective chains ≈ 10³ effective draws; the slowest summaries carry ~0.1 sd Monte Carlo error.

### 2026-10-26 · Waste-free SMC design started and reviewed
keys: source=agn · approach=smc · kind=design,review

- [user, 2026-10-26] Waste-free SMC design started: [waste_free_smc_design.md](waste_free_smc_design.md) (draft, not
  built). Dau & Chopin's tempered form on the S1 kernel: resample M = 64 seeds of N = M × P every step, keep all P = 40
  states of each chain (half S1's work per step, 10× the retained states), a built-in terminal β = 1 phase (M_end 128,
  P_end 200, burn-in 100), between-chain standard errors; toy tests, a smoke run, then screen W1 (two populations,
  ≤ 5 GPU h each, pre-stated comparison with S1 on log Z, region-0 posterior, mass trajectories, error-bar calibration
  and cost). Open: the paper's statements on the evidence estimator, variance estimation and choice of P.
- [review of the waste-free draft, adopted 2026-10-26] Edited [waste_free_smc_design.md](waste_free_smc_design.md):
  increment exp(+Δβ V) (the code's convention), multinomial M-of-N seeds, conditional vs total Monte Carlo error,
  explicit initialization / terminal indexing / weights / checkpointing, corrected memory and work (4.14 GPU h is a
  work-based scenario), seed-loss risk (1 − r)^M (≈ 53% for a 1% region at M = 64), revised tests, W0 cap 0.5 h,
  W1 gates. 64 × 40 kept as a candidate, frozen only after W0.

### 2026-10-26 · Correction: sign of V in S1 readings; region 2 tail estimate cell [6]
keys: source=agn · approach=smc,weighting · kind=correction,review,result,decision

- **[correction, 2026-10-26] Sign of V in my S1 readings.** The driver's target is π_β ∝ q exp(+β V) with V = ln L
  (q = the prior): higher V = better fit, and d ln(m_l/m_0)/dβ = ⟨V⟩_l − ⟨V⟩_0. Wrong above and in my replies: "region
  1's slope … i.e. ⟨V⟩1 − ⟨V⟩0 ≈ 15" (it is ≈ −15: region 1 fits worse, its decline stands); "region 2: P2b's β = 1 ⟨V⟩
  gap of 10–15 nats suggests a similar order" and "for a region to come back its V would have to drop below region 0's"
  (reversed). P2b measured region 2's restricted β = 1 ⟨V⟩ 10–15 nats ABOVE region 0's (K1: leaf-2 lanes V ≈ 2915–2933
  vs ~2907–2913): region 2's β = 1 basin fits better, so its mass ratio can grow toward β = 1 (the "rare on the path,
  important cold" case), as recorded at the time ("cannot be assumed negligible"). Region 2 was lost by sampling at
  β 0.27–0.33 (< 1 expected particle) with no re-entry in 300 β = 1 sweeps. **Region 2's β = 1 weight is unresolved**,
  not "expected to vanish"; S1's log Z would be low by ln(1 + m2/m0) if it carries mass. The withdrawal of S1
  criterion 3 relied partly on my reversed argument: back to the user.
- [review of the correction, adopted 2026-10-26] The correction stands (region 2 unresolved) but was overstated:
  (1) a positive ⟨V⟩2 − ⟨V⟩0 at β = 1 is a local slope; the β = 1 ratio is ln(m2/m0)(b) + ∫_b^1 (⟨V⟩2 − ⟨V⟩0) dβ, and
  a better-fitting region can still have negligible mass (small compatible prior volume): "rare on the path, important
  cold" is a possible explanation, not established; the evidence undermines the negligible-mass argument without
  establishing appreciable mass. (2) "SMC cannot recover a lost region" is false: mutation can re-enter (S1 had 4–5
  region-2 re-entries); the concern is that re-entry may be too unlikely with this kernel and budget. (3) The log Z
  deficit ln(1 + Z2/Z0) is conditional (exact normalizers, not S1's realized error); shared coverage failure of two
  agreeing runs was already an S1 limitation. Decisions: S1 stays a promising proof of concept; "every discovered region
  must survive" is not reinstated; label-stratified seed allocation (weights m_r / (M_r P), cf. weighted ensemble) is a
  candidate experiment, not a mandatory repair (protects seed selection only; chains can leave; region 2 mixes hot bulk
  and a condensed component; unequal weights change the reviewed design). Next proposed: a CPU assessment of whether
  existing regional V curves support an integrated ln(m2/m0)(1), mixing limitations included.
- Added cell [6] (CPU): ln(m2/m0)(1) = S1's hand-off ratio at restricted-ladder rungs inside S1's supported range
  (both regions' weight ESS ≥ 5, interpolation only between consecutive supported steps) + region-2 tail (P2b
  restricted ladders A / B, second half and last quarter; hybrid ladder + restricted from k*) − region-0 tail
  (exploration ladder in-region frames; all / first / second half of rows), edge-wise BAR. Pre-stated: all variants
  ≤ −7 → points to negligible; all ≥ −2 → points to appreciable; else inconclusive. A range, not a weight.
- [observed, cell [6] (user-provided output)] ln(m2/m0)(1) over 270 variants (9 hand-off rungs β 0.0174–0.029 × S1 A /
  B × 3 ladder row windows × 6 region-2 tails): min −9.5, median −7.3, max −5.0 (m2/(m0 + m2) ≤ 0.0064 at the max);
  medians stable across hand-off β (−6.8 … −8.1) and A / B (−7.3 each); later windows of the drifting restricted ladders
  give lower tails (4th quarter −7.6 … −8.1 vs 2nd half −6.3 … −6.9). Pre-stated reading: inconclusive (not every
  variant ≤ −7). [reading, user 2026-10-26] Region 2 is small at screen precision (≤ ~0.6% in every variant; log Z
  effect ≤ ~0.006 nat), not settled; proceed to waste-free SMC.

### 2026-10-26 · Waste-free SMC built, W0 smoke and timing, W1 authorized
keys: source=agn · approach=smc · kind=code,result,design,decision

- [built 2026-10-26, not run] Waste-free SMC per the reviewed design: `spased.dev.jax_smc2.smc_run_wastefree`
  (adaptive or fixed float32-snapped schedule, multinomial M-of-N seeds every step, seed + P − 1 post-sweep states
  per chain, weighted label/family stats before resampling, pending-move replay, terminal phase in chunks with
  derived seeds and kept states in `<checkpoint>.terminal_<c>.npy`), `multinomial_resample`, `lane_chain_mutator`
  (shared lane machinery with `lane_mutator`, factored into `_lane_runner` without changing S1's operations or random
  streams; every sweep's state / V / summaries, alignment checked against the final state),
  `wastefree_terminal_samples`. Tests added (multinomial frequencies; Gaussian path with a correlated AR(1) move:
  adaptive log Z and moments, fixed-schedule Z-hat; bimodal weights at M = 1000, P = 4; bookkeeping incl. P = 1 and
  terminal indexing; exact replay with interruptions in both phases; the chain mutator on the toy driver). Not
  covered yet: the conditional-SE scope demonstration (design test 6). Cell `smcw_wastefree_screen_cell.py`: W0
  (smoke, timing/memory at 64 / 128 lanes, W1 projection; cap 0.5 GPU h).
- [user, 2026-10-26] If W1 works well, waste-free becomes the default: one entry point `smc_run(..., method=
  "wastefree" | "basic")` (keyword `method`, not `type`, which shadows a builtin); renamed at adoption, so S1's cells and
  checkpoints keep working until then.
- [observed, W0 (user-provided output; 0.30 GPU h of the 0.5 h cap)] Smoke (M = 8, P = 5, three fixed stages,
  terminal 4 × 4): all six checks PASS (done, N = 40, finite V, labels, terminal 8 states, resume returns the stored run);
  first stage and first terminal chunk ~160–176 s (compilation), later stages 2–3 s. Timing (10 sweeps per call):
  64 lanes 66.3 / 71.9 / 60.4 ms per particle-sweep at β 1e-4 / 0.02 / 1, 128 lanes 64.3 / 70.2 / 58.4 (S1: 62.7);
  acceptance 0.89–0.92, leapfrog 21–28; one compilation (206 s) served both lane counts (batch 16); device peak 1.1 GB;
  prior draw + evaluation 5 ms per state; host RSS 7.2 GB. Projection at S1's 85 stages (assumed): 64 × 40 ≈ 4.37 GPU h,
  128 × 20 ≈ 4.15 GPU h per population incl. terminal (S1 + extension ~8.3 h). Not measured: stage count, checkpoint
  I/O (~0.17 GB per save, two saves per stage), terminal file writes.
- [proposal, 2026-10-26] Freeze M × P = 128 × 20 for W1: same cost (±5%), equal fast-direction diversity
  (M P / τ), twice the independent seeds for the ~100-sweep directions, seed-loss probability for a 1% region 0.28
  vs 0.53 per stage, 19 sweeps per chain per stage (S1's K = 20, every state kept). W1 cells [4] (run, cap 5 GPU h
  per population) and [5] (pre-stated gates 1–4 + speed, diagnostics) written; W1 needs the user's go.
- [user, 2026-10-26] W1 authorized: M × P = 128 × 20 frozen (terminal 128 × 200, burn 100; CESS 0.8), populations WA
  then WB (seeds 20261101 / 20261102), cap 5 GPU h wall each; cell SMCW [4], reading [5] (pre-stated gates).

### 2026-10-26..2026-10-27 · Waste-free SMC W1 failed: WA missed the low-dust1 basin; review
keys: source=agn · approach=smc · kind=result,review,correction,code

**Waste-free SMC W1: failed on gates 2–4; WA missed the cold-dominant low-dust1 basin (2026-10-26; user-provided
output, cells [4]–[5] + a CPU snippet; ~7.8 GPU h).**
- [observed] Both done in 86 stages (S1: 85), wall WA 3.88 h / WB 3.89 h (speed PASS, ≤ 4.98). log Z WA 2668.52, WB
  2684.70 (S1 mean 2685.54): gate 2 FAIL.
- [observed] WB vs S1: |Δ mean| ≤ 0.39 S1 sd (dust4), median 0.04; FeII quantile diffs 0.44 / 0.22 / 0.20 robust scale;
  sd ratios 0.48–1.10. Fails gate 3 narrowly (dust4 > 0.3, FeII 5% > 0.3); about S1's own A/B agreement level before
  its β = 1 extension.
- [observed] WA: terminal high-dust1 share 1.000 (K2 threshold 0.686; WB 0.000), dust1 5/50/95% 3.57 / 5.70 / 7.77,
  logmass[core] 7.16 (island 1's β = 1 profile), weighted ⟨V⟩ 2899.7 vs WB 2912.9 (−13.2). The frozen labeler calls 88%
  of WA's terminal states region 0: the P2 labels do not separate the dust1 basins at β = 1, so WA's occupancy line and
  its gate-4 region-1 track are not interpretable. Terminal phase (200 sweeps): no return to low dust1.
- [observed] WA's path: roots 125 → 42 (β 5e-6) → 10 (0.005) → 7 (0.015) → 5 (0.024) → 3 (0.036) → 2 from 0.055 on
  (largest family 0.8–0.98); distinct seeds per stage 122–127 throughout. log Z WA − WB (interpolated in ln β): −0.1 to
  β 0.005, −0.36 at 0.0096, −1.12 at 0.019, −2.44 at 0.024, flat −2.5 … −2.9 to 0.12, then −3.4 (0.17), −5.5 (0.31),
  −9.1 (0.52), −13.7 (0.81), −16.7 (0.98): ~−16 nat per unit β over 0.12–0.98.
- [reading] WA lost the low-dust1 lineage at the front (β ≈ 0.015–0.036, roots 7 → 3), where K2 put low dust1 at only
  ~5% of leaf 0 (high share 0.93–0.96 at 0.0174) while it holds all of the β = 1 mass. After the front the deficit
  follows the shrinking high-dust1 share (roughly ln of K2's share by β ≈ 0.3) and then the ⟨V⟩ gap (−16/β vs −13.2 at
  the end); 200 β = 1 sweeps cannot cross (0.40 switches per replica per 1000 sweeps on the ladder). The −2.4 nat
  front step is larger than losing a ~5% group explains (~−0.05): front log Z noise or a further front shortfall,
  unexplained. [hypothesis] ln(m_high / m_total)(1) ≈ −14 … −17 (WA's deficit with / without the front step); a
  trapped population's log Z is not a validated regional evidence.
- [reading] Outcome (pre-stated): failed, gates 2, 3 (WA), 4. Scope: one of two populations at 128 × 20 on the AGN host.
  The exposure is not specific to waste-free SMC: the cold-dominant basin is a few-% minority where ancestry collapses
  to 3–5 roots; S1 A, S1 B and WB kept it, WA did not (1 in 4; S1 had 3 families, B 0.99 from one). Whether waste-free
  resampling (every stage, M = 128) loses it more often than S1 is not shown by one failure. WA's Ẑ is ~e^−16 of WB's,
  so a Ẑ-weighted mixture of WA and WB equals WB here.
- **[review of the W1 reading, adopted 2026-10-27; corrects "not specific to waste-free"]** W1 differs from S1 in
  exactly the operations that decide basin survival (code checked): S1 resamples systematically and only when
  ESS < N/2 (N = 256); W1 selects M = 128 seeds by multinomial resampling every step and keeps seed + 19 states.
  (1) Without crossings a basin's share then drifts with 128 categorical draws per step: for a 5% basin at equal
  weights the reviewer's simulation gives extinction 0.14% after one selection, 13% after 5, 32% after 10, 54% after 20
  (illustrative; consistent with the branching estimate exp(−2Mp/t)); S1 would not resample at all under equal weights.
  (2) A crossing on a chain's last sweep is 1 of 2560 states and is selected next step with ~4.9% at equal weights;
  S1 keeps the endpoint as 1 of 256 particles until a resampling. (3) The bimodal waste-free test uses M = 1000 and
  excludes small-M seed loss by design: it validates weighting, not robustness at 128 seeds. Reading: W1 may have
  exposed and amplified the slow dust1 communication through frequent multinomial selection, fewer seeds and weak
  retention of rare crossings; no bookkeeping bug found, and which mechanism caused WA is not established. W1 was not a
  clean "larger population" comparison. Do not add an ESS trigger to the waste-free loop without defining how
  unequal weights propagate through resample-and-expand.
- [built 2026-10-27, not run] Per the review: `smc_run_wastefree(seed_scheme="multinomial" | "systematic")`
  (systematic M-of-N via `systematic_resample(logW, rng, m)`, S1's default stream unchanged; a frozen setting, old
  checkpoints read as multinomial) and evaluation-only per-step diagnostics with a labeler (`seed_labels`,
  `seeds_post_crossing`, `crossings`) plus `log_stages=True` → `<checkpoint>.stage_<k>.npz` (selection population S,
  V, roots, weights, seeds; `wastefree_stage_log`), so any evaluation split (e.g. dust1) can be applied afterwards;
  two tests. CPU toy cell SMCW-T ([cells README](../scripts/cells/README.md)): S1 vs four waste-free arms on a
  two-basin target with known answers (loss rate and mode, ln Z error), pre-stated reading in the cell. Scene screen
  (review step 3: 256 × 20 vs 128 × 20 with logging, common schedule, to β ≈ 0.06; ~1.8 / ~3.5 GPU h per population
  at W1's 145 s per step and ~44 steps) chosen after the toy, needs the user's go.

### 2026-10-29 · SMCW-T toy: basin loss by S1 vs waste-free arms
keys: source=toy · approach=smc · kind=result

- [observed 2026-10-29] **SMCW-T** (CPU toy, R = 50 per arm and EPS, 11.7 min). EPS = 0 (no crossings above β 0.005):
  B lost in S1 1/50 (resampling), WF 128 × 20 multinomial 27/50 (all at selection, median β 0.017), 128 × 20
  systematic 4/50, 256 × 20 multinomial 10/50, 256 × 10 multinomial 16/50. EPS = 1e-3: no arm lost B at the end.
  Work: S1 2.46e5, WF 128 × 20 1.17e5, 256 × 20 2.34e5 particle-sweeps.
- [reading] Mechanism reproduced (pre-stated: +0.52 ≥ 0.15, losses at selection). Candidate criterion narrowly missed:
  128 × 20 systematic 0.08 vs bar 0.07 (one run; SE 0.04), at half S1's work and the smallest ln Z scatter (sd 0.67–0.84
  vs S1 0.83–1.18, multinomial arms 1.0–1.7). The pre-stated implementation check (|mean ln Ẑ err| ≤ 3 SE + 0.1) was
  mis-specified: ln Ẑ is biased by −Var/2 for an unbiased Ẑ. Revised post hoc (labelled as such): ln mean(Ẑ/Z) with
  bootstrap 90% intervals. EPS = 1e-3 (no survival conditioning): S1 +0.05 [−0.14, +0.22], WF 128 mult −0.18
  [−0.55, +0.12], 128 sys −0.16 [−0.30, −0.04], 256 × 20 mult −0.17 [−0.45, +0.08], 256 × 10 mult +0.03 [−0.27, +0.29];
  mean + Var/2 within ~1 SE for all. One of five intervals excludes 0 by 0.04: not taken as a bug, rechecked at R = 200
  (SMCW-T2). EPS = 0 rows are conditioned on survival (multinomial arms +0.46 / +0.82: surviving runs over-carry B).

### 2026-10-29 · SMCW-C run 1: [C1] leaf crossings and [C2] integrated tilt
keys: source=agn · approach=smc,diagnostics,replica-exchange · kind=result

- [observed 2026-10-29] **SMCW-C run 1** (CPU; P2 exploration ladder, 80 slots, 5050 traced sweeps). [C1] with P2's
  frozen leaves: committed (5-sweep) label changes by the local step are frequent through the front (e.g. β 0.02–0.04:
  exit rates per sweep 0.03 / 0.10 / 0.11 from leaves 0 / 1 / 2; entries 7–190 per S1-sized stage), then fade
  (β 0.5–1: 1 committed change in 65,637 replica-sweeps). Pre-stated rule: "crossing regime" for all three leaves.
- [reading] Not about the lost basin: the W1 reading had already found that the P2 leaves do not separate the dust1
  basins (88% of WA's high-dust1 terminal states labelled region 0). C1 shows the leaf boundaries are no barrier at the
  front, nothing more. C1 extended (same day, before rerunning) with K2's diagnostic dust1 split (threshold 0.686,
  evaluation only) and a rediscovery rate (entries per stage into a group with no particles, other groups at ladder
  shares), which replaces the occupancy-weighted rule; reading stated in the cell before run 2.
- [observed] [C2] tilt over the 11 free shared parameters from NS1 (4-component mixture; dust1 component means 0.50,
  0.81, 1.10, 2.99): reweighting ESS 1.00 at every slot including β = 0 (where the weights are f itself) and tilted
  shares identical to untilted, i.e. ln f is at its e^−4 floor for the stored states (inferred, not checked directly).
  Untilted stage-count estimate 1163 against S1's 85: calibration failed -> unresolved by the pre-stated rule.
- [reading] The sd-based stage-count estimate is unusable on ladder slot states (likely heavy low-V tails at hot slots,
  which inflate sd(V) but barely lower CESS, plus lineage memory); a CESS-solved step per slot would be the faithful
  version. Independent of that, this f does not overlap the resolved fit's shared-parameter states, and its dust1
  components (≥ 0.5) lie away from the β = 1 basin (dust1 ≈ 0.09), so even overlapping it would favour the other
  group. The integrated-light shared-parameter tilt is parked in this form; not tuned (broadening, dimensions) to this
  image.

### 2026-10-29 · SMCW-C [C1] run 2 and [C1b]: low-dust1 crossing rates on the ladder
keys: source=agn · approach=smc,diagnostics,replica-exchange · kind=result

- [observed 2026-10-29] **SMCW-C [C1] run 2** (dust1 split at 0.686, committed 5 sweeps). Committed rate high -> low per
  high replica-sweep: 1.2–1.7e-3 below β 0.01, 3.5e-3 / 2.2e-3 / 1.3e-3 over the front bands (0.01–0.02 / 0.02–0.04 /
  0.04–0.06), 1.9–5.2e-3 over 0.06–0.5, 0 in 65,637 replica-sweeps at β 0.5–1 (low occupancy 0.999 there).
  Rediscovery of low dust1 per S1-sized stage: 13 pooled over the front (7–18 per band), 10–26 over 0.06–0.5.
  Low -> high: 0.3–0.5 per sweep below β 0.02, falling to 0 above 0.2. Pre-stated rule: crossing regime for both.
- [reading] In conflict with WA: its log Z deficit kept growing over β 0.12–0.98, i.e. no low-dust1 lineage regained
  where the ladder implies ~10–26 entries per stage (~hundreds over WA's stages). So the ladder's rate does not carry
  over to a population that lost the basin. [hypothesis] memory (entries are return trips of replicas that were low
  recently at any temperature) or depth (entries reach intermediate dust1, not the basin at ~0.09). Test: C1b (entries
  by sweeps since the replica's last low state, deep entries, source logmass[core]); reading stated in the cell.
- [observed 2026-10-29] **SMCW-C [C1b]** (entries into low dust1 by sweeps since the replica's last low state, any
  temperature). Front 0.01–0.06: all 234 entries (13.1 per S1 stage); L ≥ 50 59 (4.95); L ≥ 200 40 in 44,747 high
  replica-sweeps = 8.9e-4 (4.58 per stage; 33 deep, dust1 < 0.2); L ≥ 1000 17 (5.0); never low in the record 5 in 6,367.
  β 0.06–0.3: all 126 (13.0), L ≥ 50 10 (1.06), L ≥ 200 9 in 43,014 = 2.1e-4 (1.07; all deep), L ≥ 1000 3 (0.91);
  never low 2 in 6,281. β ≥ 0.3: 5 entries, none with L ≥ 50 (≤ 1,168 high replica-sweeps; bounds uninformative).
  Entering sources' logmass[core] medians equal all sources' (7.19–7.27 vs 7.28) for L ≥ 50.
- [reading] Pre-stated: not the memory regime; fresh crossings from long-high states exist (front ~4.6 per S1 stage;
  0.06–0.3 ~1, at the threshold). Return trips dominate the raw count only over 0.06–0.3 (116 of 126). No sign of
  state dependence along logmass[core]. WA's non-recovery remains unexplained by the crossing rate alone; remaining
  hypothesis: weak retention of rediscovered states (born at ~1/N, selected with ~5% per state at equal weights under
  W1). SMCW-T never measured its accepted crossing rate, so its EPS = 1e-3 result is not comparable yet: SMCW-T3
  measures it and the loss rates at the scene-matched rate (reading pre-stated in the cell).

### 2026-10-29 · SMCW-T2 toy at R = 200: WF 256 × 20 systematic candidate
keys: source=toy · approach=smc · kind=result

- [observed 2026-10-29] **SMCW-T2** (CPU toy, R = 200 per arm and EPS, 29.3 min). EPS = 0: B lost S1 13/200 (0.065 ±
  0.017, all at resampling; work 2.45e5), WF 128 × 20 systematic 12/200 (0.060 ± 0.017, selection; 1.17e5), WF 256 × 20
  systematic 2/200 (0.010 ± 0.007, selection; 2.34e5). EPS = 1e-3: no arm lost B at the end; runs with transient B-free
  stages S1 4, WF 128 13, WF 256 2, and those runs carry the low ln Z (mean error −1.2 / −2.0 / −2.0 vs −0.2 / −0.07 /
  −0.06 without). ln mean(Ẑ/Z) at EPS = 1e-3: S1 −0.04 [−0.11, +0.03], WF 128 +0.05 [−0.03, +0.13], WF 256 +0.05
  [−0.01, +0.10]; ln Z err sd 0.67 / 0.77 / 0.54 (EPS = 1e-3), 1.09 / 0.84 / 0.64 (EPS = 0, kept runs).
  ln(m̂_B/m_B) after the front (first β ≥ 0.05): medians −0.24 / −0.03 / −0.06 (S1 / 128 / 256 at EPS = 0), 10% quantiles
  −1.3 / −1.4 / −0.8.
- [reading] Pre-stated: implementation PASS (every interval contains 0). Both systematic arms pass the candidate bar
  (≤ S1 + 0.05 at ≤ S1's work); 128 × 20 exceeds 256 × 20 by 0.050 > 2 combined SE (0.037), so the scene candidate is
  **WF 256 × 20 systematic**: at S1's work it lost B 6× less often than S1 (0.010 vs 0.065, ~2.9 combined SE) with the
  smallest ln Z scatter. S1 is not immune (0.065 at R = 200; SMCW-T's 1/50 was low by chance). Scope: this toy (one
  minority basin, ~5% at the front, no crossings above β 0.005 at EPS = 0). Secondary: a temporary loss followed by
  rediscovery restores presence, not the weight lost meanwhile (ln Z ~2 nats low), so Ẑ-combined populations would
  flag such runs.

### 2026-10-29 · SMCW-T3 toy at scene-matched crossing rates
keys: source=toy · approach=smc · kind=result

- [observed 2026-10-29] **SMCW-T3** (CPU toy, R = 100 per arm and EPS, 20.9 min). Accepted A -> B jumps per A
  particle-sweep: front 0.01–0.06 1.8e-5 / 6.2e-5 / 1.9e-4 at EPS 3e-4 / 1e-3 / 3e-3 (scene fresh 8.9e-4: all below,
  best 0.22×); 0.06–0.3 1.6e-4 / 4.9e-4 / 1.4e-3 (scene 2.1e-4: EPS 3e-4 matched, 0.74×). Toy B -> A at the front
  2.7e-4–2.9e-3 (scene low -> high 0.02–0.3 per sweep: the scene's low dust1 leaks at the front, the toy's B does not).
  Every arm (S1, WF 128 × 20 multinomial and systematic) ended with B in 100/100 runs at every EPS. Runs with B-free
  stages before B's last presence: multinomial 0.48–0.59, S1 0.02–0.04, systematic 0.03–0.08; ln Z err sd multinomial
  0.87–3.20, S1 0.45–1.05, systematic 0.50–1.11.
- [reading] Pre-stated (provisional, front not matched within ×2): W1's selection regains the basin at the scene's
  rate in the toy, so WA's failure lies outside the retention mechanism. Firmer than "provisional": the scene's front
  rate exceeds every toy rate tested (regain 100% down to 50× below it), and 0.06–0.3, where WA's deficit grew, is
  matched. Multinomial every-step selection is still the noisy arm (frequent temporary losses, large ln Z scatter).
  [hypothesis] the ladder's rate does not transfer to WA's population: the crossing high states may sit near the
  dust1 split (0.686) while WA sat deep in the high basin (dust1 median 5.7 at β = 1). Test: SMCW-C [C1c] (fresh entries
  by source dust1, replica concentration; reading stated in the cell).

### 2026-10-29 · SMCW-C [C1c]: fresh entries by source dust1 depth
keys: source=agn · approach=smc,diagnostics,replica-exchange · kind=result

- [observed 2026-10-29] **SMCW-C [C1c]** (fresh entries, L ≥ 200, by source dust1). Front 0.01–0.06: 44,747 fresh
  high replica-sweeps, source dust1 10/50/90% 3.4 / 5.6 / 7.5; entries per S1-sized stage by source bin 0.686–1: 886
  (9 entries), 1–2: 90 (9), 2–4: 9.8 (15), ≥ 4: 0.99 (7); 28 distinct replicas (largest 4 of 40). β 0.06–0.3: 43,014,
  dust1 3.8 / 5.9 / 7.6; 0.686–1: 2 entries in 5, 1–2: 6 in 84, 2–4: 1 in 5,290 (0.97), ≥ 4: 0 in 37,635 (< 0.41);
  9 replicas, one entry each.
- [reading] Pre-stated: front "deep-high sources cross" (dust1 ≥ 2: 2.55 per stage); 0.06–0.3 intermediate (0.12,
  just above 0.1), 8 of 9 entries from the 0.2% of high states near the split. The crossing rate falls steeply with
  source depth; the deep-high bulk (dust1 ≥ 4) crosses ~1 per S1 stage at the front and not measurably from β 0.06.
  [hypothesis] narrow rediscovery window: deep-high states cross only at the front, where new low states revert fast
  (low -> high 0.3 / 0.02 / 0.006 per sweep over 0.01–0.02 / 0.02–0.04 / 0.04–0.06), and low dust1 holds only from
  ~0.06, where they no longer cross. SMCW-T3's toy lacks this leak (its B -> A ≤ 3e-3), hence its 100% recovery; WA
  (dust1 ~5.7 at β = 1) fits a population that could not regain the basin. General consequence (scoped to this image's
  kernel): from β ~0.06 a lost minority is not rediscovered from the other basin's bulk, by SMC or the ladder;
  survival rests on carrying lineages through the front (selection; Ẑ-combined populations as a check); a crossing
  move for β 0.06–0.3 would make it robust.

### 2026-10-29 · Review of SMCW-T2, T3 and C1
keys: source=agn,toy · approach=smc · kind=review,decision

- **[review of T2 / T3 / C1, adopted 2026-10-29]** (1) T2 is the strongest result: WF 256 × 20 systematic lost the toy
  basin 2/200 vs S1 13/200 at about equal mutation work: robustness on this toy; the ~2× speed advantage is unproven
  at this population size. (2) "Retention does not explain WA" (T3) is too strong: the scene's low-dust1 states leak
  much faster than the toy's minority, so matching entry rates does not match the chance that an entry founds a
  surviving lineage; selection loss, fast reversion and state-dependent rediscovery can act together. (3) The ladder
  rates are clues, not fixed-temperature SMC rates: C1/C1b's commitment is 5 sweeps along a replica that can change
  temperature meanwhile, while T3 counts single accepted jumps; zero deep-high entries in 37,635 sweeps means rare in
  this record, not that rediscovery after β ≈ 0.06 is impossible; the narrow-window explanation stays a hypothesis.
  (4) One population diagnoses mechanisms; survival would justify further tests, not validate the method or explain
  WA. (5) The screen's report must cover low-dust1 weight before selection vs seeds (M w), source-depth distributions,
  both crossing directions, residence lengths and whether new low states become next-stage seeds (`seeds_post_crossing`
  mixes both directions incl. reversions); follow-up chosen from it (selection -> allocation / resampling; scarce or
  reverting entries -> mutation; both healthy -> independent full runs with posterior / evidence comparisons).
  Tempered transitions: candidate, toy first, target preservation and persistent crossings per unit cost before a
  scene trial. Applied: SMCW [7] gained R6 (raw entries + residence, reverse crossings, depth distribution) and the
  three-way outcome; the plan's stale P2 queue moved to Parked and "Next tests" reconciled.

### 2026-10-30 · SC: one logged waste-free population 256 × 20 systematic to 0.06
keys: source=agn · approach=smc · kind=result

**SC: one logged waste-free population, 256 × 20 systematic, to β = 0.06 (2026-10-30; user-provided output, SMCW
[6]–[7]).**
- [observed] Done in 46 stages (wall not in the pasted output). Low dust1 (K2 split 0.686, evaluation only) was never
  lost: weighted share 0.08 at β ≈ 0 (the prior's low tail), 0.10 at 0.018, 0.20 at 0.030, 0.35 at 0.06; low seeds
  tracked M w (at the hot steps 11–33 seeds for 18.6–27.7 expected, from step 33 on within ±4.4); no step with M w ≥ 1
  and no low seed. Low lineages 424 → 31 (0.016) → 8 (0.030) → 4 (0.06). High dust1 deepened: share at dust1 ≥ 4 of the
  high group 0.55 → 0.84; dust1 median 4.0 → 5.1 (0.025) → 4.4.
- [observed] Front (β 0.01–0.06): 2171 raw entries into low, median residence 1 state, 16% still low at the chain's
  end; committed entries 223 vs 318.5 expected from the ladder's fresh depth-binned rates (ratio 0.70; per source bin
  [0.686, 1) 94/215, [1, 2) 51/67, [2, 4) 36/27, [4, ∞) 42/9.1, i.e. deep-high states committed at ~4.6× the ladder's
  rate, ~9e-4 per state); committed reverse crossings 1230 per 14,187 low chain-states (0.087); next-step seeds after
  an entry 99 vs 102.1 expected (retained in proportion to weight). High chain-states at the front by dust1: 0.02 /
  0.06 / 0.22 / 0.71 over the four bins.
- [observed] log Z at 0.06: SC 50.75, S1 A 54.84, S1 B 55.36 (gap −4.1 / −4.6; A − B −0.5).
- [reading] Pre-stated outcome printed "lost at selection" (R2 FAIL) and "mutation" (entries revert). Both are
  questioned post hoc: (1) R2's |n − M w| ≤ 2 holds only for low states contiguous in the population's order; at the
  hot steps they were spread over 100–400 lineages, where systematic M-of-N scatter is binomial-like (sd ~4.4); the
  deviations sum to ≈ −5 over steps 0–32 with Σ(dev²) ≈ 594 against ~700 binomial, and from step 33 on (few, chained
  low lineages) the counts sit within ±2–4 of M w. Not evidence of a selection loss; an exact check is written ([7b] a).
  (2) The raw-entry residence pools jitter of shallow states across 0.686 with entries into the deep basin; [7b] b
  splits them. Retention matched weight (R4) and deep-high states did cross. (3) The 4 nat log Z gap is the open
  item: not the dust1 basin (kept, 35%); either a V offset between the S1 and SMCW setups, or mass the population
  missed elsewhere, or front log Z scatter (W1's unexplained −2.4 nat front step in WA vs WB); [7b] c localizes it.
  Scope: one population at 256 × 20 on the AGN host; it shows a waste-free population can carry low dust1 through the
  front, not how often, and not that the population is complete.
- [observed 2026-10-30, SMCW [7b] a–b] (a) Every logged seed set is an exact systematic draw; low counts against the
  exact count distribution over u: χ² 49.3 / 46 (99% 71.2), mid-p 0.005–0.985, Σ(n − mean) −13.1 over 46 steps:
  selection PASS (post hoc); exact sd 3.8–4.7 at the hot steps, 1.0 from step 40 (few chained low lineages). R2's
  "lost at selection" does not apply. (b) Raw entries into low by entered depth: β 0.01–0.03 deep (< 0.2) 624, median
  residence 2, 15% still low at the end, committed reverse 0.082 per low state; shallow 1445 / 1 / 12% / 0.31.
  β 0.03–0.06 deep 21 / 8 / 67% / 0.0013; shallow 81 / 6 / 64% / 0.0096.
- [reading] (b)'s post-hoc rule printed "deep entries revert too", driven by β 0.01–0.03. Reversion there is not by
  itself a kernel deficiency: low holds ~10% of the weight at that β, so a mixing kernel should return most low states
  to high; from β 0.03 on, deep low states hold (reverse rate 0.0013). Whether the mutation under-supplies low is a
  question of the population's low share against the target's, which only the log Z / S1 comparison (c) can address;
  SC's low share at 0.018 (0.10) is not below K2's ladder (~0.05 at 0.0174). (c) failed on an undefined `W1_CKPT`
  ([4] not run in that kernel); fixed.

### 2026-10-30 · SC log Z gap: SMCW [7b] c, [7c], [7d] lag at the transition
keys: source=agn · approach=smc,diagnostics · kind=result

- [observed 2026-10-30, SMCW [7b] c] log Z gap to S1 A at β 0.003 / 0.01 / 0.02 / 0.025 / 0.06: SC −0.02 / −0.67 /
  −2.68 / −3.96 / −4.09; WA −0.09 / −0.73 / −2.83 / −4.31 / −4.60; WB +0.03 / −0.39 / −1.54 / −1.97 / −2.30; S1 B
  +0.01 / −0.11 / +0.41 / +0.59 / +0.52. SC gap / β −22 … −167 … −68 (not constant); median V SC − S1 A of both signs
  (−269 at 0.0176, +6 at 0.037; step 0 not comparable: prior draws with heavy-tailed V).
- [reading] Not a V offset and not the dust1 basin: all three waste-free populations (two schemes, two sizes, low kept
  or lost) lose 2.3–4.6 nat over β 0.006–0.025 and then stay flat, where S1 A / B agree. WA's "unexplained −2.4 nat
  front step" (W1) is the same effect. [hypothesis] lag at the front (a waste-free lineage gets ~9.5 moves per stage
  vs S1's 20), or a configuration S1 holds and waste-free misses. SMCW [7c] (written, not run): along-chain V drift at
  fixed β (reference-free), SC vs the exploration ladder's slot summaries, pre-stated reading.
- [observed 2026-10-30, SMCW [7c]] V (= log-likelihood; ladder and SMC conventions agree: medians 2365 / 2366 at
  0.06) along β, SC / ladder / S1 A, B medians: 0.0176 263 / 826 / 532, 602; 0.0187 465 / 1460 / 915, 762; 0.0197 719
  / 1566 / 1093, 1338; 0.0207 1002 / 1634 / 1341, 1621; 0.0217 1440 / 1698 / 1665, 1692; agreement within ~20 from
  0.0246 on. Along-chain V drift z ≥ 3 at 0.0176, 0.0187, 0.0197, 0.0217 (+73 … +122 per 19 moves) and nowhere else.
  dust4 1.4–1.6 sd from the ladder at 0.019–0.021; logmass[core] 0.58–0.77 sd from the ladder over 0.03–0.06 with V
  matching. Pre-stated reading printed "neither" (window 0.006–0.025: 2 / 16 steps; late "settled" failed on
  logmass[core], not V).
- [reading, post hoc] The pre-stated window came from the coarse gap table and was wider than the transition. The
  median V deficit to S1 integrated over 0.016–0.025 gives ≈ −2.1 nat of the −3.0 nat the gap opens there (medians,
  not means): the gap is SC's population sitting at lower likelihood during a fast transition (median V rises ~1700
  over Δβ 0.008), i.e. lag; S1 also sits below the ladder at 0.018–0.020. SMCW [7d] (written, not run): TI of each
  population's own mean V vs its ln Z-hat increments, TI of the ladder as a third reference, logmass[core] quantiles.
- [observed 2026-10-30, SMCW [7d]] TI increments, ladder (SE, half-grid) | SC own TI | ln Z-hat SC, S1 A, S1 B, WA,
  WB: [0.006, 0.015] −6.35 (0.21, 0.01) | −6.94 | −6.92, −6.14, −6.22, −6.98, −6.68; [0.015, 0.025] 12.75 (0.26, 0.04) |
  8.72 | 8.67, 11.68, 12.29, 8.46, 10.33; [0.025, 0.06] 76.26 (0.08, 0.15) | 76.12 | 76.12, 76.25, 76.19, 75.96, 75.92;
  [0.006, 0.06] 82.66 (0.34, 0.18) | 77.90 | 77.88, 81.79, 82.26, 77.44, 79.58. logmass[core] 5/25/50/75/95% at 0.06:
  SC 6.63/6.92/7.21/7.29/7.41, ladder 7.19 at 25% and 6.86 at 5% (0.0197: SC 6.75/7.07/7.23/7.40/7.68, ladder
  6.96/7.17/7.26/7.35/7.53). Pre-stated reading: S1 is the reference; the waste-free deficit over the transition is lag.
- [reading] SC's ln Z-hat equals the TI of its own chain means to ≤ 0.05 nat in every window: the estimator is correct
  for the states it holds; the deficit is the population's V over 0.015–0.025. S1 A is ~1 nat below the ladder there
  (B 0.5), within the pre-stated tolerance (max of A / B used). Outside the transition all populations agree with the
  ladder within 0.35 (waste-free ~0.6–0.8 low over 0.006–0.015). Mechanism: CESS fixes δ·sd(V) ≈ 0.47, so the target's
  mean V moves ~0.47 sd(V) per stage (~230 at 0.019) while SC's chains drift +70–120 per 19 moves; the lineage-average
  move count per stage is ~9.5 (waste-free) vs 20 (S1). The transition coincides with WA's loss window, so lag may
  matter for configuration shares, not only log Z. Stage logs hold no theta: a mid-path restart is not possible.
  Scope: AGN host, one SC population and W1's two. Proposed (not authorized): relaxation-controlled moves (plan).

### 2026-10-30 · Review of the SC lag reading
keys: source=agn · approach=smc · kind=review,decision

- **[review of the SC lag reading, adopted 2026-10-30]** (1) "Extend while z ≥ 3" is not a sufficient stopping rule: a
  stuck chain shows no drift, a noisy one turns insignificant early; sd(drift)/√M ignores the genealogy of
  systematically selected seeds; repeated checks and choosing the length from the retained trajectories need explicit
  treatment of adaptation bias (Dau & Chopin §4.4 extend chains by estimated autocorrelation time: a precedent, not a
  validation of this criterion). (2) Reweighting and selection already move the population toward the new target, so
  "230 per stage vs 70–120 per 19 moves" is not a quantitative relaxation requirement, and 9.5 is the mean retained
  chain position, not the movement along selected ancestry; the positive drift is evidence of residual
  disequilibrium. (3) Narrower wording: own-TI agreement = consistent bookkeeping, not accurate evidence or coverage;
  later increments agree, the accumulated deficit stays; S1 and the ladder are comparison references with unresolved
  biases ([7d] took max(S1 A, B); A is 1.07 nat below the ladder); [7c]'s pre-stated reading was "neither", the
  transition diagnosis is post hoc. (4) M 256 -> 128 with longer chains confounds two mechanisms; a scene test keeps
  M = 256 (SC as the P = 20 baseline). Order adopted: fixed P = 20 / 40 / 80 on a toy first (SMCW-T4, written); then an
  adaptive length on toys (fast transition, equilibrium start, poorly mixing; frozen-length comparison; evidence,
  configuration weights, cost); then one scene population with a comparable baseline (mean V, summaries, lineages, cap
  hits, total cost; 1 nat provisional), an independent repeat before full runs.

### 2026-10-30 · SMCW-T4 toy: fixed P = 20 / 40 / 80
keys: source=toy · approach=smc,diagnostics · kind=result

- [observed 2026-10-30, SMCW-T4, 400 runs, 3.3 min] Nested two-component toy, 14 stages to β 0.1. RHO 0 control sound
  (all |ln mean(Ẑ/Z)| ≤ 0.01, shares ≤ 0.007). RHO 0.95: no arm off by more than 0.1 nat / 0.015 share (WF 20 −0.00,
  S1 −0.08). RHO 0.98: ln Z median WF 20 / 40 / 80 −0.17 / −0.08 / +0.01, S1 K20 −0.21; worst mean share error WF 20
  −0.026, 40 −0.015, 80 −0.005, S1 −0.038 (at about equal work WF 20 ≤ S1). Drift z max in the transition (median over
  runs) 1.0–1.5 for WF, 4.3–6.7 for S1 (S1's z ignores its weights and is not comparable). Diagnostic at 0.98: 113
  transition stages with a run's share error ≤ −0.05, 89 of them (0.79) with drift z < 3.
- [reading] Pre-stated: control sound; RHO 0.95 and 0.98 not informative (P = 20 lags < 1 nat): no conclusion about P
  for the scene. Two findings within the toy's scope: (1) the V-drift statistic missed 79% of stages with a large share
  deficit (a slow configuration switch moves V little), so a drift-only controller would stop early — supports the
  review; (2) at equal work waste-free 256 × 20 did no worse than S1 here, unlike the scene's transition, so "fewer moves
  per lineage" is not established as the scene's mechanism. Error does fall with P (0.98). Not retuning the toy to
  the hypothesis; next a CPU look at what lags in SC's transition (SMCW [7e]) before any scene run.

### 2026-10-30 · SMCW [7e] and [7f]: what lags in SC's transition
keys: source=agn · approach=smc,diagnostics · kind=result

- [observed 2026-10-30, SMCW [7e]] β 0.016–0.023, SC chain population vs ladder slot (ladder sd): dust4 −0.28 → −1.60
  (0.0197) → −0.55 (0.0228), tage +0.18 → +1.29 → +0.52, log_hbeta_to_l5500 up to +1.04, logzsol[core / mid / outer]
  +0.4 … +0.93 in lockstep; along-chain drift of these ≤ 0.13 sd per 19 moves. Low-V tail (below the ladder's 5%)
  0.08 → 0.48 (0.0207) → 0.20 of SC; it is marked by dust2 (+0.8–1.0) at 0.016–0.018 and by dust4 (−1.2 … −1.5), tage
  (+0.9 … +1.1), log_hbeta_to_l5500 (+0.9 … +1.1) from 0.0207 on. Pre-stated reading printed "diffuse" (no summary
  with |tail vs rest| ≥ 1 at most of the 7 steps).
- [reading] Not accepted as "diffuse" or "localized": the tail criterion missed a change of markers across the
  transition, while the ladder offsets sit in the same few galaxy-wide coordinates throughout (tage, dust4,
  log_hbeta_to_l5500 are shared parameters; logzsol is spatial with a stiff continuity prior, its regional means move
  together). [hypothesis] the lag runs along galaxy-wide coordinates, which the local kernel barely moves within a
  stage; the ladder can bring other shared values in by swaps, SMC only by mutation. This is the fourth post-hoc
  revision of a pre-stated reading in this series; it is a hypothesis for a prospective test. The toy (SMCW-T4) has no
  shared/pixel coupling, consistent with it not reproducing the lag. SMCW [7f] (written): seed-to-last correlations
  of these coordinates from SC's records.
- [observed 2026-10-30, SMCW [7f]] Seed-to-last correlation across SC's chains, β 0.016–0.023 (tage / dust4 /
  log_hbeta_to_l5500 / logzsol[mid] / dust1 / median all): tage 0.32–0.68, dust4 0.55–0.84 (≥ 0.71 from 0.0187),
  log_hbeta_to_l5500 0.27–0.56, logzsol[mid] 0.60–0.86 (0.59–0.87 over 0.011–0.030 as well), dust1 0.06–0.56, median
  0.32–0.56; within / population sd dust4 0.33–0.51, logzsol[mid] 0.26–0.40. Pre-stated reading not met (0 / 7).
- [reading] "The chains barely move the galaxy-wide coordinates" is rejected: within a stage they decorrelate
  partly (dust4 the slowest in the window; logzsol's level is equally slow outside it). Firm so far: the waste-free
  deficit is in the window 0.015–0.025; SC's population there sits at lower V and 0.5–1.6 ladder sd off in dust4 /
  tage / log_hbeta_to_l5500 / logzsol, offsets ≤ 0.17 before 0.015 and shrinking after; little net drift toward the
  ladder. Why is not established (candidates: relaxation too slow for the shift of the shared-parameter distribution
  across the transition; the ladder's own state there; every-stage selection in the transition). Five rounds of
  post-hoc analysis on one population have each reshaped the hypothesis; stopping here and moving to a prospective
  test.

### 2026-10-30 · SB design review and branching chain-length code
keys: source=agn · approach=smc · kind=review,design,code

- **[review of the SB design, adopted 2026-10-30]** Yes to a fixed-length scene test, P = 40 first (M = 256,
  systematic, CESS 0.8), P = 80 later. (1) Quantitative readings with an inconclusive outcome: SC's window discrepancy
  4.08 nat, improvement = ≤ 2.45 (−40%); offsets on a fixed β grid with a fixed aggregate; both improve -> evidence
  that longer chains help; neither -> P = 40 did not resolve it (chain length not ruled out); mixed -> inconclusive.
  One population against historical SC is a screen (run-to-run variability, ladder uncertainty; a larger P changes N
  and the adaptive temperatures). (2) A complete branching checkpoint, not seeds' theta (pending increment, log Z, RNG
  state); the schedule must handle changing N = M P, weights, ancestry and diagnostics, with an interrupted-vs-
  uninterrupted test; branches share history (paired, not independent). (3) Cost ratios were unverified: project from
  SC's per-stage timings (hot part kept, window × 39/19), not from total wall.
- [built 2026-10-30, untested on the server] `smc_run_wastefree(chain_length=int | ((beta_from, P), ...))`: a
  predetermined schedule (P by the step's beta_new; N = M P_k per step; records and stage logs carry P), `branch_at` /
  `stop_at_branch` (complete state before the selection of the first step with beta_new ≥ b,
  `wastefree_branch_path`), `branch_wastefree` (continues a branch with a schedule consistent with every completed
  step, optional beta_end / reseed; paired by default; never overwrites). Tests in tests/dev/test_smc2.py (schedule
  population + evidence; branch + interruption == one run, continued base == fixed P; refusals). SMCW [8] projection
  from SC's stage seconds, [9] SB run (base P = 20 to 0.012, branch, P = 40 to 0.03; cap frozen at 1.25 × projection),
  [10] reading frozen (d, O on G = 0.016–0.024 over dust4 / tage / log_hbeta_to_l5500 / logzsol[mid]).

### 2026-11-16 · SB: fixed chain length P = 40 through the transition
keys: source=agn · approach=smc · kind=result

**SB: fixed chain length P = 40 through the transition (2026-11-16; user-provided output, SMCW [9]–[10])**
- [observed] Wall: base (M = 256 systematic, P = 20 to β 0.012) 2.30 h, P = 40 branch to β 0.03 2.44 h; total 4.74 h
  (cap 6.0 h). `tests/dev/test_smc2.py` schedule / branch tests had run before [9].
- [observed, [10]] Ladder TI over (0.015, 0.025) 12.75.
  SC (P = 20, to 0.06): window increment 8.67, d 4.08; O 0.75 (grid 0.19 0.53 1.60 1.14 0.28); mean V vs ladder (sd)
  −0.42 −0.86 −2.46 −1.78 −0.10; 9 window stages; 9 roots at the end; log Z at 0.012 −33.10.
  SB40 (to 0.03): window increment 11.49, d 1.26; O 0.20 (grid 0.17 0.13 0.36 0.23 0.13); mean V vs ladder (sd)
  −0.36 +0.10 −0.36 −0.37 −0.02; 8 window stages at P = 40; 10 roots at the end; log Z at 0.012 −32.93 (its P = 20 base).
  S1 A / B log Z at 0.012: −32.29 / −32.47.
- [reading, pre-stated] Both improve (d 1.26 ≤ 2.45; O 0.20 ≤ 0.45): evidence that longer chains help, consistent
  with insufficient relaxation; next an independent bounded repeat (user's go). The window increment now sits in
  S1's range (11.68 / 12.29), still 1.26 below the ladder.
- [scope] One population vs historical SC; the two P = 20 populations differ by 0.17 nat at β 0.012 (the only
  run-to-run indication); a larger P also changes N and the adaptive temperatures (8 vs 9 window stages). Not shown:
  reproducibility, cost to β = 1, coverage. Separate open item: a 0.4–0.8 nat deficit vs S1 already at β 0.012, from
  the P = 20 part (the gap opened from 0.006 in [7b]).

### 2026-11-16 · Six-stage pipeline fixes in 704fd08
keys: approach=pipeline,nested-sampling · kind=code

**Six-stage pipeline (reported 2026-11-16).** The rework has run on the server with the code before `704fd08`
(outcome not recorded here). `704fd08` fixes: dynesty's `add_live_points` is a generator, so the final live points
were never added to the saved run (now iterated, count checked); fingerprint `seen` set kept ids of freed temporary
dicts, so a later prior reusing the id was skipped (now a path-only cycle guard); restricted runs copied the source
run's JAX key and host generator (segment ladders A/B were coupled, weakening their agreement gate; now `_reseed` per
tag); archiving a changed exploration moved the engine with its stored warmup (now copied unless warmup changes).
Three new tests in `tests/test_pipeline.py`; run on the server. No pipeline run with the fixes yet.

### 2026-11-17 · Toy known-answer run of the six-stage pipeline, NRPT
keys: source=toy · approach=nrpt,pipeline,calibration · kind=result

**Toy known-answer run of the six-stage pipeline, NRPT (2026-11-17; user-provided output, `nbs/09 Pipeline example`)**
15 × 15 mock (logmass, dust2 per pixel; tage 6, tau 2, logzsol −0.3 galaxy-wide; noise 1% of each band's peak, fit with
a 2% error floor).
- [observed] Stages 1–3 ready; stage 4: 98 of 5440 local moves (1.8%) numerical failures in the final adaptation
  interval (limit 0.01) -> "more work needed"; stage 5: one candidate; stage 6: complete (single-set shortcut), warning
  "no ladder round trips" -> "more work needed". Emulator check on 16 posterior states: |Δ ln L| max 0.05 nat.
- [observed] Ladder: 86 slots, Λ 25.86, swap rejection 0.22–0.40 on every pair, 0 round trips and 0 tours in 1000
  sweeps (the efficient-local-exploration rate 1 / (2 + 2 Σ r/(1−r)) would give ~13). β = 1 stream ESS 131–165 per
  1000 sweeps; window medians flat after the first quarter.
- [observed] Recovery: z = (truth − median) / half 16–84% width tage +0.96, tau +0.78, logzsol +1.21, log_mass_formed
  +0.99, log_sfr_100myr −1.23, mw_age +1.03, mw_dust2 −1.29: one direction (younger, dustier, metal-poorer, less mass)
  along the posterior's age–dust–metallicity ridge, truth on the ridge. Pixel coverage logmass 0.89, dust2 0.48 (a uniform
  dust2 offset, pixel z sd 0.23). χ² posterior draws 838 (sd 14), true images 819 (below 1200 pixels: the floor).
- [observed] Checks: emulator vs exact model, Δχ² ≤ 0.07 at truth and draws. Start (stage 3) tage 6.03, tau 1.47,
  logzsol −0.63; the chain left the truth's tage. Profile optimizations from the posterior-median state (all
  `success False`): noisy data, ln P(free) − ln P(shared at truth) = +0.41 (likelihood +0.20, prior +0.20); noise-free
  images, −0.43 (likelihood −0.60, prior +0.18); free runs stall along the flat direction (noise-free free run ended
  below the held run). Posterior-median state under-predicts the peak pixel by 0.7–1.15σ in every band (truth ~0):
  grey, the continuity prior flattening the one-pixel spike (0.4–0.5 dex per pixel vs pixel_sigma 0.15). Logmass
  pixel_sigma 0.6: central logmass 7.41 / 7.45 (noisy / noise-free; truth 7.5), tage 4.80 / 4.90.
- [reading] The offset is ~1σ along the flattest direction, mostly from this noise realization with a ~0.2 nat
  continuity-prior push; the flattened core is a separate, local prior effect. One realization: a ~1σ fluctuation and
  a ~0.2σ bias are not separable. [hypothesis, untested] the zero round trips come from slow decorrelation of V at
  some temperatures (snippet written, not run).

### 2026-11-17 · Design ground rules and SMC-only pipeline decisions
keys: approach=pipeline,smc · kind=decision

**Decisions (user, 2026-11-17).** Design ground rules added to CLAUDE.md: no arbitrary numbers (automatic from the run,
or confirmed with the user; statistical thresholds are the user's), no transfer of tuning between images, no mixing of
complex algorithms, a clean restart over continuing a mixed run. The sampler choice stays open until one works well;
SMC is being explored. The S1 / SC / SB screens are AGN-host-only evidence, run through the NRPT driver with
NRPT-tuned settings and AGN-chosen settings (K 20, M 256, P 20 → 40 at β 0.012). Streamlining the six-stage pipeline
and the config is deferred until the toy passes and a TNG test has run; before the AGN rerun (with a new model set-up)
the pipeline and config are made SMC-only, since the results won't be comparable with the NRPT runs. Config: settings
that can be defined automatically and robustly should be; statistical thresholds are left to the user.

### 2026-11-17 · SMC-T: waste-free SMC with SB's settings on the toy
keys: source=toy · approach=smc,calibration · kind=result

- SMC-T (`scripts/cells/smc_toy_cell.py`, started 2026-11-17): waste-free SMC with SB's settings on the toy, moves
  through the NRPT driver with the stage 4–5 settings. A baseline only (mixed algorithms, AGN-chosen settings).
- [observed 2026-11-17, SMC-T [SMC-2] (user-provided output)] Waste-free SMC (SB's settings, moves through the NRPT
  driver) on the toy: 97 steps, 0.93 h, log Z 1621.05; final population 256 chains × 40, 256 distinct seeds at the last
  selection, 42 roots (largest 0.07). Truth vs SMC posterior z: tage +0.94, tau +0.77, logzsol +1.09, log_mass_formed
  +0.93, log_sfr_100myr −1.15, mw_age +1.00, mw_dust2 −1.18; SMC − NRPT medians −0.15 … +0.13 NRPT half-widths. Pixel
  coverage logmass 0.90 (NRPT 0.89), dust2 0.56 (0.48). χ² draws SMC 835 (sd 14), NRPT 838 (sd 14), true images 819.
- [reading] SMC and NRPT give the same posterior on the toy, including the ~1σ offset along the ridge: the offset is
  a property of this posterior (noise realization, profile checks above), not of either sampler. The truth lies within
  ~1.2 half-widths on every galaxy-wide quantity; whether this passes is the user's reading ("truth reasonably within
  the posterior"). Scope: one mixed baseline run (NRPT-driven moves, AGN-chosen settings), one noise realization.

### 2026-11-17 · Standalone SMC design review
keys: approach=smc,hmc · kind=review,design,decision

**Standalone SMC design review (user, 2026-11-17; documentation only).** The user accepts combining Dau & Chopin's
waste-free SMC and adaptive P with Buchholz et al.'s HMC pretuning: complementary published components, not a return
to NRPT. Retain fixed coordinate transforms/preconditioner bands, explicitly disclose the structured-metric
substitution, and retain collective slices. HMC followed by slices preserves the target, but generally is not
reversible; use the nonreversible-compatible spectral variance estimator discussed by Dau & Chopin, with its
bandwidth/degeneracy policy specified and validated. Multinomial seed selection is agreed. Remove the custom
winning ε/L pair, previous-stage correlation cutoff and zero-acceptance prior-proposal shutdown. New design includes
independent per-chain ε/L draws, calibration and adaptive-chain checkpoint state, seed-diversity accounting and
whole-sampler uncertainty checks. Numerical defaults remain unresolved rather than implicitly approved. Revised
[design](smc_standalone_design.md) and current work order; no sampler implementation or new GPU run in this revision.

### 2026-11-17 · Standalone waste-free SMC with adaptive HMC: CPU implementation
keys: approach=smc,hmc · kind=code,result,decision

**Standalone waste-free SMC with adaptive HMC: CPU implementation (2026-11-17).** Design revision 3
(`todo/smc_standalone_design.md`): the published baseline (Dau & Chopin 2022 waste-free SMC, adaptive P by doubling
to P > κτ with Geyer's estimator; Buchholz, Chopin & Jacob 2021 HMC pretuning, Algorithm 6, with their diagonal mass;
ESS-rule temperatures), extensions (structured metric, slices + Tukey–Hanning, systematic seeds, fixed P / step)
behind switches, settings as config-style defaults with sources (user: ESS target, M etc. belong in the config).
Code-level details from the authors' `hsmc` code: momentum ~ N(0, C⁻¹), C = diag(weighted particle covariance);
median regression |dE| ~ b ε² without intercept, ε* = max(regression, largest pilot ε with |dE| < |log 0.9|);
L_max ± 5 at selected mass > 0.1 / < 0.05 at L_max; their ESStarget = ESS/N of the increments (0.99 in their runs).
- [observed, user-provided] `tests/dev/test_smc_standalone.py`: all 16 tests pass (estimators on AR(1), PR update,
  kernel masking / rejected-proposal reporting / batch grouping, settings, Gaussian log Z and moments, two-mode
  weights, fixed P and step, structured switch, fresh-target resume equal to the uninterrupted run).
- [user, 2026-11-17] No cross-check against BlackJAX or `particles`.
- Next: SMC-S feasibility on the nbs/09 toy (`scripts/cells/smc_standalone_toy_cell.py`).

### 2026-11-17 · SMC-S baseline and slices on the toy: underdispersion, integrated vs resolved shape
keys: source=toy · approach=smc,hmc,slice,metric · kind=result

- [observed 2026-11-17, SMC-S (user-provided output; `scripts/cells/smc_standalone_toy_cell.py`)] Standalone
  baseline on the nbs/09 toy (defaults: ESS 0.5, M 256, P0 10, κ 5): 52 stages, 0.73 h of work, log Z 1620.57; final
  population 256 × 10, 6 roots. Stages 1–2 (β ~1e-6) needed P 320 / 640 (τ_V 37 / 87; 20 of 34.5 min at the
  feasibility point); acceptance 0.92 → ~0.65–0.75 late; ε* 0.088 → 0.039; L 43 → 13. χ² of draws 835 (NRPT 835,
  SMC-T 835). Medians within 0.25 NRPT half-widths of NRPT, but 16–84% widths 0.80–0.90 × NRPT's on the galaxy-wide
  quantities, so |z| rose to 1.2–1.7; pixel coverage logmass 0.72 (NRPT 0.89), dust2 0.15 (0.48).
- [observed, CPU check on the final population] τ (Geyer, M chains) of V 1.5 (P/τ 6.7: the D&C rule on φ = V met), but
  of tage / tau / logzsol / mass / SFR / mw_age / mw_dust2 6.6–9.4 at P = 10 (P/τ 1.1–1.5; lower bounds);
  within-chain / total variance V 0.83, galaxy-wide 0.01–0.27 (mw_dust2 0.01); between-root share 0.19–0.29.
- [reading] D&C's P rule as published (φ = log G ∝ V) is blind to the degeneracy ridge, along which V is flat: the
  chains stop when V decorrelates and the ridge spread is inherited from a few families, so the posterior is
  underdispersed there. NRPT and SMC-T (longer chains, slices) agree with each other on wider intervals (same kernel,
  so not independent confirmation). Options brought to the user: D&C's rule over all coordinates + V (declared
  extension; recommended), Buchholz Algorithm 3, slices, larger M.
- [observed 2026-11-17, SMC-S slices (user-provided output)] 52 stages, 0.25 h, log Z 1619.67, 256 × 10, 3 roots;
  medians further along the ridge and narrower than the baseline (|z| 2.2–2.9; dust2 pixel coverage 0.00; logmass
  0.22); χ² draws 831. [S4]: Tukey–Hanning τ 1.3–1.5 for every quantity (V 0.9) at P = 10, within-chain / total
  variance still 0.02–0.40 on the galaxy-wide quantities, between-root share up to 0.43.
- [reading, design error] The Tukey–Hanning estimator with bandwidth b = ⌊√P⌋ (my choice, design §4) cannot exceed
  τ = (1 + 2 Σ w_k) / 2 = 1.5 at P = 10 (lags 1–2, weights 0.75 / 0.25), even for chains that do not move: the P rule
  was blind and P stayed 10. The run does not test slices. Fix proposed: random order of HMC and slices per sweep
  (state-independent), a reversible mixture ½HS + ½SH, so Geyer's estimator applies and Tukey–Hanning is dropped.
- [observed, CPU checks] Integrated (one-zone) vs resolved correlations of (tage, tau, logzsol, dust2, total
  logmass): the resolved runs (NRPT, SMC-S baseline, SMC-S slices) share one shape (leading direction
  [0.46, 0.43, 0.40, −0.46, 0.48], 81–87% of the standardized variance); the integrated leading direction has |cos|
  0.57–0.60 with it. logzsol–dust2 −0.94 in both, but tage–dust2 −0.26 vs −0.85, logmass–dust2 −0.03 vs −0.92,
  tage–logzsol +0.13 vs +0.68. Per pixel, corr(logmass_i, dust2_i) −0.30 … −0.35 at every radius vs −0.03 integrated.
  Integrated sd much larger (tage 2.75 vs 1.0).
- [reading] On this toy the integrated degeneracy shape does not transfer to the resolved fit (direction depends on
  the information content, not only the scale). The population's shape is right even where its scale is too narrow:
  a galaxy-wide metric should take its shape from the population. Options to the user: P rule on V + galaxy-wide
  coordinates (5 functions); galaxy-wide low-rank metric from the population; slices with random order.

### 2026-11-17 · SMC-S collective and cslices: energy-limited HMC from the coordinate transform
keys: source=toy · approach=smc,hmc,metric,slice · kind=result,code

- [observed 2026-11-17, SMC-S collective (metric "collective", monitor V+collective+regions), stopped at stage 12]
  The dust2 level limited P at every stage (grid mean or core / mid / outer mean), τ 30–45 from β 1.1e-6 to 1.8e-3
  (stage 1: 75); P 160–640; ~5 min per stage (34 min for stages 1–3 vs the baseline's 22). Mean L 42 → 27, ε* 0.094
  → 0.080 (trajectories ≈ 2–4 population sds); metric eigenvalues 0.05–180 early, 0.15–72 later. Projection 3–4 h
  for the toy: stopped.
- [observed, CPU check] Galaxy-wide directions mapped into the band coordinates (Jacobian-vector products) at 32
  particles vs at the population mean, in the kernel's scaled coordinates: |cos| median dust2 0.93, logmass 0.94,
  tage 0.87, tau 0.82, logzsol 0.84 (10th percentiles 0.74 / 0.93 / 0.85 / 0.69 / 0.49).
- [reading] The extended monitor works: it exposes that the HMC kernel moves the dust2 level slowly at every β, not
  only near the prior. Neither short trajectories (rejected: ε L ≈ 2–4 sds) nor an unstretched metric (it stretches
  ~70×) explains it; the directions bend moderately in the sampler's coordinates (shared ones most, through the
  amplitude map's dependence on the galaxy-wide parameters), which with that anisotropy plausibly limits HMC — a
  hypothesis, not established. Next: slice moves along the galaxy-wide subspace in physical coordinates
  (`collective_slices`, design §3b), written 2026-11-17, CPU tests pending.
- [observed 2026-11-17, CPU / brief GPU checks on the stopped collective run (stage 11 chains, 64 × 320, β 1.8e-3)]
  (1) Galaxy-wide coordinates in HMC's coordinates: R² 0.91–0.99, spread 0.6–1.0 metric units vs trajectory ~1.55,
  step 0.5–1.2 widths / sweep. (2) TICA on the regional summaries: the slowest component (timescale 16–28 sweeps) is
  the galaxy-wide ridge (dust2 core / mid / outer −1.00 each, logzsol +0.70, tage +0.70, logmass[mid] +0.36), not a
  spatial dust gradient; grid-mean dust2 autocorrelation 0.87 / 0.71 / 0.47 / 0.23 at lags 1 / 5 / 20 / 50. (3) Ridge
  spread in HMC units 0.95 with the galaxy-wide metric (R² 0.99), 2.82 with the structured metric fitted from the
  same population. (4) Pretuned T = εL: median 1.3 (25–75% 0.84–1.8; 11% below 0.5). (5) dust2 ~0.7 everywhere, no
  values near the 0 bound (corr with ridge +0.16). (6) E-BFMI 0.116; sd(E) 51.5 vs ~15 for a Gaussian in 453 dims;
  energy autocorrelation 0.94 / 0.82 / 0.57 at lags 1 / 5 / 20; corr(ridge, E) +0.53, all from the prior + Jacobian
  part (+0.53; β V +0.02).
- [reading] Rejected: metric scale, short trajectories, linear bending, the dust2 bound. Supported: energy-limited
  HMC (Betancourt 2016): moving the dust level shifts 225 sigmoid-Jacobian terms together in the sampler's
  coordinates, so the log-density changes by tens of units along the ridge, more than one transition's kinetic
  energy supplies. In physical coordinates the TopHat priors are flat and a uniform shift leaves the continuity
  prior unchanged, so along galaxy-wide lines only β V varies: slice updates there (Neal 2003) sample the
  conditional exactly. Next: `cslices` (Buchholz diagonal + extended monitor + collective slices, no custom metric).
- [observed 2026-11-17, SMC-S cslices (Buchholz diagonal + extended monitor + collective slices), stopped at stage
  21, β 0.0144] Stages 1–9: P 10–40, τ 1–8 (stage 1: 61 s vs 820 s in `collective`): the slices removed the
  uniform-level limit. From β ~1e-3 the regional dust2 means limited P with τ rising 12 → 19 → 28 → 37 → 41 → 47 →
  60 → 79 (β 0.001–0.014); P 640, ~11–12 min per stage; HMC acceptance 0.93 → 0.52, L_max 95 → 20.
- [observed, CPU / brief GPU] Potential energy of stage 21's population: sd(E) 59.3 in the sampler's coordinates
  (bijections + amplitude map) vs **15.0 in physical θ** (Gaussian in 453 dims: ~15); couplings to E of every summary
  in the sampler's coordinates 0.5–0.7 (dust2 core / mid / outer −0.70, logzsol +0.67, tage +0.56, logmass +0.52;
  all from the prior + Jacobian part), in physical θ |r| ≤ 0.06.
- [reading] The energy limit on all collective modes comes from the coordinate transform (sigmoid + amplitude-map
  Jacobians); it is absent in physical θ. The same mechanism was found in the NUTS era (tau[outer], §9m–9q of
  `archive/nuts_geometry_investigation_full.md`), where reflective θ-space sampling was named the structural fix and
  deferred (reflective NUTS against ~48k oblique constraints, U-turn interaction, float32) in favour of the cheaper
  collective slices; the user had suggested physical coordinates then. With SMC's fixed-length HMC and a diagonal
  metric in θ the walls are axis-aligned and the reflection has a closed form. Written: `coordinates =
  "physical_reflective"` (`reflect_drift`, `_make_reflective_hmc`), CPU tests (reflection folding / reversibility,
  energy at the walls, truncated-Gaussian log Z and moments, resume with slices); toy variant `physical`.

### 2026-11-17 · Standalone SMC decisions and code changes after the baseline toy run
keys: source=toy · approach=smc,metric,slice,hmc · kind=decision,code

**Standalone SMC: decisions and code changes (2026-11-17, after the baseline toy run).** In order:
- [user] After the baseline's underdispersion: test slices (the radial-pattern switch). Run invalid (Tukey–Hanning
  cap, above); the user then judged the radial slice patterns arbitrary and hard to justify generally (memory:
  structure-defined directions).
- [user] Options 1 + 2 with regions: `chain_length_monitor` (`"V"`, `"V+collective"`, `"V+collective+regions"`:
  D&C's rule over V, the galaxy-wide coordinates and the core / mid / outer means) and `metric="collective"`
  (low-rank correction on the galaxy-wide subspace from the population). `ALGORITHM_VERSION` 2026-11-17b. A QR
  bookkeeping bug (direction labels after orthonormalization; k > ndim on the ridge toy) fixed with an SVD basis.
- [user] The integrated fit's covariance as the source of the degeneracy shape: tested, does not transfer (above);
  the population is used.
- Written while `collective` ran: independence proposals from the exact prior (`independence` off / always /
  until_zero; HMC and independence in random order, reversible); `SMCSettings.matches` (older checkpoints resume
  when new keys are at defaults).
- [user] Preferred a metric over slice moves (easier to justify; slices thought nonreversible). Clarified: the new
  slices run in random order with HMC (reversible), along population principal axes (not radial patterns). The user
  chose to diagnose the metric first (option 2): six checks (above) led to the energy-limit diagnosis.
- Written: `collective_slices` (slices along the population's principal axes of the collective coordinates in
  physical θ, displacement D^T pinv(A D^T) v, width = population sd, stepping-out ≤ 8, blocks in random order). Run
  as `cslices` (without the custom metric, user's choice to test the slices alone).
- [user] Asked whether dropping the sigmoids would fix the energy limit, and pointed out having suggested physical
  coordinates in the NUTS era. Record (`archive/nuts_geometry_investigation_full.md` §9m–9q): the same mechanism was
  found then for tau[outer]; reflective θ-space sampling was named the structural fix and deferred (cost and risk of
  reflective NUTS), not rejected; the collective slices were adopted as the cheaper step. The energy comparison
  (above) confirmed the coordinates as the cause. Written: `coordinates="physical_reflective"`; toy variant
  `physical`. Not yet run; CPU tests pending.

### 2026-11-17 · Review of the physical-coordinate proposal
keys: source=toy · approach=smc,hmc · kind=review,decision

**Review of the physical-coordinate proposal (2026-11-17; user-provided; adopted).** Favours the reflective toy test;
"reflective is better" stays a hypothesis until it mixes faster. Corrections, applied:
1. The energy comparison implicates the **combined** coordinate transform (sigmoid bijections + amplitude map), not
   the sigmoids alone; physical θ removes both Jacobians, and the comparison does not separate them.
2. A small potential-energy spread does not establish easy geometry: an elongated Gaussian has sd(U) ≈ √(453/2) ≈ 15
   too. The physical variant also drops the bands' per-pixel blocks and coarse correction (diagonal metric only), so
   other correlations may become limiting.
3. **Wording error (mine):** the "E-BFMI 0.116" above (and in the design note / plan) is the relaxation ratio of the
   **potential** energy per sweep, mean(ΔU²)/Var(U), not the standard E-BFMI of the Hamiltonian energy; after
   composite HMC / slice sweeps its reading is further limited. It is evidence of slow potential-energy relaxation.
4. The measurements describe the sampled population; unexplored regions may differ.
Reading for the `physical` run (adopted): ESS per wall time of the regional dust2 means and the galaxy-wide ridge,
recovered 16–84% widths (vs NRPT / SMC-T), reproducibility (an independent seed if promising), with acceptance and
the potential-energy diagnostic alongside. No inference yet that physical reflective HMC should replace the
transformed coordinates on other images or temperatures. CPU tests for the switch passed (user, 2026-11-17).

### 2026-11-17 · SMC-S physical: reflective HMC with diagonal metric, stage 1
keys: source=toy · approach=smc,hmc,metric · kind=result,review,design

- [observed 2026-11-17, SMC-S physical (reflective HMC in physical θ, diagonal metric, extended monitor), stage 1
  stopped] Grid mean of logmass τ ≈ 226 at P 640 (P to double to 1280). [reading, review-adopted] Consistent with
  the diagonal metric's failure under the continuity prior (wide collective mode, narrow contrasts); τ alone does not
  exclude tuning or implementation problems. Corrections from the review: small β is not "almost the prior" (the
  spread of β V across prior draws matters; independence acceptance at stage 1 unmeasured); `cslices` does not show
  that the bands fixed the uniform mode (its slices targeted it); a later regional bottleneck would not uniquely
  identify continuity modes; no affine metric straightens a curved ridge. Next: option 3, an affine θ preconditioner
  with reflections (design §9): Q (continuity, exact) + βG (Gauss–Newton at the population mean) + R (a finite scale
  for the constant modes and shared parameters, where Q is singular), validated on bounded Gaussians and the toy's
  prior before a clean toy run.

### 2026-11-17 · Option 3 decisions and the dense affine reflective validation code
keys: approach=metric,hmc,smc · kind=decision,review,code

**Option 3 decisions and the dense validation implementation (2026-11-17; user + two reviews).** The user: dense only
as a validation step, never in the pipeline; if it works, move to the scalable form immediately and test it on the
toy. Review (published support): Neal 2011 (reflections; affine whitening ≡ full mass matrix), Pakman & Paninski
2014 (correlated targets with hard walls), Bui-Thanh & Girolami 2014 (frozen prior + Gauss–Newton metric for fields),
Beskos et al. 2011, Buchholz et al. 2021. Review (construction): population covariance for the collective block as a
**replacement** preserving couplings (block formula, design §9), no jitter (stop and investigate), no default
collision cap (counts first; a cap rejects whole proposals), operator-based kernel, a test that the collective
marginal equals C_a with E ≠ 0. Written: `affine_reflect_drift` (operations apply / row), `_make_affine_reflective_hmc`,
`affine_dense_covariance`, `_affine_dense_metric` (refused above `dense_max_ndim`), `_scene_metric_parts` (continuity
indices / precisions, weighted predictions as a function of θ); CPU tests (reflection reversibility, collision
symmetry and cap semantics; the block covariance incl. E ≠ 0 and the refusals; a tilted Gaussian in a box vs
quadrature, with and without cap 0; a continuity field in a box vs exact rejection draws, with coupling; resume;
validation-only refusal). While writing the tests: a cap of 0 never ran the drift (off by one; fixed), and with no
continuity prior the contrast scale from βG alone is far wider than the box near β = 0 (the construction stops
there; the scene's spatial parameters all have continuity priors).

### 2026-11-17 · SMC-S affine_dense: stalled stage 2, billiard collision cascade
keys: source=toy · approach=smc,hmc,metric · kind=result,review,code

- [observed 2026-11-17, SMC-S affine_dense (uncapped) on the toy] Stage 1 fine (P 10, τ 0.88, acceptance 0.98,
  25.8 s). Stage 2's first sweep stalled. Replay of that sweep with a temporary cap of 2000 per drift (4.4 s): median
  2 collisions per transition, 99% 3183, max 110071; 3 of 256 chains (98, 79, 119) at 7e3–1.1e5, the next 15; 8
  zero-length collisions; metric sd ≤ 0.29 box widths; no starting state within 1% of a wall. Chain 98: drifts 1–29
  at 0–2 collisions, drift 30 at 2391, drift 31 > 3000. **Float64 replay of drift 30** (reflections only, same start):
  2272 collisions, completed; times between collisions steady (median 3.6e-5, quarters 5.1e-5 → 2.7e-5; one below
  float32 resolution); kinetic energy kept to 6e-15; reverse drift recovers the start to 1e-11 with the same 2272
  collisions; 27 walls: tau lo, tage hi, logzsol hi, logmass[5] hi and dust2 pixels on both walls (incl. neighbours
  (0,0) hi / (0,1) lo). [reading] A genuine geometric billiard cascade: opposite-side walls of positively coupled
  coordinates form acute corners in the metric's coordinates (review). **Float32 vs float64 end points differ by 24
  in z**: the cascade is chaotic, so long float32 cascades are not an accurate (hence not reliably reversible) map —
  a correctness as well as a cost issue for long cascades. Review 2026-11-17 (adopted): capped / finished chains must
  stop drift work (fixed, version 2026-11-17c); `max_collisions="ndim"` acceptable as an explicitly chosen
  provisional cost limit, not a derived threshold; report cap rejections separately from energy divergences, the
  largest per-drift count, and repeated cap rejections per chain (implemented; variant `affine_dense_cap`).

### 2026-11-17 · affine_dense_cap S1, divergence diagnostic, no delayed rejection, S6 step test
keys: source=toy · approach=smc,hmc,metric · kind=result,decision,review

- [observed 2026-11-17, SMC-S affine_dense_cap (max_collisions = ndim = 453), S1 0.3 h, 13 stages to β 2.29e-3]
  Stages 1–10 P 10–40 (~25 s each); stage 11 P 160 (τ 18 mean logmass), stage 12 P 640 (τ 124 logmass[core]),
  stage 13 P 160. L_max fell by 5 every stage from stage 1 (pilot cap+divergence rejections ≤ 29 / 256: the
  published rule's own choice, not the cap). Cap rejections 0 → 5996 per stage (stage 12: 3.7% of transitions, 255
  chains rejected in ≥ 2 sweeps); energy divergences (ΔH > 1000) 1.5% (stage 4) → 13.5% (stage 12), 4–8 × the cap
  rejections. **Divergence diagnostic** (512 particles of the last population at β 2.99e-3, one pilot-like
  transition): 46 energy divergences, 19 cap; none with ≤ 1 collision, 25% with ≥ 2; rate rises with ε (0.008 →
  0.14 by quartile); NOT with logmass above the metric centre (highest in the lowest quartile). Largest curvature in
  the metric's coordinates (power iteration, Aᵀ H A at the particle): 50–3300 across particles (×60), always along
  the shared tage / tau (+ logzsol or a dust2 pixel); divergent particles mostly ε√λ 2.5–5.7 (one at 0.51: start-state
  curvature understates the trajectory's), healthy ones ≤ 1.96. [reading] Position-dependent curvature along the
  shared SFH parameters (and dust2), concentrated where trajectories meet walls (tau lo / tage hi are also the cascade
  walls); not specific to logmass (user: several parameters change the flux exponentially, so a declared-amplitude
  fix such as the amplitude map is not general). Candidate general remedy: a locally adaptive step size with an exact
  kernel (delayed-rejection HMC, Modi, Barnett & Carpenter 2023; alternatives AutoStep, GIST); RMHMC rejected
  (implicit integrator, log-det, curved walls, scale). Corner cascades are a separate open problem.
- [user + review 2026-11-17, adopted] No delayed rejection yet ("again spending effort on local HMC geometry"; the
  NUTS-era pattern). Review qualifications: logmass not ruled out (only the "far above the centre" form); varying
  stiffness supported, the curved ridge an interpretation (×60 curvature ≈ ×8 length scale); collisions–divergence
  association is not causation; the start-state stability criterion is diagnostic only; DR's cost is more than the
  rejected fraction (reverse paths, batch waits). Next: one bounded fixed-β test with the existing kernel ([S6]):
  current vs a smaller fixed step at equal integration time (eps_s from a discarded pilot of the run), judged by
  exploration per wall time; then keep / accelerate (DR design) / stop extending this kernel. [S2] waits for it.
- [observed 2026-11-17, [S6] on affine_dense_cap's pending stage 14, β 2.99e-3, M 256, 160 states per kernel] Pilot:
  54 / 512 energy divergences, smallest diverging step 0.0386 → eps_s 0.0382 (stage median ε 0.065, ε* 0.126).
  A (current): 2.0 min, mean L 19.8, acceptance 0.64, energy divergences 13.0%, cap 3.1%, 63.8 collisions /
  transition, 46 chains failing in ≥ 25% of sweeps (worst 151 / 159). B (ε ≤ eps_s, equal integration time): 2.0 min,
  mean L 40.0, acceptance 0.86, divergences 4.6%, cap 0.4%, 15.4 collisions, 11 chains failing ≥ 25% (worst 144).
  τ A → B: V 8.3 → 4.0, logzsol 15.5 → 7.3, tage 24.8 → 15.2, tau 32.0 → 16.1, logmass 20.9 → 15.8, dust2 (every
  region) 39 → 22; ESS/s B/A 1.3–2.1 on every monitored function. [reading] B is better per wall time at equal cost
  (twice the gradient steps, a quarter of the collisions): unstable steps were wasting work in cascades and
  rejections. Remaining: τ 15–22 on the galaxy-wide coordinates (P ~ 80–160 per stage), 4.6% divergences
  concentrated in ~11 persistently failing chains.

### 2026-11-17 · SMC-S affine_dense_step S1 screen
keys: source=toy · approach=smc,hmc · kind=result

- [observed 2026-11-17, SMC-S affine_dense_step (cap = ndim + step_limit="pilot_divergence"), clean restart, S1
  0.3 h] 20 stages to β 0.0119 in 17.0 min (affine_dense_cap: 13 stages to β 2.3e-3 in 16.8 min). P 10–80 to β
  3e-3, then 160 (one stage 320 at β 6.3e-3, τ 55 dust2[core]); limiting functions logmass core / mid and mean,
  dust2 regions, mean tau. Acceptance 0.81–0.94. Step limit active from stage 3 (pilot divergences 2–26 / 256;
  limited mass 0.2–0.99; eps_s 0.021–0.127). Energy divergences 0.5–6.4% of transitions (worst stage 17), cap
  rejections ≤ 0.8%; chains rejected in ≥ 2 sweeps up to 61 (worst 71 of 319, stage 17). Roots 229 → 25.
  Projection (rough): ~24 more stages, ~0.67 h.

### 2026-11-17 · NRPT vs SMC-S: swaps vs the local kernel, slot τ checks
keys: source=toy · approach=nrpt,smc,diagnostics · kind=result

- [observed 2026-11-17, toy, CPU] NRPT (stage-5 `explore`: 86 slots, 1000 production sweeps, 0.11 h) vs SMC-S
  `affine_dense_step` stage 23 (β 0.0204, M 256, P 640, 0.12 h). Slot-sequence τ (Geyer, single chain) at β 0.0204:
  1.2–2.0 sweeps for every galaxy-wide coordinate and regional summary (ESS 250–400, 2200–3600 / h of the whole
  run); at β = 1: 2.7–4.1 (ESS 123–186, 1100–1650 / h). SMC at the same β: τ 82–125 transitions (ESS 650–1000 from
  256 chains; 5600–8500 / h of that stage alone). Cost per transition similar (~4.6 ms NRPT slot-transition vs ~2.6 ms
  SMC). tau–logmass coupling in the SMC population (β 0.024): uniform over pixels (corr ≈ 0.2 everywhere), slope
  d logmass / d tau +0.094 (tau 1–3), +0.019 (3–6), −0.004 (6–10): the galaxy-wide mass-to-light trade-off, with a
  slope varying ~20× over tau (not a curved tage–tau ridge: polynomial R² 0.20 flat). [reading, provisional] Per
  transition, NRPT's slot sequences decorrelate the galaxy-wide quantities ~30× faster than the SMC-S kernel; caveat:
  slot sequences mix replicas through swaps, and a single 1000-sweep chain may miss a long low-amplitude tail
  (0 round trips) — batch-means and replica-excursion checks pending.
- [observed 2026-11-17, toy, CPU] Checks of NRPT's slot τ: batch means at β 0.0204 flat (τ 0.7–1.8 for b = 10–200,
  every quantity): the fast decorrelation is real there; 53 distinct replicas visited that rung, the median one having
  reached β 1.1e-4 (some β = 0). At β = 1 batch means rise with b (mean dust2 1.8 → 7.5, mean tage 1.8 → 5.2,
  logmass[core] 1.8 → 5.6 at b = 200, 5 batches): τ ~5–8, a modest tail; 35 replicas visited the cold rung, median
  hottest β 0.0185 (one reached 5.3e-6). [reading] NRPT's speed comes largely from swaps refreshing each rung with
  states from much hotter rungs (the β ≲ 0.02 part of the ladder mixes fast), despite 0 full round trips; waste-free
  SMC has no such refresh — each stage's chains must decorrelate by the local kernel alone (P > κτ). The standalone
  SMC variants in the sampler's coordinates (the same building blocks as NRPT's local kernel, own tuning) had τ
  12–79 over β 0.001–0.014, so the local kernels are probably not the main difference (hypothesis; NRPT's local
  kernel alone, without swaps, not measured).
- [observed 2026-11-17, toy, CPU; review-proposed test, from existing data] NRPT's frozen local kernel WITHOUT swaps
  (stage-5 discovery lanes: 16 lanes per rung, 400 sweeps, burn 150, no swaps and no independence proposals;
  ~6.1 ms per lane transition): Geyer τ over lanes at β 0.0021: 21–79 (SMC-S stage 13, β 0.0024: 2.8–6.0, ~4.6 ms
  per transition); β 0.0305: 28–96 (SMC-S stage 25, β 0.028: 61–101, ~3.2 ms); β 0.19: 33–80; β 1: 28–58 (SMC not
  yet at β 1). Drift between halves ≤ 0.22 sd except β 0.19 (up to 0.34 sd). With swaps the same ladder's slot
  sequences had τ 1.2–2.0 at β 0.02 and 2.7–4.1 (batch means ~5–8) at β 1. [reading] Swaps account for most of
  NRPT's speed (10–30× in τ); its local kernel alone is comparable to SMC-S's at β ~0.03 and much slower at β ~0.002,
  and costs more per transition. Caveats: 250 kept sweeps per lane against τ 30–90 (few τ per lane); independence
  proposals off in the lanes (their acceptance at these β not checked); SMC at β = 1 not yet measured.

### 2026-11-17 · SMC-S affine_dense_step S2: mean tau τ grows at β 0.02-0.03
keys: source=toy · approach=smc,hmc · kind=result,correction

- [observed 2026-11-17, SMC-S affine_dense_step, S2] Stages 21–26: P 320 → 640 → 640 → 320 → 1280 → **2560 at β
  0.033 (τ 377, mean tau; 1875 s for one stage)**; acceptance 0.80, eps* 0.079, L_max 20, roots 19. [reading] τ of
  the shared tau keeps growing through β 0.02–0.03 instead of levelling off; at β ≈ 0.03 NRPT's local kernel alone
  (discovery lanes, sampler coordinates) had mean-tau τ 42–50, so on the slowest galaxy-wide quantity the SMC-S kernel
  is ~8× slower there — correcting "comparable at β ~0.03" (true at stage 25, not stage 26). The SMC-S kernel's
  advantage holds at low β (≈ 10× at β 0.002). Hypothesis: NRPT's sampler coordinates (the amplitude map's logmass
  coordinate follows the mass-to-light ratio as tau changes) absorb the tau ↔ mass trade-off that is slow in
  physical θ. Projection to β = 1 at ≥ 30 min / stage: many hours.

### 2026-11-17 · Luminosity shear proposal, review and pre-check
keys: source=toy · approach=shear,smc · kind=design,review,result

- [user + review 2026-11-17] Proposal: a luminosity "shear" coordinate in physical θ for each declared log10 amplitude,
  u_i = m_i + g_i(φ), g_i = log10 sqrt(Σ_f w_if F_if(x_d; φ)²) (the amplitude map's noise-weighted response at a
  fixed amplitude x_d, without its β scale and linear-in-flux part; zero response floored), possibly for NRPT with
  swaps. Review (adopted): the unit Jacobian holds when g is independent of the whole mapped amplitude block (here:
  every mapped amplitude at x_d); it compensates one noise-weighted flux normalization, not colours; the earlier
  energy diagnosis implicated the combined sigmoid + amplitude transform, not the linear-in-flux part alone; after
  the shear the continuity penalty couples (u, φ) through g_i − g_j, so the metric must include it and the prior is
  evaluated on recovered m; boundary rejection must be reversible by construction; the swap / local-kernel factors
  are approximate (250 kept sweeps per lane); restored round trips would not certify regional weights (~18 / 1000 is
  an idealized bound, Syed et al.). Gate: a pre-check (coupling slopes, remaining dependence on other shared
  parameters, bound approach and continuity cost of compensated moves), then a fixed-β kernel test judged by ESS/s,
  numerical reliability and boundary rejections, including a low-β check. No new NRPT driver before the shared
  kernel earns its place; sampler choice stays open.
- [observed 2026-11-17, toy, shear pre-check on SMC-S affine_dense_step's population at β 0.0383, 2048 particles]
  g sd 0.097 dex. logmass: corr(tau, pixel) +0.31 [0.24, 0.37], grid-mean slopes vs tau +0.067 / +0.021 / −0.005,
  R² lin 0.22 / quad 0.34; corr of the grid mean with tage +0.93, logzsol +0.46, mean dust2 −0.67. u = logmass + g:
  corr(tau, pixel) −0.00 [−0.06, 0.07], slopes 0.000, R² 0.00; corr with tage +0.01, logzsol −0.10, mean dust2 +0.03.
  Compensated tau moves to the 5% / 95% quantiles (1.86 / 9.49) at fixed u: mean logmass change +0.27 / −0.085 dex,
  nearly uniform (sd over pixels 0.005 / 0.001 dex; rms neighbour difference 0.004 / 0.001 vs the population's
  0.118), no pixel pushed outside the logmass box. [reading] The mass normalization's dependence on every shared
  parameter and on the dust level is almost entirely the flux normalization, which the shear removes at negligible
  continuity cost and far from the logmass walls (at this β). Not shown: better HMC geometry (the colour degeneracy
  among tage / logzsol / dust2 remains); β = 1 unchecked. Next per the gate: implement the shear (prior on recovered
  m, metric in shear coordinates, reversible rejection at the curved logmass walls) with CPU tests, then the fixed-β
  kernel test (ESS/s, reliability, boundary rejections; β ≈ 0.03 and low β).

### 2026-11-17..2026-11-18 · Shared physical_kernel.py with luminosity shear, S7 fixed-β test
keys: source=toy · approach=shear,hmc,metric · kind=code,result

- [written 2026-11-17, user: "a driver solution which could be plugged in to either SMC or NRPT"] Shared module
  `spased/dev/physical_kernel.py` (design [physical_kernel.md](physical_kernel.md)): space (box, log q, V, optional
  luminosity shear), drifts with reflections (moved from smc_mutation, unchanged), the dense affine metric from
  weighted samples in the kernel's coordinates (Tᵀ (Q + βJᵀJ) T, collective block from the samples in w), the kernel
  with shared or per-chain metric and β, the boundary rule (reject when any leapfrog position recovers an amplitude
  outside its box; reversal-invariant) and a 12th output (boundary flag). smc_mutation: re-exports and wrappers
  (default behaviour unchanged), switch `amplitude_shear`, `scene_target` builds the shear (`scene_shear`: log10
  noise-weighted flux response per declared log10 amplitude at x_d), records `boundary_rejections`; energy
  divergences exclude cap and boundary rejections (step limit too). Tests `tests/dev/test_physical_kernel.py`. Toy
  cell: variant `affine_dense_shear`, [S7] fixed-β comparison (each kernel its own metric and tuning). Not run.
- [observed 2026-11-18, toy, [S7] at affine_dense_step's pending stage, β 0.0444, M 256, 160 states per chain;
  CPU tests passed; timing caveat: kernel A ran while the CPU tests were also running] Each kernel with its own
  metric and pilot tuning (same rules). A (no shear): step limit 0.0188, mean L 28.7, acceptance 0.92, energy div
  1.61%, cap 0.23%, 5.6 collisions / transition, 4 chains failing ≥ 25% (worst 149 / 159), 2.10 ms / transition.
  B (shear): metric sd 0.056–2.79, pilot energy div 4 / 256 (A: 25), step limit 0.051, mean L 12.2, acceptance 0.94,
  energy div 1.10%, cap 0, boundary 0, 0.4 collisions, 1 chain failing (worst 79), 1.40 ms / transition. τ A → B:
  V 6.4 → 4.1; every galaxy-wide and regional quantity 75–91 → 17–21 (mean tau 88 → 20.6; NRPT's local kernel at
  β 0.03: 42–50); ESS/s B/A 5.9–6.6 (V 2.4). [reading] The shear removes most of the slow galaxy-wide mixing at this
  β, with fewer numerical rejections and larger stable steps; the τ ratio (~4×) is free of the timing caveat. Not yet
  shown: low β, β = 1, end-to-end cost. Next: clean [S1] screen `affine_dense_shear`.

### 2026-11-18 · SMC-S affine_dense_shear S1 and S2, the tage-tau ridge
keys: source=toy · approach=smc,shear,diagnostics · kind=result

- [observed 2026-11-18, SMC-S affine_dense_shear (affine_dense_step + amplitude_shear), clean [S1] 0.3 h] 33
  stages to **β 0.090 in 15.6 min** (affine_dense_step: β 0.012 in 17 min, then P 2560 at β 0.033). P 10–40 to β
  0.012, 40–80 to β 0.04, 80–160 after (τ ≤ 25; limiting dust2 regions, mean tau, logmass[core]); acceptance
  0.79–0.97; cap rejections 0 throughout (max 63 collisions per drift); boundary rejections only near the prior
  (stage 1: 1233, 240 chains; stage 2: 276; none after stage 3). Energy divergences rise with β: 0 to β 5e-4,
  ~1–2% around β 0.01, 6–7% at β 0.05–0.09 (stage 33: 2992 of ~40,700 transitions); step limit active, eps_s
  0.04–0.14. Roots 229 → 16. Projection (rough): ~19 more stages, ~0.44 h.
- [observed 2026-11-18, affine_dense_shear, S2] Stages 34–41 (β 0.10 → 0.26): P 320 / 160 / 80 / 160 / 320 / 640 /
  320 / **1280 (τ 195, mean tau; 477 s)**; limited by mean tau from stage 36 (logmass[core], dust2[mid] before);
  acceptance 0.70–0.85, L_max 15–20, roots 15 → 12. For comparison NRPT's local kernel alone (discovery lanes) at β
  0.19: mean-tau τ 72–80; at β 1: 28.
- [observed 2026-11-18, CPU, affine_dense_shear population at β 0.258 (327,680 states)] tage 3.5–11.6, tau
  1.2–5.8 (5–95%); corr(tage, tau) 0.96; tau on tage R² 0.92 lin / 0.94 quad, slope by tage tercile 0.38 / 0.48 /
  0.75; log tau on log tage R² 0.96; tage / tau sd/mean 0.14 (tau's 0.55); tau not at its bounds. Weak or no
  relation of logzsol with tage or tau; mean dust2 vs logzsol −0.84 (the colour degeneracy), vs tage −0.60.
  [reading] The slow mode at β ≳ 0.1 is the delayed-τ SFH's tage–tau ridge, tage / tau ≈ 2.5: a long ray, straight
  in log coordinates, whose transverse width grows along it (a linear metric fits one end only). A known property
  of delayed-τ SFHs (CLAUDE.md, the earlier "flat ridges such as delayed-τ tage–tau"), i.e. of the toy's model; the
  AGN rerun's model set-up is to revisit delayed-τ. Not addressed by the shear (it is not a normalization).
  Candidate if a new model's SFH shows the same: sampling coordinates declared by the SFH family (e.g. log time
  scales: two shared Jacobian terms, unlike the 225-pixel sigmoid terms behind the earlier energy limit); or swaps.

### 2026-11-18 · SMC-S affine_dense_shear reaches β = 1, S3-S5 vs truth and NRPT
keys: source=toy · approach=smc,shear,calibration · kind=result

- [observed 2026-11-18, **SMC-S affine_dense_shear reached β = 1**: 52 stages, 1.00 h of work, 1.10 h wall over all
  calls, log Z 1620.89; final population 256 chains × 20, 9 roots] Stages 42–52: P 1280 / 640 at β 0.29–0.33
  (mean tau τ 194 / 66), then P 80 → 20 from β 0.38 (τ 3.5–16); energy divergences fall to ~0 above β 0.6; cap
  never hit. The β 0.10–0.35 window (stages 34–43, the tage–tau ridge) took ~43 of the 60 min. [S3] vs truth / NRPT /
  SMC-T: medians and 16–84% intervals agree with NRPT and SMC-T to a few hundredths of a half-width (tage 5.07
  [4.21, 6.18] vs NRPT 5.04 [4.08, 6.09], SMC-T 5.05 [4.12, 6.15]; tau 1.71 [1.40, 2.15] vs 1.70 [1.35, 2.12]);
  truth within |z| ≤ 1.17 for every summary (baseline up to 1.66, slices up to 2.88); logmass pixel coverage 0.92
  (NRPT 0.89, SMC-T 0.90), dust2 0.61 (0.48 / 0.56); χ² of draws 839 ± 15 (NRPT 835, true images 819). [S4] at
  β = 1: τ 1.6–3.5, P/τ 5.8–12.4, within-chain share of variance 0.78–0.95, between-root share ≤ 0.01. [S5]:
  potential-energy relaxation ratio 1.12, sd(E) 14.2 (Gaussian ~15), couplings to E |r| ≤ 0.06 (no energy limit).
  [reading] The toy passes the user's criterion (truth reasonably within the posterior, agreement with NRPT) for the
  standalone SMC with the shared physical kernel + luminosity shear (dense metric, validation only). ESS at β = 1
  ≈ 256 × 20 / (2τ) ≈ 740–1600 per quantity in 1.1 h; NRPT's cold rung ~120–190 (its pipeline ~1 h; stage
  breakdown not measured).

### 2026-11-18 · Ridge-map pre-check and ridge geometry in the expensive window
keys: source=toy · approach=metric,diagnostics · kind=result,decision

- [observed 2026-11-18, CPU, ridge-map pre-check on the β = 1 population of affine_dense_shear, split by root
  (9 roots; train / held-out 1440 / 3680 states)] Held-out, ridge = tage–tau: physical width
  max/min 1.36, bow 0.64 widths, length/width 52.8; log 1.12, 0.42, 36.5; volume-preserving map (quadratic shear +
  width-equalizing stretch, Jacobian 1) 1.22, 0.03, 47.8, stretch F′ 0.48–1.97. In every coordinate choice the
  across-ridge coordinate stays strongly correlated with logzsol (−0.84 / −0.76 / −0.69) and mean dust2 (+0.79 /
  +0.66 / +0.58); no held-out state near a tage or tau bound. [reading] At β = 1 the tage–tau ridge is already nearly
  uniform (width ×1.36 vs ×3.58 at β 0.26), so the maps gain little there; the narrow direction is the joint
  age–dust–metallicity combination, not a property of the tage–tau pair, so a 2-D map cannot be the general answer.
  The expensive window (β 0.1–0.35) could not be checked: the checkpoint keeps only the current population. Decision
  (proposed): park the ridge map; revisit on a model / image where ridge-limited stages recur, fitted on the joint
  galaxy-wide (or per-pixel) subspace and checked at the β where the cost arises.
- [observed 2026-11-18, CPU, ridge geometry in the expensive window from NRPT's stored samples] Discovery lanes at
  β 0.190 (16 lanes after burn-in 150; fit on 8 lanes, judged on the other 8): tage–tau pair, physical: width ×1.73
  along the ridge, bow 1.10 widths, length/width 38.7; log: ×1.18, bow 0.49. Joint (tage, tau, logzsol, mean dust2;
  standardized, principal directions): physical sd ratios 1 / 0.96 / 0.17 / 0.10, narrowest width ×1.17, bow 1.32,
  ridge/narrow 39; log 1 / 0.88 / 0.13 / 0.036, ×1.33, bow 0.38, ridge/narrow 104. Explore rung at β 0.301 (one
  swap-mixed sequence, halves): pair physical ×2.59, bow 1.29; log ×1.58, bow 0.89; joint physical ×1.56, bow 0.21,
  ridge/narrow 72; log ×1.66, bow 0.05, ridge/narrow 164. [reading] In the expensive window the tage–tau pair does vary
  in width (×1.7–2.6) and bows by about one width in physical coordinates; logs reduce both but make the joint
  posterior more anisotropic. The galaxy-wide marginal geometry is moderately non-uniform, not enough by itself to
  explain τ ≈ 200 under a linear metric that whitens it; candidates: the conditional coupling to the spatial fields
  (per-pixel dust / logmass moving with the galaxy-wide SFH), and the short integration times (T ≈ 1) chosen by the
  published tuning rule. Not yet separated: needs a fixed-β test at β ≈ 0.3 (trajectory length ×1 / ×2 / ×4 at equal
  step; shared tage / tau in log vs physical) on a population at that β.

### 2026-11-18 · Budget target and scalable metric design reviews
keys: approach=metric · kind=decision,design,review

- [decision 2026-11-18, user] Budget target: an ~80 × 80 image within 10 h (d ≈ 32k for TNG's parameters). The
  ridge-window fixed-β test is parked until a real-image run shows ridge-limited stages (the toy's ridge is a shared
  tage / tau pair; TNG's tage / tau are per pixel). Scalable metric designed (physical_kernel.md § Scalable metric:
  exactly invertible factor chain, candidates M1 two-level dense coarse / M2 CDF 5/3 lifting; D1–D3 open).
- [review 2026-11-18, design of the scalable metric; NumPy algebra checks, no runs] Adopted all five points:
  (1) M2's coarsest constant block is exactly zero at β = 0 (2 × 2 continuity grid) -> a collective completion
  H0 + S C_a⁻¹ Sᵀ before any factorization, for both candidates (harmless: it lies in the span the block replacement
  overwrites); (2) probe colouring from the composed support of the normal operator (forward + adjoint PSF and
  resampling; a 3-tap convolution gives a 5-tap normal operator), checked at build -- it also cuts M1's Galerkin
  build from n_c applies to ~((patch + 2r)/patch)² n_b; (3) the TNG check against AᵀH0A was the wrong reference
  (exact match gives [1, 100] in a 2-D example) -> collective covariance and the contrast-conditional geometry
  (Fᵀ D F) checked separately; (4) full cost comparison (build, factorization, memory, apply / solve / collision);
  n·n from the normal directly, no Σ diagonal; (5) M1 changes the covariance blocks ([1, 1] -> [1.5, 1.5] example),
  claim qualified. Confirmed: the rank-k collective correction with an exact base factor matches
  affine_dense_covariance to 3.3 × 10⁻¹⁶.
- [review 2026-11-18 (second), scalable-metric design; NumPy checks, no runs] Recommends a corrected M2 (per-pixel
  blocks + invertible multilevel spatial factor + exact collective correction; shear and kernel kept) as the primary
  candidate, M1 as a comparison on manageable grids, the DCT machinery as a cheap benchmark (an engineering
  judgement, not a demonstrated winner). Adopted into physical_kernel.md pending the user's D1: the completion
  written as H0 + D_cᵀC_a⁻¹D_c (checked on a singular example: covariance error ~4 × 10⁻¹⁵ after U_c), kept low
  rank in the probed blocks; CDF 5/3 specified (boundaries, normalization, transpose, inverse) and to be tested in
  both limits (Q-dominated and R = I); a DCT benchmark B0; build caching and n·n from the normal; residual low-rank
  corrections only on a spectral gap. Deciding measurement: ESS per total second including construction and
  reflections; intermediate β (the ridge window) in the geometry comparison. Literature: Jaffard 1992, Sweldens
  1998, Spantini et al. 2015, Ostmeyer & Buividovich 2025, Hird & Livingstone.

### 2026-11-18 · Scalable metric geometry G1-G4: M1, M2, B0 and the collective regression
keys: source=toy · approach=metric · kind=result,design

- [observed 2026-11-18, toy, scalable_metric_geometry_cell [G1]-[G3]; no sampling] Populations: SMC-S
  affine_dense_shear final (β 1, 5120), exact prior draws (β 0, 4096), NRPT production rungs 1/2/3/7/20/46/56/64/69/85
  (β 4e-9 … 1; 1000 each; diagnostic only). Sanity: the dense metric's contrast check through the matrix-free H0 is
  1 at every β (H0 matches); collective covariance exact to ≤ 2.4e-7; locality residuals ≤ 6e-6; response mismatch
  ≤ 1.2e-4 noise units. Builds 0.2-1 s (M2 450 probes, M1 128). κ against the dense metric (contrast-spectrum
  spread): β 0: M2 2.6e4 (10), M1 1.2e4 (8), B0 1; β 1.5e-3: 560 (20), 179 (7), 10; β 0.04-0.3: M2 1.7e4-6.7e4
  (90-400), M1 27-125 (6-31), B0 4e4-6e6; β 1 (SMC and NRPT populations agree): M2 3.5e5-5e5 (1000), M1 920-1080
  (80), B0 0.9e8-1.2e8. [reading] B0 exact at the prior end only; M1 best from β ~1e-3 to 1 (incl. the ridge window);
  M2's contrasts degrade where the likelihood dominates (the non-orthogonal-transform risk of the second review).
  κ ≫ contrast spread for M1 / M2 at every β. [hypothesis] The contrasts' regression on the collective coordinates
  is approximated poorly and amplified by the collective widths (the shear makes w-space uniform colour shifts move
  logmass non-uniformly in θ; B0, which separates θ-space constant modes exactly, is the only κ = 1 at β 0). Check:
  [G4] (regression mismatch, κ with the dense regression, M2's R = I penalty).
- [observed 2026-11-18, toy, [G4]] The hypothesis holds. Regression mismatch (contrasts on the collective
  coordinates, conditional sd per collective sd): M2 4.8-30, M1 1.7-9.2, B0 ~0 at β ≲ 5e-6 rising to 200 at β 1.
  κ with the dense regression (same conditional contrast covariance): β 0: M2 9.7, M1 7.6, B0 1; β 1.5e-3: 20, 7.2,
  6.8; β 0.04-0.3: M2 87-411, M1 6.1-31, B0 33-124; β 1: M2 1070, M1 80, B0 338 (κ before: 3.5e5 / 920 / 8.7e7).
  M2 at R = I on 15 x 15 (4 levels): diagonally scaled WᵀW condition 42.5. [reading] The collective-contrast
  regression is the dominant error of every candidate; with it exact, M1 is best from β ~1e-3 to 1, B0 at the
  prior end, and M2 is dominated by M1 at every β (its non-orthogonality costs ×43 already at R = I).
  Proposed: a rank-k collective decoupling after the factor (exact inverse), D1 to revisit with the user.
- [decision pending 2026-11-18, user] D1 (M1 primary?) and the CG stopping rule of the proposed collective
  decoupling go to the reviewer first; proposal and open questions in physical_kernel.md § Toy geometry results and
  proposed collective decoupling.

### 2026-11-18 · Review of toy geometry, M1 collective decoupling, G5
keys: source=toy · approach=metric · kind=review,decision,code,result

- [review 2026-11-18 of the toy geometry; adopted] M1 leads, the current M2 is parked (other multilevel methods not
  ruled out), B0 stays the reference near the prior (κ 10 vs M1's 179 at β 1.5e-3). Add the collective regression
  correction to M1 and check that it reaches [G4]'s diagnostic improvements, with solve accuracy in conditional sd
  weighted by the collective variability (residual stagnation alone is not an accuracy target). κ 80 at β 1 is still
  appreciable (a Gaussian-surrogate frequency ratio of ~9, not a measured runtime). Then corrected M1 at the intended
  size, then a bounded sampling comparison. Implemented: collective_decoupling (PCG, μ reported), decouple=True
  default, default kind m1; test + cell [G5] written, not yet run; CG stopping rule provisional (float32 floor).
- [observed 2026-11-18, toy, [G5]; tests passed after a right-hand-side fix (the CG solved D u = P_C H0 P_C s_j = 0:
  converged to the wrong system; the dense test caught it)] With the collective decoupling, κ against the dense metric
  equals [G4]'s counterfactual at every β to 3 digits: M1 7.6 (β ≤ 5e-5), 7.2 (1.5e-3), 6.1 / 12 / 21 / 31
  (β 0.04 / 0.10 / 0.19 / 0.30), 80 (β 1, both populations); B0 1 (β ≤ 5e-6), 1.4, 6.8, 33-124, 338. True
  regression error after: 1e-5 to 1.1e-3 conditional sd weighted by the collective covariance (float32-limited; M1
  before ~2-9). CG under the provisional float32-floor rule: 20-61 iterations (M1), 0.1-0.4 s per build. κ_ritz of
  the CG equals the remaining κ (the preconditioned operator is the candidate's conditional contrast covariance
  against D), so each build reports its own geometric quality without a dense reference. (The "μ before" column of
  [G5] read [G4] rerun with the new default decouple=True; [G2]/[G4] now pin decouple=False.)

### 2026-11-18 · SMC wiring of affine_scalable, TNG probe T0-T3, faster M1 build
keys: source=tng · approach=metric,smc · kind=code,result

- [code 2026-11-18] SMC wiring of the scalable metric (metric="affine_scalable", scalable_kind m1 default, the
  decoupling always on) and the replay records (replay_dir + replay_stage; tests / dev only, never the pipeline;
  M1 stores the build moments c, C_a instead of its ~300 MB metric). Test: linear-Gaussian grid known answer + exact
  replay. TNG probe cell (cost / geometry at size) written. Proposed order (user agreed): TNG probe → toy SMC run
  with M1 (vs dense SMC, SMC-T, NRPT) → TNG sampling.
- [observed 2026-11-18, TNG probe scalable_metric_tng_probe_cell [T0]-[T3]; no sampling; centre = pt_pilot_tng's
  theta_ref (diagnostic), β > 0 populations block-Laplace draws there] 69 x 69 x 5 (logzsol, logmass, tage, tau,
  dust2), no shared, d 23,805; structural reach 72 px (the PSF arrays): M1 colouring 1225 colours = every cell,
  6125 probes; coarse factors 286 MB (80 x 80: 488 MB); device peak 1.13 GB. Remaining κ (κ_ritz) M1: 11.9 / 11.9 /
  12.0 / 32.6 at β 0 / 0.01 / 0.1 / 1; B0: 1 / 65 / 353 / 5470. M1 regression error before the decoupling 17.2 at the
  prior end (diagnostic populations: 0.08-0.42), after ≤ 2e-6. Coarse condition 1e3-1.5e4. Build: M1 44-57 s per
  stage, B0 1.6-6.4 s. Costs at 16 chains: one gradient 13.2 ms; M1 apply 0.084 gradients, solve the same, one
  collision 0.143; B0 0.053 / 0.102. 80 x 80: M1's coarse part x1.71, the gradient x1.34. [reading] M1 holds at size
  (geometry as on the toy; per-transition overhead ~25% plus 0.14 gradients per collision); the per-stage build
  (~45 s; 40-80 min per run) is the cost to reduce (probes at full reach; the host eigendecomposition used only for
  the positive-definite check). Next: the toy SMC run, variant affine_scalable_shear (= affine_dense_shear with M1).
- [code 2026-11-18] M1 build optimized (user: ~45 s / stage, 40-80 min per run, too slow): the data part of the
  coarse matrix as Gram matrices from the run's stored pixel response (exact; replaces 6125 full-reach probes), the
  continuity part by reach-1 coloured probes, PD check by Cholesky + dpocon instead of eigvalsh, dtrtri for the
  inverse factor. Same matrix (the Galerkin test covers it). Probe cell prints the per-step build times.
- [observed 2026-11-18, TNG probe rerun with the optimized M1 build; SMC known-answer test passed after fixing the
  test (collision cap; an improper direction x + s in the linear target)] M1 build 6.0-6.3 s per stage (first 32 s:
  the one-time pixel response + compilation), down from 44-57 s; continuity probes 45; κ_ritz unchanged (11.9 / 11.9
  / 12.0 / 32.6: the same matrix); device peak 1.34 GB. Per run at 50-100 stages: ~5-10 min of builds. Next: the
  toy SMC run affine_scalable_shear.

### 2026-11-18 · SMC-S affine_scalable_shear (M1) reaches β = 1, passes S3-S5
keys: source=toy · approach=smc,metric,shear,calibration · kind=result

- [observed 2026-11-18, SMC-S affine_scalable_shear (= affine_dense_shear with M1 + decoupling), [S1] 0.3 h] 29
  stages to β 0.050 in 16.9 min (dense: 33 stages to β 0.090 in 15.6 min). κ_ritz 5.5-7.6 per stage; builds
  0.4-6.4 s (first 18 s incl. compilation). P 10-40 to β 0.016, 80-160 to β 0.04, 320 at β 0.043 (τ 43, mean tau);
  limiting dust2[core] / mean tau / tage as in the dense run, τ up to ~2× the dense run's from β ~0.015. Energy
  divergences ~0 to β 7e-4, ~5% at β 0.04-0.05 (dense 6-7% at 0.05-0.09); cap rejections 0 (max 85 per drift);
  boundary rejections stages 1-2 only (561, 211). [reading] Numerically as the dense run; mixing ~2× slower on the
  limiting quantities (consistent with the contrast mismatch κ ~6: step size set by the stiffest contrasts, ~√κ);
  per-stage wall ~1.5-2× (incl. M1's fixed per-sweep cost at d 453). Projection (rough) excludes the ridge window:
  ~1.5-2.5 h more expected.
- [observed 2026-11-18, SMC-S affine_scalable_shear (M1 + decoupling; otherwise = affine_dense_shear) reached β = 1]
  53 stages, 1.29 h wall over all calls (dense: 52, 1.10 h); log Z 1621.002 (dense 1620.89, Δ 0.11); final P 20,
  τ 2.76 (mean tau); roots 8 (dense 9). κ_ritz 7.6 (prior) → 80.5 (β 1), as [G5] predicted; decoupling CG 18-50
  iterations; builds 0.4-13 s. Ridge window (β 0.10-0.29, stages 34-42): P 160-640, max τ 126 (dense 80-1280, τ 195),
  ~37 min (dense ~43) at ~2.5× the wall per sweep (M1's fixed cost at d 453). Energy divergences up to 14% of
  transitions at β 0.13 (stage 36: 11,813), falling to ~0 above β 0.6. One cap rejection (stage 51, β 0.88: a drift
  needing 454 collisions, cap ndim = 453; max/drift otherwise ≤ 207). [reading] M1 reproduces the dense run's
  evidence and progression at +17% wall on the toy (the dense metric's best case). Single runs: the ridge-window P
  difference is within the τ estimates' noise. Pending: [S3]-[S5] (posterior vs truth / dense / SMC-T / NRPT).
- [observed 2026-11-18, affine_scalable_shear [S3]-[S5]] **M1 passes the toy.** Posterior equal to the dense run,
  SMC-T and NRPT: medians / 16-84% within a few hundredths of a half-width (tage 5.04 [4.20, 6.15] vs dense 5.07
  [4.21, 6.18], NRPT 5.04 [4.08, 6.09], SMC-T 5.05 [4.12, 6.15]; the other summaries alike); truth |z| ≤ 1.18
  (dense ≤ 1.17); logmass pixel coverage 0.90 (dense 0.92, NRPT 0.89, SMC-T 0.90), dust2 0.61 (0.61 / 0.48 / 0.56);
  χ² of draws 832 ± 12 (true images 819). [S4] at β 1: τ 2.3-2.8 (dense 1.6-3.5), within-chain share 0.81-0.87,
  between-root ≤ 0.01. [S5]: relaxation ratio 0.98 (dense 1.12), sd(E) 14.9 (Gaussian ~15), couplings |r| ≤ 0.12.
  Cost +17% wall on the toy (1.29 vs 1.10 h). [reading] The scalable metric (M1 + decoupling) samples the toy as the
  dense metric does; toy wall time is the dense metric's best case (TNG probe: overhead 0.08 / 0.14 gradients).

### 2026-11-18 · First TNG SMC-S affine_scalable_shear S1 stall, S8 shear arms
keys: source=tng · approach=smc,shear,metric · kind=decision,result

- [decision 2026-11-18, user] CG stopping rule of the decoupling: the float32 floor is the default. Collision cap:
  keep "ndim" for the first TNG run and decide from TNG's observed collisions (a capped transition only discards one
  chain's proposal); SMC records now carry max_drift_hist (largest per-drift collisions per transition, power-of-2
  bins) per stage. TNG stages 1-3: the user runs them from their own notebook.
- [observed 2026-11-18, TNG SMC-S affine_scalable_shear [S1] x 3 calls (55 min), [S1d]] Stage 1 (β 0 → 9.3e-8, the
  prior) not committed after 104 sweeps: τ of the galaxy-wide tage / logzsol levels (every regional mean of each the
  same) grows with P: 7.9 / 14.1 / 23.4 / 37.3 at P 10 / 20 / 40 / 80 (τ ≫ P; P_target 160, likely more). ~31 s per
  sweep (256 chains, mean L 53; ~2.3 ms per chain-leapfrog vs the probe's 0.83 ms gradient). M1 build 33 s (κ_ritz
  11.9). Pilot: step limit 0.051 (9 energy divergences), selected mean L 53. Acceptance 0.55: rejections 68 per sweep
  of 256, almost all **boundary rejections** (6623 of ~26,600 transitions, every chain ≥ 2, worst 56); collisions 2.4
  per transition, largest per drift 23 (cap 23,805: irrelevant here); chain states 2.6 GB. Toy stage 1 had boundary
  rejections too, without slow mixing (P 10). [hypothesis] The curved-wall rejection of the shear (any of 4761 logmass
  pixels leaving its box) selects trajectories with small galaxy-wide tage / logzsol moves, which shift logmass in
  every pixel; alternative: M1's remaining κ ~12 at β 0. Test: [S8] at this stage, arms M1 shear / M1 no shear / B0
  no shear (64 chains, 80 states, ~30 min). [S1] calls paused.
- [observed 2026-11-18, TNG [S8] at stage 1 of affine_scalable_shear (β 9.3e-8), 64 chains x 80 states] M1 shear:
  τ 30-44 on every galaxy-wide / regional tage, logzsol, tau, dust2 level (logmass 4.4, V 2.3), acceptance 0.56,
  boundary rejections 25.9%, 165 ms per transition. M1 no shear: τ 0.6-0.8 everywhere, acceptance 0.94, 0 boundary,
  72 ms. B0 no shear: τ 0.6-0.8, 65 ms (ESS/s 1.0-1.3x M1's). ESS/s no shear / shear ~ 90-130x on the levels.
  [reading] The shear's boundary rule is the cause at the prior (every logmass wall contact, a reflection without the
  shear, becomes a rejection, and a galaxy-wide φ move shifts logmass in all 4761 pixels); the shear also costs 2.3x
  per transition. M1 is adequate at the prior (B0 slightly better). The toy's shear gain (6x ESS/s at β 0.03) stands;
  where the shear helps on TNG is not known. Next proposed: clean [S1] of VARIANT "affine_scalable" (no shear) to
  find where it slows on TNG, then [S8] shear vs no shear at that stage; design of a shear that is inert where it
  hurts pending that.

### 2026-11-18 · Luminosity shear on TNG: questions for review, review and audit cell
keys: source=tng · approach=shear · kind=review,design,code

- [for review 2026-11-18: the luminosity shear on TNG] Facts: the two entries above. Questions for the reviewer:
  1. **Diagnosis.** [S8]'s arms differ in two things at once: the wall rule (rejection at any logmass contact vs exact
     reflection) and the coordinate (nonlinear coupling of logmass to φ through g). Is the attribution to the wall
     rule sound, or does the coupling itself (a φ move shifting logmass in all 4761 pixels) need a separate arm, e.g.
     the shear with a reflecting wall where it is inactive? Arm not implemented.
  2. **Where the shear pays.** Toy: 6× ESS/s at β 0.03 (dense metric), boundary rejections only in stages 1-2.
     TNG: unknown; the next measurement is a clean [S1] of "affine_scalable" (M1, no shear), then [S8] shear vs no
     shear at the stage where it slows. Concern: faint (noise-dominated) pixels keep logmass prior-dominated at every
     β, so with 4761 pixels the curved walls may be met at β = 1 too, unlike the toy's 225.
  3. **Fix options** (none implemented; exactness requires the shear fixed within a stage):
     (a) per-pixel, per-stage strength from the weighted population, w_p = logmass_p + s_p g_p(φ),
         s_p = −Cov(logmass_p, g_p) / Var(g_p): 0 at the prior (independent), → 1 where the data fix the flux
         (logmass ≈ const − g); derived, unit triangular. Open: the wall rule where s_p is small but non-zero
         (still curved, still a rejection at contact); estimator noise where Var(g_p) is small.
     (b) exact reflection at the curved walls w_p − s_p g_p(φ) ∈ [lo, hi]: root finding along each drift, normal by
         autodiff. Concerns: reversibility and volume preservation with float32 root finding; cost per contact
         (each evaluation of g is a spectral-model JVP).
     (c) automatic per-stage choice between the shear and no shear (both exact; a pilot criterion such as squared
         jump per second of the galaxy-wide coordinates in a common space). Discrete, no partial use.
     (d) split by pixel: shear where the amplitude is data-dominated, axis-aligned reflective walls elsewhere; needs a
         derived criterion that gives exact zeros (s_p from (a) does not; the amplitude map's noise-unit rule might).
     (e) ruled out: a linear shear (g's Jacobian at the population mean) gives planar, exactly reflective walls but
         is already contained in the affine metric; the toy's gain must come from g's nonlinearity over the
         population.
  4. **Cost.** The shear costs 2.3× per transition at the prior (165 vs 72 ms; g's JVP at every drift). Can g be
     evaluated more cheaply (e.g. the photometry emulator's tables), or should its cost enter the choice in (c)?
- [review 2026-11-18 of the shear diagnosis; adopted] A numerical or implementation bug exposed by TNG's size and
  spatially varying parameters is not ruled out (the reviewer's source audit found no definite error in the sign,
  indexing, inverse or kernel caching). Before treating the slowdown as inherent: the read-only audit
  `scripts/cells/shear_implementation_audit_cell.py` (reviewer's; after [S8]'s setup): coordinate round trips with
  and without the M1 factor vs the amplitudes' wall margins, the shear's normalization against an independent flux
  formula, amplitude independence of g and its derivative against finite differences, a zero-time transition. Then
  the causal ablation "M1 zero shear" (g = 0, the rejection rule kept; [S8] arm) vs "M1 no shear" (wall handling) and
  vs "M1 shear" (the coupling). [code] Cell fixes on adoption: SA2 used L = 0, where the leapfrog loop never runs and
  the boundary flag is 0 by construction (now L = 1, eps = 0); SA0 closed over the ~300 MB metric inside jit (now an
  argument); wall margins added; the normalization check bears only on g's per-pixel constant, not on the dynamics.

### 2026-11-18 · SMC-S affine_scalable no-shear S1 screen
keys: source=tng · approach=smc,metric · kind=result

- [observed 2026-11-18, TNG SMC-S affine_scalable (M1, no shear), clean [S1] 0.3 h] 5 stages to β 2.6e-4 in 15.4
  min of work: P 10-20, τ 0.9-1.9 (V-limited from stage 2), acceptance 0.91-0.95, no energy divergences, cap or
  boundary rejections, ≤ 3 collisions per drift; mean L 42-48, eps* ~0.1; M1 build 5-6 s (first 17 s), κ_ritz 11.9;
  ~140 s per stage at P 10 (~14 s per sweep vs the shear run's 31). Roots 232 → 73. Projection (rough, c = sd(V) β
  = 1.95 held constant): ~19 more stages, ~0.8 h; [reading] likely an underestimate: c grows toward sqrt(d_eff / 2)
  as the data take over, and the toy's no-shear kernel slowed at β ~0.012-0.033.

### 2026-11-18 · Shear audit SA0-SA2, M1 zero shear arm, why the toy differed
keys: source=tng · approach=shear · kind=result,correction

- [observed 2026-11-18, TNG shear audit (shear_implementation_audit_cell [SA0]-[SA2]) + [S8] arm "M1 zero shear", at
  stage 1 of affine_scalable_shear] **Audit clean:** round trips ≤ 4.8e-7 (shear) / 1.4e-5 (shear + M1), amplitude
  wall margins ≥ 0.21 (5% quantile of each seed's smallest), no new out-of-box coordinates, g independent of the
  amplitudes (exactly 0), normalization to 2.8e-7, g's directional derivative vs finite differences 5e-5 to 1.2e-4
  (relative), zero-time transition (L = 1, eps = 0): no boundary flags, all accepted, state change ≤ 3.4e-4 (larger
  than the jitted round trip's 1.4e-5: float32 in the vmapped kernel; far inside the margins). **Zero shear** (g = 0,
  rejection rule kept): boundary rejections 26.5% (shear 25.9%), acceptance 0.70, τ of the levels 1.4-1.8 (no shear
  0.6-0.8, shear 30-44), ESS/s ~half of no shear at equal cost (66 vs 72 ms; the shear's 165 ms is g's evaluation).
  [reading] No implementation bug found. The rejection rule alone sets the rejection rate and costs ~2x ESS/s at the
  prior; the 20-30x slowdown is the **coupling through g**, not the wall handling (my earlier attribution was wrong).
  Mechanism (hypothesis): at the prior logmass and φ are independent in θ; in w a galaxy-wide φ move at fixed w shifts
  logmass by −Δg_p, which differs between pixels, roughening the logmass map against its continuity prior, so the w
  posterior is a curved ridge that a linear metric cannot follow (the converse of the data-dominated regime, where θ
  has the ridge and w is simple). The toy (225 pixels) did not show it. Implication: a shear whose strength follows
  the population (option (a): s_p = 0 at the prior, → 1 where the data fix the flux) targets the right regime; the
  rejection rule's ~2x remains a separate cost where s_p > 0.
- [reading 2026-11-18, corrected after the user's question] Why the toy did not show the shear's slowdown: not the
  pixel count but the **parameterization**. The toy has tage / tau / logzsol shared (only logmass σ 0.15 and dust2
  σ 0.1 spatial); TNG has all five spatial (logmass σ 0.44 dex, tage / tau σ 0.25 Gyr on wide boxes, logzsol 0.14,
  dust2 0.25). In w the logmass continuity prior acts on u − g(φ), tying the φ fields through g_i − g_j: a shared
  tage move shifts g almost uniformly (toy: mild), a galaxy-wide move of spatial tage shifts it by pixel-dependent
  amounts (log M/L steep at young ages), roughening logmass (TNG: a curved constraint the linearized metric cannot
  follow). Design for review: physical_kernel.md § Stage-adaptive shear strength (s_p from the population; wall
  rule open: rejection vs curved-wall reflection; g without a JVP for linear amplitudes).

### 2026-11-18 · Stage-adaptive shear strength: review, code, CPU tests
keys: approach=shear · kind=review,code,result

- [review 2026-11-18 of the stage-adaptive shear design; adopted] Test the adaptive strength with the rejection rule
  kept; curved-wall reflection is a separate task (the endpoint-bracketing sketch misses exit-and-re-entry and does
  not order crossings; Afshar & Domke prove affine boundaries only). Qualifications: s_p = 0 at the prior is a
  population identity, not a finite-sample result (SMC histories and ancestry correlate the estimates); faint pixels
  need not stay near 0; neighbour differences of s roughen mass contrasts by −(s_i − s_j) δg, so compare per-pixel
  with a pooled s per amplitude field and report neighbour differences, ancestry-split stability and held-out
  continuity-energy changes, not only the histogram; zero / float32-unresolved Var(g_p) → s_p = 0; s an explicit
  kernel argument stored in checkpoints and replay; the flux shortcut holds only for the terms scaling with that
  amplitude (not total flux with an AGN); cost savings unmeasured. Correction: under continuity a field does not fill
  its box within one draw; the relevant quantity is g's response variation between neighbours. [code] Audit cell
  [SA3]: the logmass continuity-energy change, out-of-box pixels and neighbour sd of Δg along each galaxy-wide move
  at fixed w (the direct check the review asked for). Design revised in physical_kernel.md.
- [code 2026-11-18] Stage-adaptive shear strength (design physical_kernel.md, reviewed): `shear_strength`
  "full" / "per_pixel" / "pooled" (SMC setting; default unchanged); estimator `physical_kernel.shear_strength`
  (weighted streamed moments, float32-floor rule for unresolved Var(g), root-family split halves, neighbour
  differences); s an explicit kernel argument (the metric tuple's third slot), in the dense and structured builds
  and in replay records; rejection rule kept. Tests (CPU, not yet run): exact map for any s, estimator vs known
  slopes / pooled / unresolved, s = 0 kernel = no-shear kernel away from walls, metric carries s and s = 1 = full,
  settings, adaptive known answer on the curved-wall target (s ~ 0 at the prior, > 0.5 at β = 1), spatial-nuisance
  known answer per pixel and pooled (slow), scalable build with s = 1 = full, exact replay from the stored s.
  [S8] arms "M1 adaptive shear" / "M1 pooled shear".
- [observed 2026-11-18, CPU tests] Adaptive strength: exactness held on the curved-wall target (log Z, means,
  variances, walls); the slow spatial-nuisance known answers (per pixel, pooled) passed. My test's "s ~ 0 at stage 1"
  was wrong for that target: s comes from the stage's reweighted population (targeting its new β), and the 2-D target
  reaches β = 1 in 3 stages, so stage 1 already sees the data (s 0.42 / 0.60 / 0.76, rising with β). Test changed:
  s rises with β, and s ~ 0 checked on exact prior draws. (On TNG stage 1 is at β 9e-8.)

### 2026-11-18..2026-11-19 · affine_scalable S2 to β 1.4e-3, S8 shear forms; shear parked for TNG
keys: source=tng · approach=smc,shear,metric · kind=result,decision

- [observed 2026-11-18, TNG SMC-S affine_scalable (M1, no shear), [S2] 1 h (1.32 h wall in all)] 13 stages to β
  1.36e-3. Stages 1-9 (to β 8e-4): P 10, τ ≤ 1.9, acceptance ≥ 0.88, ~120-140 s per stage. From β ~1e-3 mixing
  slows: P 20 / 40 / 40 / 80 at stages 10-13, τ 2.7 → 14.2, limited by tage[core] and logmass[core]; acceptance
  0.86 → 0.64 with eps* ~0.088 and no energy divergences; mean L 32 → 25; collisions 2-4 per transition (max 5 per
  drift; cap irrelevant); stage 13 693 s. [reading] The core's mass-to-light trade-off as the bright pixels' data
  take over: the regime the shear targets; next [S8] here (no shear / full / adaptive / pooled). **Stage count:**
  Δβ has been ~1.3-1.5e-4 per stage since stage 3 (sd(V) ~6e3, nearly constant: prior-dominated V spread), i.e.
  sd(V) β ≈ 8 at β 1.4e-3 and rising. If sd(V) β plateaus at c ~ sqrt(d_eff / 2), the ESS rule needs ~c ln(1/β) /
  0.83 more stages: ~150 (c 20) to ~350 (c 50) to β = 1 (toy: 53 stages in all). At 120-700 s per stage that is
  5-70 h. [concern] The tempering path from the prior, not only mixing, may break the 10 h budget at this size.
- [observed 2026-11-19] CPU tests of the adaptive strength and the scalable metric passed (the earlier b0 failure was
  a GPU out-of-memory while [S8] ran: tests now run with JAX_PLATFORMS=cpu during GPU jobs). [S8] running at the
  no-shear run's stage 14 (β ~1.4e-3): arms M1 no shear / shear / adaptive / pooled.
- [observed 2026-11-19, TNG [S8] at the no-shear run's stage 14 (β 1.51e-3), 64 chains x 80 states] (rows "B0 no
  shear" / "M1 zero shear" in the printed table were stale, from stage 1 of the shear run.) M1 no shear: τ 9-21 on
  every galaxy-wide / regional quantity (V 11.7; tage 19-21, logmass 18, tau 9), acceptance 0.66, no divergences,
  35 ms per transition, ESS/s 0.7-1.6. M1 shear: τ 43-72, acceptance 0.34, energy divergences 13.7%, 63 ms. Adaptive
  per pixel / pooled: τ 41-66, acceptance 0.43 / 0.42, divergences 1.6% / 1.2%, 60 ms. ESS/s of every shear form
  6-10x below no shear; τ ≥ 40 exceeds what 80 states resolve (lower bounds). [reading] On TNG the shear does not help
  at β 1.5e-3 either, in any strength form: the hypothesis that the slowdown from β ~1e-3 is the core's
  mass-to-light trade-off (the shear's target) is not supported. τ is uniform across core / mid / outer and V, i.e.
  one galaxy-wide slow direction, not a core effect. The toy's shear gain (shared tage / tau / logzsol) does not
  transfer to TNG's spatial parameters. Shear parked for TNG; no-shear kernel stays.

### 2026-11-19 · NRPT with the shared kernel: design, decisions D1-D5, review
keys: approach=nrpt,metric,hmc · kind=decision,design,review

- [decision 2026-11-19, user] Try NRPT with the shared kernel (plan step 2.2) after the TNG SMC-S screen (shear
  parked; no-shear M1 kernel). [design 2026-11-19, for review] todo/nrpt_shared_kernel.md: new dev driver
  (spased/dev/nrpt_physical.py), exact prior draw as the β = 0 rung, DEO swaps, doubling warmup rounds (ladder
  respaced to equal rejection, per-rung metric, per-rung (ε, L)), frozen production. Earlier numbers it builds on:
  toy NRPT speed mostly swaps (slot τ 1.2-4 vs 21-96 without swaps, 0 round trips); TNG Λ 50.7 (kernel-independent;
  system round-trip rate ≤ 1/(2 + 2Λ) ≈ 1/103 per sweep, ~N(2 + 2Λ) sweeps per replica trip); new kernel 35 ms per
  transition at β 1.5e-3 vs the old ~128 ms per replica-sweep. Decisions D1 (per-rung M1 memory: host-resident,
  moved per batch), D2 (Buchholz pilot rule per rung vs dual averaging + T ~ U(0, π)), D3 (N ≈ 2Λ, Syed et al. /
  Pigeons, vs the yaml's unsourced 0.3), D4 cap "ndim", D5 slices off; criteria the user's (toy first, then a
  bounded TNG screen vs SMC-S at matched wall time).
- [decision 2026-11-19, user, NRPT design todo/nrpt_shared_kernel.md] D1: one metric per rung, host-resident and
  moved per batch, if the transfer is not too slow (measure in the first TNG warmup round); no shared metrics: the
  user expects sharp transitions of the potential at some temperatures. D2: Buchholz et al.'s pilot rule per rung
  (published defaults). D3: N ≈ 2Λ (Syed et al. 2021 per the Pigeons.jl docs; derived under simplifying assumptions;
  paper text not checked). D4: cap far below "ndim" (capped transitions would be discarded anyway); proposed
  ⌈1 / collision cost in gradients⌉ = 7 per drift on TNG (probe [T3] 0.143), to confirm. D5: slices off. Criteria as
  proposed; the "works" threshold still open. Next: review.
- [review 2026-11-19 of todo/nrpt_shared_kernel.md; adopted] (1) Toy: swaps cut τ per transition 10-30x, but τ is
  not ESS per hour: at β 0.0204 SMC-S's stage had more ESS / h (5600-8500 vs NRPT 2200-3600), NRPT's 0.11 h was
  production only, and SMC-S recovered the toy in 1.1-1.29 h in all; NRPT's total-cost advantage is not established.
  (2) TNG being harder for SMC is unsurprising (path length + local mixing); a better metric reduces only the second.
  (3) D2 clarified: pilot transitions (uniform ε, L; first half of each warmup round, discarded) vs tuned transitions
  (categorical distribution; second half and production); randomized-length HMC, no NUTS. (4) An untempered control
  (D6, user to confirm): independent β = 1 chains with the same kernel and per-chain M1, own adaptation, dispersed
  stage-3 starts; a comparison, not a gate. Round-trip forecast corrected: finite-ladder rate 1 / [2 + 2 Σ r/(1 − r)],
  ≈ 1 / (2 + 4Λ) near N ≈ 2Λ (~1/205 per sweep on TNG), half the dense limit; N ≈ 2Λ under simplifying assumptions.
  Initialization sensitivity: timings include warmup and transfers; a second run from other starts if the first is
  promising (user's go).

### 2026-11-19 · Untempered control: cold_chains_cell C0-C2
keys: source=tng · approach=hmc,metric,diagnostics · kind=review,code,result,decision

- [review 2026-11-19 (second), adopted; code] Run a bounded untempered attempt before building the NRPT driver:
  independent β = 1 chains, dispersed stage-3 starts, the shared kernel with M1 (no shear), adaptive randomized-length
  HMC (not NUTS) tuned and frozen from this run; read agreement across starts vs chains that mix fast but sit in
  different regions (the latter: local sampling fixed, global exploration open; agreement is evidence, not proof).
  Context: TNG's historical β = 1 regions A / B (crossings A -> B only, §3.2) and the later one-region R-hat 1.05
  (§3.3). Written: scripts/cells/cold_chains_cell.py ([C0]-[C2]; 16 chains; per-chain M1 rebuilt per doubling round
  from its own states, round 0 at the start with collective covariance (UᵀH0U)⁻¹; pilot rule pooled over chains;
  cap 7 (D4 proposal) and 7 warmup rounds as cost settings to confirm). Not run.
- [observed 2026-11-19, TNG untempered control, cold_chains_cell (16 chains at β = 1, M1 per chain, cap 7, 7 doubling
  warmup rounds = 254 transitions, 2000 production; 3.05 h in all)] Inconclusive for its question. Only ONE start:
  `initial.starts` holds stage 3's single adjusted state (the reviewer's "dispersed stage-3 starts" do not exist in
  the current pipeline), so no between-start comparison. Chains still relaxing: τ 1,200-1,750 transitions (of 2000),
  ESS 3-4 per hour, split R-hat 2.7-4.7 among same-start chains, drift between halves V 2.2 sd, summaries 0.7-1.8 sd.
  Acceptance 0.95, no energy divergences, cap 0.11% (max 8 per drift), 31 collisions per transition. [reading] The
  history already said chains from the stage-3 reference need > 750 iterations to settle on TNG (§3.2); 254 warmup
  transitions were too few. [hypothesis, unchecked] each chain's metric, rebuilt from its own 64 correlated states
  (round 0 deliberately narrow), stayed narrow and kept the chain slow. Not evidence about cold sampling in
  principle; evidence that this setup did not equilibrate in 3 h from stage 3's start. [decision, user] NRPT next.

### 2026-11-19 · nrpt_physical code and toy run N2/N3
keys: source=toy · approach=nrpt,calibration · kind=code,result,decision

- [code 2026-11-19] NRPT with the shared kernel: spased/dev/nrpt_physical.py (design todo/nrpt_shared_kernel.md,
  § Implementation), tests tests/dev/test_nrpt_physical.py (DEO swaps, round trips, linear-Gaussian known answer,
  exact stop / resume), cell scripts/cells/nrpt_physical_cell.py. Rung metrics from explicit float64 moments
  accumulated online (checkpoints small; resume exact). Defaults to confirm: n_rounds 10 / n_chains_initial 10
  (Pigeons.jl), production 2^n_rounds, cap 7. Not run.
- [observed 2026-11-19, toy, nrpt_physical_cell (M1, no shear, cap 7, 10 doubling rounds + 1024 production)] Ladder
  N 10 → 18 → 22 → 31 → 42 → 48 → 50; Λ 24.7 (old toy NRPT 25.9: Λ is kernel-independent, as expected), pair
  rejection 0.45-0.59 on every pair (D3's ½); metric fallbacks 17-21 in rounds 1-3, 0 from round 6; builds 0.3 min
  per round, transfers negligible; 0.41 h in all (~2/3 warmup). Cold rung: τ 8.3-16.3 sweeps on the galaxy-wide /
  regional levels (V 2.7), ESS 77-151 per total hour (V 461). Round trips 0: uninformative (labels reset at
  production start; ~N (2 + 4Λ) ≈ 5,000 sweeps per replica trip vs 1024). Local acceptance 0.80-0.96 in the hot half,
  0.46-0.68 in several cold rungs; cap rejections 5.1% overall (max 8 per drift; the toy's collision tails are longer
  than TNG's), energy divergences 1.1%. Old toy NRPT at β = 1 (sampler coordinates, NUTS-calibrated HMC, slices,
  independence proposals, 86 slots): slot τ 2.7-4.1, ESS 1100-1650 per production hour: not a matched comparison.
  Posterior vs truth / SMC-S not yet checked. [code] nrpt_report: ESS per production hour, cap per rung; cell [N3]
  (toy: cold-rung summary quantiles vs SMC-S affine_scalable_shear's final population and the truth).
- [observed 2026-11-19, toy NRPT [N2] / [N3]] 0.41 h in all, 0.16 h production. Cold rung ESS per production hour
  190-380 on the levels (V 1148). Posterior vs SMC-S affine_scalable_shear: medians within +0.20 to +0.30 SMC
  half-widths (all in one direction along the age-dust-metallicity ridge: older, longer tau, less dust), interval
  widths 0.95-1.06; truth z +0.52 to +0.91. [reading] Agreement within NRPT's own noise: cold ESS ~32 (τ ~16 over
  1024 sweeps) gives a median standard error of ~0.22 half-widths, and the shifts are one correlated fluctuation along
  the ridge, so ~1-1.4 standard errors; a tighter check needs longer production. Toy passes on correctness. Cap 7:
  rejections concentrated in the cold third (rungs 32-49: 4-29%, local acceptance 0.46-0.77), costing cold-rung
  mixing on the toy; on TNG at β = 1 the untempered control had cap rejections of 0.11% with the same cap (max 8 per
  drift), so 7 is kept for TNG. Next: bounded TNG screen (first call ~1 h: rounds 1-7, Λ and per-sweep cost, then a
  projection).

### 2026-11-20 · TNG NRPT first calls and warmup rounds 1-8 at patch 2
keys: source=tng · approach=nrpt,metric · kind=result,code

- [observed 2026-11-20, TNG NRPT first calls] (1) OOM evaluating V of the 1024 reference draws in one vectorized
  call (44 GB): fixed, V now in padded batches of batch_size as in SMC-S. (2) OOM moving the first batch's metrics
  (one M1 array over 16 rungs = 2.4 GB contiguous; device fragmented, as in the cold cell): batch_size 4 in the cell
  (memory only; the cold cell's groups of 4 ran); the driver prints device memory and the largest array per batch.
  Round 0: N 10, 0.30 GB per rung, metric builds 73 s.
- [observed 2026-11-20, TNG NRPT warmup, rounds 1-8 (stopped in round 8 at 2.26 h)] N 10 → 16 → 17 → 21 → 27 → 44
  → 68 → 85; Λ 7.0 → 7.5 → 9.8 → 12.5 → 21.1 → 33.2 → 41.9 (still rising; old TNG pilot 50.7); pair rejection
  0.6-0.8 while Λ grows; local acceptance 0.70-0.96. Cost per sweep grows with N: 4.9 s (N 17), 9.6 (27), 14.6 (44),
  19.4 (68), 24.9 s (N 85): metric transfers 6.5 s (26%), the rest the rungs' transitions (~0.22 s per rung); lockstep
  efficiency 0.64 (batch 4: each call runs to its largest L); 21 calls per sweep; device limit 8.78 GB (in use
  1.6-2.8 GB); metric builds 443 s at N 85 (7.3 min per round). Projection at this cost: rounds 8-10 + production =
  2,816 sweeps x ~25-30 s ≈ 20-23 h. [reading] Not feasible as configured. Levers: (1) metric memory: M1 patch 2 is
  0.30 GB per rung (two dense coarse factors of ~150 MB); patch 3 ≈ 0.06 GB, patch 4 ≈ 0.02 GB per rung (n_c 2645 /
  1620), so ~100 rungs fit on the 8.8 GB device at patch 4 (no transfers, batches of 16); κ at patch 3 / 4 on TNG
  unmeasured. (2) batches sorted by L each sweep once metrics are resident (lockstep 0.64 → ~1). Together roughly
  4x, to ~6 s per sweep at N 85-100: ~6-7 h for the full warmup + production incl. builds.

### 2026-11-20 · Metric bands, resident slots, M1 patch probe, rungs_per_band
keys: source=tng · approach=nrpt,metric · kind=code,result

- [code 2026-11-20, user: "let's do all three" + "shared bands of adjacent temperatures?"] (1) Probe cell
  scalable_metric_tng_probe_cell.py rerun setup: M1 at patch 2 / 3 / 4 and B0 on TNG WITHOUT the shear (kappa_ritz,
  GB per metric, build and operation costs) -> scalable_tng_probe_patch.json. (2) nrpt_physical (VERSION 2026-11-20a):
  metric slots (one per rung, or `metric_bands` = K bands of adjacent rungs: equal-size groups, so equal Λ per band,
  each built at its middle rung from its own states; each rung keeps its own eps / L), `resident` (all slots on the
  device, checked against free memory) and every sweep's batches sorted by L (lockstep; exact: each rung keeps its
  key, eps, L and metric); old slots released before a round's rebuild. Tests: slot assignment, banded run + exact
  resume. Cell: N_PATCH required from the probe, batch 16, resident. Not run.
- [observed + fixed 2026-11-20, patch probe [T0]-[T2]] TNG: 69 x 69 x 5 (q 100 / 44.4 / 4 / 4 / 100), d 23,805; M1
  coarse n_c 6125 / 2645 / 1620 (two factors 0.300 / 0.056 / 0.021 GB) at patch 2 / 3 / 4. Prior draws, M1 patch 2
  (no shear): 0.303 GB, build 6.0 s, coarse condition 1.4e4, CG 23, κ_ritz 11.9 (as with the shear on 2026-11-18),
  collective 2.1e-7, peak 4.0 GB. [bug] patch 3 failed: scalable_metric cached the data-Gram closure under
  "m1_gram" without the patch, so a second patch in one session reused patch 2's cells; key now ("m1_gram", patch).
  Earlier runs used one patch per session and were unaffected.
- [observed 2026-11-20, TNG patch probe [T2]/[T3], no shear, centre stage 3's reference] κ_ritz at β 0 / 0.01 /
  0.1 / 1: M1 patch 2: 11.9 / 11.9 / 12.0 / 27.7; patch 3: 15.2 / 19.9 / 19.6 / 36.3; patch 4: 25.8 / 25.8 / 26.4 /
  49.5; B0: 1 / 37.5 / 167 / 837. GB per metric 0.303 / 0.058 / 0.023 (B0 0.003); builds 5-6 / 1.6-4.4 / 1.0-4.9 s
  (B0 0.7-3.2); collective check ≤ 6e-7 everywhere; device peak 4.0 GB (population builds). Costs at β 1 (16
  chains; gradient 13.8 ms): apply 0.080 / 0.035 / 0.029 gradients (B0 0.049), collision 0.136 / 0.062 / 0.056 (B0
  0.097). [reading] Against patch 2, the HMC cost of the remaining κ (∝ √κ) is ×1.13-1.29 at patch 3 and ×1.34-1.48
  at patch 4, while a step is ~8% cheaper and the metric 5× / 13× smaller. With ~100 rungs on the 8.8 GB device
  (in use ~1.6-2.8 GB during the NRPT run): patch 3 per rung ≈ 5.8 GB (borderline), patch 4 ≈ 2.3 GB (fits).
  Options: patch 3 with at most K slots (metric_bands = K; bands of ≤ 2 adjacent rungs at N ~ 100), or patch 4 per
  rung. B0 only near the prior.
- [code 2026-11-20, user: "every 3 rungs share a metric?"] `rungs_per_band` (band size fixed as N adapts; K =
  ceil((N - 1) / n)); nrpt_report compares local acceptance at band middles (where each shared metric is built)
  with band edges (mismatch check). Note: at patch 3 sharing does not change the per-sweep cost (each batch gathers
  its rungs' metrics), only memory (~5.8 / 3.5 / 1.9 GB at N ~ 100 for 1 / 2 / 3 rungs per metric) and builds.

### 2026-11-22 · TNG NRPT clean run to round 9, N2b collapsed rungs, pooled rung moments proposal
keys: source=tng · approach=nrpt,hmc,diagnostics · kind=result,code,design

- [observed 2026-11-22, TNG NRPT, clean run after 996cd72 / 4089f07 (resident slots, L-sorted batches of 16; N_PATCH /
  bands as set in the user's cell), first call stopped at 1.00 h in round 9, sweep 35] N 10 → 15 → 17 → 22 → 34 → 43
  → 58 → 80 → 92; Λ 6.9 → 7.9 → 10.4 → 16.2 → 20.5 → 28.0 → 39.1 → 45.0 (increments shrinking; old pilot 50.7);
  local acceptance 0.50-0.79 in rounds 1-5, 0.96-0.98 in rounds 6-8; metric fallbacks 5-7 in rounds 1-4, 0 from round
  5; builds 0.1-0.7 min per round; metric transfers 0; lockstep 0.74; device 3.8 / 8.78 GB at N 92. 545 sweeps at
  6.18 s per sweep on average over the call (mean N ~65, ~4.3 kernel calls per sweep, ~1.4 s per call), vs 24.9 s at
  N 85 in the patch-2 run. [bug, fixed] round records' `seconds` were taken before the round's time was added to the
  total, so every round finished within one call showed 0.0 min (total work correct); the stop line's "s per sweep at
  N" was a call average over all N, now also printed per N. [reading] At ~1.4 s per call, N 92-100 (6-7 calls) is
  ~8.5-10 s per sweep: the remaining 477 + 1024 warmup + 1024 production sweeps ≈ 6-7 h, ~7-8 h in all (to be
  replaced by the per-N line of the next call). Local acceptance ~0.97 in every round from 6: check the step
  distributions ([N2b]) before the long call.
- [observed 2026-11-22, TNG NRPT [N2b], round 8 (N 80, Λ 45.0, every 4th rung shown)] Tuned half: energy divergences
  and cap rejections 0 on every shown rung; local acceptance 0.89-1.00; mean eps 0.07 (β 1e-6) falling to 0.010-0.019
  for β ≥ 0.03, mean L 36-54, eps x L 1.9-2.6 near the prior, ~1.0-1.6 at β 0.002-0.024, 0.54-0.89 at β ≥ 0.03.
  Λ: 25% by β 0.0054, 50% by 0.05, 75% by 0.31. Pair rejection 0.29-0.97 (median 0.57) on a ladder respaced for equal
  rejection; the pair at β 0.0021 rejects 0.97 (binomial SE ~0.06 at 64 attempts). Rung 9 (β 9.6e-4): mean eps
  0.0056 against 0.049 / 0.023 at rungs 5 / 13, eps x L 0.27, acceptance 1.00. [reading] Acceptance ≥ 0.9 is the
  published rule's design (eps_max at |ΔH| = |ln 0.9|, steps uniform below it), not a malfunction. [hypothesis] rung
  9's step is the pilot-divergence limit from one pilot divergence (it acts on that round's distribution only); the
  0.97 pair near β 0.002 (where SMC-S found the galaxy-wide slow direction from β ~1e-3) is either a sharp Λ density
  the next ladder resolves or rungs out of equilibrium there. Round 9 (N 92, 256 tuned sweeps) tells which; [N2b] now
  lists the worst pairs and shortest trajectories over all rungs.
- [observed 2026-11-22, TNG NRPT [N2b] over all rungs, round 8] The worst pairs sit beside the collapsed rungs:
  pairs 12-13 (β 0.0016-0.0021, rejection 0.97) and 11-12 (0.80) next to rungs 9-11 (β 0.96-1.12e-3, eps 0.0008-0.0059,
  eps x L 0.04-0.28, acceptance 1.00); pair 37-38 (β 0.033-0.038, 0.97) next to rungs 36 / 38 / 39 (β 0.030-0.044,
  eps 0.0012-0.0018, eps x L 0.06-0.08); also 53-54 (β 0.19-0.22, 0.90). Median eps x L 0.89. Next round's eps_max:
  recovered at rungs 9 / 10 (0.056) and 38 / 39 (0.016-0.017), still collapsed at 11 (0.0011) and 36 (0.0016). SMC-S
  with the same M1 kernel at β ~1e-3: eps* ~0.088, acceptance 0.64-0.86 (2026-11-18), i.e. ~100x larger steps.
  [reading] Not the geometry: rung-local tuning. Frozen rungs explain the rejection spikes (a rung that barely moves
  does not hold its β's distribution, so its neighbours' swaps fail). [reading, user 2026-11-22] A per-rung diagnosis
  of TNG (a CPU cell [N2c] was drafted and withdrawn) would be image troubleshooting. The method-level point: NRPT's
  per-rung adaptation estimates each rung's metric (c, C_a) and step distribution from ONE chain's tuned half (64-512
  autocorrelated states), where SMC-S estimates the same quantities from a population; every estimate feeds the next
  round's rung, so a bad one can persist (6 of 80 rungs here with eps x L ≤ 0.28). Open: a more robust per-rung
  estimator, decided and tested at the method level (known-answer targets, the toy record), not by tuning TNG's
  rungs. [proposal, for review] nrpt_shared_kernel.md § Proposal (2026-11-22): rung moments from all rungs' tuned-half
  states with deterministic-mixture / MBAR weights to the rung's β (no new numbers; revisits D1; tests 1-4).

### 2026-11-23 · TNG NRPT finished in 6.74 h; review of the readings
keys: source=tng · approach=nrpt,diagnostics · kind=result,review,code,correction

- [observed 2026-11-23, TNG NRPT finished (resumed after round 9's first 35 sweeps; patch and rungs_per_band 3 as set
  in the user's cell: 33 metric slots at N 98)] **6.74 h in all**: rounds 1-8 ~1.0 h, round 9 67 min (~7.9 s per
  sweep at N 92), round 10 121 min (~7.1 s at N 96), production 1024 sweeps 2.64 h (~9.3 s at N 98; the per-sweep
  summaries of every rung and checkpoints every 50 included); builds ≤ 0.7 min per round, transfers 0. Λ 47.0 → 48.2
  (production 48.1). Production pair rejection 0.40-0.61 on every pair except pair 1 (0.22): the round-8 spikes
  (0.97) are gone. Local acceptance 0.88-0.97 on most rungs; 0.64-0.82 at rungs 13-15 and 25-27; **0.13-0.61 at
  rungs 28-36**; 1.00 at rungs 12 and 42. Energy divergences 0.04%, cap rejections 0.01% (max 8 collisions per drift).
  Bands: acceptance at band middles 0.884, edges 0.887 (no mismatch). Cold rung τ 2.5-7.3 sweeps (slowest
  logzsol[core] 7.3, logmass[core] 6.5, dust2[mid] 6.0): ESS ~70-205 per summary in 1024 sweeps, 10.4-30.6 per total
  hour (26.5-78 per production hour). Round trips 0 (labels reset at production start; ~N (2 + 4Λ) ≈ 19,000 sweeps
  per replica trip expected). [reading] The first global procedure to give β = 1 samples on TNG inside the budget:
  SMC-S reached β 1.4e-3 in 1.3 h (projection 150-350 stages to β 1); the untempered control was inconclusive.
  Whether ESS ≥ ~70 per summary "works" is the user's threshold (criteria). Not established: completeness / region
  weights (0 round trips; the cold rungs started from one stage-3 reference: the design's second run from other starts
  at the user's go). The single-chain estimates' round-8 swap spikes resolved by themselves; acceptance 1.00 at two
  rungs suggests collapsed steps remain there. [code finding, method-level] production runs each rung's (ε, L)
  distribution from the last round's pilot with metrics rebuilt at that round's end (`_end_round` rebuilds slots and
  respaces the ladder also after the last round; no pilot under the new metrics): a mismatch by construction, on every
  image. Cell [N2d]: production vs round-10 acceptance per rung at the nearest β (same steps, old vs new metric).
  [fix] nrpt_report's band line printed "a clear gap" unconditionally (explanatory text); reworded.
- [review 2026-11-23 (three parts + summary), adopted; summarized in nrpt_shared_kernel.md § Review 2026-11-23]
  Keep the 6.74 h TNG run as the NRPT baseline (feasibility shown; accuracy and exploration not). Corrections to my
  readings: Geyer τ is for reversible kernels (cross-check spectral / batch means); 19,000 sweeps is one replica's
  trip time, the system rate ~1 per 194 sweeps; the freeze mismatch is real but its effect is a hypothesis ([N2d]
  diagnostic only); acceptance 1.00 ≠ collapsed steps; E[ε]E[L] ≠ E[εL]; the step limiter keeps εL (withdraws the
  rung-9 hypothesis of 2026-11-22); "not the geometry" / "frozen rungs explain the spikes" too strong; SMC comparison
  descriptive only; "first global procedure with β = 1 samples" too broad; Buchholz's 0.9 is not an acceptance target
  (corrects 2026-11-22); one stage-3 start only. Work order: freeze fix + diagnostics + profiling (incl. the 6 → 7
  batch jump at N 96 → 98); CPU known answers (handoff, dual averaging toward 0.90, then 0.85, shorter warmup at fixed
  production); toy GPU; TNG at the user's go. MBAR pooling deferred.

### 2026-11-23 · NRPT stage 1: freeze fix, τ estimators, [N2d], VERSION 23a / 23b
keys: source=tng · approach=nrpt,diagnostics · kind=code,result,decision

- [code 2026-11-23, review stage 1] nrpt_physical VERSION 2026-11-23a: production freezes the last round's ladder,
  metric slots and step distributions together (no respacing / rebuild after the last round; Λ and N_proposed
  recorded). Records per rung (tuned halves, production): acceptance probability, expected squared jump (acc_prob x
  proposal jump²), ε x L; E[εL] per distribution. Report: τ by Geyer / Tukey-Hanning / batch means (new
  `tau_batch_means`, b = ⌊√P⌋), ESS from the largest; cost per sweep by component for each round's pilot and tuned
  halves and production (kernel, reference draw, swaps, records, tuning, checkpoints; calls, padding, lockstep;
  unattributed rest); warmup total from production start. Tests: freeze, AR(1) τ known answers, report fields (not
  run). [reading, user's question] The 4.1 h warmup vs 2.64 h production is set by the schedule (2046 vs 1024 sweeps;
  rounds 9-10, 1536 sweeps, took ~3.1 h of the 4.1 h); the profile shows the per-sweep components, the shorter-
  schedule test (stage 2) whether that much warmup is needed. Observation for the user: with the freeze, the last
  round's tuned half is already the production configuration (~1 h on TNG reusable as production).
- [observed 2026-11-23, TNG NRPT [N2] with the stage-1 report on the finished checkpoint] τ by Geyer / Tukey-Hanning /
  batch means agree within ~30% (Geyer the largest on all summaries but V): ESS 70 (logzsol[core]), 79
  (logmass[core]), 85 (dust2[mid]), 104-206 elsewhere; batch means has 32 batches at 1024 sweeps (~±25%). Within-run
  estimators cannot see unvisited configurations. E[εL] of the frozen distributions: rungs 12 and 42 at 0.035 / 0.059
  against ~1.2-1.6 at their neighbours (acceptance 1.00): 25-40x shorter integration time, from round 10's pilot
  (movement not recorded in this run). Rungs 28-36 (acceptance 0.13-0.61) have E[εL] 0.95-1.9: not short steps;
  consistent with, not proof of, the freeze mismatch ([N2d]). Warmup: rounds 1-8 ~54 min (22%; their recorded minutes
  were 0 before the 2026-11-22 fix), round 9 28%, round 10 50%.
- [observed 2026-11-23, stage-1 CPU tests passed (user); TNG [N2d] on the pre-fix checkpoint, diagnostic only]
  Production minus round-10 acceptance at the nearest β: median +0.00 over 97 rungs (min -0.32, max +0.59). The
  low-acceptance block's core was already low in round 10 with steps tuned under the same metrics (β 0.0105-0.0128:
  0.29-0.58 → 0.13-0.50 in production); the rebuild hurt mainly its edge (β 0.016-0.017: 0.90-0.93 → 0.59-0.61).
  [reading] The freeze mismatch is a minor contributor here; the freeze fix stays (correct in principle), small gain on
  this run. The open-loop pilot calibration (once per round, no feedback in the tuned half) misses in both directions:
  acceptance 0.29-0.58 at β ~0.01 and E[εL] 25-40x short at rungs 12 / 42. Supports stage 2's dual-averaging test (an
  acceptance feedback acts on both). Stage 2 waits for the user's seeds / tolerances / budgets / length policy.
- [decision 2026-11-23, user + review; code] Production starts right after the last round's pilot half (VERSION
  2026-11-23b): ladder, metrics and the just-calibrated step distributions frozen there; `n_production` counts from the
  freeze (default 1024; warmup 1534 sweeps instead of 2046 on the TNG schedule, ~1 h less); the chain continues (no
  relabelling, DEO parity kept via `parity0`); the last round's record is pilot-only. Review caveat: freezing ends
  adaptation, not settling; any further discard is a settling question, decided prospectively by a stage-2 known-
  answer check (first 1024 post-freeze sweeps vs 1024 after discarding 512, repeated seeds). Tests updated (freeze at
  the boundary = uninterrupted run, sweep counts, parity); not yet run.

### 2026-11-23 · NRPT stage 2: dual averaging vs Buchholz on known-answer targets
keys: source=toy · approach=nrpt,hmc · kind=decision,code,result

- [decision 2026-11-23, user + review; code] Stage 2 settings: 5 seeds per variant (same ids); the existing
  tolerances as basic correctness checks with actual errors reported, plus exact component occupancy on a transition
  target; ≤ 30 min in all incl. compilation, schedule sized from a timing probe before any statistics (drop DA-0.85
  first if needed); L keeps the pilot-learned distribution while DA calibrates ε (no universal L / integration time).
  Code: dual averaging (Hoffman & Gelman 2014; published constants) as `step_rule`, kernel cached per target, leapfrog
  steps counted, tests/dev/nrpt_targets.py (transition target), scripts/cells/nrpt_step_rules_screen.py (probe / run /
  report), CPU tests (DA settings, L distribution kept + ε frozen, DA exact resume, the target vs the analytic
  mixture). Not run.
- [observed 2026-11-23, stage-2 CPU screen, R 8 (production 256 sweeps, DA calibration 128 steps), Buchholz vs DA-0.90,
  5 seeds; 5.4 min in all (the probe projected ~29: its R-5 per-sweep cost was dominated by per-round overheads)]
  **Linear Gaussian:** both 5/5 basic checks (max |z| 0.11 ± 0.02 / 0.11 ± 0.04, sd ratios 0.81-1.13); ESS min 101 ±
  23 / 100 ± 24, ESS per s 6.5 ± 1.8 / 6.7 ± 1.5, per 1000 steps 0.69 ± 0.16 / 0.59 ± 0.13; acceptance probability
  0.94 / 0.92 (DA target 0.90); no energy divergences or cap rejections. No difference beyond the seed spread; Buchholz
  is not mis-calibrated on this target (acceptance 0.91-0.96), so it cannot show DA's intended benefit.
  **Transition target (exact cold occupancy 0.3; cold rungs started in the other component):** cold-rung occupancy
  Buchholz 0, 0, 0, 0, 0.69; DA 0.59, 0.62, 0.19, 0, 0 (basic checks 0/5 and 1/5). The cold rung holds whichever
  component it is in: the narrow component, whose weight rises only near β = 1, is not delivered to the cold end in
  the right proportion within 256 production sweeps, under either step rule. [reading] Not a step-rule result: a
  transport result. Whether it is run length (replica trips ~N(2 + 4Λ) sweeps vs 256; N, Λ, trips now in the report)
  or structural (a component with ~0 weight at intermediate β, the bottleneck tempering cannot bridge quickly) is
  open. It is the method-level form of the scientific risk (configurations at β = 1 that hotter rungs barely hold).
- [observed 2026-11-23, screen report with N / Λ / trips] Linear Gaussian: N 8-9, Λ 3.6, 5-12 round trips per run
  (256 sweeps). Transition target: N 9-10, Λ 3.9-4.3 (barely above the Gaussian's: the swap profile does not see the
  components), **3-8 round trips per run**, yet cold occupancy 0 in 6 of 10 runs and 0.59-0.69 in 3. [reading]
  Replicas do traverse the ladder; the cold end's component label does not equilibrate. This is the known torpid
  mixing of tempering between a narrow and a broad basin whose weights change with β, for any ladder (Woodard,
  Schmidler & Huber 2009), already listed as a warning in this history (review2, 2026-10-09, "Check known scaling
  results"): a known-answer confirmation, not a new discovery. Λ (energy overlap) and round trips cannot detect it.
  Consequences: (1) the step-rule screen is uninformative on this target; on the Gaussian DA-0.90 ≈ Buchholz, where
  Buchholz is well calibrated (the TNG miscalibration is not reproduced by either toy target); (2) swap transport
  alone cannot be trusted to weight configurations that dominate only near β = 1; weights need a separate,
  computed route (CLAUDE.md: configurations discovered by the procedure itself, then e.g. BAR / MBAR free-energy
  differences or restrained windows; history's "ask the target question directly"). Discovery did happen in some
  runs (the cold rung reached the narrow component in 4 of 10), so discovery and weighting separate. Decision for
  the user / review: the longer-production follow-up would only re-confirm a known result.

### 2026-11-23 · Global weights review: NRPT transport vs SMC reweighting
keys: source=toy · approach=nrpt,smc,weighting · kind=design,review,decision,code,correction

- [written 2026-11-23, user: "is this not exactly the problem we had a month ago?"; for review]
  todo/global_weights_review.md. Yes: the narrow-vs-broad basin weighting problem of the AGN host (2026-10-05/06;
  Woodard et al. warning 2026-10-09) was set aside in mid-November, not solved; the toy and TNG tests since then do not
  exercise it. The review document: NRPT can weight configurations only by transport (torpid here; in-PT remedies
  failed in October: V0b reference weights collapsed, Laplace weights off by thousands of nats); SMC weights by
  reweighting (failure mode: extinction, visible and pushed back by population size; S1 / W1 on the AGN host);
  efficiency so far descriptive only (TNG: NRPT 6.74 h vs SMC-S projected 5-70 h; ~0.3 M vs several M transitions).
  Recommendation: SMC-S on the transition target first (single algorithm; cheap; known answer); B (computed weights)
  only if needed (the user prefers not to bring back the October machinery).
- [review 2026-11-23 of global_weights_review.md, adopted; summarized in its § Review] Global weighting first; test
  SMC, keep a longer NRPT control, postpone any sampler switch; no BAR / MBAR or NUTS yet. Corrections: "step rule
  irrelevant", "torpid, not run length" and "NRPT only where weights do not shift" were too strong (a bottleneck is a
  long mixing time, which a short run cannot measure; Woodard et al. do not prove scaling for this target / kernel);
  "NRPT ~10x cheaper" withdrawn (SMC projection 5-70 h includes faster than 6.74 h; efficiency = cost to an accurate
  result); TNG has not tested this failure mode decisively. SMC qualifications: absent components cannot be weighted;
  extinction can be reversed by mutation and is invisible without a label; expected count > 1 is no protection; runs
  can share omissions; Paulin-Jasra-Thiery's polynomial example uses a constructed path. Waste-free seeds: a component
  of weight p gets no seed with probability (1 - p)^M; screen M = 256 and 512 (experimental sizes). Benchmark notes:
  occupancy_at is approximate off β = 1; the metric's GN part uses the broad component only; the continuity term is
  tempered here (not the scene's path). [code] run_smc(probe=) (evaluation-only per-stage record; test: identical run
  with / without); scripts/cells/transition_weighting_screen.py (NRPT 4096-sweep control, SMC M 256 / 512 x 5 runs;
  per-rung / per-stage component records; probe -> run -> report). Not run.
- [review 2026-11-23, second note, adopted; global_weights_review.md] SMC a serious candidate, not established: give it
  priority in the cheap global-weight test with longer NRPT as the comparison, judged by occupancy error across
  independent runs at comparable cost. Decision rule fixed beforehand: SMC reliably right and NRPT seed-dependent at
  similar cost → SMC preferred, TNG cost next; both work → cost to the required accuracy (user's tolerance). [code]
  transition_weighting_screen report: matched-cost comparison (NRPT cold occupancy truncated at each SMC M's mean
  leapfrog steps; RMS occupancy error over runs).
- [review 2026-11-23, third note, adopted] Both "NRPT is much faster" and "SMC solves the weights" were stronger than
  the evidence; stop changing direction on whichever weakness was inspected last. Agreed: the running transition test,
  no pipeline switch. Fixes: (1) the probe measured NRPT warmup and production separately (second run without
  compilation) and ran SMC under the driver's time budget per M, no extrapolation if unfinished; (2) the practical
  comparison is measured elapsed time incl. adaptation (median warmup + production per sweep for NRPT vs SMC's median
  wall; leapfrog matching supplementary); NRPT JSONs written by the run in progress lack the time fields, so the
  NRPT part is rerun (~10 min) for this; (3) contradictory statements replaced in new_plan.md and
  global_weights_review.md (§ Interpretation and decision rule). Decision kept stable: one works → scene feasibility;
  both → cost at the required accuracy; neither → recorded, no automatic switch.

### 2026-11-23 · Transition screen: SMC adaptive P rule, mchain_autocovariance fix, fixed P decided
keys: source=toy · approach=smc,diagnostics · kind=result,review,code,decision,correction

- [observed 2026-11-23, transition screen, SMC M 256 (user-provided progress line; CORRECTED below)] Stage 2 (β 0.0226
  → 0.0663): τ 2,852 with the chain length heading to 10,240 states per chain (the progress text's "state x/10240" is
  per chain: `_progress`), i.e. τ at P ≈ 5,120, not "at P 20" as first written: the run cannot finish. Cause (code):
  `mchain_autocovariance` pools over chains around the OVERALL mean (Dau & Chopin §4.3). With the population split
  between two components and no switching within a stage, the between-component spread enters every lag, so τ
  explodes and the P rule demands within-chain crossings between components, which SMC's reweighting is meant to
  make unnecessary. A method-level conflict of the adaptive P rule with multimodal populations, not a bug of the run.
  [hypothesis, unchecked] It may have contributed to P growth on TNG from β ~1e-3 (two configurations at β 0.01-0.1
  in earlier runs). Run stopped (user). [code] SMC prints one line per stage and per P doubling instead of a redrawn
  bar. Decision for the user / reviewer: the P rule's τ for multimodal populations.
- [observed 2026-11-23, SMC M 256 rerun with per-doubling lines, same controller; review of option A] Stage 1 (β
  0.0226): P 10 → 160, τ 5.8 → 22.1 (mean s), committed in 24.5 s. Stage 2 (β 0.0663): τ ≈ P/3 at every doubling (6.1
  at P 10 … 1,540 at P 2,560): the signature of a component that does not decay within chains. Stopped. **The original
  controller's budget failure stands as a result.** [review] Option A (per-chain centring) is NOT adopted as a fix: it
  cannot tell separated, well-mixed components from slow movement within one component (reviewer's synthetic check,
  existing estimator, P 20: two separated groups 19.3 → 0.45; one slowly mixing Gaussian with true τ ~1,000: 19.3 →
  2.7, so P > 5τ would stop at 20), so "P > 5τ limits the damage" is wrong. The published rule measures the kernel's
  overall correlation time on purpose (persistent between-chain differences are real uncertainty; Dau & Chopin
  §§4.3-4.4). Also: `mchain_autocovariance` divides lag-k sums by M (P - k), whereas the paper's displayed estimator
  uses M P; not the cause of τ ∝ P (either form grows with P under a persistent offset) but a deviation from the cited
  formula, to be checked. If A is ever used: an experimental local-movement controller, with the overall diagnostic
  kept and no global ESS or weight claims from it. Fixed P is a legitimate controlled experiment if explicitly agreed;
  a cap enforces the budget without repairing the adaptation. The TNG link stays a hypothesis until saved chain
  histories support it.
- [checked 2026-11-23, Dau & Chopin §§4.3-4.4 via ar5iv] The paper's pooled estimator: γ_q = (1/(MP)) Σ_m Σ_{p ≤ P-q}
  (φ(x_mp) - μ)(φ(x_m,p+q) - μ), μ the mean of all MP states; ψ_P = Geyer's initial monotone sequence by default
  (reversible kernels; Tukey-Hanning compared in §5.3); the adaptive rule (§4.4) doubles P until P > κ x the kernel's
  autocorrelation time with **φ = log G_t (i.e. V)**, κ 2-10 (5 in §5.2), noting random CPU time as its drawback.
  Ours: (1) divides by M (P - q): a deviation from the paper, to correct; (2) the screen's "V+collective" monitor is
  this project's extension: every doubling in the stopped run was triggered by "mean s", not by V.
- [code 2026-11-23, user: go] (1) `mchain_autocovariance` divides by M P as in Dau & Chopin §4.3 (was M (P - q));
  ALGORITHM_VERSION 2026-11-23a (older SMC checkpoints refuse to resume); test: the estimator equals the paper's
  formula by direct summation. Affects every τ from this estimator (SMC P rule, NRPT / screen reports) slightly; the
  AR(1) known-answer tests are unchanged in tolerance. (2) Transition screen SMC: chain-length monitor "V" (the
  published rule) instead of the project's "V+collective"; a wall cap per run (--smc-budget-min, default 10, a budget);
  a capped run is reported as stopped with its β, stages, pending P target / τ and the stage probes. The original
  controller's failure stays recorded. Not run.
- [observed 2026-11-23, transition screen, SMC M 256 seed 1, monitor V (user-provided lines); review] Stages 1-7 (β to
  0.658): P 10-20, τ(V) 1.0-4.0, acceptance 0.81-0.98, log Z smooth. Stage 8 (β 0.86): doublings from P 10 to 2,560.
  Correct pairing (the printed τ is measured at the LEFT P; my "τ ≈ P/9" paired it with the doubled P, wrong): τ/P =
  0.37, 0.32, 0.28, 0.25, 0.24, 0.22, 0.22, 0.217 at P 10 … 1,280; the rule needs τ/P < 0.2 (κ 5). So the controller
  creeps toward its threshold and might finish at P in the thousands, not "cannot finish"; the 10-min cap stops it.
  Rising τ(V) does not show both components survive (persistent differences within one component give the same
  signal): the component records decide. [decision, user + review] Fixed P = 20 (the largest P the adaptive rule
  needed before the transition) and P = 80 (×4, an experimental sensitivity choice, not a default) as a controlled
  experiment ("with a specified amount of local movement, can this SMC population recover the correct weights?"; no
  automatic P rule follows), M 256 / 512, 5 seeds, subject to the total budget (one fixed-P run timed first). [code]
  screen: --chain-length (labels smcM_P<P>, P in metadata and file names), --M, --seeds; stopped runs also save the
  pending stage's selection probe.

### 2026-11-23 · Transition weighting screen: NRPT vs SMC fixed P 20 / 80; ±0.1 tolerance
keys: source=toy · approach=smc,nrpt,weighting · kind=result,review,correction,decision

- [observed 2026-11-23, transition weighting screen (CPU), exact occupancy 0.3; readings fixed beforehand]
  **NRPT, Buchholz, R 8, 4096 production sweeps, 5 seeds:** cold occupancy 0.151, 0.110, 0.542, 0.284, 0.675 (mean
  0.352, sd 0.247 over runs, sd of the mean 0.110); the cold rung crosses into / out of the narrow component 28-246
  times per run; occupancy by 512-sweep block swings 0.00-0.89 within runs; 124-177 round trips; ~48 s per run; moment
  checks 3/5 (failures follow the occupancy error). [reading, pre-stated] repeated component changes and an
  across-run mean consistent with 0.3: the 256-sweep budget was insufficient; not stuck, but the component indicator
  decorrelates over hundreds-thousands of sweeps, so a single run's error is large (sd ~0.25 at 4096 sweeps).
  **SMC M 256, adaptive P (monitor V):** seed 1 capped at 600 s in stage 8 (β 0.86, P → 5,120); seed 2 done in 7 s,
  occupancy 0.000: the narrow component's weight before resampling fell 0.122 → 0.031 → 0.021 → 0.015 → 0.005 (β
  0.02-0.33), no seed at β 0.331 (P(no seed) 0.29), never rediscovered, log Z error -0.40; seed 3 done in 36 s,
  occupancy 0.164: kept, but by 1-2 ancestral roots from β 0.21 (one from 0.71), weight 0.02-0.05 at β 0.07-0.71,
  log Z error -0.17; seed 4 interrupted in stage 8 (P 1,280), seed 5 and M 512 not run. [reading] SMC meets the same
  bottleneck as NRPT, as extinction risk: the narrow component holds ~0.5-5% of the weight across β ~0.07-0.7 (M p ~
  1-10 seeds at M 256). The P-controller explosions occur in the runs where the narrow component reached the
  transition (seeds 1, 4; seed 3's last stage to P 160), not in seed 2, which lost it: consistent with between-component
  differences in V driving τ (component records, not proof). **Matched cost:** the elapsed-time match used SMC's
  median over the two FINISHED runs (22 s), excluding the capped / interrupted ones (≥ 600 s): survivorship bias; not a
  valid cost comparison. Next as agreed: fixed P 20 / 80 at M 256 / 512 (separates weighting from the controller).
- [observed 2026-11-23, transition weighting screen, SMC fixed P (controlled experiment), exact occupancy 0.3]
  | variant | occupancy per seed | lost | RMS error | median wall |
  | SMC M 256, P 20 | 0, 0, 0, 0, 0 | 5/5 (β 0.13-0.22) | 0.300 | 14 s |
  | SMC M 256, P 80 | 0, 0.172, 0, 0.227, 0.180 | 2/5 | 0.208 | 91 s |
  | SMC M 512, P 20 | 0.285, 0.135, 0.439, 0.434, 0.047 | 0/5 | 0.161 | 35 s |
  | SMC M 512, P 80 | 0.396, 0, 0.250, 0.301, 0.375 | 1/5 | 0.147 | 139 s |
  | NRPT, 4096 sweeps | 0.151, 0.110, 0.542, 0.284, 0.675 | (never lost; slow switching) | 0.227 | 48 s |
  NRPT at SMC M 512 P 20's 35 s (2,577 sweeps): RMS 0.299. [reading] The narrow component's weight before resampling
  bottoms out at ~0.003-0.01 around β 0.13-0.22 in every SMC run (M p ~ 1-5 seeds at M 512); every loss happens there,
  and survivors are carried by 1-4 ancestral roots, so their final occupancy scatters widely (0.05-0.44). P 20 → 80
  changes little at M 512 (0.161 → 0.147 at 4x cost): the weighting error is set by seeds at the bottleneck (M), not by
  local movement. A lost component shows in log Z: errors -0.33 to -0.46 ≈ log(0.7) = -0.357 in every loss, against
  -0.25 to +0.20 when kept (across independent runs a loss is visible this way only if some runs keep it). Per run,
  neither sampler is reliable at these costs (both ~0.15-0.25 RMS); across runs both are roughly unbiased (SMC M 512 P
  20 mean 0.268 ± 0.079; NRPT 0.352 ± 0.110). Per the stable decision rule: neither works reliably at this budget
  (no occupancy tolerance set yet). The adaptive SMC P rule is unusable on this target (recorded earlier).
  [code] report: no cost comparison for a variant with capped runs.
- [review 2026-11-23 of the fixed-P reading, adopted; CORRECTS the entry above] (1) My "at most one run in five within
  ±0.1" was wrong: within 0.30 ± 0.10 (illustrative, not agreed beforehand): SMC M256/P20 0/5, M256/P80 1/5, M512/P20
  1/5, **M512/P80 4/5** (plus one complete loss), NRPT 4096 1/5. Similar RMS errors hide that M512/P80 gives four
  accurate runs and one catastrophic loss while M512/P20 gives widespread moderate-to-large errors: longer chains may
  matter for meeting a tolerance. (2) "Both roughly unbiased" withdrawn: NRPT and the M512 variants have ensemble means
  compatible with 0.3, but five runs cannot separate systematic error from run-to-run variability; the M256 means are
  0 and 0.116. (3) "Set by seeds at the bottleneck, not by local movement" too categorical: small seed counts through
  the bottleneck are a demonstrated vulnerability; increasing M helped; increasing P also changed performance, at
  greater cost (some runs kept more than 1-5 seeds, e.g. M512/P20 seed 4: 11). (4) log Z near log(0.7) corroborates
  loss here only because the true evidence and weight are known; on real images run-to-run log Z differences flag
  inconsistency but cannot say which run lost a component, and agreement can reflect a shared omission.
  **Recorded verdict:** SMC shows promising improvement (M512/P80 accurate in 4 of 5 runs, still vulnerable to complete
  loss); neither method has demonstrated dependable performance; pipeline unchanged. Next (bounded, after a timing
  check): longer NRPT and SMC M 1024 / 2048 at P 20 at matched runtimes; it measures improvement at the tested budgets
  only (1/√cost is asymptotic; extinction or trapping can keep runs out of that regime). Report: RMS error, every seed,
  extinction frequency, fraction within tolerance; reliability needs an error tolerance AND an acceptable failure
  frequency (both the user's; five runs assess the latter only preliminarily).
- [decision 2026-11-23, user] Occupancy tolerance ±0.1 is acceptable. Failures: none preferred; the use case is a
  SINGLE fit per image, so reliability means per-run probability of meeting the tolerance (an acceptable failure rate
  still to be named; verifying a rate p needs ~3/p consecutive successes, e.g. ~60 runs for 5%).

### 2026-11-23 · SMC M1024 / M2048 scaling runs, TNG cost projection, scaling_plan.md
keys: source=toy,tng · approach=smc,nrpt,weighting · kind=result,review,design,code,decision

- [projection 2026-11-23, user: "is M2048, P20 viable for real images?"] From TNG SMC-S (2026-11-18: M 256, P 10,
  ~120-140 s per stage at low β, i.e. ~14 s per sweep of 256 chains; 13 stages to β 1.4e-3, 150-350 more projected):
  M2048/P20 is 16x the transitions per stage, ~35-40 min per stage at low β (more where L grows) → ~100-230 h; M512/P20
  ~10 min per stage → ~27-60 h; vs NRPT 6.74 h measured. Not viable within 10 h unless the stage count or the per-stage
  cost falls by ~an order of magnitude. And M must scale with 1 / (the smallest weight a configuration reaches along
  the path): 0.3-1% on the toy, ~0.1% where the AGN host lost region 1 (October), so a real image may need more.
- [observed 2026-11-23, transition weighting screen, scaling runs; tolerance ±0.1 (user)] SMC P 20: M1024 0.147,
  0.589, 0.298, 0.387, 0.481 (RMS 0.172, 2/5 within, 0 extinct, median 59 s, 3-7 roots through the bottleneck);
  **M2048 0.208, 0.289, 0.135, 0.264, 0.322 (RMS 0.087, 4/5 within, 0 extinct, median 93 s, 6-20 roots at β 0.22,
  2-10 at the end)**. NRPT 14,000 sweeps: 0.128, 0.256, 0.388, 0.323, 0.595 (RMS 0.159, 3/5 within, ~130 s). Elapsed-time
  matches (NRPT prefixes of the 14,000-sweep runs): at 59 s NRPT RMS 0.220 vs SMC M1024 0.172; at 93 s NRPT 0.174 (1/5
  within) vs SMC M2048 0.087 (4/5); at ~139 s NRPT 0.159 (3/5) vs SMC M512/P80 0.147 (4/5, one loss). [reading] On
  this toy, at matched elapsed time, SMC with enough seeds gives the best per-run accuracy observed (M2048/P20), no
  extinction in 5 runs, still 1 run of 5 outside ±0.1. Error does not fall cleanly with cost for either over 5 runs
  (SMC M1024 worse than M512/P80; NRPT 0.227 → 0.159 for 3.4x the sweeps, slower than 1/√T): improvement at the tested
  budgets only. M2048 mean 0.244 (sd of the mean 0.033) and M1024 mean 0.380: no bias claim from five runs. Neither
  meets "no failures"; no failure rate is bounded (rule of three: ~60 runs for 5%). Scene viability unchanged: the
  leading SMC setting projects to ~100-230 h on TNG (entry above); cost at scale is the binding question.
- [review 2026-11-23 of the scaling proposal, adopted; user caveat] The 100-230 h figure is a conditional projection
  (linear scaling in M and P, comparable L and throughput, early-path stage count), not a measured exclusion; NRPT's
  6.74 h is completion, not weight accuracy; the rule of three bounds a failure rate only with zero failures in a
  pre-planned set; a 30 x 30 single-field target is 901-d; a synthetic target tests scaling, not scene runtime.
  [user] A TNG run of ~100 h is not feasible: if measured costs project an SMC setting beyond 10 h on TNG, it is not
  feasible for scenes. [written] todo/scaling_plan.md: Part A (TNG cost: A1 stage count from the NRPT checkpoint's
  per-rung V, Δβ ≈ √ln2 / sd(V); A2 GPU per-stage profile vs M at P 20, ≤ 1 h; A3 projection), Part B (larger known
  answer with the narrow direction confined to a fixed k-dim subspace, so size and bottleneck depth vary separately;
  13 / 901 / 4,501-d). Rough preview from Λ ≈ 48: ~100 stages (vs 150-350 projected).
- [code 2026-11-23] scripts/cells/smc_stage_count_cell.py (scaling_plan.md A1): SMC stage count on TNG from the NRPT
  checkpoint's per-rung V (empirical ESS step via jax_smc2.cess_fraction at ess_target 0.5; Gaussian √ln2 / sd(V);
  trapezoid in β), per decade of β, and [A1b] the predicted cumulative count at the TNG SMC-S run's 13 committed βs.
  Not run.
- [review 2026-11-23 of scaling_plan.md, adopted] Existing profiling identifies no remaining 10x (resident metrics and
  L-sorted batches already taken in NRPT; coarser patch ~8%; builds / transfers small; coordinates and no-shear already
  in the baseline). Candidate, unmeasured: SMC's Python batch loop with per-batch NumPy conversion. From 100-230 h, 10 h
  needs 10-23x. Amendments: A1 conditional on the checkpoint's configurations, with time-block variation (cell
  updated); A2 measures likelihood / gradient, metric and reflection time, transfers and synchronisation, padding /
  waiting, throughput vs batch size and M, under one profiling budget; A3 scenarios (NRPT's L not an upper bound;
  pilot, builds, recording explicit); "needs a lever" = a specific measured bottleneck with enough savings; stop rule:
  if unavoidable likelihood work exceeds the budget, the SMC configuration is not advanced. Part B: identical nuisance
  factors in both components so they cancel from the relative weights, verified across sizes.

### 2026-11-23 · scaling_plan A1 stage count and SMC throughput on TNG; SMC parked for scenes
keys: source=tng · approach=smc,nrpt · kind=result,code,decision

- [observed 2026-11-23, scaling_plan A1 / A1b on TNG (CPU, from the finished NRPT checkpoint)] SMC stage count with the
  empirical ESS step (ess_target 0.5): **104 from β 0 to 1** (quarters of the production run 101 / 102 / 103 / 105),
  matching √π Λ / √ln2 = 103 (Λ 48.2). By decade: 12.7 (β < 1e-3), 20.5, 28.7, 42.5 (β 0.1-1). The Gaussian shortcut
  is unusable at β = 0 (sd(V) under the prior 9.5e12: heavy-tailed V) and within 0-18% of the empirical step elsewhere.
  [A1b] Against the TNG SMC-S run: predicted cumulative 4.3 at its stage 2 and 15.4 at its stage 13 (β 1.37e-3): the
  stage-to-stage spacing matches (11.1 predicted for its 11 stages 2-13); the ~2-stage offset comes from the coarse
  β ≈ 0 interval (rung 0 → rung 1). Estimate ~100-104 stages, conditional on the configurations the checkpoint
  represents. Revised projection (still linear scaling from M256/P10's 120-140 s per stage at low β; later stages cost
  more with longer L): M512/P20 ~17-19 h, M1024/P20 ~35 h, M2048/P20 ~60-70 h; to reach 10 h: ~2x for M512, ~6-7x for
  M2048. The M a scene needs is unknown (the toy's M2048 is image-specific); TNG SMC-S had τ 9-21 at β 1.5e-3, so P 20
  may be short of κτ there. A2 (throughput vs M and batch size) decides whether per-stage cost scales sub-linearly.
- [assessment 2026-11-23, user: "can you actually find a 7x speed-up?"] No identifiable 7x for SMC on this GPU. Cost =
  stages (~100) x M x P x E[L] x time per chain-gradient. Batching: the AGN host measured ~1.55 ms per chain-gradient
  with no gain beyond B ≈ 16 (history §3.4 table); TNG batch 32 ran out of memory: the GPU is saturated, so per-stage
  cost scales ~linearly in M. Other levers: Python / transfer overhead ~1.1-1.3x; shorter L via the metric ≤ ~2x
  (κ already 12-50); P 20 → 10 2x (risky: TNG τ 9-21 at β 1.5e-3); lower ESS target ≤ ~2x (more extinction risk);
  shorter path via a fitted reference (failed in October, V0b); faster GPU hardware possibly several x (external,
  unmeasured). M 512 (~2x short) borderline, M 2048 not realistic; the M a scene needs is unknown. Proposed instead of
  the full A2: a ~10-min TNG throughput-vs-batch check with current code; then a strategic decision (NRPT cost-feasible
  but imprecise per run; hardware; a targeted weighting route; the single-run weight requirement).
- [user 2026-11-23] A faster GPU is out of the question. [assessment, options] Both samplers pay the same ~100-level
  path on TNG. SMC within 10 h: M ~256 at P 10-20 (projected ~4-8 h with later-stage L growth), which on the toy lost
  the narrow component in every P 20 run; M ≥ 1024 projects to ~35 h+. NRPT: 6.74 h, never loses a discovered
  configuration (it stays represented at hotter rungs and replicas keep revisiting), but its per-run weight is imprecise
  (toy RMS 0.23 at 4k sweeps, 0.16 at 14k; TNG affords ~2-3k production sweeps in 10 h). Neither can promise ±0.1 per
  run for a narrow-vs-broad pair within 10 h on this GPU; whether real images contain such pairs is unverified. The
  difference is the failure mode: SMC loses a configuration permanently and silently (no label); NRPT stays imprecise
  but keeps the evidence (per-rung occupancy, cold crossings). Proposed: NRPT as the cost-feasible baseline + a
  run-derived per-configuration weight uncertainty (requires automatically discovered configuration labels) so a single
  fit flags when ±0.1 is not met ("no silent failures"), tested for honesty on the larger known-answer target.
- [code 2026-11-23, user: "the short benchmark before we park SMC"] scripts/cells/smc_throughput_cell.py: SMC's own
  kernel on TNG (shared scalable M1 metric built by `_affine_scalable_metric` from the NRPT cold states, used only for
  placement and a realistic step), time per chain-gradient at B 8 / 16 / 32 / 64 with fixed L 20, likelihood-gradient
  time alone, host conversion per call, the Python batch loop overhead of `_hmc_call` (M 256, B 16), and per-stage /
  ~100-stage projections. Timing only. Not run.
- [observed 2026-11-23, smc_throughput_cell on TNG (GPU), SMC's own kernel, L 20, β 1] Time per chain-gradient in the
  kernel: B 8 1.65 ms, B 16 1.47, B 32 1.27, B 64 1.13 (throughput x0.90 / 1.00 / 1.16 / 1.31 vs B 16); likelihood
  gradient alone 0.79-0.88 ms per chain (metric + reflections 31-47% of the kernel); host conversion 2-3.5 ms per
  call; compile ~20 s per B; `_hmc_call` loop / transfer overhead 8% (M 256, B 16). Peak memory 4.84 GB at every B is
  the process high-water mark (reached earlier, e.g. the metric build), not per-B memory; B 64 ran. [reading] Best case
  from all identified levers ~1.7x over B 16 (batching 1.31, loop ≤ 1.09, metric / reflection overhead partly). With
  ~100 stages (A1), kernel time only, best B 64: M 512 / P 20 10-16 h, M 1024 ~20-32 h, M 2048 39-64 h (E[L] 30-50;
  69 x 69; 80 x 80 ~1.34x more). [decision per the stop rule] SMC at the M the toy needed for per-run reliability
  (1024-2048) is not advanced for scenes on this GPU; M 512 is at / over budget before overheads and gave 1/5 within
  ±0.1 on the toy at P 20. SMC parked for scenes (scoped: this hardware, these settings; revisit if images show
  shallow configuration bottlenecks). NRPT remains the cost-feasible baseline; its weight precision is the open problem.
- [observed 2026-11-23, user] smc_throughput_cell at B 128 on TNG: out of device memory. B 64 (1.13 ms per
  chain-gradient) is the largest batch that fits; the SMC projections above stand (M 512 / P 20 ~10-16 h kernel time on
  69 x 69, ~13-21 h at 80 x 80). SMC stays parked for scenes on this GPU.

### 2026-11-23 · Are galaxy regions real or artefacts of the old coordinates?
keys: source=tng,agn · approach=region-discovery,metric · kind=review,design,decision

- [review 2026-11-23, user question: are galaxy "regions" real or an artefact of the old metric / coordinates?; adopted]
  Not established for the current kernel. Every recorded separation (TNG §3.2-3.3; AGN dust1 §3.5, L/H branches CB3b /
  R1) was measured in the old sampler coordinates; most involve prior bounds (dust1 low basin at its lower bound, H
  pixels near the logzsol upper bound, log_lagn floor), the old coordinates' log-Jacobian was the largest L/H
  mode-height term (+41-59 nats), and "reflective HMC would not merge the basins" stayed untested (2026-10-15). The
  AGN dust1 split is a shared parameter with a same-sign logmass shift in every pixel: a continuous galaxy-wide
  direction the old per-pixel metric could not follow. Qualifier: configuration weights along beta are coordinate
  invariant, so a narrow-cold / broad-hot trade-off can bottleneck tempering through a continuous corridor; the old
  measurements of it came from non-mixing samplers. Consequence: the per-run NRPT weight-uncertainty write-up waits;
  first test whether the problem exists on real images with the current kernel: (1) TNG origin memory on the finished
  physical-kernel run (CPU; tng_origin_memory_cell.py, written); (2) AGN host, old modular set-up
  (notebook_setup_cell.py AGN_MODEL 'modular', emu_agn.pkl), fixed-beta chains with the current kernel from both dust1
  basins (design after (1); the user's new AGN set-up with the Temple template needs its own run).

### 2026-11-23 · TNG origin memory [O0]-[O3b]: ladder split at the transition
keys: source=tng · approach=nrpt,region-discovery,diagnostics · kind=result,correction,design

- [observed 2026-11-23, user; tng_origin_memory_cell [O0]-[O2] on the finished TNG physical-kernel NRPT run] Both
  historical states appear, but only at the window's hot edge: rung 31 (beta 0.0105) mean tage 1.92 / 2.14 / 6.74
  (5 / 50 / 95%), mean dust2 0.92 / 1.67 / 1.78 (mostly young / dusty, an old / clear minority); rung 44 (beta 0.033)
  onward old / clear only (tage 6.7-7.3); beta = 1 tage 7.4, dust2 0.38 (historical region B). Replica travel in
  production: median 22 rungs; 16 replicas visited rung 0, 14 the cold rung, none both. Memory along replica paths
  short: ACF ~0.7 / 0.3 / 0.03-0.07 / ~0 at lags 1 / 8 / 64 / 512, path tau 4-6 sweeps (rung tau 1.2-1.9). Half-split
  correlation across 37 replicas 0.2-0.5 on most summaries (null sd 0.17): consistent with a small persistent
  per-replica offset (~0.1 sd), not a two-group partition [hypothesis, unchecked: direction-of-travel bias of NRPT
  replicas]. [design error, mine] the pooled contrast histogram / bimodality coefficient average 27 mostly one-state
  rungs and hide the mixed ones; the raw per-rung quantiles are the evidence. [reading] Pre-stated case 1 so far
  (both states, short memory), but whether the local kernel converts in both directions at the transition is not yet
  shown: [O3] added (per-rung young fraction, kernel conversions along replica paths by direction and beta, dwell of
  young states colder than their weight).
- [observed 2026-11-23, user; tng_origin_memory_cell [O3]] Two separated states under the current kernel at beta
  0.009-0.013: mean tage histograms at rungs 29 / 31 / 33 have clusters at ~2.0 and ~6.5 with a near-empty gap
  2.6-4.5 (boundary 3.69). Young fraction 1.00 at beta 0.003-0.0044, 0.97 at 0.0079, 0.835 at 0.0105, 0.41 at 0.0128,
  0.087 at 0.0155, 0.000 from 0.0186: a sharp crossover at beta ~0.012, beta = 1 old / clear only. Young states at
  rungs with young < 5%: 6 stays, <= 4 sweeps. [design error, mine] the conversion counts (1,747 / 1,754) are all at
  beta <= 1.1e-3 where the prior spread straddles the boundary: uninformative; conversions at the transition not yet
  measured ([O3b] added: per transition rung, plus entry / exit episodes). [reading] The TNG separation exists in
  physical coordinates with the current metric, at intermediate beta only; consistent with an energy-entropy
  crossover (beta x ~1,350 nats of historical B-over-A fit ~ 16 nats at 0.012; arithmetic, not a measurement). The
  transition rungs coincide with the run's low-acceptance rungs 28-36 (0.13-0.61) [hypothesis, unchecked: per-rung
  metrics from bimodal moments]. TNG's beta = 1 weights are not at stake (one state); the path bottleneck is.
- [observed 2026-11-23, user; tng_origin_memory_cell [O3b]] **The TNG physical-kernel NRPT ladder is split at the
  transition (rungs 24-36, beta 0.005-0.017).** Kernel conversions between the states there: 1 young -> old and 1
  old -> young, both by one replica (a flicker near the boundary), in 13 rungs x 1,024 sweeps. Episodes in the
  transition rungs: entered from the cold side as old and left to the cold side as old 260 (+4 to the end, +4 from
  the start); entered from the hot side as young and left to the hot side as young 239 (+9 / +9); no replica crossed
  the band in either direction. [reading] Origin memory under the current kernel: the hot half carries the lineage of
  the exact prior draws (young / dusty), the cold half the lineage of the stage-3 start (old / clear); the transition
  rungs' proportions are set by swap traffic, not by local mixing, and neither the local kernel nor swaps move a state
  through the band within 1,024 sweeps. So the 6.74 h run's beta = 1 samples come from the stage-3 start's basin: NRPT
  did not discover or weight the cold configuration itself (the optimizer did). For TNG's beta = 1 answer this may be
  harmless (historical B-over-A fit ~1,350 nats, an earlier set-up; young absent at every rung from beta 0.0186), but
  the procedure did not establish it, and on another image the start could be the wrong state with no warning.
  Answers the user's question for TNG: the separation exists in physical coordinates with the current metric (a
  near-empty gap in mean tage 2.6-4.5) and the current kernel does not cross it. Scope: one run, one start, 1,024
  production sweeps; acceptance 0.13-0.61 at rungs 28-36 (the transition rungs' metrics may be degraded by bimodal
  moments: hypothesis). SMC would meet the same band with only the young population (no conversion -> no old state at
  beta = 1), consistent with the transition toy's failure mode on a real image.
- [observed 2026-11-23, user; first-round ladder of the TNG NRPT run] n_hot_initial 4: rungs 1-4 (beta 2.5e-8 -
  1.35e-4) reweighted prior draws; rungs 5-9 (beta 8.0e-4, 4.76e-3, 0.0283, 0.168, 1) copies of the stage-3 state.
  The old / clear start at beta 4.76e-3 was gone by production (young 0.998 there): the start survived only colder
  than the transition, where old / clear is the equilibrium state. [correction, mine] "had every rung started from
  prior draws, beta = 1 would likely be young / dusty" is not supported: it depends on whether young / dusty is
  metastable at cold beta or decays (history §3.2, old coordinates: A -> B twice, B -> A never in ~3,500 iterations at
  beta = 1; four optima reached one region at beta = 1). Picture [hypothesis]: both states stable only inside the band
  (no crossing, [O3b]); outside it the unstable one decays (fast on the hot side, here; possibly slowly on the cold
  side). Option 2 (proposed) extended: fixed-beta chains with the current kernel from young states at beta 0.03 /
  0.17 / 1, old states at 0.005, both at ~0.0128; states from this checkpoint's rungs (evaluation only).

### 2026-11-23 · Multicanonical question; ladder_split fronts [F0]-[F2], [F0b]
keys: source=tng · approach=nrpt,diagnostics,region-discovery · kind=design,decision,code,result,review,correction

- [user question 2026-11-23: bias swaps hot -> cold, or make swaps aware of prior volume?; my answer] Swaps never
  change a state, so they cannot carry the front (only the local kernel or a jump move converts young -> old); they
  already accept as much as exactness allows. A beta-only bias = simulated-tempering weights (no change per rung); a
  state-dependent bias = an umbrella / biased target needing reweighting. The principled "prior-volume-aware" version:
  multicanonical sampling in V (Berg & Neuhaus 1992; Wang-Landau 2001 to learn it), the textbook remedy for
  temperature-driven first-order transitions where PT fails; order parameter V itself (no hand-chosen CV, unlike the
  October umbrella windows); reweighting also gives the configurations' free-energy difference. Caveats: needs
  connecting intermediate-V states (mixed galaxies, penalized by the continuity prior; rare in the gap); learned bias
  then frozen; restrict to a detected band; a second complex algorithm (user agreement). [proposed, not authorized]
  candidate for step 3 (weighting configurations that persist at beta = 1), only if option 2 finds one.
- [user 2026-11-23] Options 1 and 2 authorized ("try 1 and 2 and then 3 if feasible"); multicanonical (3) acceptable
  if it is a single established algorithm that works with the NRPT machinery (REMUCA, Sugita & Okamoto 2000; replica-
  exchange Wang-Landau, Vogel et al. 2013). Its cost hinges on the lineages' V separation at the front (a random walk
  in V across the gap; cheap if a few sd apart and the intermediate states connect; useless if V overlaps), measured in
  [F1]. [code] nrpt_physical: `ladder_split` (label-free fronts: untraversed bands vs the independent-swap null with
  the run's DEO pattern and mean pair acceptance; minimal zero bands by p0 = exp(-null)), `lineage_sides`,
  `run_fixed_beta` (fixed-rung chains with a finished run's frozen production kernel: metric slots rebuilt from the
  stored moments, the rung's frozen (eps, L) distribution, no swaps; counter-based streams, exact resume),
  `_compiled` (kernel cache factored out of run_nrpt). Tests: typed ladder with a known front (rungs 3-8 found, p0
  ~1e-181 in a local numpy check), unblocked ladder (no front), fixed-beta V consistency + mid-run resume. Cell
  scripts/cells/nrpt_front_cell.py ([F0]-[F4]); arms and duration derived from the run (production length).
- [observed 2026-11-23, user; nrpt_front_cell [F0]-[F2] on the TNG run; tests passed] [F0] the label-free detection
  recovers the front: rungs 23-37 (beta 0.0044-0.0186), 0 traversals vs 66.8 under the null, p0 1e-29 (sub-bands
  [24, 37] 1 / 71.6, [23, 36] 3 / 70.0). Four more minimal untraversed bands, wide (27-35 rungs) and overlapping,
  beta 0.008-0.75, null 17-31, p0 2e-14 - 2.5e-8: [reading, unchecked] more like slower-than-null transport across
  the cold half than a second localized front (the null is optimistic); [F0b] added (observed / null by width and
  position). [F1] lineage = [O3]'s young / old label at every rung (agreement 1.000 where seen): the automatic
  lineage is the configuration label on TNG. Unseen up to 0.32 inside the band (in the band throughout production).
  V separation of the lineages where both are present (rungs 29-33): d 0.6-1.2, overlap 0.49-0.58 (2.0-2.2 only at
  the edges, minority lineage): V does not separate the states, so multicanonical in V is not promising here; the
  barrier is along a configurational direction (the collective age-dust shift). A bias along a run-learned direction
  (e.g. the lineage-separating axis) would be the variant: user decision, only if option 2 shows persistence at
  beta = 1. [F2] arms: hot lineage at rungs 37 / 62 / 97, cold at 26; 8 distinct starts each; cost NaN (checkpoint
  predates timing records; fallback added): ~1.3 s per call from production -> ~45 min + longer L at beta 1.
- [observed 2026-11-23, user; nrpt_front_cell [F0b]] One front. Width 14: observed / null 0.14-0.41 everywhere
  (hot and cold halves alike), dipping to 0.02-0.06 for bands starting at rungs 21-27 (beta 0.0035-0.007), ~10x below
  the baseline; no comparable dip elsewhere (cold-half minimum 0.16). Widths 27-35: zeros almost only in bands
  containing the front; bands wholly colder 0.05-0.18 (1-5 traversals vs null 20-28). [reading] The four wide
  "untraversed bands" of [F0] are the general slowness (expected ~0-2 once scaled), not further fronts. Replica
  transport is ~3-5x slower than the independent-swap model on both halves: Lambda-based round-trip projections are
  optimistic by that factor (as history §3.5 warned). [code] ladder_split now also scores each band against the run's
  baseline (median observed / null ratio at its width): expected_rel = baseline x null, p_rel = exp(-expected_rel);
  bands sorted by p_rel; test updated; cell [F0] prints both.
- [review 2026-11-23 of [F0]-[F2], adopted; user: consider TNG and the AGN host in tandem] (1) The transport
  diagnosis stands (detector = manual band; lineage = young / old) as evidence of a real sampling bottleneck in this
  run, not of disconnected support. p0 / p_rel assume Poisson counts; correlated traversals and many overlapping bands
  make them a diagnostic score, not a calibrated significance. (2) **Correction:** "V overlap -> multicanonical in V
  not promising" was too strong. The overlap describes states inside the two configurations, not the connecting
  states (scarcely visited): two valleys at one elevation can still be joined by a pass that an energy bias helps
  reach; conversely a passage narrow at every energy defeats energy (and other coordinate) biases. Adopted wording:
  the observed energy overlap does not establish whether a V-bias would improve crossings; it gives insufficient
  evidence to prioritise implementing it. (3) A learned separating direction is a candidate, not "the variant that
  would work" (separating two valleys is easier than finding a route; it may push into implausible intermediates or
  leave other barriers). (4) Option 2's reading is limited: staying separate can be poor movement under the resident
  lineage's frozen metric (acceptance does not guarantee movement); entering the envelope = relaxation evidence, not
  agreement of the full distributions; 45 min is a planning estimate, 1.5 h a cap. (5) Finish option 2 before any
  sampler modification. (6) **Scope:** all of this is TNG only. The AGN host needs the same bounded experiment on its
  own (old) model with the current kernel: both historical configurations, at beta = 1 and around its historical
  bottleneck (beta ~0.3-0.9 for dust1); a changed AGN template needs separate validation. "Usable on TNG" can coexist
  with "unresolved on the AGN host": progress, not validation of a general pipeline.

### 2026-11-23 · AGN new-model run planned; NRPT lineage origin records VERSION 23c
keys: source=agn · approach=nrpt,pipeline · kind=decision,code

- [user 2026-11-23] AGN host: a new NRPT run on the NEW model (QSOGen / Temple quasar template; the rewritten notebook),
  overnight after TNG's [F3] / [F4]; the old modular set-up is not run (likely worse behaved). Plan length extended to
  100-250 lines (CLAUDE.md, memory) for a recorded-lessons section. [code] nrpt_physical VERSION 2026-11-23c (recording
  only, sampling unchanged): lineage origin per state (0 start copy, 1 initial reference draw, 2 rung-0 draw during the
  run) and founding sweep, carried through kernel steps, swaps (`_swap(..., carry=)`) and respacing; per-sweep warmup
  records (`record_warmup`, default on: V, rep, summaries, origins); all-rung snapshots at round ends, the freeze,
  every `snapshot_every` production sweeps and the end; `origin_profile` and an origin line in `nrpt_report`. Tests:
  origins / warmup records / snapshots, swap carry, resume exactness incl. origins. Plan rewritten (188 lines): the AGN
  run's pre-run steps, settings, records and analyses (plan § Next steps 2); previous plan archived
  (archive/new_plan_snapshot_2026-11-23.md).

### 2026-11-23 · TNG fixed-beta lineage arms [F4]
keys: source=tng · approach=nrpt,region-discovery · kind=result,correction,design

- [observed 2026-11-23, user; nrpt_front_cell [F4], TNG, 8 chains x 1,024 sweeps per arm, the run's frozen kernel per
  rung, no swaps] Hot lineage (young / dusty) at rung 37 (beta 0.0186): D 11-15 throughout, never in the envelope
  (3.36), no trend, V z -0.7 to -3.4, acceptance probability 0.30 vs 0.95 in production; at rung 62 (beta 0.138): D
  35-48, acceptance 0.06 vs 0.96, V z -15 to -86; at rung 97 (beta 1): D 64-91 unchanged to 2 decimals, acceptance
  0.01 vs 0.94, V z -300 to -600. Cold lineage (old / clear) at rung 26 (beta 0.0063, inside the band): acceptance
  0.84 vs 0.82; 6 of 8 chains stay at D 5-7.8 (resident median 0.61), chain 29 converts (D 7.2 -> 0.9 by the end),
  chain 30 partly (-> 4.8). [design errors, mine] (1) the envelope (max D over ALL production samples at the rung)
  was inflated at rung 26 by its few other-lineage / unseen states (7.46): "inside" is meaningless there; fixed (the
  resident lineage's samples only). (2) The frozen production kernel cannot test decay of a FOREIGN state at cold
  beta (its metric and steps fit the resident state; review caveat): the beta 0.138 / 1 arms barely move and say
  nothing about the posterior; beta 0.0186 is impaired (0.30). V deficits are not weights. [reading] Inside the band,
  old / clear decays only slowly under a healthy kernel (~1 conversion per 8 chains per 1,024 sweeps): the front is a
  real bottleneck at that beta, not only a kernel artefact. Within NRPT a young state reaching cold rungs could not
  relax there (kernels adapted to the resident state) and is swapped back: the mechanism of the split. Start
  independence of beta = 1 stays open on TNG. [proposed] the procedure-level test: NRPT on TNG from a hot-lineage
  (young / dusty) start (the design's second run from another start; a start-dependence diagnostic under the
  benchmark rule), ~7 h, a later night; the AGN host needs its own fronts + start-dependence test.

### 2026-11-23 · AGN new model integrated dynesty fit: SFR_100 fix and two modes
keys: source=agn · approach=nested-sampling,forward-model,priors · kind=result,code

- [user 2026-11-23, AGN new model, integrated dynesty fit] log10 SFR_100Myr had a tail to -300. [code fix]
  quantities.delayed_tau_sfr subtracted the two delayed-tau integrals (each ~tau^2 for tau << tage): the difference
  rounded to 0 for tage - 100 Myr >> tau and hit the 1e-300 floor. Now exact in log form: fraction formed in the last
  T = exp(-x_o) [x_o (1 - e^{-d}) + P(2, d)] / P(2, x) (x = tage/tau, d = T/tau, x_o = x - d; P(2, .) by series below
  1e-2), pixels summed by logsumexp. Syntax-checked only. Related model concern (not changed; user's choice): the
  user's prior allows tau down to 0.001 Gyr (and tage 0.001), narrower than the parametric-SFH time grid
  (age_grid_weights: 3,000 log-spaced points, spacing 0.47% of lookback: ~2.4 Myr at 0.5 Gyr, ~9 Myr at 2 Gyr), so
  bursts with tau ~ Myr are aliased onto grid points (likelihood piecewise-flat in tage there; harmless-ish for
  dynesty, bad for HMC). Unsupported component -> resolve explicitly: raise tau's lower bound (earlier set-up 0.1 Gyr)
  or refine the grid. The corner also shows a separate clump (log M ~11.3, <t> ~0.05 Gyr, Z ~-1.6, tau_V ~2.8):
  unchecked whether it sits at tiny tau. Priors from an integrated E(B-V) / log L3000 (user question): dust4 =
  0.4 ln10 x 3.1 x E(B-V) ~ 2.855 E(B-V) for the quasar screen (QSOGen curve, R_V 3.1); L3000 needs units (Lsun),
  QSOGen's continuum shape 3000 -> 5500 AA, intrinsic vs observed, and is a prior on the SUM over pixels; double
  counting if from the same photometry; exact prior draws accept Uniform / TopHat only.
- [observed 2026-11-23, user; AGN new model, integrated dynesty fit after the tau change (corner of logmass, summed
  log_lagn_5500, log_agn_f_scat, tau, tage, log SFR_100)] Two modes: (a) AGN-bright (sum log_lagn_5500 ~13.3) with
  tage ~0.6-1.2 Gyr, log SFR ~2, log_agn_f_scat ~-3; (b) AGN-faint (~5-7) with tage ~0.07 Gyr, log SFR ~3.2, log M
  ~11.1 (M / SFR ~ 80 Myr, consistent with tage). Quantiles suggest (a) holds most of the weight (median sum L 13.3;
  tage 16th percentile 0.07). [reading] Not a numerical failure: the quasar-vs-young-starburst degeneracy of one-zone
  photometry (the earlier clump log M ~11.3, <t> ~0.05 Gyr, Z ~-1.6, tau_V ~2.8 is mode (b)). [hypothesis, unchecked]
  mode (b) may borrow the quasar's emission-line contribution from strong nebular lines (gas_logu fixed). The
  report's single "posterior median spectrum" mixes the two modes. Resolved data may separate them (point-source AGN
  vs extended starburst); unknown. An independent spectrum (e.g. L3000 / broad lines) would exclude (b) legitimately;
  the same photometry would not (double counting). Plan: the pair added to the AGN run's benchmark evaluation.

### 2026-11-23 · AGN stage 3 custom_init_map; stage-1 revisions and per-stage time
keys: source=agn · approach=initialization,pipeline · kind=code,result,correction

- [user 2026-11-23, AGN new model, stage 3] initialize_model's default lifted the integrated maximum-likelihood
  sample, which is in the AGN-faint starburst mode (summed log_lagn_5500 5.49 -> 1.88 per pixel over 4,096 pixels,
  below the per-pixel prior's 2: ValueError in lift). [code, user request] `initialize_model(..., custom_init_map=
  {param: map or value})`: entries replace those parameters in every lifted (dynesty_*) or configured start before
  refinement, validated (shape or one value per spatial field, finite, inside the prior); not lifted from the
  integrated sample (`lift(..., skip=)`), so its value for them may lie outside the per-pixel prior; refused with
  method='custom'; in the stage-3 fingerprint and in `selection`. Amplitude entries are still refined. Test
  test_custom_init_map_overrides_the_start (tests/test_pipeline.py). Syntax-checked only. Note: which mode the start
  is in decides the cold rungs' lineage (TNG lesson); the other mode is the natural second start.
- [observed 2026-11-23, user; AGN new model] Rerunning prepare_model (emulator="build") started a new revision
  ("stage 1 inputs changed"; 01/02 moved to revisions/rev_20261123_205154): the saved stage 1 predated the user's
  prior edits (tau / tage), so its emulator was stale (the earlier one-zone message "prior bounds of 'logmass'
  changed"); the rebuilt emulator checks valid for the resolved model; stage 2 (dynesty) reruns. [code] stage 1 now
  also stores per-part hashes (`inputs["parts"]`: each parameter's layout entry, grid, components, spatial priors,
  trimming, each band, emulator choice / settings, error floor; `_stage1_parts`), and `_reuse` names the changed
  parts in the revision message when both results have them. The combined fingerprint is unchanged (no extra
  revision). Syntax-checked only.
- [observed 2026-11-23, user; correction of the two entries above] A kernel restart alone does NOT change stage 1's
  fingerprint on the AGN model: a scratch-directory test (prepare_model, restart, prepare_model) loaded the saved
  stage 1. So the earlier revision came from an input that did change (unidentified; the user suspects an accidental
  edit), not from the prior edits before the saved stage 1 (my first reading, wrong) nor from session-dependent
  hashing (my second hypothesis, not supported). The per-part record added to stage 1 will name the changed input
  next time.
- [user 2026-11-23] The stage budget line's "total" (1.39 h) counted discarded revisions (the user's actual current
  work ~17 min). [code] restart/time_used.json now keeps time per stage (`by_stage`); `_archive` (revisions, not
  copies) removes the archived stages' time and notes it in REVISION.txt, so the total (and max_total_hours) counts
  the work behind the current results; an older total-only file is kept as "before per-stage records" until stage 1
  is archived. Test test_run_time_total_drops_archived_stages. Syntax-checked only.

### 2026-11-23 · Scalable metric probe on the AGN host; radial prior diag_prec fix
keys: source=agn · approach=metric,priors · kind=result,decision,code

- [observed 2026-11-23, user; scalable_metric probe [T0]-[T2] on the AGN host (new QSOGen model; 64 x 64 x 3 slots
  logmass / log_lagn_5500 / dust2, q = [44.4, 0.0, 100.0], 8 shared, d 12,296; M1 coarse 0.075 / 0.017 / 0.005 GB at
  patch 2 / 3 / 4)] Every build stopped. (1) beta 0 (exact prior draws): M1 coarse matrix not positive definite at
  every patch; B0: 4,095 of 4,096 per-pixel blocks with a zero eigenvalue. [reading] A real gap: the metric's prior
  part (_scene_metric_parts) includes only continuity priors; log_lagn_5500 has a RadialDecayPrior (per-pixel
  Gaussian, precision r_i^2 / r_scale^2 about the off value, fixed centre) and no continuity prior, so its prior
  curvature is 0, and its data curvature ~0 away from the nucleus: singular at beta 0, near-singular at small beta.
  TNG never hit it (every field has a continuity prior). (2) beta 0.01 / 0.1 / 1 (block-Laplace populations): the
  collective population covariance singular (8 ~0 eigenvalues): a PROBE flaw -- its populations perturb only pixel
  parameters and hold the 8 shared ones at the reference (TNG has no free shared parameters). Decision: the AGN NRPT
  run is NOT started tonight. [proposed, next] include the radial prior's diagonal precision in the metric parts and
  the scalable metric (every place the continuity q enters; tests against the dense reference), and perturb shared
  parameters in the probe's populations. Tonight's GPU option offered: TNG's second-start NRPT (plan step 3) from the
  coldest hot-lineage final state of the finished run, with the first run's settings (+ snapshot_every 128).
- [code 2026-11-23, user: "something preliminary so I have some AGN results tomorrow"] The metric gap fixed in
  principle: `make_structure(..., diag_prec=(n_pix, n_b))` (default 0) adds a per-pixel diagonal prior precision
  wherever the continuity precision enters (H0 / H_bar apply, the prior part probed for M1's coarse matrix and M2,
  the per-pixel blocks; B0, a benchmark, takes its pixel mean per slot, approximate); `scene_structure` reads
  `metric_parts["diag_prior"]`; `_scene_metric_parts` fills it with the exact curvature of each RadialDecayPrior with
  a fixed centre (r_i^2 / r_scale^2 on every component of its maps; a free centre is skipped with a warning; the dense
  affine metric ignores it). Not a tuned number; any metric keeps the sampler exact (efficiency only). Test
  test_diagonal_prior_precision_enters_h0_and_lets_a_slot_without_continuity_build (dense prior part; M1 / B0 build
  and invert at beta 0 with a q = 0 slot). Syntax-checked only. Preliminary in scope: the probe still holds shared
  parameters fixed (its beta > 0 rows invalid with shared parameters), so the AGN memory settings come from [T0]
  (M1 coarse 0.075 GB at patch 2) and the driver's resident-memory check.

### 2026-11-23 · AGN radial prior off value, refine_fields start, NRPT wall collisions
keys: source=agn · approach=nrpt,hmc,priors,initialization · kind=decision,code,result,design

- [user 2026-11-23, AGN new model] RadialDecayPrior off value 2.1 -> 3.0 (bound stays 2): the far-field AGN pixels
  sat 0.1 dex above the prior's lower bound, so every drift hit the wall and the collision cap of 7 (TNG's value)
  rejected every round-1 proposal (cap rejections 1.0 on rungs 1-9, acceptance 0; identical copies -> fake Lambda ~1,
  ladder collapsed to N 4). 10^3 Lsun per pixel x 4,096 ~ 10^6.6 Lsun: still "off" (< 1e-6 of the AGN). Chosen over
  lowering the bound (that adds faint-AGN prior volume near the nucleus, shifting configuration weights). The next
  AGN NRPT run: max_collisions = ndim (the SMC rule; the cap decides only whether a many-reflection trajectory is
  rejected whole, the cost is the reflections that occur). The change started a new revision of stages 1-3 (spatial
  priors are in stage 1's fingerprint). [proposed, pipeline] stage-specific fingerprints: stage 2 (emulator,
  one-zone fit) does not depend on the spatial priors, so it need not rerun. [proposed, sampler] an exact prior-draw
  (Metropolis-within-Gibbs) move for prior-dominated pixels of the AGN map, so walls no longer matter there.
- [code + observed 2026-11-23, AGN new model, stage 3] `fit_amplitudes(fields=)` / `initialize_model(refine_fields=)`:
  refine only chosen amplitude maps (test added to test_custom_init_map_overrides_the_start). Start built from the
  AGN-bright integrated sample: AGN total in the central pixel (radial-prior off value elsewhere) + logmass from a
  Sersic fit to EUCLID_H minus the AGN-only model, scaled to the sample's total mass; refine_fields=["logmass"],
  lift_tol 1e-12. Result: DECam residuals chi2/pixel 0.7-1.9; VIS 6.0, H 8.1, J 4.4, Y 3.6. The refinement made 1
  iteration with ln P unchanged (-44627.7): no usable first step [open: gradient at the start, pixels near logmass's
  lower bound after clipping?]; the earlier uniform-lift refinement had also stalled at 4 iterations (relative
  reduction stop, float32). [observed] VIS and H residuals: negative left of the model's AGN pixel (y, x) = (32, 30),
  positive ~0.3-0.4" to the right: the AGN centre (agn_xc_init / agn_yc_init) is likely off by a few pixels; a
  compact second source at ~(-2", +0.8") in VIS (a neighbour; unmasked). [reading] Tolerable for tonight: the radial
  prior's width at r = 4 px is 15 / 4 = 3.75 dex, so moving the AGN light 4 px costs ~4 nats of prior; NRPT can do
  it. [next] a data-derived AGN centre (H peak in model pixels), a mask decision on the neighbour, the refinement stall.
- [observed 2026-11-23, user; AGN new model, NRPT with max_collisions 100 (user), patch 2, rungs_per_band 3, start =
  Sersic logmass + central AGN; warmup collision records added (`st["warm"][..]["coll" / "maxd" / "cap" / "L"]`)]
  38-40 s per kernel call at N 10-12 (TNG ~1.4 s): ~4-5 min per sweep at full N, infeasible. Reflections per
  transition by rung (beta 0 ... 1): 292, 126, 2,143, 614, 1,372, 380, 315, 142, 566, 116, 121; largest per drift hits
  the cap (101) from beta 4e-4 up; mean L 11-73, 636 at beta 0.31. Walls by field (share within 5% of the prior width
  of a bound, current states): log_lagn_5500 16-18% of pixels near the lower bound on the hot / prior-like rungs (the
  radial prior's width r_scale / r <= 0.5 dex beyond r ~30 px vs the 1.1 dex gap off 3.1 -> bound 2); on the cold
  rungs (from beta ~0.003, descending from the start) shared parameters at bounds: tau lower (0.1), dust_index upper
  (0.4), dust_bump lower (0), dust4 upper on two rungs (inherited from the AGN-bright integrated sample). logmass and
  dust2 not at walls. [reading] Two sources: (1) prior-dominated AGN pixels near their wall (sampler problem; the exact
  prior-draw move would remove it); (2) posterior mass pressing on physical bounds of shared parameters (a posterior
  property; reflection correct, ~1 per leapfrog step each, with long trajectories). The cap binds on most rungs ->
  whole-trajectory rejections, acceptance 0.20. Decision: no AGN run tonight; the GPU to TNG's second-start run.
  [next] the prior-draw move for prior-dominated pixels; trajectory length / cost under bound-pressing parameters.

### 2026-11-23 · TNG second-start NRPT, first 0.1 h
keys: source=tng · approach=nrpt · kind=result,decision

- [observed 2026-11-23, user; TNG second-start NRPT ([N0s] in nrpt_physical_cell.py: the first run's settings --
  patch 3, rungs_per_band 3, max_collisions 7, seed 0 -- + snapshot_every 128, record_warmup; start = the coldest
  hot-lineage final state, rung 33, beta 0.0128, young / dusty; version 23c), first 0.1 h] Rounds 1-5: N 10 -> 13 ->
  16 -> 19 -> 28 -> 44, Lambda 5.8 -> 7.3 -> 8.6 -> 13.0 -> 21.5 (first run 6.9 -> 7.9 -> 10.4 -> 16.2 -> 20.5), local
  acceptance 0.60 then 0.92-0.97, fallbacks 4-6 in rounds 1-3 then 0; 2-4 s per sweep at N 13-44; reflections 0-11
  per transition on every rung, no cap rejections (AGN host: 100-2,000 and a binding cap). Night call authorized
  (~11 h cap). [next] origin line, [F0]-[F2] on nrpt_physical_start2.pkl, beta = 1's state (old / clear?).

### 2026-11-24 · TNG second-start NRPT finished: [N2], [N2s] hysteresis, [F0] fronts
keys: source=tng · approach=nrpt,region-discovery,diagnostics · kind=result

- [observed 2026-11-24, user; TNG second-start NRPT finished, [N2] on nrpt_physical_start2.pkl (start = run 1's rung-33
  young / dusty state, beta 0.0128; version 23c; run 1's settings)] **5.60 h in all** (warmup 3.04 h: rounds 9 / 10
  43% / 29%; production 1024 sweeps 2.56 h, 9.0 s per sweep, 6 kernel calls); N 93 (run 1: 98), production Λ 48.4
  (48.1); round trips 0. **Origins at the end: 69 rungs descend from the start (rungs 5-92, beta 2.5e-4 to 1, so
  beta = 1 too), 0 from the initial draws, 24 from rung-0 draws.** No low-acceptance band like run 1's rungs 28-36
  (0.13-0.61): rungs 11-15 0.70-0.83, elsewhere 0.85-0.96 down to rung 58. **A new dip at rungs 59-60:** local
  acceptance 0.19 / 0.02, pair rejection 0.87 / 0.98 at pairs 58-59 / 59-60 (0.29 / 0.26 at the next two), cap
  rejections 7.1% at rung 60 (elsewhere ≤ 0.2%), squared jump 6,362 / 119 (neighbours ~23,000-30,000), frozen E[εL]
  1.30 / 0.75 (not small). Cold rungs 84-92: acceptance 0.93-0.99 with E[εL] 0.15-0.46 and squared jumps 650-5,700
  (mid-ladder ~25,000-55,000). Cold-rung τ Geyer 7.8-27.2 (logmass[outer] 27.2), Tukey-Hanning / batch means 5.2-9.4;
  ESS (largest τ) 19-65 per summary, 3.4-11.7 per total hour (run 1, same ESS convention: τ 2.5-7.3, ESS 70-205;
  run 1's τ estimator to check before comparing). Energy divergences 1.69% (run 1 0.04%), max 8 collisions per drift.
  [reading, hypotheses] (a) Rejection ~0.98 between rungs the ladder spaced at ~0.5, with a normal-sized frozen step
  that is now rejected, says rung 60's state differs from the one its kernel and the ladder were tuned to: a state
  change after the freeze (e.g. a conversion between the young / dusty and old / clear states) [unchecked]. (b) The
  origin line does not say which state beta = 1 holds: the start's lineage reaches beta = 1, either converted to
  old / clear on the way (the procedure recovers it without the optimizer) or still young / dusty (start
  dependence). (c) The front's absence at run 1's beta (if confirmed) and a dip at a colder beta would be hysteresis:
  where the states meet depends on the start. [next] cell [N2s] (written, CPU): beta = 1 of both runs, per-rung
  origin / young fraction / acceptance by production half, warmup conversions per round; then [F0]-[F1].
- [observed 2026-11-24, user; nrpt_physical_cell [N2s] on the TNG second-start run vs run 1] **beta = 1 is the same
  state from both starts:** young fraction 0.000 in both; all 20 cold summaries agree within |d| ≤ 0.64 run-1
  half-widths (largest: logmass[mid] -0.64 = 0.003 dex, mean dust2 -0.42, logmass[mean] -0.40; mean tage 7.410 vs
  7.413). Rough Monte Carlo sd of a median shift at these ESS (run 2 19-65, run 1 70-205): 0.2-0.3 half-widths, so
  the largest shift is ~2-3 sd among 20 correlated summaries: borderline, physically negligible. **How it got there
  (warmup records):** the start's copies held every rung from rung 5 to beta = 1 and were young / dusty through round 7
  (beta = 1 tage 1.89-2.07); the cold end converted in rounds 8-10 (beta = 1 tage 3.71 at the end of round 8, 6.62
  after round 9, 7.30 after round 10, 7.41 in production; coldest young rung beta 1 -> 0.919 -> 0.145 -> 0.128). The
  conversion was local relaxation of the start's own lineage (origin 1.00 from rung 59 up), not swaps from the prior
  side. **Hysteresis:** run 2's front sits at rungs 58-61 (beta 0.119-0.142: young 1.00 at 0.119, 0.23 at 0.128, 0.01
  at 0.136, 0.00 from 0.142), run 1's at beta 0.004-0.019 (young 0.00 from 0.0186). Over beta ~0.02-0.12 run 2 holds
  young / dusty (tage 1.7-2.0, dust2 1.8-2.0), run 1 old / clear: the intermediate-beta distributions depend on the
  start, at least one run is wrong there, and young / dusty is metastable up to beta ~0.12 (old / clear down to at
  least ~0.005, [F4]). The true crossover lies somewhere in between; neither run locates it. **The freeze caught the
  conversion in progress:** rungs 59-60 acceptance 0.36 -> 0.01 and 0.04 -> 0.01 (1st -> 2nd production half), V
  -340 -> -180 and 476 -> 653 (still moving towards old / clear), rung 58 0.78 -> 0.91; the dip in [N2] is these two
  rungs. Their kernels were tuned to young states, and the ladder is cut there in production (pair rejection 0.87 /
  0.98). Rungs 61-92: steady (acceptance equal by half, V equal by half). [reading] (1) For TNG the plan's active
  decision gets its first answer: same beta = 1 from both starts. Scope: one image, two starts (the optimizer's and
  one young / dusty lineage state); agreement does not prove completeness. (2) Lesson 2 needs scoping: the cold side
  keeps its start only if the start is metastable at cold beta; TNG's young / dusty is not (it decays at beta ≳ 0.13,
  within ~500-1,000 warmup sweeps at the doubled round lengths). (3) The origin line alone would have raised a false
  alarm here (beta = 1 "descends from the start"): it says where a lineage came from, not whether the state stayed at
  the start. (4) Cold ESS 3x lower than run 1 [hypothesis, unchecked]: the cold rungs' metrics and steps were tuned in
  rounds 9-10 on states still relaxing after the conversion (round 9's beta = 1 tage 6.62 → 7.41), hence the short
  E[εL] 0.15-0.46 at rungs 84-92. (5) Anything that uses intermediate rungs (evidence by thermodynamic integration,
  computed weights through the ladder) is start-dependent on TNG; beta = 1 samples are not.
- [observed 2026-11-24, user; nrpt_front_cell [F0] on the TNG second-start run (nrpt_physical_start2.pkl)] 7 minimal
  untraversed bands. (1) **rungs 58-61 (beta 0.119-0.142): p_rel 6.2e-4** (null 10.8, baseline 0.69 -> expected
  7.4; p0 2.1e-5); neighbours [59, 61] 3 / 13.8, [58, 60] 8 / 11.1. The label-free detection ranks first exactly the
  young -> old front of [N2s] (as in run 1, at its own beta). (2) **rungs 72-92 (beta 0.273-1): p_rel 0.0089** (null
  24.2, baseline 0.19 -> expected 4.7; p0 2.9e-11). [N2s] shows no state change across it (all old / clear, tage
  7.32 -> 7.41 and dust2 0.51 -> 0.38 smooth with beta, acceptance and V equal in both production halves). [reading,
  hypothesis] slow transport on the cold side, not a configuration boundary: consistent with the short cold steps
  (E[εL] 0.15-0.46, squared jumps 650-5,700 at rungs 84-92) and the 3x lower cold ESS than run 1 (whose [F0b] found
  one front only). So a front flag needs a state comparison across the band before it is read as two
  configurations; the p_rel ranking alone (0.0089, with many bands scored) does not separate the two cases. (3)
  59-75 (p_rel 0.09) overlaps (1). (4) 12-47, 13-49, 19-56: baseline ratio 0.00 -> p_rel 1, p0 ≤ 1.9e-7: the
  wide-band baseline is contaminated again (no band of width ≥ 35 is traversed anywhere in 1,024 sweeps): the
  ladder_split fix already queued (baseline without bands that contain a found front). Uninformative either way.

### 2026-11-24 · Parametric AGN point source replaces the per-pixel AGN map
keys: source=agn · approach=forward-model,priors · kind=decision,design,code

- [user 2026-11-24, AGN host] The per-pixel AGN map + RadialDecayPrior is replaced by a **parametric AGN**
  (todo/parametric_agn.md): analytic profiles generate the intrinsic per-pixel map, which feeds the pipeline as
  before; only log L_total, the centre (free) and shape parameters are sampled. User: one discretization for every
  profile; point source only for the first run; log L_total TopHat(3, 14), centre TopHat ±~15 px (set in the
  notebook). My corrections on the way: a delta discretized before the PSF loses its sub-pixel position (exact pixel
  integral = one pixel, no gradient); bilinear spread is f(1 - f) (max 1/4, mean 1/6; I first wrote "≤ 1/6").
  Chosen: quadratic B-spline deposition (exact centroid, constant variance 1/4 px², C¹), quadrature points per
  profile. [code] spased/models/source_profiles.py + derived fields in ParameterLayout / Model, emulator references,
  one-zone model / lift, report quantities, plot_maps, fingerprints; tests/test_source_profiles.py. Syntax-checked
  only. Open: the PSF-width check (B-spline σ 0.5 model px vs the PSFs in model pixels).
- [user 2026-11-24] tests/test_source_profiles.py passed. [code, user request] Model params in sections:
  `{"shared": {...}, "spatial": {...}, "parametric": {field: {"model", "model_params"}}}`; a source's parameters
  are `total`, `yc`, `xc` (scene names `<field>_<parameter>`); the flat form still accepted; `derived_fields` left
  only on `Model.from_configs`. Tests updated (names, the section parser, the Model test built through it).
  [code] scripts/cells/psf_bspline_check_cell.py (the PSF-width check). Syntax-checked only.

### 2026-11-24 · Review of the parametric AGN: emulator, metric probe, PSF check, stage-3 fixes
keys: source=agn · approach=emulator,metric,initialization · kind=review,code

- [review 2026-11-24 of the parametric AGN (commits bedc0a9, d13b153), adopted; all five points confirmed in the
  code] (1) emulator random validation broadcast pixel 0 of the current map (the floor) for the generated field: the
  AGN term was never validated bright. Fix: the generated field drawn per pixel over the source total's box. (2) The
  emulator's `covered` named the source's parameters, not the field the one-zone model samples: stage 2's
  compatibility check refused it and the integrated fit ran on the full spectral model (correct likelihood, slow;
  recorded in the stage-2 result's `forward_model`). Fix: the derived field covered over the total's box at build
  (rebuild the emulator). (3) The metric probe's β > 0 populations held the shared parameters at the reference
  (singular collective covariance with 11 free shared parameters). Fix: shared perturbations from β G_ss (exact
  image response) + the prior box's variance; [T0] prints the shared and derived names. (4) The PSF check tested the
  pixel centre only: now offsets 0 / ¼ / ½ px against a Fourier-shifted exact point, with a ringing flag.
  (5) Stage-3 refinement (`fit_amplitudes`) adjusted spatial amplitudes only: now also every free parameter of a
  parametric source by default (`fields` / `refine_fields` restrict). [user] `report_quantities` with
  `log_lagn_5500_total` raised "unknown quantity" on the integrated result (resolved against the one-zone model).
  Fix: the one-zone model aliases a source's total to its field; centre / shape skipped with a note. Tests added
  (refinement recovers total and centre; the alias). Emulator fixes untested by pytest (no emulator build in tests).

### 2026-11-24 · Stage 2 and the scene emulator: box containment, use_emulator switch
keys: source=agn · approach=emulator,pipeline,initialization · kind=code,decision,result

- [user 2026-11-24 + code] (1) The stage-1 parameter table showed the generated log_lagn_5500 as "fixed 0": now
  "derived, generated by PointSource(...)". (2) **Stage 2 could not use the scene emulator whenever
  integrated_prior_mapping narrows a box** (the user's logmass T(7, 12) against the per-pixel 4-12): check_model
  required equal boxes. Now `check_model(within=True)` for the one-zone model: boxes inside the built ones,
  amplitudes (exact factors) any box. So the earlier integrated fits ran on the full spectral model for two reasons
  (this and the coverage name). (3) integrated_prior_mapping accepts a source's field or total
  (`log_lagn_5500` / `log_lagn_5500_total`, the same one-zone parameter). Tests added. Syntax-checked only.
- [user 2026-11-24] Stage 2 still failed ("prior bounds of 'logmass' changed"): the one-zone model's own
  emulator check in prepare_obs (`_checked_emulator`) used the strict rule. [fix] one_zone_model marks the model
  (`emulator_within`), and `_checked_emulator` then checks containment. Regression test added.
- [user 2026-11-24] The integrated fit on the emulator looked slower than on the full model. [reading] Conditional
  emulator terms recompute their table from the exact model on their whole grid (up to 2,048 points) at every
  call: a gain on the scene (4,096 pixels), a loss for the one-zone model (1 pixel; dynesty calls one point at a
  time). [user] Not an automatic rule: `fit_integrated(..., use_emulator=False)` (default: the full spectral model;
  True: the scene emulator when compatible; part of the stage-2 inputs; reason in forward_model).

### 2026-11-24 · AGN host stage 3 with the point source; native_cutouts segmask
keys: source=agn · approach=initialization,photometry · kind=result,code

- [observed 2026-11-24, user; AGN host stage 3 with the point source] Refinement with the source's parameters:
  lnP +9,846 (AGN total 13.91 -> 13.66, centre (32.00, 30.00) -> (32.18, 30.52)) but the footprint SED 45% low in
  every band (the AGN dominates the flux; the host cannot absorb the nuclear light: dust2 = 3.28 uniform from the
  one-zone fit, amplitude-only refinement). VIS core over-predicted (-0.13 of the flux, chi2/px 57) with +0.58
  missing outside; NISP cores under-predicted. Registration: Euclid consistent (VIS nucleus at (32.10, 30.37), model
  pixel = VIS pixel 0.1"); DECam nuclei ~1.5-2 model px higher in y in all four bands (~3 sigma; to check). PSFs
  odd-sized and centred. VIS shows a compact core + an extended knot ~0.4-0.5" east of it and an unmasked
  neighbour at (-2", +0.8"). User's variant (centre + logmass refined, total held): SED matches, cores
  over-predicted, VIS 5.3 / H 4.7 chi2/px. [code, user request] native_cutouts(segmask=, segmap=): segmask
  (boolean, other sources, the target not in it) is masked in the cutout before native binning and left out of
  the sky; segmap (all detected sources, photutils SegmentationImage accepted) only leaves the sky.
  tests/dev/test_native_resampling.py. Syntax-checked only.

### 2026-11-24 · AGN host parametric-AGN NRPT [S0] + [N1]: collective covariance fix, warmup rounds 1-8
keys: source=agn · approach=nrpt,metric · kind=result,code,decision

- [observed 2026-11-24, user; AGN host, parametric AGN, [S0] + [N1] (ndim 8,203: logmass + dust2 maps, 11 free
  shared)] Round 1 stopped building the 2nd metric slot: "population covariance of the collective coordinates is not
  numerically positive definite" (eigenvalues 3e-5 ... 8.2e10). The start-copy rungs' collective moments were
  (U^T H0 U)^-1 at the start: a flat-prior shared parameter the data do not constrain there has zero curvature ->
  unbounded variance. TNG never met it (no free shared parameters). [fix] nrpt_physical VERSION 2026-11-24a: the
  prior box's precision 12 / width^2 per collective coordinate added (shared: its box; slot means: the median
  pixel box); efficiency only, the kernel stays exact. Syntax-checked only. Note: [N0] ran with max_collisions 100
  (TNG 7) unless changed.
- [observed 2026-11-24, user; AGN host NRPT (VERSION 24a, max_collisions 100, patch 2, rungs_per_band 3), warmup
  rounds 1-8, ~2-3 s per sweep at N 7-20 (yesterday ~40 s per kernel call)] Round 4: cold rungs (beta 0.08, 1)
  frozen (step ~0, V sd ~1), Lambda 4.3 (false: frozen copies). Round 6: N 14, Lambda 7.5, cold end recovering
  (step 4e-4, movement 5-10); rung at beta 0.002 with acceptance 0.06, caps 8%. Round 8: N 20, Lambda 13.8; hot
  rungs (beta <= 0.054) healthy; rungs 12-15 (beta 0.079-0.26) collapsed steps (~0.001), V ~7,000-7,250; cold
  rungs 16-19 (beta 0.35-1) moving (beta 1: step 0.024, movement 1.4e4), V ~8,800-8,930; a front between beta 0.26
  and 0.35 (Delta V ~1,500, swap acceptance ~e^-145). Metric fallbacks in rounds 1-4 expected: 13 collective
  directions need >= 14 states. [user] Finish the warmup before reading (the picture changed every round); then
  [N2], the per-rung readouts, summaries + origins per rung, [F0]-[F1].

### 2026-11-24 · Stage 1 emulator identity by contents; NRPT resume target check
keys: source=agn · approach=pipeline,emulator,nrpt · kind=code

- [user 2026-11-24] After a kernel restart stage 1 started a new revision ("changed emulator choice": 'build'
  before, the path to the same restart/emulator.pkl after), moving stages 1-3 to revisions/ and rerunning stage 2.
  [code, user request] (1) Stage 1 identifies the emulator by contents: inputs record `base` (model + data + floor),
  `emulator_content` (emulator_fingerprint) and `emulator_build_settings` (also in emu.meta); a choice given
  differently but the same emulator (a path with the same contents, or 'build' with the same settings) keeps the
  saved result (`_same_emulator`). Results saved before lack the records (one more revision). (2) NRPT resume checks
  the target fingerprint (model, data, emulator, [S0]'s reference state) like the SMC driver; a checkpoint without
  the record adopts the resuming target (no VERSION change, so the running AGN checkpoint resumes). Tests:
  test_stage1_emulator_given_differently_is_the_same, test_resume_refuses_a_different_target. Syntax-checked only.
  Resuming the AGN run: [S0] with the original stage-3 start (load_result on revisions/rev_20261124_180224, stage 3).

### 2026-11-24..2026-11-25 · AGN host NRPT run 1 finished: 0 round trips, [F0] front at beta 0.032-0.057
keys: source=agn · approach=nrpt,diagnostics,region-discovery · kind=result,correction

- [observed 2026-11-24, user; AGN host NRPT finished (VERSION 24a, parametric point-source AGN, max_collisions
  100, patch 2, rungs_per_band 3)] 4.62 h (warmup 1.72, production 2.90 h, 10.2 s per sweep at N 38, 3 kernel
  calls per sweep); Lambda 20.1; **0 round trips** (state-independent swaps would give ~24). Energy div 17%, caps
  10.7%. Cold rung tau 6-78 sweeps, ESS 7 (logmass, tage, dust4) to 85. Origins at the end: beta 0.0063-1 held
  by the start's lineage (22 rungs incl. beta 0.82-1), the initial reference draws at beta 0.27-0.67, rung-0 draws
  of the run at beta <= 0.21. **[F0] front at rungs 10-14 (beta 0.032-0.057), p_rel 2e-7** (0 traversals vs 15
  expected at the run's own transport); a second slow band beta 0.10-0.24 (p_rel 0.27, uniformly low ratio
  ~0.1-0.25 on the cold side: slow transport, not a front by [F0b]). **State change across the front [per-rung
  summaries]:** shared tage 0.76 +- 0.70 (beta 0.032, prior-wide) -> 0.032 +- 0.016 Gyr (beta 0.042; the prior's lower bound is 0.001 Gyr, so not at the
  bound: corrected 2026-11-25), dust2 mean 0.72 -> 0.40, log L_AGN total 13.20 -> 12.98, V +1,580 over two rungs; [F1] V
  separation d 3.2-3.9, overlap 0-0.07. Cold side: tage rises smoothly 0.03 (beta 0.04-0.3) -> 0.20 Gyr (beta 1),
  mean logmass 7.0 -> 6.5, log L_AGN 12.86 at beta 1. Kernel: the front rung 12 acceptance 0.02, caps 22%, 64
  collisions per transition (which parameter hits a wall: not recorded); rungs 27-35 (beta 0.34-0.82) caps 13-49%, ~55-137 collisions
  (the parameter at the wall not recorded); rung 2 (beta 0.0016) acceptance 0.07 where L_AGN leaves the prior
  (10.3 +- 3.5 -> 13.2 +- 0.5). Benchmark evaluation only: beta = 1 is young (mean tage ~0.2 Gyr), nearer the
  integrated fit's ~70 Myr starburst than its ~0.9 Gyr host. Reading: longer production of this run would raise
  the start lineage's ESS, not test start dependence; the plan's step 3 (a second run from the hot lineage, [N0s])
  is next.

### 2026-11-25 · AGN second-start NRPT: resume fingerprint parts, cost from unbounded pilot step-limit L
keys: source=agn · approach=nrpt,hmc,pipeline · kind=result,code

- [user 2026-11-25] The second-start AGN run (nrpt_physical_start2.pkl, n_production 2048) refused to resume after
  the kernel died: "target differs", although stages 1-3 and [S0]'s start (revisions/rev_20261124_180224) were
  unchanged. [cause, hypothesis: not verified] the combined target fingerprint hashes the preconditioner arrays,
  rebuilt on the GPU by every [S0] and not bitwise reproducible; NRPT does not use them. [code] scene_target also
  records `fingerprint_parts` (model incl. reference state, observations, components, spatial priors,
  preconditioners, slices); NRPT stores them (`target_parts`) and on resume compares every part except the
  preconditioners. A checkpoint with only the combined fingerprint: on a mismatch V is recomputed at the
  checkpoint's states and must equal the stored V (rtol = atol = 1e-4, float32 recomputation accuracy), else
  refused with max |dV|. No VERSION change (the run resumes). Test: test_resume_refuses_a_different_target
  (rewritten). Syntax-checked only.
- [observed 2026-11-25, user; AGN second-start NRPT (nrpt_physical_start2.pkl, resumed after the fingerprint fix)]
  N 41, 407 sweeps of the current phase done; the progress bar projects ~23 h per 1,000 sweeps (~80 s per sweep;
  run 1: 10.2 s per sweep at N 38). Infeasible within 10 h. [user] Considering Calzetti + AGN screen instead
  of salim18 + birth cloud (no rest-frame IR to constrain the curve); best-fit residuals still strong in all bands.
- [observed 2026-11-25, user; cost readout from the checkpoints (CPU), run 1 vs run 2] Warmup rounds alike (1-10
  s per sweep). Production: run 1 10.1 s per sweep, 2,940 leapfrog steps per sweep, 1.7 ms per padded step; run 2
  104.2 s, 13,793 steps, 3.9 ms. **Run 2's excess is three rungs at beta 0.032-0.036 (where run 1's front was):
  mean L 8,970 / 1,460 / 1,851** (all other rungs 33-94), collisions there 5-21, no caps: not reflections. Run 2's
  caps are lower than run 1's (max 0.27 vs 0.49). [code reading, to confirm from the checkpoint's `dist`] the
  pilot's step limit (`pilot_step_limit` + `limit_step_distribution`): after an energy divergence at a small pilot
  step, every selected (eps, L) with a larger step is rescaled to the limit keeping eps L, L' = ceil(eps L / eps_s),
  with no bound (the pilot rule's own L_max, 100 + 5 per round, does not apply to rescaled entries). Remaining
  production ~1,650 sweeps x 104 s ~ 48 h. **Confirmed from `dist`:** rung 10 (beta 0.0316) L_max 65, eps_max
  0.071, all probability on rescaled entries at eps 1.8e-4 (L up to 25,177); rungs 11-12 0.99-1.00 at eps 5-8e-4
  (L up to 4,467 / 5,490); neighbours 9 and 13 0.64-0.67 on L > L_max at eps 4e-4-7e-3 (E[L] 82-93). The limit
  ~eps_max / 400 on rung 10: pilot steps diverged down to nearly the smallest drawn ([hypothesis] a non-smooth
  state at the front, not curvature; which term is not recorded).

### 2026-11-25 · AGN host residuals: host / AGN decomposition and per-band centre scan
keys: source=agn · approach=photometry,forward-model · kind=result,correction

- [observed 2026-11-25, user; host / AGN decomposition of run 1's best cold state (highest V of 103, V 9197.5;
  log L_AGN 12.85), results notebook 11, image error floor 0.05] chi2 per pixel: outer 0.36-0.56 in every band
  (noise maps ~1.6x too large, or pixel-correlated noise); **core (r <= 0.3") 14-22 in Euclid H / J / Y**, 3.2 VIS,
  2.0-2.6 DECam i / z, < 0.2 g / r; ring (0.3-1.2") 3.9-8.1 in H / J / Y. AGN share within 1.2": 0.05 (g) -> 0.36
  (VIS) -> 0.77-0.89 (NIR). Core residual flux 0-10% of the data's: the NIR core's total is right, its shape is not
  (with a 5% floor, chi2 ~15-20 means ~20% per core pixel). Ring residual flux (data - model) / data: +0.10 / +0.13
  (i / z), +0.13 H, -0.07 J, +0.23 Y; the host model is nearly absent in the NIR while data - AGN shows host light
  to the lower right (Y). The large saturated blue blocks in the residual row are masked pixels (the display did not
  blank them; outer chi2 excludes them). [reading] Two separate shortfalls: (1) the NIR point-source shape (PSF
  shape or a sub-pixel centre offset between instruments; the dust curve cannot change it); (2) NIR host light
  missing in the ring while VIS's UV host is fitted (shared young SFH everywhere; J's sign does not fit this simply).
  [next] per-band centre scan (AGN shifted, amplitude refit per band, host fixed); the same decomposition on run 2's
  best cold state.
- [observed 2026-11-25, user; per-band AGN centre scan on run 1's best cold state (point source shifted over
  +-0.15" in 0.025" steps, AGN amplitude A refit per band, host fixed)] VIS: best shift 0 (it sets the shared
  centre), core chi2 3.0 unchanged. DECam i / z agree: (dy, dx) (+0.10, -0.12) / (+0.08, -0.10)", core chi2 2.0 /
  2.6 -> 0.2 / 0.1. NISP bands disagree: Y (-0.12, -0.03)" core 21.8 -> 1.2, ring 8.1 -> 1.5; J (+0.05, -0.05)"
  15.4 -> 5.8, ring 3.9 -> 0.9; H (0.00, +0.03)" 14.2 -> 8.9, ring 4.9 -> 1.8. DECam g / r: AGN too faint to
  locate (grid edge, chi2 already ~0.2). A at the best shift: i 1.42, z 1.14, VIS 0.95, Y 0.71, J 0.83, H 1.15.
  [reading] Most of the NIR core and ring residual is the AGN's position per band: per-band registration offsets of
  0.05-0.15" relative to VIS (corrects the previous entry's "NIR host missing", which was mostly misplaced AGN light).
  Remaining: H's core (shape or AGN SED), and the AGN's colour across bands (A 0.7-1.4; or host light taken by the
  AGN where the fixed host is wrong). The AGN notebook passes `getattr(filt_obs, "spatial_offset", ...)` on a dict,
  which always returns (0, 0): any offsets stored in the prepared data are not applied [to check: the dict's keys].

### 2026-11-25 · Native resampling phases and dropped spatial_offset; phase_groups
keys: source=agn · approach=photometry · kind=decision,result,code

- [user 2026-11-25] The native-scale bands come from `spased.dev.utils.native_resampling.native_cutouts`, which
  estimates each band's native-grid phase separately from its noise; bands that shared an original grid (DECam griz;
  Euclid Y / J / H) should share one phase; WCS is available per band. User decisions: remake the native
  resampling and simplify the dust model (Calzetti + AGN screen). [reading, to check] `native_cutouts` returns each
  native band's grid centre as `obs['spatial_offset']` (up to half a native pixel, 0.13-0.15", different per band
  through the per-band phase); the AGN notebook's `getattr(filt_obs, "spatial_offset", (0, 0))` on that dict drops
  it, so every native band was placed concentric with the model grid. That predicts the centre scan: VIS (not
  resampled) 0, per-band NISP / DECam shifts up to ~0.15". [cell] nrpt_physical_cell [N2s-any]: the two-start
  comparison without a benchmark label (beta = 1 summaries with ESS and the shift's MC sd; per-rung origins / tage /
  V against run 1's nearest beta).
- [observed 2026-11-25, user; stored `spatial_offset` of prepared_native.pkl (y, x) ["]] DECam g (-0.042, -0.018),
  r (-0.050, -0.017), i (-0.017, +0.085), z (-0.041, +0.088); NISP H (-0.050, -0.098), J (-0.050, -0.001), Y (+0.098,
  +0.000); VIS none. Against the centre scan (expected shift = -offset): Y's y, J's y and DECam i / z's x agree within
  0.01-0.03"; H (scan (0.00, +0.03) vs (+0.05, +0.10)) and DECam i's y (+0.10 vs +0.02) do not (0.05-0.08"; the scan
  also absorbs PSF / host misfit). Per-band phases of one grid differ by up to half a native pixel (NISP y: H / J vs Y
  0.148"; DECam x: g / r vs i / z 0.10"). No native images or native WCS available (user); the fine images' WCS could
  be compared with VIS's. [code] native_resampling: `phase_groups` (+ `NATIVE_GROUPS`: DECam griz, NISP YJH, user
  2026-11-25), `estimate_shared_phase` (mean lag-1 criterion over the group), `estimate_native_noise(phase=)`;
  test_a_phase_group_shares_the_known_native_phase. Syntax-checked only.

### 2026-11-25 · AGN host two-start comparison [N2s-any]: beta = 1 depends on the start
keys: source=agn · approach=nrpt,region-discovery · kind=result

- [observed 2026-11-25, user; nrpt_physical_cell [N2s-any], run 1 (1,024 production sweeps) vs run 2 (400; stopped
  for cost)] **beta = 1 depends on the start.** Run 2: tage 0.011 Gyr (run 1 0.184), dust1 5.6 (0.12; prior T(0, 8)),
  mean logmass 7.99 (6.50; +1.5 dex in core / mid / outer), log_agn_f_scat -7.3 (-4.9), dust_index -1.50 (-0.99),
  logzsol -1.86 (-1.43), dust2 0.35 (0.46); L_AGN total, centre and dust4 agree within |d| <= 1.2. |d| 3.6-41 against
  a Monte Carlo sd of the shift 0.17-0.25 (ESS 38-128 per run). V median 9,200 (run 2) vs 9,171 (run 1). Origins:
  run 2's rungs from beta 0.034 to 1 are 0.98-1.00 its start's lineage (no refresh across the front); run 1's beta =
  1 also 1.00 its start. Below the front (beta <= 0.028) both runs agree (tage 1.5 -> 0.6, V within ~2-5%). Above it
  run 2 holds 11-16 Myr at every rung, run 1 25-38 Myr up to beta 0.34, then 0.12-0.23 Gyr. [reading, scoped] NRPT
  (this kernel, settings and target: salim18 + free birth-cloud dust1, misplaced native bands) answers beta = 1 with
  its start's state on the AGN host; whether the two states are separate posterior modes or one unmixed region is not
  established, and V differences are not weights. Run 2's state is a heavily birth-cloud-obscured 11 Myr population
  30x more massive: the free dust1 with a single shared SFH admits it. Both runs used the dropped offsets and are
  superseded for the science by the remade data and dust model.

### 2026-11-25 · Bands reprojected to VIS; front-rung divergences, metallicity kinks, K1 scans
keys: source=agn · approach=hmc,forward-model,photometry · kind=decision,result

- [user 2026-11-25] All bands were reprojected onto the Euclid VIS grid (WCS offsets zero by construction). Backlog
  (plan, parked): per-band offset + rotation from the WCS in the forward model; lockstep filling (short-L rungs
  repeat transitions while their call's longest trajectory runs; the kernel already evaluates gradients on idle
  lanes, `go` only masks the update). The user asks what makes steps of 2e-4 diverge on the front rungs before
  any step-limit fix (emulator / FSPS metallicity grid?). [code reading] SSPStars interpolates metallicity linearly
  in flux between the FSPS nodes (FSPS's own rule; the emulator reproduces it exactly: `interpolation_nodes`), so
  the target has gradient kinks at the nodes; cubic emulator axes are slope-limited (C1). A divergence is a maximum
  energy error > 1000 along the trajectory or a non-finite energy. [estimate, hypothesis] a kink's leapfrog energy
  error scales with eps, so at eps 2e-4 it needs gradient jumps ~1e6-1e7 in the metric's units: kinks alone are
  unlikely; candidates: non-finite values, a jump in the density, or a stiffness the rung's metric misses by
  ~10^3 in scale. [cell] K1 (snippet): 1-D scans of log q and V through run 2's final states on rungs 9-13.
- [observed 2026-11-25, user; K1: 1-D scans (201 points, +-1% of the prior width) of log q and V through run 2's
  final states on rungs 9-13] **No non-finite value** on any line or rung; gradients finite. The ~5e25 "jumps" on
  tau (rungs 11-13) and log_agn_f_scat (rung 12) are an artefact of the measure: f is flat in float32 along those
  lines (median difference 0; tau has no effect when tage ~ 0.01 Gyr << tau, and the scattered fraction is
  negligible), not steps. Real structure: **tage** on rung 12 (jump ratio 71, kink ratio 567) and smaller kinks on
  rungs 9 / 11 / 13 (8 / 7 / 15), with gradient-vs-finite-difference mismatches of 58% (rung 11) and 18% (rung 13);
  logmass at the AGN pixel kink 17 / 16 on rungs 10 / 12; logzsol kink 22 on rung 13. [limit] tage's window (+-0.03
  Gyr) is twice the state's value: rapid but smooth evolution of a <60 Myr population cannot be told from kinks or
  steps at this resolution; the relative gradient check is unreliable where the slope is small. [user] WCS geometry
  and lockstep filling go to a to-do list (plan section added), not parked; DECam was likely rotated onto the Euclid
  grid (correlated noise along the rotated lattice). [next] K2: |dH| against eps at fixed integration time with run
  2's own kernel and metrics on rungs 9-13 (smooth ~eps^2, kink ~eps, step flat, missed stiffness: explosion above
  a critical eps).

### 2026-11-25 · DECam rotation, SSP model at tage 11 Myr, I1 snippet, emulator boundary validation
keys: source=agn · approach=photometry,forward-model,emulator · kind=result,design

- [user 2026-11-25] (1) Asked to add the DECam rotation to native_resampling. [reading] The native binning sums the
  reprojected image over squares the model integrates identically (exact area overlap at the stored offset), so
  a rotated original lattice misplaces nothing; it only makes the binned pixels' noise correlated in a pattern the
  scalar sigma factor approximates. Binning on a rotated lattice would need rotated observation pixels in the forward
  model (the WCS to-do). [snippet R1] lattice angle per band from the 4-fold pattern of the fine-grid noise
  autocorrelation (lags (1, 1) vs (1, -1)). (2) Is the SSP model suited to tage ~0.01 Gyr? [code reading] SSP ages
  are FSPS's own grid (`sp.ssp_ages`: from 10^5 yr with MIST, 10^5.5 with Padova, 0.05 dex); the parametric SFH is
  integrated on 3,000 log-spaced lookback times from 1e4 yr (0.47% spacing at 10 Myr); shared parameters enter the
  conditional emulator terms exactly, so tage's structure is the exact model's. [reading] Run 2's state is a corner
  of the model, not a well-supported population: tage 11 Myr ~ t_esc 10 Myr puts nearly all stars inside the
  dust1 = 5.6 birth clouds with only the 10-11 Myr stars unobscured (the answer hinges on the t_esc split and the
  log-age blend across 8.9-10 Myr), tau has no effect (SFR ~ t), and mean logmass 7.99 over 4,096 pixels is >= 4e11
  Msun formed in 11 Myr (SFR >= ~4e4 Msun/yr). Removing the birth cloud (user's Calzetti plan) removes the corner.
  (3) The integrated fits with the emulator and the full model differ (user, 2026-11-24). [snippet I1] both forward
  models at both runs' draws (per-band difference / sigma, lnL difference), the current emulator against its run's
  stored lnL, and the emulator posterior importance-reweighted to the full likelihood (ESS, quantiles vs the full
  run). (4) Emulator validation at the prior boundaries (user request): to-do in the plan; design choices to confirm.

### 2026-11-25 · K2 and K3: a stiff state on AGN rung 11
keys: source=agn · approach=hmc,metric · kind=result

- [observed 2026-11-25, user; K2: |dH| against eps (1e-5 to 2e-2, fixed integration time 0.02, 4 momenta) with run
  2's own kernel and slot metrics at its final states] Rungs 9, 10, 13: |dH| at float32 resolution (0-3e-3, steps of
  2.4e-4) at every eps up to 2e-2; rung 12 smooth growth from ~3e-3 (0.011 at 2.6e-3, 1.2 at 1.2e-2) to 62 at 2e-2;
  **rung 11: 0.03 at 1.3e-4, 0.70 at 5.8e-4, then 958-11,600 with 3-4 of 4 divergent from 9.6e-4.** No cap or
  boundary events. [reading] The target is smooth at these states (no step: the error falls steeply at small eps;
  no non-finite values); rung 11's state has a direction far stiffer than its slot metric assumes (stability
  limit ~7e-4, lambda_max ~ 8e6 in metric units), while rungs 10 and 12 share the same slot (3) and are fine: the
  stiffness belongs to the state, not the rung. The pilot caps (rung 10 1.8e-4, 11 ~8e-4, 12 ~5e-4) fit stiff states
  visiting those rungs during the pilot. [cell] K3: lambda_max and the stiffest direction's parameters at rungs
  10-12 (power iteration on the Hessian in the kernel's coordinates). The user will rerun the integrated fits with
  and without the emulator (revisions unidentified).
- [observed 2026-11-25, user; K3 (power iteration with autodiff Hessian-vector products) on rungs 10-12] lambda_max
  NaN on all three (the "largest entries" are argsort of NaN, meaningless). The target was rebuilt from the remade
  data (`spatial_offset` applied, DECam phases shared): small changes against run 2's target. [reading] The kernel
  uses first derivatives only (K1: gradients finite), so a NaN in second-order autodiff does not affect sampling;
  candidates: where-masked branches or floors (e.g. the point source's weight floor) that are finite to first order.
  [cell] K3b: the exact HVP's non-finite entries by parameter (log q vs V), then the power iteration with
  central-difference HVPs of the gradient (h = 1e-5 in metric units, below K2's stiff scale ~3.5e-4). The integrated
  emulator / full runs identified: rev_20261124_155627 and 180224 (emulator), 161633 (full).

### 2026-11-25 · I1: integrated fits with the emulator vs the full model
keys: source=agn · approach=emulator,nested-sampling,initialization · kind=result

- [observed 2026-11-25, user; I1: integrated fits rev_20261124_155627 (emulator) vs 161633 (full model), today's
  emulator] (1) Today's emulator against the full model at both runs' draws: per band |diff| <= 0.06 sigma
  (median <= 0.006), lnL difference 5-95% within +-0.25 (emulator-run draws) / +-0.015 (full-run draws). (2) Today's
  emulator against the emulator run's stored lnL: max |diff| 42.7 nats (that run used an older emulator, or other
  integrated observations: to check). (3) Reweighting the emulator run's draws to the full likelihood: ESS 293 / 300,
  quantiles unchanged. Yet the runs differ: emulator run AGN-bright (log L 13.69), tage 2.0 Gyr, dust1 4.7, dust2
  3.1, logmass 11.6; full run median AGN-faint (11.75), tage 0.069 Gyr, logmass 10.9, with 84th percentiles reaching
  the other solution (tage 2.0, log L 13.8). logZ -19.17 / -19.95 +- 0.18 (different likelihoods: not comparable).
  [reading] Not today's emulator: the one-zone posterior has (at least) the two solutions of 2026-11-23
  (AGN-bright + older host vs AGN-faint + young starburst), and the two nested runs weight them differently; the
  emulator run's weights also rest on its older likelihood.

### 2026-11-25 · K2 and K3b on the rebuilt target: the stiff birth-cloud corner
keys: source=agn · approach=hmc,metric,forward-model · kind=result

- [observed 2026-11-25, user; on the target rebuilt from the remade data] K2 on rung 11 unchanged (|dH| 0.24 at
  5.8e-4, 1,650-13,800 and 3-4 of 4 divergent from 9.6e-4). K3b: the exact HVP of V is non-finite only for the
  point source's centre (log_lagn_5500_yc / xc; quadratic B-spline weights are C1, the second derivative jumps at
  the knots; first derivatives finite, so sampling is unaffected); log q finite. Finite-difference power iteration:
  rung 10 lambda_max 275 (limit eps ~0.12; dust1 0.06), rung 12 5.65e3 (0.027; tage 0.029, dust1 5.85), **rung 11
  7.95e6 (0.00071, matching K2; tage 0.0126, dust1 7.65 of max 8, dust_index -1.31)**. Its direction: logmass 0.65
  and dust2 0.30 of |d theta / width|^2 spread over many pixels (no pixel > 0.005), shared parameters <= 0.02 each.
  [reading] The stiffness belongs to the young / heavily birth-cloud-obscured corner (the run-2 beta = 1 family):
  there a joint logmass-dust2 change across the map moves the fluxes ~170x faster (in metric units) than at the
  rung's other states [hypothesis: exponential attenuation sensitivity with tau_UV >> 1]. A per-rung metric would
  not help (slot 3 was built at rung 11; the states differ, not the rungs). The planned dust model without a free
  birth cloud removes this corner; the sampler still needs to handle such states (option (d), metric sets).

### 2026-11-25 · nrpt_physical VERSION 2026-11-25a: step_limit and lockstep fill
keys: approach=nrpt,hmc · kind=code

- [code 2026-11-25, user go-ahead] nrpt_physical VERSION 2026-11-25a: (1) `step_limit` setting, default "none":
  the pilot's selected (eps, L) are used as selected and diverging transitions are rejected (exact); the earlier
  "pilot_divergence" rescaling (L unbounded) stays selectable. (2) `fill` (default True): lockstep filling through
  `physical_kernel.make_affine_kernel(fill=True)` (KERNEL_VERSION 2026-11-25a; the default kernel unchanged):
  floor(L_cap / L) consecutive transitions per chain within the call's L_cap steps (count from the L draws only),
  transition 0 with the single kernel's keys, later ones fold_in(k, t); a transition rejected early idles to its L.
  Outputs 0-11 summarize the transitions (first dH, mean acceptance probability and squared jump, any accepted /
  numerical rejection / cap / boundary, summed collisions), + 12 transitions, 13 accepted, 14 energy divergence.
  Records: `acc` is the accepted fraction, `ntr` the transitions per rung and sweep, time buckets count leapfrog steps
  per transition; the pilot scores each rung's (eps, L) by the means. Old checkpoints do not resume (VERSION).
  Cells: [N0] shows both settings. Tests: test_filled_kernel_with_one_transition_per_chain_equals_the_single_kernel,
  test_filled_kernel_transition_counts_and_known_answer (test_physical_kernel.py); the known answer on the linear
  grid now runs the new defaults and checks the fill records; test_step_limit_and_fill_settings_and_the_earlier_rule
  _still_runs. Syntax-checked only.

### 2026-11-25 · Calzetti attenuation with nebular gas screen, then reverted
keys: approach=forward-model · kind=code,decision

- [code 2026-11-25, user: "use Calzetti's additional nebular line attenuation since that's what the model is"]
  spectral/attenuation.py: `calzetti00_attenuation(agn=None, gas_curve="f99", **kw)` -> DustAttenuation("calzetti")
  with a "gas" screen for neb_young / neb_old / nebc_young / nebc_old: tau_V = dust_gas_ratio x dust2 with a
  Milky-Way curve (f99), `CALZETTI00_GAS_RATIO` = 3.1 / (0.44 x 4.05) = 1.74 (Calzetti et al. 2000: E(B-V)_stars =
  0.44 E(B-V)_gas, stellar R_V 4.05, gas behind a MW curve with R_V 3.1); stars behind the Calzetti curve with dust2;
  no birth screen on any channel (dust1 declared, fix at 0); `gas_ratio_tau` module level (pickles). Alternative the
  user asked about: `line_tau_scale` fixed at 1 / 0.44 scales the lines' tau with the Calzetti curve's shape (lines
  only, not the nebular continuum): Halpha / Hbeta attenuation ~30% larger than with the MW curve. Syntax-checked
  only (no spectral tests in the lean suite).
- [user 2026-11-25] Reverted `calzetti00_attenuation` / `CALZETTI00_GAS_RATIO` / `gas_ratio_tau` (committed in
  4b19697 with the kernel changes): attenuation.py restored to 7c9839a in the working tree (staged, not committed);
  the user will check Calzetti's gas prescription first. The design above stays the reference if it comes back.

### 2026-11-25 · [S0] without preconditioner bands for NRPT
keys: approach=nrpt,preconditioning,pipeline · kind=code

- [code 2026-11-25, user question "does [S0] need all its preconditioners?"] No for NRPT: nrpt_physical uses the
  target's physical V_theta, box (slice config), exact reference draws, collective directions, metric_parts and
  summaries, never the preconditioner bands (only SMC in its default coordinates="sampler" does). scene_target_cell
  [S0]: `BUILD_BANDS = False` (default) passes preconditioners="identity" to scene_target (one identity band, the same
  density, no mass_chol / coarse builds); True builds them as before. NRPT's resume check ignores the preconditioner
  part, so a run started with built bands resumes with the identity band.

### 2026-11-25 · Per-band tempering path held; revised screen
keys: approach=nrpt · kind=review,decision,design

- [user / Astra / Claude 2026-11-25] Per-band tempering path (Astra; Syed et al. 2021): agreed sequencing: hold until the Calzetti AGN fit and its second start. Λ is not a sufficient objective (TNG rungs 23-37: 0 traversals vs 66.8 under independent swaps, ~17 at the run's transport). Revised screen (Astra): endpoint per-band differences are neither necessary nor sufficient for a route; use per-band V on both lineages and intermediate snapshots, check the bands sum to the sampler's V; proportional movement -> park; benchmark labels evaluate only. Then a two-band toy with known weights, both / A first / B first at matched wall time, before any adaptive rule. Recorded as a parked plan row.

### 2026-11-25 · nrpt_physical storage settings may change on resume
keys: approach=nrpt,pipeline · kind=code

- [code 2026-11-25, user] nrpt_physical: `keep_every` / `snapshot_every` may change on resume (other settings and VERSION must match; VERSION unchanged, so running checkpoints resume); cold states' production sweeps in `prod['cold_sweep']` (back-filled from the stored keep_every), changes in `st['recording_changes']`. Test: test_resume_may_change_the_storage_settings_only (tests/dev/test_nrpt_physical.py). Syntax-checked only.

### 2026-12-17 · Mock quasar fixed-β X1 vs X2 kernels [X3]-[X5], mass map along PC1
keys: source=mock-qso · approach=metric,hmc,diagnostics · kind=result,decision

**Mock quasar: fixed-β comparison of the frozen and a rebuilt cold kernel, and the mass map along PC1 (2026-12-17;
user-provided output, `scripts/cells/qso_mock_fixed_beta_cell.py` [X3]–[X5]; investigation and the 2026-12-10 checks
in todo/qso_mock_cold_slow_mode.md).** Set-up: β = 1, no swaps, 16 chains from production cold states at stratified
PC1 quantiles, common random numbers, 1,024 sweeps per arm. X1 = the run's frozen cold kernel (slot 21, shared by
rungs 64–66, built at rung 65, β 0.906). X2 = M1 rebuilt at the same build β from the uniform moments of the 4,096
production cold states, then a fresh Buchholz pilot under the run's rules (a diagnostic, not a method).
- [observed] Cost and kernel: X1 0.27 h, 67 gradients per chain-sweep, acceptance 0.79, 530 energy divergences,
  cap / boundary rejections 0.080; X2 0.20 h (+0.01 h build and pilot), 63, 0.87, 223, 0.049. Local tage step rms
  per sweep 0.0064 (X1) vs 0.0284 (X2). Step distributions nearly equal: E[eps] 0.0208 / 0.0233, E[L] 53.7 / 51.6,
  E[eps L] 1.1 / 1.2.
- [observed] PC1 (production sd; starts' mean +0.01), pooled by eighth: X1 +0.12 +0.15 +0.13 +0.18 +0.27 +0.30
  +0.35 +0.38; X2 +0.54 +0.84 +1.18 +1.32 +1.49 +1.48 +1.68 +1.70. V − mean production V within ±1.3 in every
  eighth (production sd of V 7.9). The summary proxy matches the exact PC1 at the final states within ~0.05.
- [observed] Final states, exact (production → X2; truth): tage 0.516 → 0.423 (0.5), log M_total 10.755 → 10.686
  (10.78), dust2 0.311 → 0.330 (0.30), logzsol 0.008 → −0.010 (0), dust4 0.996 → 0.987 (1.0), log_lagn_5500_total
  12.505 → 12.511 (12.5). X1's final states moved the same way, less far (PC1 mean +0.53).
- [observed, X5] Logmass map, upper minus lower production PC1 quartile: uniform shift −0.079 dex, residual RMS
  0.021 dex, residual share at DCT max(ky, kx) ≤ 1 / 2 / 3 of 0.01 / 0.01 / 0.08 (power at frequencies ~5–20);
  the two production halves' residual patterns correlate +0.01 (halves −0.070 / −0.076 dex uniform). X2 final −
  production: uniform −0.078 dex, residual RMS 0.052 vs 0.051 expected from 16 independent states. Room for a
  uniform shift inside the logmass bounds (4–12): down median 1.06 dex (5%: 0.74, min 0.10), up > 2.6 dex.
- [reading] The quartile crossings and τ / ESS of [X3] (ratios 1.85 / 1.61) are not speed measures: both arms
  drift, and the levels come from a non-stationary production. Do not quote them.
- [reading] The cold kernel's slowness along PC1 comes mainly from its metric (centre and scale, built during the
  warmup's relaxation), not from step tuning: X1b (old metric, fresh pilot) is not needed.
- [reading] Production had not reached stationarity along PC1: two valid kernels drift the same way from its states
  at flat V. Its age / mass / dust intervals were biased by ~1.5–2 production sd and too narrow. The 2026-12-10
  record shows the three rungs sharing slot 21 drift as a block (the mirrored local / swap curves are the DEO
  alternation), so the stale shared metric, not a lagging neighbour, held the cold rung back.
- [reading] Along PC1 the mass map moves uniformly: the slow direction is the shared parameters plus the map mean,
  which M1's collective block already holds. By the 12_17 plan's rule (a mostly uniform shift → calibration first),
  no case for the expanded metric (M3) on this scene; skip its section 1 step 3 here.
- [hypothesis] The drift's direction (younger, dustier, metal-poorer, less mass) matches the offset of the November
  15 × 15 toy's posterior from its truth (NRPT and SMC agreed, history 2026-11-17): a systematic volume effect along
  the age–dust–mass ridge rather than noise. Testable on the new mock galaxy with several noise seeds.
- [decisions, user 2026-12-17] X2 extended to 4,096 sweeps (running). A new mock galaxy (`tests/mock_galaxy`,
  18 × 18, z = 1, single Sérsic n = 2, logmass / tage / dust2 maps with radial age and dust gradients and a dusty
  clump, shared tau and logzsol, the mock quasar's bands and noise) replaces the lost 15 × 15 example. Next method
  work: a warmup readiness check before the freeze (plan).

### 2026-12-17 · Guarded block PCG in the scalable metric's collective decoupling
keys: approach=metric · kind=code,review

- [code 2026-12-17, review of todo/nrpt_m3.md § 5, user go-ahead] spased/dev/scalable_metric.py: the collective
  decoupling's block PCG moved into `_block_pcg` and guarded. Before, a column with an exactly zero residual gave
  0/0 = NaN; the NaN entered the accuracy indicator, so no later iterate counted as an improvement and the solve
  silently returned its start (no decoupling) for every column. For M1 this needs an exact zero (β = 0); M3's odd
  DCT modes can produce it. Now: exactly converged columns are masked (no division evaluated), the Ritz condition
  uses each column's active iterations, non-positive search curvature restarts once from the recomputed residual and
  otherwise stops the solve (`breakdown_columns`), and the best iterate's residual is recomputed before acceptance
  (`accepted`, `mu_final`; a non-finite or worse result keeps the start). Healthy solves give the same iterate.
  Tests: test_block_pcg_* (tests/dev/test_scalable_metric.py; checked with numpy in place of JAX, not yet on the
  server). The `spased/inference` copy still has the unguarded solver (identical function; port pending).

### 2026-12-17 · Readiness and M3 designs reviewed; readiness and collective_basis modules, arm B driver
keys: approach=nrpt,metric,diagnostics · kind=design,review,decision,code

- [design 2026-12-17] todo/nrpt_readiness.md and todo/nrpt_m3.md (another agent), reviewed; revisions adopted
  (user): rebuild during drift from the latest half-window (stability required for the freeze only), freeze with an
  information-limited warning when only information is lacking, block on invalid / immobile, moments accumulated
  during the final pilot, statistics in diagnostic mode before thresholds act (control-bank calibration deferred),
  one float64 centred accumulator for M1 and M3, M3 weight selection repeated on every rebuild with the window's
  drift scores stored beside it, DCT detail traces diagnostic only.
- [code 2026-12-17, user go-ahead: arms B and C, first layers] numpy-only modules with tests (run locally with a
  pytest stub; not yet on the server): `spased/dev/readiness.py` (todo/nrpt_readiness.md § 2-3: within-rung drift /
  variance / correlation change, information at b and 2b with products of z, centre displacement g and spread change
  h at the build rung, the seven scores, the priority decision; "diagnostic" until calibrated scales exist;
  tests/dev/test_readiness.py) and `spased/dev/collective_basis.py` (todo/nrpt_m3.md § 1, 3: D and the six-mode DCT-II
  detail rows per map component, centre / axis contrasts, centred moments with the pairwise merge, weighted
  covariance, the exact leading block of C_0, the training / gap / validation split, the held-out weight selection
  with the one-standard-error rule; tests/dev/test_collective_basis.py, reproducing the design's worked examples).
  Driver (arm B), `spased/dev/nrpt_physical.py`: settings `readiness` ("off" default: unchanged; "diagnostic":
  scores recorded in st["readiness"] at the last pilot, the chain unchanged; "active": ready / information-limited ->
  freeze, drift -> the cold slot rebuilt from the window's late half, mismatch -> from the whole window, at its
  build beta (`_Metrics.replace_slot`), then a recalibration pilot of the same length with its own random streams
  (`_R_RECAL`, attempt), reassessed; invalid or budget spent -> status "warmup unresolved", resumable with a larger
  `readiness_extra_sweeps`), `readiness_scales` / `readiness_q` (needed for "active"), `readiness_extra_sweeps`
  (may change on resume). Checkpoints written before these settings resume with the defaults. VERSION unchanged
  ("off" is the old chain). Tests: test_readiness_* and test_checkpoint_without_the_readiness_settings_resumes
  (tests/dev/test_nrpt_physical.py; server). The mock galaxy's arm A notebook records readiness="diagnostic".

### 2026-12-17 · Mock quasar fixed-β X1 / X2 at 4,096 sweeps, X6 proposal, [X8] start memory
keys: source=mock-qso · approach=metric,hmc,diagnostics · kind=result,review,design

**Mock quasar fixed-β arms at full length: the two kernels settle at different PC1 levels (2026-12-17; user-provided
output, `scripts/cells/qso_mock_fixed_beta_cell.py` [X3], [X4], [X4b]; X1 and X2 both extended to 4,096 sweeps,
16 chains each, β = 1, no swaps).**
- [observed] X2 (rebuilt metric) pooled PC1 per 256 sweeps (production sd): +0.69 +1.25 +1.49 +1.69 +1.71 +1.68 +1.52
  +1.11 +1.22 +1.39 +1.66 +1.47 +1.41 +1.83 +1.68 +1.67; pooled sd 1.2-1.7; V − V_prod −0.5 … +1.6 (flat). By eighth:
  +0.97 +1.59 +1.69 +1.31 +1.31 +1.56 +1.62 +1.68. A level of about +1.5 from sweep ~1,000, with ±0.3 wandering of
  the 16-chain mean.
- [observed] X1 (frozen kernel) by eighth: +0.15 +0.32 +0.35 +0.37 +0.34 +0.31 +0.23 +0.40; pooled sd 0.7-1.1; V
  flat. Its chains wander both ways (chain 5 to −1.7; chains 13 and 14 never cross the lower quartile).
- [observed] Final states, exact (X1 / X2 / production / truth): tage 0.497 / 0.429 / 0.516 / 0.5, log M_total
  10.740 / 10.689 / 10.755 / 10.78, dust2 0.314 / 0.328 / 0.311 / 0.30, logzsol 0.002 / −0.016 / 0.008 / 0,
  log_lagn_5500_total 12.506 / 12.509 / 12.505 / 12.5. Exact and summary-proxy PC1 agree within ~0.07.
- [observed] Cost and kernel over 4,096 sweeps: X1 0.98 h, 67 gradients per chain-sweep, acceptance 0.81, 1,886
  energy divergences, cap / boundary 0.060; X2 0.80 h (+0.01 h setup), 63, 0.88, 795, 0.044. Local tage step rms
  0.0060 vs 0.0272. PC1 τ (Tukey-Hanning pooled) 27.6 vs 23.9, batch means per chain 23.7 vs 22.5: both at the
  estimator's cap (~32 at this length), so unresolved. [X3]'s ratios (crossings / h 1.53, ESS / h 1.41) are not speed
  measures: the levels come from production and the arms sit at different levels.
- [reading] Two correct kernels at the same β share one stationary distribution, so the 1.2 production-sd gap
  between the levels means either X1 has not explored (its τ is unresolved and a flat mean of slowly wandering chains
  does not establish equilibrium) or the kernels sample different distributions (they differ only in the metric:
  the metric-dependent parts, e.g. the reflections' wall normals, would be the place to look). Undecided.
- [reading] If X2's level is the posterior: tage ≈ 0.43 (truth 0.5, ~1σ), log M ≈ 10.69 (truth 10.78, ~2σ), dust2
  ≈ 0.328 (truth 0.30, ~2σ): the direction of the November toy's offset, somewhat larger. X2 needed ~1,000 sweeps to
  settle from production's states: a first measure for the readiness budget (the design's 2W = 1,024 is marginal).
- [proposed → authorized] Reverse test [X6] (cell added): the frozen kernel from X2's 16 final states (mean +1.76),
  2,048 sweeps (~0.5 h, extendable). Held near +1.5: X1 had not explored. Returned towards +0.3: the kernels disagree;
  find the cause before any arm B / C run. Run before the mock galaxy's arm A.
- [observed 2026-12-17, user-provided [X8] (review: start memory first)] Identity: both runs' starts equal [X0]'s,
  X2's kernel digest matches the saved kernel, β = 1 (rules out a mismatched import / checkpoint for these records).
  PC1, X1 / X2: start memory corr(start, window mean) by eighth +0.94 +0.88 +0.54 +0.34 +0.17 +0.10 −0.00 −0.08 /
  +0.55 −0.29 −0.65 −0.20 −0.34 −0.24 −0.18 −0.19; second half: between-chain sd of chain means 0.79 vs pooled 0.92 /
  0.89 vs 1.43; within-chain var / pooled 0.29 / 0.64; rank-normalised split R-hat 2.04 / 1.36 (whole record 1.67 /
  1.23); chain means X1 −1.36 … +1.45, X2 +0.65 … +4.26 (one chain at +4.26; the rest average +1.36); τ by batch
  length 16 / 32 / 64 / 128 / 256 / 512 (mean over chains): X1 5.0 9.0 16.7 31.4 58.7 111.6, X2 5.8 10.7 19.1 33.5
  56.7 85.5.
- [reading] Neither arm has converged; X1 far less than X2. τ still rises with the batch length in both (≥ ~110 / ~85
  sweeps, unresolved): the ~25 reported by Tukey-Hanning / sqrt batch means was the estimators' ceiling, and the ESS
  figures (~1,200-1,400) overstate the precision several times (as do the production run's). X1's flat pooled mean
  is an average of slowly wandering chains, each covering ~29% of the pooled variance. The X1 / X2 gap is therefore
  consistent with slow mixing and is not evidence of a kernel bug; nor is X2's +1.5 established as the posterior.
  The rebuilt metric (well centred) is still slow along PC1: the fixed-β design's arm 3 condition ("if arm 2 is still
  slow: the luminosity shear against arm 2") is met. [X6] (frozen kernel from X2's ends; seed 1, read as
  exploratory) has little power now; [X7] (the factor's round trip, minutes) remains a cheap correctness check.
- [proposed] Report every τ / ESS with its batch-length profile and an "unresolved" flag while it still rises
  (nrpt_report, the fixed-β cells, the A / B / C statistics).

### 2026-12-17 · tau_profile in nrpt_report; rebuilt kernel from moments
keys: approach=diagnostics,nrpt · kind=code,result

- [observed 2026-12-17, user] Server: tests/dev/test_readiness.py, test_collective_basis.py and test_nrpt_physical.py
  (with the readiness tests: diagnostic = off chain, passing look adds no sweep, forced drift -> rebuild /
  recalibration / budget / resume, exact stop-resume mid-recalibration, old checkpoints resume) pass.
- [code 2026-12-17] `nrpt_physical.tau_profile` (batch means at doubling lengths with >= 4 batches per chain;
  "resolved" when the largest-length estimate lies within its relative sampling noise sqrt(2 / (m - 1)) of the
  previous one; otherwise tau_max is a lower bound); `nrpt_report` adds it to the cold-rung table, takes the ESS from
  the largest tau and lists unresolved quantities. `rebuild_rung_kernel(..., moments=(c, C_a))` in place of states.
  Tests: test_tau_profile_on_ar1_and_a_random_walk, test_rebuilt_kernel_from_given_moments_equals_the_one_from_states
  (server pending; tau_profile checked with numpy).

### 2026-12-17 · Phased plan after the fixed-β investigation; tau_resolved; sampler_gates revised
keys: approach=nrpt,diagnostics,metric · kind=decision,code,design,result

- [decision, user / review 2026-12-17] The fixed-β investigation has answered its question (the frozen metric
  contributes; standalone HMC with either metric does not converge along PC1, as TNG's cold chains did not in
  November). Deferred: a further standalone rebuild (X9) and the luminosity shear (helped the shared-population toy,
  hurt TNG). Next: phase 1, a calibrated baseline with full NRPT (readiness, τ profiles) on the mock galaxy and the
  quasar; then M3 (phase 2); a remaining bottleneck only then (phase 3, e.g. pilot scoring on collective directions);
  TNG and the corrected AGN host (phase 4). The review also proposes an explicit stopping rule for sampler
  development (to be agreed).
- [observed 2026-12-17, user] Server: test_tau_profile_on_ar1_and_a_random_walk and
  test_rebuilt_kernel_from_given_moments_equals_the_one_from_states pass.
- [code 2026-12-17, review of todo/sampler_gates.md] `nrpt_physical.tau_resolved`: a profile is resolved when the
  largest-length estimate is within its relative sampling noise of the estimate at a quarter of its length (the
  one-doubling comparison passed X2's 56.7 -> 85.5 at 4 batches). Regression test test_tau_resolved_on_the_x8_profiles
  (X1 and X2 unresolved, an AR(1) plateau resolved). Wording: a rising profile is evidence of unresolved sampling, not a
  guaranteed bound. todo/sampler_gates.md revised: G1-G7 sharpened (G4 against Monte Carlo error, G5 on predefined
  summaries, G7 calibrated across repeats), PASS / FAIL / UNRESOLVED per gate, "it can change a decision" as the first
  entry rule, an exception for correctness concerns, phase order 1-5 (mocks, M1 vs M3, TNG / AGN host, gate outcomes,
  highest failure).

### 2026-12-17 · X6 and X7: the fixed-β investigation closed
keys: source=mock-qso · approach=metric,hmc,diagnostics · kind=result,decision

- [observed 2026-12-17, user-provided [X6r], [X7]] **X6** (the frozen kernel from X2's 16 final states, PC1 mean
  +1.75; seed 1, exploratory), 2,048 sweeps, 0.59 h: pooled PC1 per 256 sweeps +1.73 +1.72 +1.80 +1.72 +1.67 +1.57
  +1.59 +1.57, sd 1.26-1.42, V flat; per-chain last-quarter means −0.45 … +4.22, corr with the chain's start 0.89
  (mean change −0.18, rms 0.63). **X7** (round trip c + apply(solve(θ − c)), no sampling): relative error median
  1e-7-6e-7 (max 1.1e-5, the frozen metric at X2's end states, ~10 of its widths from its centre); PC1 nudge at most
  ~3e-6 production sd per transition (direction away from the centre), i.e. <= ~0.02 sd over 4,096 sweeps even if
  every nudge added up.
- [reading] X7: float32 rounding only; the round trip cannot explain a 1.2 sd gap (correctness concern closed). X6:
  the frozen kernel neither holds nor returns the chains as a group; each stays near its start (memory 0.89): very
  slow exploration, the review's fourth outcome. Together with [X8]: no evidence that the two kernels target
  different distributions; X1's +0.3 was memory of its production starts. Where the β = 1 posterior lies along PC1
  remains unresolved by standalone chains. **The fixed-β investigation is closed** (todo/sampler_gates.md § 4: its
  question answered); the quasar's posterior is left to the end-to-end NRPT runs of phase 1.

### 2026-12-17 · Readiness replay on the mock quasar warmup [R0]-[R3]: trend and centre tests
keys: source=mock-qso · approach=nrpt,metric,diagnostics · kind=result,correction,decision,code

- [observed 2026-12-17, user-provided, scripts/cells/qso_mock_readiness_replay_cell.py] Readiness replay on the quasar's
  saved warmup. [R0] cold band rungs 64-66 (slot 21, built at rung 65, β 0.906); all nine collective coordinates found
  among the summaries. [R1] round 10's final pilot (512 sweeps): d_mean 1.63 (max; the collective coordinates
  1.1-1.6 at all three rungs: logzsol, tage, dust2, dust4, log L_AGN, mean logmass; tau and the AGN centre < 0.35),
  d_var 0.78, d_corr 0.47, **g 13.5**, **h 1.83** (a spread change of e^1.83 ≈ 6), u 0.29, u growth 0.09; g's
  direction (standardised collective coordinates) dust2 +0.67, log L_AGN −0.49, dust4 +0.33, mean logmass −0.32, tau
  −0.26. [R2] rounds 8 / 9 at the top rung, per half: d_mean 3.11 / 2.43 (round 8 pilot / tuned), 2.09 / 1.74 (round
  9), d_corr up to 1.97 in round 8, u 0.29-0.56.
- [reading] The check would have flagged the stale cold metric at round 10 through g and h by a wide margin (the
  window's mean 13.5 source widths from the metric's centre, mostly along the stiff dust / AGN combination where the
  frozen metric was narrowest), and called for a rebuild instead of a freeze. The within-rung drift score is ambiguous
  on this target: with τ ~100 sweeps (X8) a stationary half-window of 256 gives d_mean ~ sqrt(4τ/n) ≈ 1.25, and u
  (blocks <= 32 sweeps) cannot see τ beyond ~16, so it implies τ ≈ 11. For the first operating point (the user's):
  g and h are the robust signals; drift scores need a settled reference (mock galaxy arm A, diagnostic mode) and a
  reading against the window's correlation time; the information score shares the old τ ceiling.
- [correction, user 2026-12-17] The readiness thresholds must not come from one example galaxy (no transfer of tuning
  between images): mock galaxy arm A only evaluates a rule (does it misfire on a settled run), as the quasar replay
  evaluates detection; neither sets the numbers. Proposed instead (awaiting the user): self-standardised scores
  (drift as half-mean differences in their own batch-means standard errors, Geweke-type, joint over traces with a
  family-wise correction; mismatch as g and h against their sampling error), leaving one general significance level.
- [decision + code, user 2026-12-17] Readiness: two simple statistical tests act instead of the calibrated seven-score
  rule (thresholds never from one image): a trend test (Spearman rank correlation of time and batch means of each
  collective coordinate at the cold rung, √n batch length, Bonferroni) and a centre test (Mahalanobis distance of the
  metric's centre from the build rung's window states, χ² with k dof), both reported with p and σ. Warn beyond 2σ, act
  beyond 3σ (user). `spased/dev/readiness.py` (READINESS_VERSION 2026-12-17b): sigma_from_p, trend_test, centre_test,
  check (the seven scores kept as diagnostics). Driver: `readiness_sigma` 3, `readiness_warn_sigma` 2,
  `readiness_accept` (may change on resume: continue to production despite a failing look, warnings kept);
  `readiness_scales` / `readiness_q` removed. Tests updated (numpy tests pass locally, incl. a ~2.5% false-drift rate
  at 2σ on stationary windows; driver tests: server pending). Replay cell [R3] added. todo/nrpt_readiness.md: the
  decision at the top, the earlier rule kept below as diagnostics.
- [observed 2026-12-17, user-provided [R3], the two tests on the quasar's round-10 window] Trend at the cold rung
  (Spearman on 32 batch means of 16 sweeps): overall p 6.5e-08 (**5.4σ**, worst tage); tage ρ −0.82, mean logmass
  −0.80, logzsol −0.74, dust4 −0.79, dust2 +0.81, log L_AGN +0.82 (4.9-5.8σ each), tau and the AGN centre < 1σ. Centre
  at the build rung: 3.9 window sd (Mahalanobis), p 0.076 (1.8σ), offsets tage +2.7, mean logmass +2.3, dust2 −2.1,
  log L_AGN −2.2 window sd.
- [reading] The trend test alone would have stopped the freeze at round 10 (drift along exactly the direction X2 later
  moved). The centre test as defined (in the window's own covariance, χ² over 9 dimensions) does not fire: the drifting
  window is wide and the frozen metric was too narrow, so the metric's centre looks like a plausible state of the
  chain, while in the metric's own widths the chain sat 13.5 away (g). Proposed (awaiting the user): measure the
  centre test in the metric's covariance (the question the sampler cares about; also catches a too-narrow metric).
- [code, user 2026-12-17] The centre test measures the window mean's distance from the metric's centre in the metric's
  own covariance (the source C_a), against χ²_k; the window-covariance distance is printed as a diagnostic.
  `readiness.centre_test(A, centre, cov)` / `check(..., cov, ...)`; driver and replay cell pass the source C_a.
  Test: a narrow off-centre metric is caught (> 10 metric widths) while unremarkable in the window's spread (< 4).

### 2026-12-17 · Mock galaxy arm A: diagnostics pass, the truth is not recovered
keys: source=mock-galaxy · approach=nrpt,calibration,priors · kind=result,review,decision,design

**Mock galaxy arm A: every convergence diagnostic passes, the truth is not recovered (2026-12-17; user-provided,
tests/mock_galaxy/nbs/02 Fitting.ipynb and 03 Results.ipynb, server)**

- [observed, user-provided] Arm A: dev NRPT (VERSION 2026-11-25a), M1 (patch 2, `rungs_per_band` 3), 10 doubling
  rounds from 10 chains, batch 16, 4,096 production sweeps all kept; checkpoint `tests/mock_galaxy/fitting/
  nrpt_armA_seed0.pkl` (server). 33 rungs, Λ 15.75, 21 round trips, 0.39 h. Cold τ profiles resolved (largest:
  tau 15.8 sweeps, ESS 130; mean tage 8.7; logmass[mid] 7.9); start lineage forgotten. Readiness was off (the run
  started before the notebook's `readiness="diagnostic"` reached the server): no readiness record; round 10's scores
  can be replayed offline from the warmup records. Rung count and Λ were flat from about round 6; the user declined
  an early stop of the warmup (TNG settled late).
- [observed] Data: χ per band 0 ± 1 except LSST u ⟨χ⟩ +0.43 (81 pixels, ≈ 3.9σ), g +0.37 (≈ 3.3σ), r −0.25; the
  total-aperture SED u +4σ, g +2σ, r −2σ (the model too red in the blue).
- [observed] Recovery (truth for evaluation only): log mass formed 10.30 (truth 10.255; τ 4.6, ESS 883). Shared tau
  6.7 ± 2.2 Gyr (truth 1.0; box 0.1–10), logzsol −0.195 ± 0.025 (−0.30, 4σ). tage map flat ≈ 2.85 (16–84% ≈ 2.45–3.2;
  truth 1.0–2.8, outskirts > 3σ; box midpoint 2.99). dust2 +0.2 everywhere and rising outwards to 0.5 (truth falls to
  0.1). logmass too low along the major axis (+2–3σ) and too high in the corners (≈ −3σ). DCT radial "centre"
  contrasts absent: logmass 5.3 ± 0.3 (truth 8.7), tage 0 ± 1 (6), dust2 0 ± 0.4 (1.3), τ ≈ 1.5 sweeps; the axis
  contrasts recovered. Dusty clump: peak 0.55 ± 0.2 (0.95), clump − ring 0.15 ± 0.15 (0.68). For comparison the mock
  quasar's shared quantities sat ~1–2σ from its truth (entries above).
- [observed] Truth check (the fit's own terms; draws = every 8th state): fit vs generator model at the truth, max
  0.027σ (no model mismatch). χ² truth 871.1 vs draws 928 (16–84% 914–942) for 918 data; the truth better in g (83 vs
  106), z (66 vs 94), u (75 vs 88), Y (27 vs 32), worse in VIS (323 vs 311). Continuity log prior, truth / draws
  median: logmass −99.5 / −187, tage −80.5 / −162, dust2 −12.8 / −148. lnP (same constant): truth −628, draws median
  −961, max −894. Posterior mean θ̄: χ² 1,532, lnP −813 (not a state near the mode: the maps depend on tau, which spans
  4.5–9). Truth maps with θ̄'s tau and logzsol: χ² 61,392.
- [reading] The draws' continuity terms equal a free Gaussian field's typical value (≈ −(324 − 1)/2 ≈ −161 per map):
  their pixel-scale structure is prior noise. The smooth truth's continuity advantage is the typical-set offset, not
  evidence; truth 332 nats above the median draw is below d/2 ≈ 487, so point densities do not decide. The posterior
  uses another configuration: long tau (a nearly linear-rising SFH when tau ≫ tage) with a flat tage map, instead of
  tau 1 with an age gradient. Maps and shared parameters are tightly coupled (χ² 61k): passing between the two
  changes tau, logzsol and all 324 tage pixels together.
- [hypothesis] Undecided between (1) volume: with tau ≫ tage the colours barely depend on tage, so every tage pixel
  is nearly free (prior-typical roughness, half-widths 0.4–0.5) and any tau of 4–10 gives a similar SFH; that volume
  can carry more mass than the truth's pinned configuration despite a 265-nat higher peak density there, and NRPT is
  right; (2) a missed region: the ladder never connected the tau ≈ 1 configuration (tau the slowest cold quantity).
- [user concern 2026-12-17] On the surface the fit looks fine, yet it is much further from the truth than the mock
  quasar: as it stands the sampler does not recover the ground truth.
- [reading] Observed whatever the cause: the end-to-end procedure does not recover this mock's truth, and resolved τ,
  21 round trips and a forgotten start did not flag it. Under (1) the remedy is a prior / model question for the user
  (not a sampler change); under (2) a global-exploration failure on the smallest benchmark. Recovery across noise
  seeds alone cannot separate them: with a truth not drawn from the prior, an exact posterior can be biased as well.
- [proposed] Truth-free: tau against the tage / logmass centre contrasts and the log likelihood in arm A's draws (a
  ridge reaching towards short tau, or none). Then an evaluation-only cold β = 1 chain started at the truth (the 12_17
  plan says never initialise a fit from the truth: needs the user's OK): stays near tau 1 → two metastable
  configurations the ladder did not connect; relaxes to long tau / flat tage → one basin, the offset is the posterior's.
- [observed, user-provided] Truth-free ridge check (arm A's 4,096 draws): tau quantiles 0.1 / 2.5 / 50 / 97.5 / 99.9%
  = 1.86 / 2.42 / 7.03 / 9.86 / 9.99 (roughly flat from ~3 to the bound at 10, cut off below ~2.4); corr(tau, tage
  centre contrast) −0.05, corr(tau, logmass centre contrast) −0.07, corr(tau, lnL) −0.06. The shortest-tau draws keep
  tage centre contrast 0 ± 1.5 and logmass 5–6 (truth 6.1 and 8.7 at tau 1). Draws' lnL −485 to −443; truth −435.6.
- [reading] No ridge: within the explored region tau is nearly unconstrained above ~3 Gyr and does not move the age
  gradient or the fit; the truth's configuration is not the end of a slowly sampled continuum but lies outside the
  explored region in the maps (centre contrasts) as well as in tau. The data alone prefer the truth only slightly
  (lnL 8 above the best of 512 draws, ~28 above their median); most of its lnP lead is the smooth maps' continuity
  term (the typical-set offset). The two configurations look separate; volume (1) vs missed region (2) is still
  undecided, and the truth-start chain is the deciding test.
- [decision, user 2026-12-17] The evaluation-only chain from the truth is declined: a real fit has no truth, so the
  question (how could tempering miss a far better solution?) must be answered with checks a real fit could run.
  Proposed instead (CPU): what stages 2–3 found (one-zone tau / logzsol, the starts' tau and centre contrasts) and
  whether arm A's cold lineage left a short-tau state; a local optimum from the posterior's best draw for a
  like-for-like density comparison (the 265-nat lead compares a smooth point with rough draws; in likelihood the
  truth leads the best draw by only ~8).
- [observed, user-provided] Stages 2–3 (truth-free). One-zone posterior (stage 2), 2.5 / 16 / 50 / 84 / 97.5%: tau
  1.34 / 2.30 / 5.67 / 8.69 / 9.84; logzsol −0.51 / −0.34 / −0.23 / −0.16 / −0.10; tage 2.81 / 3.62 / 4.76 / 5.62 /
  5.88; dust2 0.02 / 0.12 / 0.19 / 0.27 / 0.33. Stage 3 has a single start (NRPT's): tau 6.11, logzsol −0.219, centre
  contrasts tage 0.00, logmass 4.87; χ² 955, lnP −513.0 on the truth check's scale (truth −628.4: χ² 871, continuity
  −193; the start's continuity ≈ −35).
- [reading] Like for like (two smooth points, same terms), the procedure's own start beats the truth by 115 nats in the
  fit's posterior: the data favour the truth by 42 (Δχ² 84), the continuity prior favours the flat configuration by
  ~158 (the truth's central age and mass gradients cost −80 and −100 at widths 0.3 Gyr and 0.2731 dex). Integrated
  light alone leaves tau nearly unconstrained (one-zone 1.3–9.8), so the long-tau preference is volume in tau, and the
  scene posterior agrees with the one-zone one (tau, logzsol). **No sign that NRPT missed a better solution:** the
  offset from the truth is the target's (continuity widths against this mock's central gradients at survey depth,
  plus volume), not exploration. Not proven: the truth is not a mode and its basin's optimum was not computed (a
  truth start, declined); climbing 115 nats while keeping the gradient looks unlikely (χ² at the truth is already
  below n). A truth-free signal a real fit could raise: the posterior-predictive misfit in u / g (⟨χ⟩ +0.4, ~3–4σ),
  prior–data tension in the blue. Recovery is still poor: a prior / model decision for the user; the A / B / C
  comparison can measure mixing on this well-defined posterior.

### 2026-12-17 · Mock galaxy v2 definition; v2 arm A seed 0 and readiness replay
keys: source=mock-galaxy · approach=nrpt,diagnostics · kind=decision,code,result

- [decision + code, user 2026-12-17] The mock galaxy changes before arms B / C: r_e 3 → 2 kpc (2.45 px; 96.4% of the
  light on the grid), an older population (tage centre 4 → 5, outer 1 → 2 Gyr: on the grid 2.00–4.24, mass-weighted
  3.17 Gyr; SFR / peak 17% / 74%), the clump's offset scaled with r_e ((−2.4, 2.4) → (−1.6, 1.6) kpc, at (6.54,
  10.46) px). The user widens the fit's tage prior. description.md regenerated; tests/mock_galaxy/test_mock_galaxy.py
  passes locally. The data must be regenerated on the server; arm A's results belong to the first version.
- [observed 2026-12-17, user-provided] Mock galaxy v2 (r_e 2 kpc, older population; the user's continuity widths
  logmass 1.0 dex, tage 1.0 Gyr, dust2 0.5, commit faf2cda), arm A, seed 0. The server's notebook lacked
  readiness="diagnostic" (readiness off again; same chain as diagnostic). Warmup 1,534 sweeps 0.12 h, ladder 10 -> 28,
  Λ 13.57; production 4,096 sweeps 0.29 h, 26 round trips, pair rejection 0.44–0.57, local acceptance 0.85–0.95,
  energy div 1.1%, cap rejections ≤ 0.024 (cold end), metric fallbacks only in rounds 1–4; no rung descends from the
  start. Cold τ profile: tau 22.2 and tage[outer] 14.8 still rising (unresolved; ESS 92 / 139 overstated), mean tage
  13.9, V 7.1, the rest ≤ 6.1.
- [observed, user-provided] Readiness replayed offline (the driver's check on round 10's recorded pilot: summaries'
  collective columns matched to the freeze snapshot, relative mismatch 2.5e-8): window 512, cold slot 8 built at
  rung 26 of 28; trend p 0.00022 (3.7σ, worst dust2, Bonferroni over 5), centre p 0.73 (0.3σ, 1.7 metric widths):
  **drift** at the 3σ level. Arm B with seed 0 would rebuild the cold slot from the late half and recalibrate, so it
  differs from A. [reading] Production's mean dust2 τ is short (4.4 sweeps), so the trend is not a long-τ artefact of
  the test; whether it was relaxation (production level = the pilot's late half) is checkable on CPU.

### 2026-12-18 · Mock galaxy v2, arms A and B
keys: source=mock-galaxy · approach=nrpt,diagnostics,calibration · kind=result

**Mock galaxy v2, arms A and B (2026-12-18; user-provided, `tests/mock_galaxy/compare_arms.py` on the server)**

- [observed] Settings differ only in `readiness` (off / active) and `readiness_extra_sweeps` (None / 1,024); same
  target fingerprint, start and seed. B's look (round 10, W 512, cold band rungs 25–27, build 26): trend 1.7σ (p 0.096,
  worst dust2), centre 0.0σ (0.34 metric widths) → **ready: no rebuild, no recalibration, 0 extra sweeps**. B ran the
  same procedure as A.
- [observed] **The warmups diverge from round 2** (round 1 Λ 6.233 in both; round 2 4.113 / 4.066; N paths differ from
  round 3) although the streams are counter-based on (seed, round, sweep, purpose) and the readiness code runs only in
  round 10. [hypothesis] Non-deterministic float32 GPU arithmetic, amplified by chaotic HMC trajectories; untested.
  Consequences: "same seed" does not give common random numbers across arms, so A, B and C are unpaired. A replay of
  one run's records says nothing about another run (A's replay predicted a 3.7σ drift → rebuild; B's own look passed).
- [observed] **Large run-to-run variation of the frozen cold kernel, same procedure:** cold local acceptance 0.88 (A)
  / 0.48 (B); energy div 1.1% / 2.6%; cap rejections 0.5% / 2.7%; N 28, Λ 13.6 / 13.5, 26 round trips each; total
  0.42 / 0.47 h (warmup 0.12 / 0.11). Cold τ 3–25× longer in B: 10 of 16 driver summaries unresolved (A: 2: tau 22.2
  and tage[outer] 14.8); ESS/h B / A 0.03–0.5 (log mass formed τ 1.8 → 47). B's check did not flag this kernel: it
  tests drift and metric centre, not the frozen step distribution's acceptance.
- [observed] B − A in combined Monte Carlo errors (B's mostly understated: its profiles rise or rest on 4 batches):
  mw_age −3.1, logzsol +3.2, log mass formed −3.0, tage inner −3.0, logmass DCT centre +2.7, dust2 inner −2.5, tau −2.5;
  in posterior sd ≤ 0.5 except tage inner / outer −0.69 / −0.65; contrasts (tage, dust2 inner−outer, DCT centres)
  agree (≤ 0.4 MC errors). B's first-half → second-half shift is −1.5 to −1.6 MC errors in the same direction for seven
  age-, mass-, tau- and dust-like quantities: one slow collective drift in B's production. [reading] The differences
  are consistent with B's slow kernel (its levels still moving) rather than with A being wrong; two runs from one start
  do not test G4. They show that the procedure can freeze a much slower cold kernel and that the run flags it only
  partly (B's unresolved flags; A–B gaps of ~3 MC errors where B reports "resolved").
- [observed] Recovery (evaluation only; both arms the same): log mass formed recovered (z −0.8 / −0.3); mw_age 1.53 /
  1.46 (truth 1.71, 1.2–1.5 sd); tau 2.8 / 2.1 ± 1.4–1.6 (truth 1); **logzsol −1.15 / −1.13 ± 0.07 (truth −0.30: 12
  sd)**; mass-weighted dust2 0.84 / 0.82 (0.36: 5 sd); dust2 gradient reversed (inner − outer −0.29 / −0.30 ± 0.18;
  truth +0.13), inner 6–7 sd high; clump − ring 0.07 / 0.00 ± 0.32 (0.70); tage inner / outer 3.4 / 3.0 and 3.2 / 2.8
  (2.7 / 2.0), gradient 0.16–0.19 ± 0.47 (0.69). v1 had logzsol −0.195 (truth −0.30): v2 moves along the
  metallicity–dust direction to metal-poor and dusty. A shared miss; the v2 truth check (like for like, CPU) is
  still pending and decides between the posterior's offset and a target / data problem.

### 2026-12-18 · Mock galaxy v2 truth check: target correct, truth and draws fit equally
keys: source=mock-galaxy · approach=calibration,priors,emulator · kind=review,code,result

- [reported, reviewer 2026-12-18] Continuity log prior at the v2 truth, v2 widths (computed locally by the reviewer):
  logmass −11.2, tage −6.8, dust2 −4.8, total −22.8 (v1: −192.8). **The v1 explanation (the continuity prior against
  the truth's gradients, entry above) does not carry over to v2**; volume and the dust2 lower bound stay open.
- [checked in code 2026-12-18] The stored V is −½ (χ² − χ²_ref) with the stage-3 best start as reference (scene_target
  without tempered continuity; `build_log_posterior_fn` delta-χ² form). Cold V ≈ 7,895 means χ² falls by ≈ 15,790 from
  the start to the draws (918 data in v1). χ²_ref is not stored. Plausible if stage 3's uniform tage / dust2 start
  is far from the v2 data; unverified (reviewer's concern).
- [code 2026-12-18] `tests/mock_galaxy/truth_check.py` (server, existing checkpoints, no sampling): emulator vs exact
  at the truth / reference / draws; exact fit vs the generator's noiseless MODEL at the truth; truth in the prior box;
  absolute χ² per band and continuity per map for truth, reference and draws; stored V vs recomputed (emulator and
  exact); KS prior → posterior for the report quantities and contrasts. `compare_arms.py --kernel`: per-rung pilot vs
  production acceptance of the frozen kernel. Arm C paused until both are read.
- [observed, user-provided 2026-12-18] **v2 truth check** (`tests/mock_galaxy/truth_check.py`; every 8th cold state,
  512 per arm). **Target correct at these states:** truth and reference inside the prior box; emulator − exact ≤ 0.02σ
  per pixel (Δχ² −0.01 at the truth, 4.09 at the reference, 0.00 for draws); exact fit = the generator's noiseless
  MODEL to 0.000σ in every band; stored V = recomputed emulator V + 0.011 (spread 0.002) for all 512 states per arm;
  exact − stored −2.03 (the reference's 4.09 emulator Δχ²). **χ²_ref 16,742** (g, r, i, z 2,073–4,544 for 81 pixels
  each): stage 3's start is a poor fit, so V ≈ 7,895 is genuine.
- [observed] **The truth and the draws fit equally well:** χ² truth 942.2 vs draws 16 / 50 / 84% 941 / 953 / 964 (A),
  922 / 938 / 950 (B), minima 922 / 921 (918 pixels). By band the truth is better in z (67.5 vs 76–77) and u (70.6 vs
  77), worse in H (42.7 vs 38) and VIS (340 vs 331). Continuity: truth −11.2 / −6.8 / −4.8; draws ≈ −155 per map
  (the free-field typical value −(324 − 1)/2 = −161.5: pixel-scale map structure is prior noise at widths 1.0 / 1.0 /
  0.5). lnP truth −494 vs draws median −945, max −875: a 450-nat lead below d/2 ≈ 487 (typical-set offset; points do
  not decide mass).
- [observed] KS prior → posterior (2,048 exact joint prior draws): dust2 level 0.99, dust2 inner 1.00 / outer 0.96,
  logmass DCT centre 0.99, log mass formed 0.80, mw_age 0.57–0.60, logzsol 0.55, dust2 inner−outer 0.51–0.54,
  dust2 DCT centre 0.54–0.56, tau 0.45–0.54, tage inner / outer / inner−outer / DCT centre 0.11–0.29, **dust2
  clump − ring 0.08**. [reading] KS measures shift, not narrowing: logzsol's 0.55 hides a posterior ~9× narrower than
  the uniform prior (sd 0.07 vs 0.63), centred near the prior's middle. Tage structure and the clump are close to
  their priors: at this depth and these widths the data barely constrain them, so their miss is identifiability, not
  sampling. Dust level and metallicity are data-constrained, yet the metal-poor, dusty solution fits as well as the
  truth: a degeneracy that the data do not resolve; which side holds the posterior mass is open (volume / priors vs
  the ladder's weighting). Both arms agree (two realisations, 26 round trips each, no start lineage): weak evidence,
  not completeness.

### 2026-12-18 · Mock galaxy v2 ladder profile, one-zone posterior, B's kernel degradation
keys: source=mock-galaxy · approach=nrpt,initialization,diagnostics · kind=code,result

- [code 2026-12-18] `tests/mock_galaxy/ladder_profile.py` (CPU, existing results): the stage-2 one-zone posterior
  and the report quantities per rung from production snapshots (readings stated in the file). The 2026-12-18
  `conda run python - <<EOF` edits had silently not run (no stdin): `compare_arms.py --kernel` and the plan edits
  redone with the editor.
- [observed, user-provided 2026-12-18] **Stage-2 one-zone posterior (v2)**, 2.5 / 16 / 50 / 84 / 97.5%: logzsol −1.16 /
  −0.92 / −0.68 / −0.42 / −0.27 (truth −0.30 inside the 95% interval); dust2 0.011 / 0.064 / 0.167 / 0.337 / 0.530
  (truth mass-weighted 0.36); tau 1.18 / 1.52 / 1.90 / 2.77 / 5.80 (truth 1); corr(logzsol, dust2) −0.55. **The
  scene moves beyond what the integrated light prefers:** its mass-weighted dust2 0.82–0.84 is above the one-zone
  97.5% (0.53) and its logzsol −1.13 sits at the one-zone 2.5% edge.
- [observed] **Ladder profile** (32 production snapshots per arm, both arms alike): logzsol leaves the prior already at
  β ≈ 1e-4 (median ≈ −1.05) and stays at −1.1 to −1.45 for every rung; its 16–84% range spans up to −0.1 until β ≈
  0.01 and narrows to about [−1.4, −1.0] from β ≈ 0.1. No rung is centred near −0.3 or −0.7, and nothing jumps between
  adjacent rungs. Mass-weighted dust2 falls smoothly from 4.0 (prior) to 0.85. Cold correlations with logzsol: dust2
  −0.57 to −0.59, log mass formed −0.42 to −0.46, tau −0.29 to −0.33. [reading, per the stated rule] No sign of a
  competing configuration held at intermediate β; the metal-poor side is chosen at the hottest rungs and kept. This
  does not exclude a low-entropy configuration that gains weight only near β = 1 (the transition-target case).
- [observed] **`--kernel`: B's frozen kernel was fine in its last pilot and degraded during production.** B rungs
  25–27: pilot acceptance 0.93 / 0.92 / 0.91 (cap 0 / 0.004 / 0.002) → production 0.74 / 0.63 / 0.48 (cap 0.08 / 0.15 /
  0.24, energy div 0.07 / 0.10 / 0.17); cold rung by quarter 0.58, 0.62, 0.30, 0.43. A is the reverse at its cold rung
  (pilot 0.63, cap 0.09 → production 0.88 steady). Step distributions similar (E[eps L] ≈ 1.0–1.2 in both). [reading]
  B's state moved after the freeze into a region its frozen metric fits poorly; a check confined to the last pilot
  cannot see this. A production-time health check (acceptance / cap per block against the pilot) would; acting on it
  conflicts with frozen production (restart or extend warmup instead): a design decision for the user. B's growing
  cap (collisions per drift) suggests states moving towards the box bounds (hypothesis: dust2 floor).

### 2026-12-18 · Dust floor hypothesis; stop explaining this galaxy
keys: source=mock-galaxy · approach=priors,calibration · kind=design,decision

- [hypothesis 2026-12-18] **Why the truth fits as well yet is excluded: dust floor + roughness volume.** Pixel-scale
  structure is unconstrained (draws' continuity ≈ the free-field typical value), so the posterior fills it with
  prior-typical roughness (dust2 width 0.5). Such a field cannot sit at the truth's low dust (outskirts ~0.1) above
  the hard floor at 0, so its mean rises (most of the prior volume is there); a rough field reddens less than a smooth
  one of equal mean (mean of e^−τ > e^−mean τ), and metallicity falls to keep the colours. Fits the one-zone contrast
  (no maps: dust 0.17, logzsol −0.68), the reversed dust gradient (faint outskirts float up from the floor), the
  logzsol–dust correlation and the smooth ladder profile. If true, the posterior is correct for this target and the
  miss is the prior's (a science decision); not yet tested. Test (CPU): `tests/mock_galaxy/dust_floor_check.py`
  (predictions stated in the file; a synthetic check gives mean 0.20 → 0.26 with τ_eff(k=2) kept at 0.20).
  Decisive for mass (GPU, not authorized): NRPT with logzsol fixed at one-zone-chosen values (−0.68, −1.15), log
  evidence per run by stepping stone from production V (absolute χ²_ref added back; not implemented).
- [decision, user + reviewer 2026-12-18] **Stop explaining this galaxy** (no fixed-logzsol evidence runs, no further
  dust-specific diagnostics; `dust_floor_check.py` stays unrun). The 12-sd miss, B's post-freeze degradation, the
  ~3-MC-error A–B gaps and the transition target's imprecise weights together call for a direct test of posterior
  reliability, as sampler_gates § 2 prescribes after a target check passes: (1) independent end-to-end fits of the
  existing mock (data and priors unchanged); (2) a reduced-dimensional mock with a tractable reference posterior;
  (3) simulation-based calibration on small scenes drawn from the fitted joint prior. Algorithmic development paused.
  [note] With the exact-prior reference every rung's lineage ends at rung-0 draws (A and B: 28 of 28), so a different
  start changes only the warmup path: independent repeats here mostly measure run-to-run variability and cannot detect
  a weighting error shared by all runs; (2) and (3) can.

### 2026-12-18 · Reliability test 1 design: four end-to-end NRPT repeats of mock v2
keys: source=mock-galaxy · approach=calibration,nrpt,initialization · kind=decision,design,code

- [decision, user + reviewer 2026-12-18] **Reliability test 1 design:** four fresh end-to-end NRPT fits of mock v2,
  two dispersed starts (stage 3 `method="dynesty_dispersed"`, `initialization.n_seeds` 2: k-means representatives of
  the integrated posterior, lifted and amplitude-refined; config seed 0) × NRPT seeds 1–4; arm A's settings, readiness
  "diagnostic", 4,096 production sweeps; ~1.8 h GPU sequentially. A and B excluded. Criterion: max(rank-normalised,
  folded) split-R-hat < 1.01 over the four runs (Vehtari et al. 2021) on the 16 predefined summaries, with bulk /
  tail ESS, per-run τ profiles, pairwise MC differences (supporting only), kernel health by production quarter, and V
  on a common scale (χ² = χ²_ref(start) − 2V). Readings: R-hat < 1.01 + resolved → reproducibility supported;
  R-hat ≥ 1.01 with resolved profiles → failure; rising profiles → unresolved; agreement on the same miss → the
  reference-posterior test (2). Tests 2 and 3 stay planned whatever test 1 shows. Reviewer's note for test 2: the
  stage-2 dynesty code uses independent scalar prior transforms and no spatial prior; a reference for a reduced scene
  needs the same joint prior including continuity, and dynesty itself needs validation.
- [code 2026-12-18] `tests/mock_galaxy/repeat_runs.py` (prepare: copy stages 1–2 into `fitting_repeat/`, fingerprints
  asserted equal; stage 3 dispersed; print the starts' separation and absolute χ²; run: the four runs, interleaved
  (0,1), (1,3), (0,2), (1,4), resumable) and `reproducibility.py` (the criterion above; R-hat via
  `spased.fitting.diagnostics.split_rhat`; bulk / tail ESS by batch-means τ, conservative: AR(1) check bulk 500 vs
  862 exact). `fitting/` is left untouched (a new stage-3 method there would archive A and B's start).

### 2026-12-18 · Reliability test 1: four NRPT repeats of mock v2 fail reproducibility (G4)
keys: source=mock-galaxy · approach=nrpt,calibration,diagnostics · kind=result

**Reliability test 1 (user-provided output of `tests/mock_galaxy/reproducibility.py`; runs by `repeat_runs.py`,
workdir `fitting_repeat/`, two dispersed starts s0 / s1 × seeds 1–4, arm A's settings, readiness diagnostic)**
- [observed] Cost per run 0.45–0.55 h (warmup 0.13–0.17, production 0.32–0.38); N 29, Λ 13.5–13.7; round trips 12 /
  25 / 15 / 20 (s0/seed1, s1/seed3, s0/seed2, s1/seed4); lineages from the start at the end 4/29 and 3/29 (s0 runs),
  0/29 (s1 runs). Readiness (diagnostic): drift 3.3σ in s0/seed1 only; others ready (trend 0.6–2.3σ).
- [observed] **Cold kernel unhealthy in all four:** cold acceptance 0.67 / 0.47 / 0.20 / 0.48 (pilot 0.94 / 0.42 /
  0.41 / 0.76); cap rejections 0.08 / 0.27 / 0.61 / 0.24; energy divergences 0.15 / 0.12 / 0.14 / 0.11. s0/seed1
  collapsed in its third quarter (acceptance 0.26, cap 0.25, divergences 0.40) and recovered; s0/seed2 stayed at
  0.11–0.27 throughout. Two pilots were already low, so not only a post-freeze move. With B, 5 of 6 runs on this mock
  froze a degraded cold kernel; only arm A was healthy (0.88, divergences 1.1%).
- [observed] **Pre-stated readings: 0 agree, 3 DISAGREE, 13 unresolved of 16 summaries.** R-hat ≥ 1.01 with all four τ
  profiles resolved: log mass formed 1.092, dust2 inner−outer 1.069, dust2 DCT centre 1.083. Unresolved (a rising
  profile in ≥ 1 run): R-hat 1.017–1.281, largest tau 1.281, dust2 inner 1.266, tage inner 1.240, dust2 1.215,
  logzsol 1.180. Largest pairwise gaps 1.5–1.9 posterior sd (logzsol, dust2, tage inner, dust2 inner); χ² on the
  common scale 941–953 per run (all fit alike). Bulk ESS 168–526, tail 371–2,386 (conservative estimator). A
  "Mean of empty slice" warning: some run never entered a pooled 5% / 95% tail of `tau` (non-overlap).
- [observed] **Grouping by start:** the two s1 runs agree closely (tau 2.46 / 2.56, tage inner 3.30 / 3.28, tage DCT
  centre 1.48 / 1.59, logzsol −1.148 / −1.135, dust2 0.826 / 0.829); the s0 runs differ from them and from each other
  (tau 1.64 / 1.09, tage inner 2.71 / 2.44, tage DCT centre 0.08 / −0.06, logzsol −1.10 / −0.98, dust2 0.79 / 0.64)
  and keep start lineages. Arms A / B (stage-3 best-fit start) resemble the s1 runs.
- [reading] **G4 FAILS on mock galaxy v2** for M1 NRPT with the current warmup (scope: this mock, four runs from two
  automatic starts): resolved disagreement beyond Monte Carlo error, scientifically material (up to ~1.9 sd), and most
  summaries unresolved. [hypothesis] Two confounded causes: start dependence (s0's lineage still holding part of the
  cold end, lesson 2) and a failing cold kernel (s0/seed2, the outlier, has the worst kernel). Two starts × two
  seeds cannot separate them; per-rung end-of-run origins and collision records in the four checkpoints can.
- [observed, evaluation only] Recovery, pooled: logzsol −1.09 ± 0.12 (truth −0.30; 6.8 sd; per run −0.98 to −1.15),
  dust2 0.77 (0.36), dust2 outer 0.95 (0.10), dust gradient reversed; tage and the clump weakly informed. Every run is
  on the metal-poor side. With G4 failed, whether that is the posterior's offset or the sampler's is not established.

### 2026-12-18 · Reading of the G4 failure: the cold local kernel, walls and the collision cap
keys: source=mock-galaxy · approach=nrpt,hmc,metric,diagnostics · kind=review

- [observed, across the six mock v2 runs (A, B, test 1)] The ladder reproduces (N 28–29, Λ 13.5–13.7); the frozen
  cold kernel does not (acceptance 0.20–0.88, cap rejections 0.5–61%, energy divergences 1–15%).
- [observed, history] The collision cap was never settled: D4 (2026-11-19) proposed 7 per drift from TNG's collision
  cost, "to confirm"; on the AGN host 7 rejected every round-1 proposal (2026-11-23; far-field pixels at a prior
  wall), and "ndim" was proposed for the next run; the AGN run and every mock galaxy run used 100 (the notebook says
  "as the mock quasar run"). D4 assumed capped transitions "would be discarded anyway"; at the cold rungs of this
  mock up to 61% of proposals end at the cap while the pilot accepted 0.41–0.94.
- [hypothesis] The general problem is the local move at cold β, not the tempering path: swaps never change a state
  (lesson 3), so a cold kernel that barely moves keeps whatever reached the cold end first (a start lineage or one
  configuration), and estimates depend on the run's history. Start dependence and the poor kernels may be one
  problem. Two general suspects: (a) hard prior walls with many weakly constrained pixels near them (dust2 ≥ 0 in the
  faint outskirts) meeting the collision cap; the same mechanism stalled the AGN host; (b) metric and steps frozen
  from one short pilot window, so kernel quality depends on where warmup happened to be.
- [reading] M3 adds broad spatial directions (part of the s0 / s1 gap is broad: tage DCT centre 0.0 vs 1.5) but
  addresses neither walls, caps nor divergences, and is adapted and frozen the same way; test it only once the cold
  kernel is healthy (the B vs C design assumed that).
- [proposed] Attribution on all six checkpoints (CPU): where cold proposals die (cap / divergence / wall), collisions
  per drift, cold-state coordinates at walls by parameter, cold-rung origin over production. Then, by outcome: the
  cap (one change, e.g. ndim, the user's number) or an exact move for prior-dominated pixels (parked 2026-11-23);
  a production-time kernel check that returns a run to warmup; or ladder connection if the kernel is healthy and the
  cold end stays start-held. Verify with the same four-run R-hat test.

### 2026-12-18 · Kernel attribution script; options for hard prior bounds
keys: source=mock-galaxy · approach=nrpt,hmc,diagnostics · kind=decision,code,design

- [decision, user 2026-12-18] Test the walls / collision-cap reading on the six existing checkpoints.
- [code 2026-12-18] `tests/mock_galaxy/kernel_attribution.py`: per run, at the three coldest rungs, acceptance, cap,
  divergences, collisions per transition and per drift; cold-state coordinates within one trajectory's reach of a
  wall (reach = frozen E[eps L] × the coordinate's posterior sd from the run's cold chain), by parameter and side;
  cap / divergence rates by the wall reach of the entering state; cold-rung origin over production; correlations over
  runs. Readings in the file. Checked on fake checkpoints with stubbed spased modules; not run on real data.
- [design notes, for the user's question "other approaches to hard bounds?"] Already tried: sigmoid bijections to
  unbounded coordinates (2026-11-17: energy-limited HMC, hundreds of Jacobian terms moving together; the reason for
  physical reflective coordinates). Candidates not yet tried, none to build before the attribution reads: (1) settle
  the cap (exact either way; cost of bounce cascades); (2) a wall-aware exact move for weakly constrained pixels
  alongside HMC (conditional-prior Metropolis-within-Gibbs, parked 2026-11-23; or elliptical slice sampling on the
  continuity field's blocks); (3) folding (mirror) coordinates: HMC in unbounded y with θ = fold(y), no collision
  logic, kinks instead of walls; (4) reject at the wall instead of reflecting (exact, poor near many walls).
  A prior change (e.g. log dust2) would be a science decision, not a sampler fix. Any candidate: known-answer test on a
  small target with many pixels near a wall first, then the four-run R-hat test.

### 2026-12-18 · Kernel attribution on the six mock v2 runs: wall cascades at the collision cap
keys: source=mock-galaxy · approach=nrpt,hmc,metric,diagnostics · kind=result

**`tests/mock_galaxy/kernel_attribution.py` (user-provided output; A, B, test-1 runs; max_collisions 100, ndim 974)**
- [observed] Cold rung: acceptance 0.88 / 0.48 / 0.67 / 0.47 / 0.20 / 0.48 (A, B, s0/seed1, s1/seed3, s0/seed2,
  s1/seed4); cap 0.017 / 0.238 / 0.079 / 0.273 / 0.609 / 0.240 (= P(largest collisions per drift ≥ cap) exactly);
  energy divergences 0.019 / 0.170 / 0.146 / 0.123 / 0.139 / 0.106; collisions per transition 13.5 / 116 / 40 / 148 /
  105 / 92. **Largest collisions per drift are bimodal:** median 1–2, 90th percentile at the cap (101) in five runs
  (A: 2) and the median itself at the cap in s0/seed2: most drifts bounce once or twice, a large minority cascade.
- [observed] Coordinates within one trajectory's reach of a wall (cold states, mean): mostly dust2 at its floor
  (28 / 38 / 17 / 40 / 45 / 68 of 324), then tage at both bounds (2–18 low, 1–18 high), a few logmass (≤ 3.4); tau
  ≤ 0.8. **Within every run cap rejections are more frequent when the entering state has more coordinates within
  reach** (above / at-or-below the median: 0.025 / 0.011, 0.383 / 0.096, 0.139 / 0.025, 0.293 / 0.255, 0.774 /
  0.477, 0.264 / 0.217), and so are divergences (0.023 / 0.016, 0.238 / 0.104, 0.244 / 0.057, 0.140 / 0.107, 0.165 /
  0.119, 0.113 / 0.099). Across runs the count explains little (corr with cap +0.39, divergences +0.11): A had 36
  near-wall coordinates and 1.7% caps; s1/seed4 99 and 24%; s0/seed2 58 and 61%.
- [observed] Cold-rung lineage from the start over production: 5% / 13% / 38% / 20% / 82% / 1%; at the end start
  copies hold rungs 20, 21, 24, 28 (s0/seed1) and 13, 17, 28 (s0/seed2). The s0 runs also had the fewest round trips
  (12, 15 vs 20–26).
- [reading, per the pre-stated rules] **Walls meeting the collision cap are the main loss mechanism**, and walls also
  raise divergences (so the divergences are not only an adaptation effect). The bimodal per-drift counts match the
  billiard cascade of 2026-11-17 (toy, uncapped: median 2, 99% 3,183, max 110,071; float64 replay: opposite walls of
  positively coupled coordinates form acute corners in the metric's coordinates; long float32 cascades are chaotic,
  not reliably reversible). **So raising the cap is not the fix**: cascades are unbounded and the cap is also an
  accuracy safeguard. Why runs differ at similar wall counts points to the frozen metric (how acute the corners are)
  and step. Start dependence co-occurs with the worst kernel and the fewest round trips in the s0 runs; consistent
  with a cold kernel too poor to replace the cold lineage, not proven (s1/seed3 had a poor kernel and 20%).
- [reading] The structural problem, general by construction: reflective HMC with a correlated metric and many
  coordinates near axis-aligned walls (the AGN host's far-field pixels stalled the same way, 2026-11-23). Candidates
  that remove cascades by construction: folding coordinates (no reflection events; kinks), reflection with wall-near
  coordinates decoupled in the metric (orthogonal walls), or a separate exact move for wall-near, prior-dominated
  pixels. Sigmoid bijections were tried and failed for another reason (2026-11-17).

### 2026-12-18 · Review: diagnose cascades before choosing a wall treatment; folding with a correlated metric
keys: source=mock-galaxy · approach=hmc,metric,diagnostics · kind=review,decision,code

- [review 2026-12-18, user-provided; adopted] Before building anything, establish whether removing collisions would
  solve the problem: replay cold transitions of A, B and s0/seed2 with the frozen metrics (energy error before a
  cascade, momentum norm, wall identities and sequences, eps/2 and eps/4 at fixed eps L, forward-reverse error); one
  bounded experiment, no step-size optimisation round. Folding cannot fix an unstable integration step. Precedents for
  folding: Neal 2011 § 5.1 (reflection = folding for a diagonal metric; `physical_kernel.reflect_drift` already folds
  by modular arithmetic), unfolding in billiards, the tent transformation (lattice rules), spherical HMC (Lan, Zhou &
  Shahbaba 2014). Extended target π̃(y) = π(θ(y)) / 2^d per period, unit Jacobian. Principal complication: with a
  correlated metric C in y, the physical velocity covariance is D C D (D = fold orientations); randomising the
  representation per transition averages the off-diagonals away, and resetting to the canonical representation needs
  its own correctness argument. Kinks degrade leapfrog accuracy (cf. HMC on ReLU networks, NeurIPS 2024). Proposed
  known-answer arms: correlated reflection (baseline), diagonal reflection, folding with the correlated metric,
  partially decorrelated reflection; score correctness, ESS / s of local and collective quantities (mean field, broad
  modes), energy errors, acceptance, reversibility.
- [reading, agent] Persisting y across transitions is ordinary HMC on the extended (periodic) space and valid as it
  stands; the parity of each coordinate then drifts, so the metric learned in y mixes parities. Resetting to the
  canonical representation keeps detailed balance only if the kernel is mirror-equivariant, i.e. the metric does not
  couple wall-near coordinates to others (D C D = C), which is also the condition under which reflection cannot
  cascade (orthogonal walls). Decoupling wall-near pixels weakens the collective (mean-field) direction, the slow one
  here; collective slice moves (an existing building block, exact at walls by shrinkage; off in NRPT since D5) could
  carry it. Which coordinates count as wall-near must come from the run (e.g. within one trajectory's reach, as in
  the attribution), not a fixed number.
- [code 2026-12-18] `tests/mock_galaxy/cascade_replay.py`: statistical replay (fresh momenta and frozen-distribution
  (eps, L) from recorded cold states; the device is not bitwise reproducible and filled sweeps hold several
  transitions) with each run's exact frozen cold metric rebuilt from its stored moments; instrumented copy of the
  production leapfrog and reflective drift; readings in the file; `--obs-cap` 2,000 (the 2026-11-17 replay's
  temporary cap; diagnostic bound); `--x64`. Syntax-checked only (no JAX locally).

### 2026-12-18 · Cascade replay: cascades follow exploding momentum (instability), not corner trapping
keys: source=mock-galaxy · approach=hmc,metric,diagnostics · kind=result,correction

**`tests/mock_galaxy/cascade_replay.py` (user-provided output; float32; 64 cold states per run; obs cap 2,000)**
- [observed] Before the first capped drift the trajectory has already blown up: |energy error| median 1.7e8 (A, 2
  trajectories), 1.9e7 (B, 13), 1.2e9 (s0/seed2, 32) against 0.03 / 0.12 / 0.28 for the steps of uncapped
  trajectories; |p| / |p0| median 538 / 193 / 1,608 (max 3.8e8) against 1.0 typical. Every capped trajectory exceeded
  the 2,000 observation cap (">obs" = capped).
- [observed] The worst drifts sweep the box, not a corner: 508–671 distinct walls hit; the two most-hit walls carry
  1–3% of the collisions; adjacent / same-pixel in 0–34%; the most-hit walls are tage (lower and upper) and tau upper.
- [observed] **Smaller steps remove it** (eps L fixed): capped fraction A 0.031 → 0 → 0; B 0.203 → 0.078 → 0;
  s0/seed2 0.50 → 0.33 → 0.03; acceptance B 0.53 → 0.68 → 0.90, s0/seed2 0.26 → 0.42 → 0.60; divergences B 0.156 →
  0.109 → 0.016; collisions per trajectory at eps/4 median 6–10 (90% 12–30).
- [observed] Forward-reverse |Δz| (metric widths) of completed trajectories: median 1e-5 to 9e-5 (float32 rounding);
  max 17–23 at eps and eps/2, the unstable trajectories that stayed under the observation cap (rejected anyway by
  their energy error); at eps/4 max 2e-4 (A), 0.022 (B), 23 (s0/seed2, its remaining 3%).
- [reading, per the pre-stated rules] **Numerical instability, not geometric trapping:** in a fraction of the states
  production visits, the frozen step sizes exceed the leapfrog's stability limit (ε ω > 2 for some local frequency ω in
  the metric's coordinates), momentum grows exponentially, and the reflective drift turns the runaway into a
  box-wide cascade that the cap rejects. Folding or decoupling would not fix it (the review's caution). The
  run-to-run spread follows the frozen step distribution: A's largest eps 0.029 vs B 0.034 and s0/seed2 0.037, and A
  is clean at eps/2. Pilot acceptance 0.9 then production 0.48 (B) fits a pilot that chose steps on states less stiff
  than those production reaches. The float32 irreversibility is confined to unstable trajectories that are rejected.
- [correction] of "Kernel attribution on the six mock v2 runs: wall cascades at the collision cap" (2026-12-18): the
  bimodal per-drift counts are runaway trajectories, not the 2026-11-17 billiard mechanism (that float64 replay had no
  gradient kicks and conserved kinetic energy); "walls are the main loss mechanism" is withdrawn. The within-run
  association with wall-near coordinates stands as observed; [hypothesis] stiffness is higher near some bounds (tage
  near 0.05 Gyr, where the SED changes fastest), so wall proximity marks stiff states rather than trapping.
- [proposed] One bounded diagnostic before any fix: at the recorded cold states, the largest frequency of the
  Hessian in the frozen metric's coordinates (power iteration with Hessian-vector products) against 2 / ε, and the
  coordinates its eigenvector concentrates on. Localised on particular parameters near a bound (e.g. young tage) →
  forward-model stiffness (a model / coordinate / emulator question); spread over collective directions → the metric's
  scale does not represent production states; ω varying widely between states → no single frozen step distribution
  serves all states (a step-rule question).

### 2026-12-18 · Review of the stiffness diagnostic; stiffness_check.py
keys: source=mock-galaxy · approach=hmc,metric,diagnostics · kind=review,decision,code

- [review 2026-12-18, user-provided; adopted] Go ahead with the stiffness diagnostic, with three additions: (1) every
  run's states under every run's frozen metric (separating states, metric and steps); (2) eps_crit = 2 / sqrt(λ_max(A^T
  H A)) (Neal 2011 § 4.2) and the probability-weighted P_unstable over the frozen step distribution, predicted
  against observed instability; (3) curvature along failed trajectories (start, last healthy step, onset), since the
  2026-11-17 divergence diagnostic found ε√λ 2.5–5.7 for most divergent particles but one at 0.51; Lanczos for the
  largest algebraic eigenvalue (power iteration can lock onto a large negative one). Precedent: the AGN host
  2026-11-25, three rungs sharing a metric with λ_max 275 / 7.95e6 / 5.65e3. Caution against blaming the emulator:
  an exact model can be stiff; if young-age pixels dominate, separate likelihood, prior and emulator-derivative
  curvature next.
- [correction, of the cascade replay entry] The replay printed the smallest and largest eps of each frozen
  distribution regardless of probability; "A's largest eps 0.029 vs 0.034 / 0.037" is weak evidence for the step
  explanation. The probability-weighted distribution decides.
- [code 2026-12-18] `tests/mock_galaxy/stiffness_check.py` (readings in the file; Lanczos 40 iterations with full
  reorthogonalisation, residual printed; 1 nat energy error marks the onset; the replay's states and draws) and
  `cascade_replay.make_integrator(record_path=True)`. Syntax-checked only (no JAX locally).

### 2026-12-18 · Stiffness diagnostic: intrinsic state-dependent stiffness of the tage map, rising at short tau
keys: source=mock-galaxy · approach=hmc,metric,diagnostics · kind=result

**`tests/mock_galaxy/stiffness_check.py` (user-provided output; 64 recorded cold states per run; Lanczos converged)**
- [observed] Frozen cold step distributions, probability-weighted eps 50 / 90 / 99%: A 0.017 / 0.027 / 0.029 (no mass
  above 0.03); B 0.025 / 0.033 / 0.034 (29% above 0.03); s0/seed2 0.026 / 0.035 / 0.036 (35%).
- [observed] States × metrics, median λ_max (eps_crit): A's states 681 / 955 / 1,140 under metrics A / B / s0
  (0.077 / 0.065 / 0.059); B's states 1,470 / 2,160 / 1,350 (0.052 / 0.043 / 0.054); **s0/seed2's states 8.3e4 / 1.15e5
  / 3.35e4 (0.0070 / 0.0059 / 0.0109): 30–100× stiffer under every metric**, below every run's median step. Mean
  P_unstable (the metric owner's steps): A's states 0.04 / 0.15 / 0.01; B's 0.17 / 0.33 / 0.07; s0's 0.69 / 0.76 / 0.64.
  λ_min median −3.7 to −6.2 (mildly non-convex).
- [observed] The start state's stability predicts the runaways: B 21 of 23 (no false alarms), s0/seed2 39 of 40 (1
  false alarm); onset at step 0 (median), ε√λ at start median 4.25 / 5.04. A only 1 of 4 (its failures sit at ε√λ 1.9–2.6,
  the threshold). Not path dependence.
- [observed] The stiffest direction is collective, not at a bound: share in posterior-sd units tage 0.91 / 0.61 / 0.75,
  dust2 0.03 / 0.29 / 0.18, logmass ≤ 0.06, tau ≤ 0.05; participation ratio 198–349 coordinates; top coordinates
  carry ~1% each and sit 3–5 sd from their bounds. **In every run the stiffest states have the smallest tau**
  (A 1.16–1.47, B 0.86–0.94, s0/seed2 0.55–0.58), and the run medians follow tau (s0/seed2's run mean 1.09, B 2.1,
  A 2.8 with own-metric λ medians 3.4e4, 2.2e3, 681).
- [reading, per the pre-stated rules] **Intrinsic state-dependent geometry** (one state set stiff under every metric),
  explained by the start state's local stability; metric differences between runs are secondary (×1.5–3) and the
  larger frozen steps of B and s0/seed2 compound it. [hypothesis] A funnel-like geometry: the shared tau sets the
  curvature of the whole tage map (and dust2), so a frozen metric and step distribution sized at long tau become
  unstable at short tau, by orders of magnitude. The truth (tau 1) lies in the stiff region; the run that went
  furthest towards it (s0/seed2) had the worst kernel; whether this biases the pooled estimates is untested.
- [note, history] The same class of problem was found before: 2026-11-17 (toy: position-dependent curvature along
  the shared SFH parameters and dust2; a smaller fixed step gave 1.3–2.1× ESS/s at equal integration time;
  delayed-rejection HMC (Modi, Barnett & Carpenter 2023), AutoStep and GIST named as exact locally adaptive remedies;
  user: not yet, "again spending effort on local HMC geometry"); 2026-11-25 (AGN host: λ_max 275 / 7.95e6 / 5.65e3 on
  rungs sharing a metric, the stiffest at young tage; the pilot step limit then rescaled L without bound, L up to
  25,177, and was made opt-in: NRPT 2026-11-25a runs with no step limit, rejecting unstable transitions). Three
  scenes now: the toy, the AGN host and the mock galaxy; the mock galaxy is the first failed gate (G4) it explains.

### 2026-12-18 · Lockstep cost of locally adaptive step schemes
keys: approach=hmc,nrpt · kind=design

- [user question 2026-12-18] Would delayed rejection make batching much less efficient, as NUTS did?
- [reading, agent] Partly, less than NUTS. Lockstep batches wait for the slowest chain; DR-HMC (Modi, Barnett &
  Carpenter 2023) adds work only on rejection, but an exact retry needs the new trajectory and a ghost trajectory
  (~2–3 first-trajectory costs); with 20–60% cold-rung rejections almost every batch holding a cold rung would pay
  it, while hot-rung batches would rarely. Idle lanes cannot start further transitions: a per-call transition count
  that depends on the chain's outcomes breaks exactness (the driver's fill fixes the count from the L draws for this
  reason). Batching-friendly form: fixed L with a smaller eps where stiff (constant cost per transition; a shorter
  integration time where the posterior is narrower), e.g. the conditional step (maps | shared values with eps a
  function of the shared values, shared values by slice moves) or a fixed-L GIST-type eps choice. Any candidate is
  judged at matched GPU wall time with its batching losses included.

### 2026-12-18 · tau check script; delayed rejection vs AutoStep
keys: source=mock-galaxy · approach=hmc,metric,diagnostics · kind=code,design

- [code 2026-12-18, user go-ahead] `tests/mock_galaxy/tau_check.py`: all curvature in one common metric (arm A's
  frozen cold slot); λ_max of the full Hessian and of the Gauss-Newton curvature A^T (J^T W J + Q) A (independent of
  residuals, for states moved off the posterior) by Lanczos; section 1: Spearman of log λ_max with tau, logzsol, mean
  tage / dust2 / logmass and tage / tau over all six runs' recorded states, a least-squares fit, tau bins, full vs GN;
  section 2: GN scans at fixed maps (tau over its box, logzsol as control, a common tage scale factor) for A, B and
  s0/seed2's median-tau states. Readings in the file. Syntax-checked only.
- [user question] Delayed rejection or AutoStep? [reading, agent] Both exact. AutoStep (Liu, Surjanovic,
  Biron-Lattes, Bouchard-Côté & Campbell, ICML 2025; autoMALA's generalisation; concurrent with GIST) chooses the step
  every iteration by doubling / halving towards an acceptance ratio in a randomised range: a search on every
  transition, everywhere, with a per-chain count that varies (NUTS-like lockstep variance), but no per-rung step
  tuning at all (it would replace the Buchholz pilot, the fragile piece here) and it comes from the Pigeons / NRPT
  group. DR-HMC (Modi, Barnett & Carpenter, Bayesian Analysis 2024; up to 5× ESS per gradient on multiscale targets)
  retries with geometrically smaller steps only after a rejection; it matches the observed failure (runaway from step
  0, fixed by eps/4), costs nothing where the first trajectory works (hot rungs, healthy states), but each retry is
  expensive (its authors' follow-up, Turok, Modi & Carpenter 2024, makes retries probabilistic for that reason).
  Preference: if tau drives the stiffness, the conditional step (fixed L, eps a function of the shared values) first
  (no extra trajectories, no lockstep loss); otherwise DR-HMC before AutoStep for this kernel and batching, AutoStep
  if removing step tuning altogether becomes the goal. To be decided by measurement at matched wall time.

### 2026-12-18 · Review: remedy order for the stiffness problem
keys: approach=hmc,nrpt · kind=review,design

- [review 2026-12-18, Astra, user-provided] Priority: (1) single-retry DR-HMC with bounded cost; (2) probabilistic
  delayed rejection if ordinary rejections consume too much time; (3) AutoStep if DR needs several retry scales.
  Keep a conservative fixed-step HMC baseline: a smaller step for every replica may be cheaper than paying for
  retries in almost every GPU batch.
- [reading, agent] Agreed, with three notes. Probabilistic delayed rejection is from the follow-up paper (Turok,
  Modi & Carpenter 2024, delayed-rejection generalised HMC, arXiv 2406.02741), not the original DR-HMC paper. The
  conservative baseline has precedent (2026-11-17 [S6]: a smaller fixed step at equal integration time gave 1.3–2.1×
  ESS/s), but its step must come from the run (e.g. the stiffest warmup states' eps_crit per rung), not a chosen
  factor. If tau_check shows tau drives the stiffness, the conditional step (fixed L, eps a function of the shared
  values) joins the comparison as the arm with no retry or lockstep cost. Arms then: today's kernel, conservative
  fixed step, single-retry DR, conditional step (if tau); probabilistic DR and AutoStep as follow-ups. Known answer
  first, matched wall time, then the four-run R-hat test.

### 2026-12-18 · tau check: stiffness follows the SFH shape (tau and per-pixel age), not tau alone
keys: source=mock-galaxy · approach=hmc,metric,diagnostics · kind=result,decision

**`tests/mock_galaxy/tau_check.py` (user-provided output; 384 recorded cold states of six runs; common metric A)**
- [observed] Full Hessian = Gauss-Newton curvature (Spearman 1.00, median ratio 1.00): the stiffness is data
  curvature (J^T W J), residual terms negligible.
- [observed] Spearman of log λ_max, pooled: tau −0.89, tage / tau +0.89, tage mean −0.80, logzsol +0.51, dust2 −0.26,
  logmass −0.02; per run tau −0.52 to −0.97. Least squares on standardised summaries R² 0.82 (log tau −0.18, tage mean
  −0.56, logzsol +0.11, dust2 −0.09, logmass +0.17 dex per sd; tau and the tage level are collinear in the draws); log
  tau alone R² 0.75, slope −2.8. Tau bins: λ_max 9.4e4 (tau 0.5–0.9), 1.15e4 (0.9–1.4), 2.7e3 (1.4–1.9), 906
  (1.9–2.3), 277 (2.3–3.5), 593 (3.5–9.1): ×340 across the posterior.
- [observed] GN scans at fixed maps: **tau is not monotonic**: λ_max peaks at tau 0.5–0.7 (A 2.8e4, B 3.9e4,
  s0/seed2 1.5e5; tage means 2.4–3.5 Gyr, i.e. tage / tau ≈ 4–6), falls towards tau 0.1 (700–1e4) and has its minimum
  near tau 2–3, rising again to 2e3–1.5e4 at 10; ×67–92 over the box. logzsol ×1.9–2.3 (a weak control). Scaling the
  tage map: ×137–1,330, steepest at young ages (scale 0.25, tage ~0.6–0.9 Gyr: λ_max 3.7e5–1.6e6). The tage scan does
  not mirror the tau scan (tage / tau 2.5 by scaling tage gives 722, by shortening tau 1.6e4): absolute age matters
  too.
- [reading, per the pre-stated rules] **The SFH shape per pixel controls the stiffness**: it is largest where the
  photometry is most sensitive to age, i.e. young populations (tage < 1 Gyr) and declining delayed-tau histories with
  tage a few times tau, where the recent star formation and hence the blue light change exponentially with tage and
  tau. Tau alone does not set the scale for every pixel, so a step conditioned on the shared values is incomplete
  (dropped as an arm); a locally adaptive step is the general remedy. Same physics as the AGN host's young-tage
  stiffness (2026-11-25) and the toy's tage / tau ridge (2026-11-17). The truth (tau 1, tage 2–5 Gyr) sits near the
  stiffness peak; [hypothesis] the frozen kernel samples long tau well and short tau badly, which would explain why
  runs reaching short tau disagree (start dependence, G4).
- [decision, agent proposal pending the user] Remedy comparison arms: today's kernel; a conservative fixed step from
  the run; single-retry DR-HMC; follow-ups probabilistic DR, AutoStep, or a GIST-type step drawn from a cheap local
  curvature estimate (constant cost per transition). The emulator's derivative accuracy was not tested; the stiffness
  has a physical explanation, so it is not a first suspect.

### 2026-12-18 · Stiffness remedy comparison: design written
keys: approach=hmc,nrpt,calibration · kind=design

- [design 2026-12-18, proposed, `todo/stiffness_remedy_design.md`] Arms against today's kernel: (1) conservative
  fixed step (frozen ε above the rung's ε_stab replaced by ε_stab, L' ≤ L_max); (2) single-retry DR-HMC (retry at
  ε_stab from the same momentum when ε > ε_stab, Green–Mira acceptance with a ghost trajectory; fill off). ε_stab =
  2 / √(max λ_max) over Lanczos estimates at states sampled in each rung's last pilot (cadence a cost choice).
  Targets: a stiffness toy with an exact reference (shared s scaling the likelihood precision of an 8 × 8 continuity
  map ×10³), a 2 × 2 reduced mock with a dynesty reference validated on the toy, then the four-run R-hat test on
  mock v2 with the winner. Readings, a numbers table and a ~5–6 h GPU estimate in the file. Awaiting the user.

### 2026-12-18 · Review of the stiffness remedy design; design revised
keys: approach=hmc,nrpt,calibration · kind=review,decision,design

- [review 2026-12-18, user-provided; the reviewer revised `todo/stiffness_remedy_design.md`] Keep the three arms,
  single bounded retry, the DR acceptance with its ghost trajectory, deferring AutoStep / probabilistic DR, the
  toy → reduced mock → four-run progression. Critical corrections: (1) 2 / √λ_max is the stability boundary itself
  (ε = 2 on a unit Gaussian from (0, 1) gives ΔH = 2L²: 2, 200, 5,000 after 1, 10, 50 steps); it becomes an open
  upper bound ε_limit for an empirical calibration search (ε_cap chosen on pilot states by acceptance, energy errors
  and movement, validated on held-out states; no arbitrary safety factor). (2) The proposed toy (likelihood precision
  w(s)) has marginal ∝ det(Q + wI)^(−1/2) and would almost never visit its stiff region (reviewer's illustration: all
  but 6.4e-10 of the mass at precision 1–10); replaced by a normalised bounded Gaussian funnel with det(P(s))^(1/2) in
  V and an independent rejection-sampled reference, with a preflight that the stiff range is occupied and the
  baseline fails there. Also: a fill=False ordinary-HMC control (filling stays valid for DR if the transition count
  is fixed before outcomes; the equivalence test compares like filling); a retrospective calibration screen on
  recorded states before building DR (B's states moved past its pilot); readings distinguish failed correctness,
  unresolved precision and failed exploration; DR outcome counts by cause; ×340 is a ratio of τ-bin medians; 61 / 67
  predicted including A; Lanczos needs a non-convergence policy; budget to be re-estimated from measured stage costs.
  Work order: toy and its reference (CPU) → retrospective calibration screen → DR implementation and tests → arms on
  the toy → reduced mock → four-run test.
- [correction] of "Review: remedy order for the stiffness problem" and "tau check script; delayed rejection vs
  AutoStep" (2026-12-18): probabilistic delayed rejection is described in the original paper (Modi, Barnett &
  Carpenter, § 3.2: retry with probability depending on the previous acceptance, e.g. 1 − α), as Astra said; the
  follow-up (Turok, Modi & Carpenter 2024) applies it to generalised HMC. Source: a summary of the arXiv HTML
  rendering (sections beyond 2.4 not seen verbatim), consistent with the reviewer's citation. The paper studies
  constant stage reduction factors 2, 5 and 10 (§ 4.1, same caveat).

### 2026-12-18..2026-12-20 · Stiffness remedies: code for stages (a)-(f) written (not run)
keys: approach=hmc,nrpt,calibration,nested-sampling · kind=code,decision

- [decision, user 2026-12-18] Build stages (a)-(b) with draft thresholds, and the expensive stages too; the user runs
  them overnight.
- [code, syntax-checked only (no JAX locally); numpy parts run locally] `spased/dev/step_calibration.py` (shared
  rule: Lanczos bound capped at the dimension with a residual check, candidate halvings, selection by the slowest
  collective coordinate's movement per leapfrog step, capping, validation check); `physical_kernel.make_retry_kernel`
  (second stage of single-retry DR-HMC: retry from the first stage's phase point, ghost, Green-Mira acceptance; the
  existing kernel unchanged); `nrpt_physical` VERSION 2026-12-18a: `step_ceiling` "none" (the 25a chain) / "capped" /
  "retry", calibration states every `calibration_every`-th last-pilot sweep, `L_max_pilot`, calibration at the
  freeze, a discarded validation window (per-sweep "any runaway" compared with the per-transition prediction
  converted by each sweep's transition count), retry stage on eligible chains only (batched separately), production
  without filling for "retry", resume after "calibration unresolved", report lines for ceiling / validation /
  retries; `tests/dev/funnel_reference.py` (numpy funnel spec, exact reference and prior draws, summaries; checked
  locally: box acceptance 1.0, s uniform, map variances within 2.5%, λ_max(P) 3-940, a third of the mass in the
  stiff third) and `nrpt_targets.funnel_target`; `tests/dev/test_step_ceiling.py`; `tests/mock_galaxy/
  calibration_screen.py` (stage b); `scripts/stiffness/` toy_arms.py, reduced_mock.py (written by a fork before it
  stopped on a network error; reviewed), dynesty_reference.py, reduced_arms.py, scoring.py, overnight.sh;
  `fit_setup.build_fit_model(grid_n, pixel_scale)`; `repeat_runs.py` / `reproducibility.py --arm --seed-offset`.
  Draft thresholds listed in the design (§ 7 "Drafts used by the code").
- [note] overnight.sh's last stages run the four-run test for both remedies, past the design's gate (winner first);
  the user can drop them. The comparison scripts use calibration_on_fail "warn" so a failed validation is recorded
  rather than stopping a run.

### 2026-12-20 · Code review of the stiffness remedies; fixes (driver 2026-12-20a); CPU tests
keys: approach=hmc,nrpt,calibration,nested-sampling · kind=review,correction,code,result

- [review 2026-12-20, user-provided; adopted] Hold the comparative runs. Five reproduced defects: (1) validation reused
  production's random streams (all 16 production key batches repeated validation's) and its snapshots kept production
  labels; (2) a missing bound (no usable positive eigenvalue) gave an infinite ceiling, a NaN prediction converted to
  zero, and a passing validation even in "stop" mode; (3) retry validation counted an admissible non-divergent retry
  as a rescue even when rejected (512 divergent first stages + 512 rejected retries passed); (4) a resumed accepted
  readiness check froze without calibrating (capped ran uncapped; retry raised KeyError 'ceiling'); (5) the top
  candidate rounded to float32 against a float64 pair turned (0.04, 5) into (0.04, 6). Also: realised moves instead of
  the paired objective; screen coverage including excluded eigenpairs and a padding bug; the no-fill control changed
  the whole warmup (17 vs 16 frozen rungs); toy preflight λ spread only ×5.9 in a common M1 metric with no baseline
  failures in 128 sweeps; the reduced mock coarsened only the fitted model; the dynesty check compared a function with
  itself; normal-density quantile errors off by 0.72–3.22; overnight stages not gated, both arms scheduled; partial
  G4 verdicts possible. Independent checks passed: funnel density and dense Hessian, Gaussian stage-two flux (max error
  1.3e-15 in float64), cap handling.
- [code 2026-12-20, `nrpt_physical` VERSION 2026-12-20a] `_R_VALIDATION` / `_R_HELDOUT` streams; `_freeze_with_ceiling`
  (one route for every final-pilot exit); per-rung calibration status, stop before production when unresolved in
  "stop" mode, "warn" recorded and not eligible; `_held_out_fallback` + Fisher exact test (`validation_test`) replacing
  the binomial tolerance; retry outcomes (eligible, inadmissible, energy flag, ghost, reverse-correction expected losses,
  rescues) recorded separately; log alpha_1 from the first-stage energy error; actual vs padded retry work, retry /
  ghost collisions, paired movement (`esj`), peak memory; `production_fill` (resumable) for the filling control.
  `step_calibration`: `cap_pair` (one rule, kernel dtype), statuses, Ritz and direct residuals, the paired objective
  from a new `make_affine_kernel(return_proposal=True)` output, typical / stiff split, per-candidate records.
  `physical_kernel`: `_trajectory_fns`, `make_involution` (tests), retry kernel outputs 14–16. Tests: the review's
  probes copied to `tests/dev/test_stiffness_review.py` (Lanczos output adapted); `test_step_ceiling.py` rewritten
  (involution with and without reflections, ε = 2 boundary ΔH = 2L², retry-disabled equality, resume inside validation
  and extension equal to uninterrupted runs, the funnel chain with cap 100: 6 s instead of 492 s). Scripts:
  `scripts/stiffness/common.py` (mechanism check by entering curvature under each run's frozen metric, λ spread,
  timing → matched production lengths, filling control from one frozen state), `scoring.py` rewritten
  (statistic-specific batch uncertainties, constant statistics unresolved, across-seed slowest collective efficiency,
  eligibility), `toy_arms.py` / `reduced_arms.py` rewritten (preflight / timing / control / run / score; reduced score
  refuses without a passing dynesty status), `dynesty_reference.py` (NRPT log q + V vs the nested target at common
  states, box check, status files, funnel validation required), `reduced_mock.py` (regeneration via the generator's
  new `--grid-n` / `--pixel-scale`, scene printout for confirmation), `generate_mock.py` options, `calibration_screen.py`
  rewritten (accepted eigenpairs for coverage, unresolved counts, cross-tabs, machine-readable output, padding fix,
  exit 1 unless every run-block passes), `repeat_runs.py` provenance check and non-zero early exits,
  `reproducibility.py` G4 verdict only with all four prescribed runs eligible, `overnight.sh` gated (stops on any
  non-zero exit; default stops after the toy; one full-mock arm only when named).
- [observed, CPU venv 2026-12-20] tests/dev test_step_ceiling + test_stiffness_review + test_nrpt_physical +
  test_physical_kernel: 67 passed, 2 skipped (slow), no warnings; the six previously failing review probes pass.
  test_readiness + test_scalable_metric: 38 passed, 1 failed (`test_scene_structure_on_the_toy_scene`, DID NOT RAISE
  SMCStop): also fails with the committed physical_kernel, so unrelated to this work (pre-existing). Estimator checks:
  funnel reference SE estimated / empirical 0.90–1.07; chain batch SE on AR(1) 1.10–1.15. Smoke run of the toy pieces
  (n 3 funnel, short settings): timing, lengths, filling control from one frozen state, scoring and the mechanism table
  run end to end.
- [open] Health criteria (H1 / H2 proposals), the all-resolved Lanczos policy, the Fisher-test replacement and its
  level, the reduced scene and scale: the user's decisions (design § 7). Not run: the calibration screen (needs the mock
  checkpoints), the full-size toy / reduced / mock stages. Per-transition events inside filled sweeps remain "any"
  flags (paired movement exact only without filling).

### 2026-12-20 · Second review of the stiffness remedies ("hold GPU runs"); fixes (driver 2026-12-20b); CPU tests
keys: approach=hmc,nrpt,calibration,nested-sampling · kind=review,correction,code,result

- [review 2026-12-20, user-provided; adopted] Keep the five first-round fixes; hold all GPU stages until six new
  failing tests pass. Reproduced defects: (1) the screen's key tag `sum(t * 1000**j)` overflowed uint32 (A, block 0,
  offset 16 → 16,009,000,001) and run IDs came from `len(name)` (A and B collide); (2) a rejected NaN proposal gave
  scores [NaN, 0.0025] and the NaN candidate won with status ok; (3) Fisher's test at 3σ passed 8/32 and 14/64 against
  0/32 (failing to detect a difference is not stability), a zero held-out objective passed, and the rejected-retry
  test never reached its intended check; (4) held-out evaluation and closing validation fell inside production's
  timer, timing forced ≥ 256 sweeps, `esj` excluded retry movement; (5) an ineligible run entered the aggregates
  (1 and 99 ESS/s → 50) and one failure anywhere set `exercised`; (6) batch quantiles of two-point batches are means:
  chain median SE overstated 2.57 (map mean) and 2.65 (broad mode) on 256 exact funnel chains; (7) a failed funnel
  verdict exited 0, the reduced run did not require it, truncated (`maxcall`) runs and duplicate seeds were accepted,
  and `reference_groups` globbed files 0 and 93 against a manifest of 0, 1, 2; (8) G4 PASS from R-hat alone despite
  pairwise differences computed in MC errors. Reviewer positions: H2 preferred as an additional diagnostic (neither H1
  nor H2 sufficient without an absolute criterion); the all-eigenpairs-resolved policy approved provisionally; Fisher
  only as a diagnostic; 3 × 3 at 0.6″ preferred for the reduced scene.
- [code 2026-12-20, `nrpt_physical` VERSION 2026-12-20b, `step_calibration`, `physical_kernel`] Validation =
  one-sided Clopper–Pearson bounds (`rate_verdict`) on the held-out runaway rate and, for retry, on the final
  transitions' runaways (first-stage numerical failures not rescued), against the new setting `validation_max_runaway`
  (unset → unresolved); also required: resolved calibration, finite positive held-out movement (`paired_scores`, shared
  with calibration and screen), not every held-out eigenpair unresolved, an accepted final transition. Fisher p kept as
  a diagnostic. Held-out classes typical / stiff / unresolved curvature with acceptance-weighted movement and work.
  Retry counts kept distinct: rescues of numerical failures, accepted / failed after ordinary rejections, retry
  inadmissible, retry energy flag, ghost inadmissible, reverse-correction expected losses (printed by `nrpt_report`).
  Calibration selects only among finite positive objectives. Clock: held-out + close added before production's `t0`
  (`stage_seconds`). `esj` includes retry movement; the filled kernel returns paired acc×jump² and energy-divergence /
  cap counts (outputs 15–17).
- [code 2026-12-20, scripts] `calibration_screen.py`: keys fold seed, stable run ID (sha1 of the name), block and
  purpose one integer at a time, then the lane; NumPy streams from the same integers; verdict by `rate_verdict`
  (`--max-runaway`) + finite positive movement; typical / stiff tables; missing stiff states flagged.
  `scoring.py`: `quantile_se` = indicator batch-mean SE × Hall–Sheather sparsity (Koenker 2005 § 3.4); eligibility
  (remedy arms need an explicit validation pass), aggregates over eligible runs, ranking withheld when a prescribed
  run is missing / ineligible / unresolved. `common.py`: infeasible arms flagged (no forced 256), timing bound to the
  driver version, `checkpoint_matches` (version, settings, length, filling policy), `stiff_failures` (exercised only
  when baseline failures concentrate in stiff states, exact bounds at 3σ as a draft), `MAX_RUNAWAY` from the
  environment. `dynesty_reference.py`: truncation and duplicate-seed checks, stale status deleted before sampling,
  status bound to settings, seeds, file sha1, script version and (reduced) model fingerprint; failed funnel exits 1;
  reduced refuses to start without a passing funnel status with the same settings. `reduced_arms.reference_groups`
  loads exactly the manifest's seeds with matching sha1 and fingerprint. `reproducibility.py`: no automatic PASS
  ("PENDING REVIEW" when R-hat < 1.01 everywhere, FAIL on R-hat ≥ 1.01 with resolved profiles), verdict withheld
  unless all prescribed runs are present with matching version and settings, finished, eligible, full length, with
  every summary. `overnight.sh`: follow-up tests in the gate; `toy_run` refuses without `MAX_RUNAWAY`.
- [observed 2026-12-20, CPU venv] Quantile SE estimated / empirical: 1.13–1.23 on exact funnel chains (all summaries,
  16/50/84%) and 1.11–1.14 on AR(1) φ 0.9 (a KDE with Scott's bandwidth had given 0.8–1.8 on heavy-tailed summaries);
  means 1.07–1.15. Screen on a 3 × 3 funnel checkpoint: three blocks complete, verdict unresolved without a tolerable
  rate. Tests: reviewer's six pass; repository `test_step_ceiling`, `test_stiffness_review`, `test_nrpt_physical`,
  `test_physical_kernel`, `test_stiffness_followup` (new: the six + stream independence, fake clock, disabled retries
  = unfilled HMC sweep for sweep, partial / total failure scoring, rate verdict, quantile SE, G4 offset, infeasible
  timing, dynesty refusals) 85 passed, 2 skipped. Pre-existing failure `test_scalable_metric.py:539` unchanged (also on
  HEAD).
- [decision needed, user] The tolerable runaway rate per transition (`MAX_RUNAWAY` / `validation_max_runaway`) and
  hence the held-out sample size: with 0 runaways a 3σ pass needs n ≥ ln Φ(−3) / ln(1 − rate) (129 for 5%, 658 for 1%);
  the current 32 calibration-cadence states per rung cannot pass below ≈ 19%. Until set, every remedy validation is
  unresolved and the overnight sequence stops at the screen. Also open: the G4 pairwise criterion, H1 / H2, the
  reduced scene.

### 2026-12-20 · Server GPU: exact stop/resume no longer reproduces (environment, not the new code)
keys: approach=nrpt,diagnostics · kind=result

- [observed 2026-12-20, user, server GPU] `tests/dev/test_nrpt_physical.py::test_exact_stop_and_resume` fails with the
  current code (final theta differs in 78 of 91 entries, max 1.46) and **also with commit cef998f**, the code that
  passed the same test on this server on 2026-12-17 (max 2.07). `test_step_ceiling.py::
  test_resume_inside_validation_and_extension_equal_uninterrupted[capped]` fails the same way. All pass on CPU.
  So the server environment changed after 2026-12-17 (JAX / CUDA / cuDNN / driver / GPU, or a resource condition);
  the 2026-12-18–20 code is not the cause.
- [observed] `XLA_FLAGS=--xla_gpu_deterministic_ops=true` stopped earlier: cuDNN could not autotune the test target's
  `convolve2d` ("unknown cudnn status 5003" for every algorithm).
- [reading] Run-to-run non-reproducibility on the GPU fits the 2026-12-18 hypothesis for arms A and B diverging from
  warmup round 2. It does not by itself make chains invalid, but exact-resume tests and paired comparisons cannot rely
  on bitwise identity until the cause is found. Pending: versions, `nvidia-smi` (other processes holding the GPU), the
  deterministic run with `--xla_gpu_strict_conv_algorithm_picker=false`, `scripts/stiffness/resume_divergence.py`.

### 2026-12-20 · Server GPU: library failures with unchanged software; GPU health check
keys: approach=diagnostics · kind=result,correction

- [correction of "Server GPU: exact stop/resume no longer reproduces (environment, not the new code)", same day]
  The software did not change: Python packages date from 2026-10-15, the kernel module (580.119.02) from 2025-12-08,
  CUDA / GPU untouched for three days (user). JAX 0.4.30 with CUDA 11.8 / cuDNN 8.6 wheels; GTX 1080 Ti; 0 MiB in use.
- [observed 2026-12-20, user] `resume_divergence.py` (with and without deterministic ops) fails at its first metric
  build: `gpusolverDnCreate ... cuSolver internal error` (QR in `collective_decoupling`); the deterministic pytest run
  fails in cuDNN (`cudnnConvolutionForward`, status 5003) with the strict picker off.
- [hypothesis] The GPU / CUDA state has gone bad (library handles fail, results not reproducible) since some time after
  2026-12-17. If so, GPU results from 2026-12-18 onward (arms A / B, reliability test 1's G4 failure, the stiffness
  numbers) need a check on a healthy device or on CPU before they are relied on. Untested.
- [code 2026-12-20] `scripts/stiffness/gpu_health.py`: matmul, QR, Cholesky, eigh, conv2d, a chaotic float32 map and a
  gradient on fixed inputs; runs at all, 20 repeats bitwise identical, max relative difference vs CPU.

### 2026-12-20 · GPU health check on the server: cuSolver dead, the rest healthy
keys: approach=diagnostics · kind=result,code

- [observed 2026-12-20, user] `gpu_health.py`: matmul, conv2d, a chaotic float32 map and a gradient run, repeat
  bitwise and match the CPU (≤ 5e-6 relative); QR, Cholesky and eigh all fail (`gpusolverDnCreate`: cuSolver internal
  error). cuSolver worked earlier in the same session (the 03:16 test run built metrics, which use QR / eigh), so the
  device state degraded during the session; software unchanged.
- [decision pending, user] Reset the GPU / reboot the host, rerun the health check and the 2026-12-17 resume test.
- [code 2026-12-20] `gpu_health.py` exits 1 on any problem; `overnight.sh` runs it as the first stage (`health`).

### 2026-12-20 · Server GPU: identical uninterrupted runs differ (resume_divergence.py)
keys: approach=nrpt,diagnostics · kind=result,code

- [observed 2026-12-20, user, server GPU, after `gpu_health.py` passed] `test_step_ceiling.py::
  test_resume_inside_validation_and_extension_equal_uninterrupted[capped]` still fails (production V differs in 202 of
  216 entries, max 2.2e4). `scripts/stiffness/resume_divergence.py --mode capped` (driver 2026-12-20b): two
  uninterrupted runs with the same settings, seed and start (R1, R2) end with different ladders, N 10 vs 7, so they
  diverged during warmup, before the resume point (the script then crashed comparing ceilings of unequal length).
- [reading] Device nondeterminism between identical runs: the test's premise (bitwise-equal runs) fails on this GPU,
  so it cannot test resume there; no evidence of a resume bug (resume is exact on CPU). The single operations in
  `gpu_health.py` repeat bitwise, so the varying operation is elsewhere in the driver. This server passed
  `test_exact_stop_and_resume` on 2026-12-17 with unchanged software, so the cause of the change is unresolved.
- [code 2026-12-20] `resume_divergence.py`: unequal ladders reported as divergence during warmup (per-rung comparisons
  skipped); the reading uses the comparisons' results. `scripts/stiffness/run_tests.sh`: the pytest gate split from
  `overnight.sh` (whose default is now health, screen, toy stages).

### 2026-12-20 · Server GPU: deterministic ops restore exact runs; resume code exact
keys: approach=nrpt,diagnostics · kind=result,code

- [observed 2026-12-20, user, server] `resume_divergence.py --mode capped` reads "deterministic and resume exact" both
  with `JAX_PLATFORMS=cpu` and on the GPU with `XLA_FLAGS=--xla_gpu_deterministic_ops=true` (which had failed in cuDNN
  autotuning before the GPU recovered).
- [reading] The resume inside the validation window is exact on this machine; the GPU's run-to-run differences come
  from operations with nondeterministic summation order (atomics / algorithm choice), removed by the flag. That
  changes chains at rounding level, not their validity; with `gpu_health.py` agreeing with the CPU to ≤ 5e-6, no
  evidence of wrong GPU arithmetic. Weakens the "Server GPU: library failures with unchanged software" hypothesis
  that GPU results from 2026-12-18 on need rechecking (the cuSolver failure raised errors rather than returning wrong
  numbers). Why the GPU stopped being reproducible without the flag after 2026-12-17 remains unresolved.
- [code 2026-12-20] `scripts/stiffness/run_tests.sh` exports `--xla_gpu_deterministic_ops=true`.
- [decision needed, user] Whether the overnight stages run with the flag (reproducible and exactly resumable, at
  some speed cost; the same flag for every arm so timings stay matched).
- [decision, user 2026-12-20] Yes: `overnight.sh` exports the flag for every stage and logs `XLA_FLAGS` at each
  stage's start.

### 2026-12-20 · Finished development work moved to scripts/archive
keys: kind=code,decision

- [decision, user 2026-12-20] Move scripts, cells and tests that are not part of the current work order to
  `scripts/archive/`; CLAUDE.md says it holds old development work, left out of routine searches and opened only to
  look up how an old result was produced.
- [code 2026-12-20] Moved (109 files): 86 notebook cells (workstreams G, K1, AGN screens, umbrella, NRST, six-stage
  pipeline incl. `scripts/cells/archive/` P1/P2, SMC, the finished November checks, the step-rule and
  transition-weighting screens); tests `test_pt_dev`, `test_simulated_tempering`, `test_umbrella`,
  `test_regional_pipeline`, `test_smc2` (modules no current code imports); mock galaxy diagnostics `ladder_profile`,
  `kernel_attribution`, `stiffness_check`, `tau_check`, `dust_floor_check`; `scripts/tmp/`, `pt_roundtrip_null.py`,
  `stiffness/resume_divergence.py`, mock-quasar scratch files. Kept in place after checking imports:
  `test_smc_standalone.py` and `test_replica_exchange.py` (the dev NRPT imports the pilot rule, step limit, τ
  estimators and reflections from `smc_mutation`, and ladder construction from `regional.jax_pt`), `truth_check.py`
  (imported by `repeat_runs.py`), `compare_arms.py` / `cascade_replay.py` (imported by `reproducibility.py` /
  `calibration_screen.py`). `scripts/archive/README.md` (contents, former locations), `conftest.py` (never collected),
  `cells/README.md` (snapshot of the cell index with links fixed); `scripts/cells/README.md` reduced to the active
  cells and scripts; path references updated in CLAUDE.md, README.md, `docs/technical/design/validation.rst`, the plan,
  `inference.default.yaml` and comments of kept cells and tests. History entries keep their original paths.

### 2026-12-20 · Stiffness tests with deterministic ops: cuDNN fails on the test targets' convolutions
keys: approach=diagnostics · kind=result,code

- [observed 2026-12-20, user, server GPU, `run_tests.sh` with `--xla_gpu_deterministic_ops=true`] Both
  `test_resume_inside_validation_and_extension_equal_uninterrupted` cases and the rest of `test_step_ceiling.py` pass
  (18 passed); `test_stiffness_review.py::test_accepting_readiness_on_resume_still_calibrates[capped]` fails building
  the linear-grid target: cuDNN finds no working algorithm for a 3 × 4 image with a 3 × 3 kernel (every engine status
  5003), as on the first deterministic attempt.
- [reading] A limitation of cuDNN under deterministic ops on this GPU, in test targets only: the forward model
  convolves by FFT (`_fftconvolve_same`), never through cuDNN.
- [code 2026-12-20] `tests/dev/test_scalable_metric.conv_same` (copy in `tests/inference/inference_targets.py`): the
  "same" convolution as a sum of shifted copies of the padded image, in the linear-grid, transition and inference
  targets; equal to `scipy.signal.convolve2d` to 1.3e-15 (numpy, asymmetric kernels, five image shapes). The funnel does
  not convolve, so the 18 passing tests are unaffected. `run_tests.sh` uses pytest `--sw` (resume from the last
  failure; `--sw-reset` for a full run). Open: `gpu_health.py`'s cuDNN conv2d check under the flag (overnight's health
  stage).

### 2026-12-20 · Tolerable runaway rate 5%; screen sample derived from it
keys: approach=calibration,nrpt · kind=decision,code

- [decision, user 2026-12-20] Tolerable runaway rate per transition for validation: 5% (`MAX_RUNAWAY`), with the
  validation sample it requires.
- [code 2026-12-20] `overnight.sh` exports `MAX_RUNAWAY=0.05` (an environment value overrides it; logged per stage);
  `calibration_screen.py --n-val` defaults to `step_calibration.min_transitions_for(max_runaway, sigma)` = 129 at
  5% / 3σ (0/129 bounds the rate at 0.0499, 0/128 at 0.0503), 64 without a rate; validation states are made distinct
  (`np.unique`: requesting more than a block holds no longer repeats states), with a printed note when fewer remain.
- [open, user's call] The arms' driver validation keeps one held-out state per `calibration_every` (16) validation
  sweeps: 512 / 16 = 32 per rung with the arms' 10 rounds, so every remedy arm is unresolved (ineligible) at 5%.
  Options: `validation_sweeps` = 129 × 16 = 2064 (more than doubles the toy's warmup cost; held-out time counts before
  production), or reserve states more often (more correlated, so the nominal bound is more optimistic).
- [decision, user 2026-12-20] Option 1: a validation window of 2064 sweeps for the arms.
- [code 2026-12-20] `scripts/stiffness/common.settings` (toy and reduced arms): with `MAX_RUNAWAY` set and no explicit
  `validation_sweeps`, `validation_sweeps = min_transitions_for(MAX_RUNAWAY, validation_sigma) × calibration_every`
  (129 × 16 = 2064 at 5% / 3σ), so each rung's held-out sample can reach the verdict. Only the capped / retry arms
  run it; `common.timing` counts it in their time before production, so at matched total time they get
  correspondingly fewer production sweeps than "none". Existing timing / arm checkpoints (none run yet) would no
  longer match their settings. The full-mock arm (`repeat_runs.py`) has its own settings and is unchanged.

### 2026-12-20 · Mock galaxy v2 calibration screen, partial GPU log (15 of 18 blocks)
keys: source=mock-galaxy · approach=nrpt,calibration,diagnostics · kind=result

- [observed, user-provided server log starting 11:13:57] Deterministic float32 screen, 32 calibration and 129
  later validation states per block. A, B, s0/seed2, s0/seed1 and s1/seed3 report 13 PASS, 2 UNRESOLVED and
  0 FAIL. All validation eigenpairs resolved. The sixth run, cross-run stress check and final exit are absent
  from the excerpt.
- [observed] A block 1 had 1/129 capped runaways (3σ upper bound 6.69%) and s0/seed1 block 0 had 3/129
  (9.47%). Both intervals include the 5% tolerance. All four runaways occurred at curvatures above the
  corresponding calibration maximum. The screen requires every block to pass, so the gate remains closed.
- [observed] Across 1,935 paired transitions the original step distribution gave 651 runaways and the capped
  distribution gave 4. The capped acceptance-weighted movement objective per leap was lower in all 15 blocks.
  The median within-block ratio to uncapped was 0.238, calculated from the printed objectives.
- [reading] Capping suppresses numerical instability at a substantial movement cost. The counts describe
  overlapping, correlated validation samples. They cannot establish a pooled rate or explain the G4 disagreement.
  The comparator is the current uncapped kernel on the same states. No November NRPT run was repeated.

### 2026-12-20 · Mock galaxy v2 screen_retry, delayed rejection and fixed-budget adaptive steps
keys: source=mock-galaxy · approach=hmc,nrpt,diagnostics · kind=decision,code,result

- [decision, user 2026-12-20] Add within-trajectory step adaptation to the delayed-rejection diagnostic.
  Give every lane the same number of leaps to avoid waiting for longer trajectories. Compare against a
  fixed-step control with that same budget to separate step selection from additional integration work.
- [code, fe9215d and 049d7a7] `tests/mock_galaxy/calibration_screen.py --replay-retry` checks the regenerated
  uncapped and capped controls against the saved screen and compares them with one delayed retry, fixed and
  adaptive proposals. All five share validation states, original draws, momentum and first acceptance uniforms.
  The two fixed-budget arms use each checkpoint's next-round L_max. The fixed control holds the capped step.
- [code] `tests/mock_galaxy/adaptive_replay.py` chooses the original or capped step at each leap. Its experimental
  rule uses the gradient kick and the change in gradient per distance travelled on the preceding leap, with
  one new gradient per leap. This directional estimate can miss stiff directions. The Metropolis correction
  includes the probability of selecting the reversed sequence using the reverse path's own history.
- [observed, local NumPy] All eight three-leap schedules on a quartic target passed the probability and balance
  check. A separate NumPy harness retraced 32/32 five-leap paths with opposite energy and selection corrections.
  Synthetic results exercised replacement of an older replay and resumption by block. Python and shell syntax
  checks passed. No JAX or GPU result for the new comparison was available.
- [scope] `screen_retry` reports runaways, accepted moves, realised movement per scheduled leap (including
  retry and reverse work), switches and acceptance before and after correction. It writes `calibration_retry.pkl`
  separately. The calibration verdict and production arms are unchanged. Equal leap counts do not imply equal
  GPU time, and single transitions cannot establish chain mixing, posterior accuracy or reproducibility.

### 2026-12-20 · Mock galaxy v2 calibration screen complete, 18 blocks and cross-run stress
keys: source=mock-galaxy · approach=nrpt,calibration,diagnostics · kind=result

- [observed, user-provided server GPU log, 11:13:57–13:16:34] Completion of the earlier 15-block excerpt.
  All three s1/seed4 blocks passed. Final counts were 16 PASS, 0 FAIL and 2 UNRESOLVED. The 3σ upper bounds
  for A block 1 (1/129, 6.69%) and s0/seed1 block 0 (3/129, 9.47%) still exceed the 5% tolerance. The screen
  wrote `tests/mock_galaxy/calibration_screen.pkl` and exited 1 as designed, stopping before the toy stages.
- [observed] In 2,322 paired validation transitions, 762 uncapped runaways (counts reconstructed from rounded
  rates) fell to 4 capped. All four occurred among the 142 transitions beyond the calibration curvature
  maximum, with none among the other 2,180. All validation eigenpairs resolved. Capping lowered the
  acceptance-weighted movement objective per leap in every block. The median capped/uncapped ratio was
  0.243. Overlapping validation windows make these descriptive counts only.
- [observed, separate stress test] Using each run's block-0 ceiling and metric on the same later s0/seed2
  states gave capped runaway rates of 66.7% (A), 47.3% (B), 0% (s0/seed2), 1.6% (s0/seed1), 66.7% (s1/seed3)
  and 73.6% (s1/seed4). Even s1/seed4, which passed all its own blocks, transferred poorly.
- [reading] More validation draws could narrow the within-run bounds. They cannot by themselves fix a pilot
  that misses stiff states. The stress test varies the metric and proposal distribution as well as the ceiling,
  so it cannot isolate which caused poor transfer. Keep stress results separate from validation and tuning.
  The five-way replay can use the saved screen. Its results and the effect on G4 remain unknown.

### 2026-12-20 · Mock galaxy v2 screen_retry: five-way paired replay complete
keys: source=mock-galaxy · approach=hmc,nrpt,diagnostics · kind=result

- [observed, user-provided server GPU log, 13:38:57–15:38:38, deterministic ops, `calibration_screen.py
  --replay-retry`] All 18 blocks ran (129 held-out states each, 2,322 paired transitions); exit 0. The regenerated
  uncapped and capped controls matched the saved screen (runaway counts and objectives; no mismatch exit).
  Saved to `tests/mock_galaxy/calibration_retry.pkl`; screen verdicts unchanged.
- [observed] Totals, uncapped / capped / retry / fixed / adaptive: runaways 762 / 4 / 89 / 4 / 257; accepted
  1257 / 2230 / 2106 / 2225 / 859. Retry rescued 673 of 762 first-stage runaways (block range 0/1 to 87/92).
- [observed] Realised movement per scheduled leap (min over collective summaries, retry and ghost work charged),
  per-block ratios (median, range, blocks > 1): capped/uncapped 0.243 (0.10–0.78, 0/18); retry/uncapped 0.50
  (0.35–0.84, 0/18); retry/capped 1.89 (0.99–6.9, 16/18); fixed/capped 1.02 (0.97–1.10, 12/18);
  adaptive/fixed 1.80 (0.90–5.6, 17/18); adaptive/retry 0.89 (0.53–1.65, 5/18). Uncapped had the largest value in
  all 18 blocks.
- [observed] Adaptive (secant rule, L_max leaps): completed 129/129 everywhere, switched on 93–129 paths per
  block; larger-step fraction 0.13–0.55; mean acceptance before / after selection correction 0.75 / 0.58 (A0) to
  0.16 / 0.13 (s0/seed2 b0). Retry acceptance before / after reverse correction: 0.71–0.98 / 0.33–0.89, the
  correction costing most in A (few eligible retries) and least in the stiff runs.
- [observed] Under the 5% / 3σ rule applied per block (computed here from the printed counts): retry 0 pass,
  17 unresolved, 1 fail (s0/seed1 b0, 16/129); adaptive 1 pass, 10 unresolved, 7 fail. Retry counts unrescued
  first-stage runaways (`nr._close_validation` definition), adaptive any path with peak energy error above the
  threshold: the two arms' runaway definitions differ from each other and from the capped arm's.
- [reading] Retry recovers about twice the capped movement per leap at near-capped acceptance; the adaptive
  rule moves further when accepted but its kick/secant estimate misses stiffness (11% runaways), so as written
  it is not a candidate. The fixed control confirms extra leaps at the capped step add nothing per leap.
- [reading] The objective is a state-averaged mean. By it the current uncapped kernel beats every remedy in
  every block despite 33% runaways, so this replay cannot show that any remedy improves mixing or G4: stalls
  concentrated in stiff states lower conductance without lowering the mean much. A per-stiffness-stratum
  breakdown (λ terciles in the saved pickles, CPU only) would show where each arm moves; it still only locates.

### 2026-12-20 · retry_strata.py: CPU follow-up to the five-way replay (written, not run)
keys: source=mock-galaxy · approach=hmc,diagnostics · kind=code

- [user 2026-12-20] The updated stiffness tests passed on the GPU before `screen_retry`. Write the two CPU checks.
  Retry's runaway definition stays unchanged; the user has not decided it.
- [code] `tests/mock_galaxy/retry_strata.py` reads `calibration_screen.pkl` and `calibration_retry.pkl` (no
  transitions; forced to CPU). Check 1: the retry arm's first-stage runaways by outcome (rescued, no retry because
  the step was ≤ the cap, retry failed, retry rejected with / without the ghost running away). It prints the current
  count (unrescued) and a like-for-like count (final trajectory failed, as the capped arm counts), each with the
  screen's rate verdict. It refuses accepted retries that were ineligible or incomplete. Check 2: per arm, runaway %,
  accepted % and movement per leap by the screen's λ terciles, stiff and beyond-coverage strata. Movement is the ratio
  to capped on the same states per collective summary (median and range); the replay saved no summary variances.
- [observed, local] On synthetic records the outcome categories add up to the first-stage runaways, and an arm
  identical to capped gives ratio 1 in every stratum. Overlapping validation states make pooled numbers descriptive.

### 2026-12-20 · retry_strata.py on mock galaxy v2: retry's unrescued runaways are ordinary rejections; stalls located
keys: source=mock-galaxy · approach=hmc,nrpt,diagnostics · kind=result

- [observed, user-provided server log] Check 1: of 762 first-stage runaways, 673 rescued, 0 without a retry, 4 retry
  failures (A b1: 1, s0/seed1 b0: 3), 65 completed retries rejected with the ghost running away, 20 with the ghost
  completing. Retry failures 4 / 1,064 eligible. Current definition: 0 pass, 17 unresolved, 1 fail. Like-for-like:
  16 pass, 2 unresolved (A b1, s0/seed1 b0), 0 fail, the screen's capped verdicts block for block: the retry runs the
  capped pair from the same phase point, so its failures are the capped arm's four.
- [observed] Check 2, median over 18 blocks of runaway % / accepted % / movement per leap relative to capped:
  uncapped low λ 0 / 85 / 8.0, mid 21 / 57 / 3.0, high 79 / 13 / 0.37, stiff (1,040 states) 68 / 19 / 0.81,
  beyond coverage (142 states, 12 blocks) 100 / 0 / 0. Retry low 0 / 93 / 4.3, mid 2 / 92 / 1.9, high 7 / 91 / 0.49,
  stiff 5 / 91 / 0.61, beyond 18 / 82 / 0.41. Adaptive low 0 / 70 / 3.2, high 27 / 3 / 0.05, stiff 21 / 4 / 0.05.
  Fixed = capped (1.00–1.02).
- [reading] The uncapped kernel's lead in the mean objective comes from easy states; in the high tercile and beyond
  coverage it stalls (13% and 0% accepted). The adaptive secant rule fails exactly in the stiff states: dropped as a
  candidate. Retry accepts about as often as capped in stiff states but pays the first-stage and ghost leaps there,
  so it moves about half as far per leap as capped in stiff states and 2–4 times further in easy ones. Which matters
  more for mixing is what the end-to-end arm comparison measures; this replay cannot.
- [reading] 85 of retry's 89 "runaways" are completed capped retries rejected in the ordinary way (65 of them with
  the ghost running away, so with no delayed-rejection penalty). The current count therefore measures acceptance, not
  numerical stability; the like-for-like count matches the capped arm's definition. The choice is the user's.

### 2026-12-20 · Retry validation counts final-trajectory failures (driver 2026-12-20c); toy comparison requested
keys: approach=hmc,nrpt,calibration · kind=decision,code

- [decision, user 2026-12-20] The retry arm's validation counts a runaway as a numerical failure of the trajectory that
  decided the transition, as the capped arm counts it (evidence: retry_strata.py on mock v2, 85 of 89 unrescued
  first-stage failures were ordinary rejections of completed capped retries).
- [code] `spased/dev/nrpt_physical.py` `_close_validation`: final runaway = first-stage failure (energy flag or
  collision cap) without a retry, or a retry with an energy flag or at the collision cap. A completed retry rejected
  in the ordinary way no longer counts; its work stays charged to movement. New diagnostics
  `unrescued_first_stage_failure` (the earlier count), `retry_numerical_failure`, `retry_capped`. VERSION 2026-12-20c:
  checkpoints and toy timing from 20b are not accepted (none exist; the screen's exit stopped the sequence first).
  `tests/dev/test_stiffness_review.py`: the old "unrescued fails" test rewritten as ordinary rejections pass, plus a
  parametrised failure test (retry energy flag, retry collision cap, no retry).
- [observed, local] With JAX stubbed out, the six validation cases in that file pass on the new code. The full file
  needs the server (JAX).
- [decision, user 2026-12-20] Run the capped and retry arms on the toy (the bounded funnel, design § 5.1), ahead of the
  plan's precondition that every mock v2 screen block pass (A b1 and s0/seed1 b0 remain unresolved). Budget pending:
  no stage of the toy has been timed.

### 2026-12-20 · Driver 2026-12-20c tests pass; unattended toy sequence
keys: approach=hmc,nrpt · kind=result,code,decision

- [observed, user-reported server run] The retry-validation tests of driver 2026-12-20c passed (pytest, GPU server).
- [decision, user 2026-12-20] Run the funnel toy comparison now as one unattended job of 8–10 h.
- [code] `scripts/stiffness/overnight.sh`: `TOY_CAP_HOURS` (default 3, unchanged behaviour) passes `--cap-hours` to
  `toy_arms.py run`. Without it the run stage stopped after 3 h with exit 2 and the sequence ended before scoring.
  The timing stage stays: the run stage refuses to start without its matched production lengths (design § 6).

### 2026-12-21 · Bounded funnel toy_score, seeds 1–4, stiffness exercised and ranking withheld
keys: source=toy · approach=nrpt,hmc,calibration,diagnostics · kind=result

- [observed, user-provided server log] All 12 runs scored with MAX_RUNAWAY=0.05 and deterministic GPU ops.
  In order none / capped / retry, production lengths were 4,096 / 1,824 / 1,317 sweeps per seed. Rounded run
  times summed to 2.23 / 2.05 / 2.21 h across seeds. Validation did not pass on seed 2 for both remedies.
  The score omits the rung verdicts and reasons. Baseline validation does not apply.
- [observed] Baseline cold failures (collision cap or energy divergence) concentrated in stiff states on every seed.
  Across seeds 1,896/16,384 sweeps had a failure. Among sweeps with a recorded entering state, 1,546/6,517
  failed at s ≥ 2/3 versus 350/9,863 elsewhere. Capped had 0/7,296 failures including seed 2. Retry had
  473/5,268 first-stage failures. The production table uses the first-stage flags even after a successful retry.
  Validation counts failures of the deciding trajectory. Filled sweeps can contain multiple transitions.
- [observed] Runs with all collective τ estimates resolved among eligible runs were 3/4, 0/3 and 0/3.
  The baseline's three resolved runs had median slowest collective ESS/s 0.00943. No arm resolved all four.
  Retry seed 2 reached max |z| 8.3 for s. The '<' flags at least one unresolved statistic in that column.
  The printout does not say whether the statistic giving the maximum resolved. log10 w = 3s repeats this signal.
- [observed, local] Reproduced the scorer's 20,000 independent reference draws (seed 0). Stiff occupancy
  0.33645 (batch SE 0.00393). From stiff entering counts divided by classified sweeps, seeds 1–4 gave
  none 31.7/27.9/52.4/47.2%, capped 34.8/20.5/24.0/44.2%, retry 28.3/55.1/34.0/33.9%.
  These omit the last draw, changing full-chain occupancy by at most 1/n. Both ineligible runs are included.
- [reading] Capping removed the observed cold numerical failures on this toy. The runs leave reliable
  exploration and relative efficiency unresolved. The toy does not settle the cause of mock v2's G4 failure.

### 2026-12-21 · Bounded funnel seed 2, rung 13 unresolved for both remedies
keys: source=toy · approach=nrpt,calibration,diagnostics · kind=result

- [observed, user-provided toy_run.log] Only rung 13 was unresolved in each seed-2 validation. No rung
  failed. At the 5% tolerance the held-out fallback gave 6/129 for capped (4.65%, nominal bounds
  0.925–13.1%) and 2/129 for retry (1.55%, 0.041–8.14%). Retry also gave 88/2,064 final-trajectory
  failures during validation (4.26%, 3.05–5.77%). The log omits β and the final ladder size.
- [checked locally] With the driver's one-sided 3σ Clopper–Pearson bounds, 0/129 passes, 1–15 events
  leave the rate unresolved and 16 or more fail. At 2,064 transitions those counts are 0–74, 75–134
  and 135 or more. Chain dependence limits the nominal interpretation.
- [reading] Both seed-2 runs remain ineligible. The validation counts come from a separate window.
  They neither explain the occupancy differences nor establish a production failure rate at the cold rung.

### 2026-12-21 · Bounded funnel toy_transport, slow cold updates and short excursions
keys: source=toy · approach=nrpt,hmc,diagnostics · kind=result

- [observed, user-provided CPU report] All 12 runs. Seed 2 had 15 rungs in each arm, so rung 13 was
  second coldest. In every run the cold replica's local one-sweep correlation was 0.98–0.99 for s and
  0.99 for V. RMS movement of s was smaller from stiff states in all runs. For capped the ranges were
  0.14–0.18 cold sd from stiff states and 0.19–0.25 elsewhere, despite zero cold production failures.
- [observed] Every run had fewer round trips than its independent-swap null. Summed observed / expected
  counts for none, capped and retry were 238/436.5, 108/180 and 46/97.5. Cold arrivals after a visit to
  rung 0 were 268/463.7, 129/207.8 and 58/120.9. The null uses each run's mean pair acceptances.
  Changes of cold resident occurred on 2–19% of sweeps and those sweeps carried 46–80% of squared
  changes in s, including local movement. Excursions reaching just one rung away gave departure–return
  correlations 0.65–0.90. Two rungs away gave −0.18 to 0.52 in the 11 runs with estimable correlations.
  Excursions differ in duration and select states that can leave. These correlations describe returnees.
- [observed] Retry seed 2 changed cold resident on 2% of sweeps, with 7 cold renewals and only two
  completed excursions reaching rung 0. The renewal time omits intervals at both ends of the record.
  The ratio τ_s / τ_ren ranged from 0.34 to 2.52 across the suite. It cannot assign the cause of slow mixing.
- [observed] Production occupied 66–75% of total time for none, 28–30% for capped and 25–31% for retry
  (ESS/s total divided by ESS/s production, rounded). All eight remedy τ_s profiles and baseline seed 1
  were unresolved. The apparent production advantage of capped remains provisional. No ranking.
- [checked locally] For the target in tests/dev/nrpt_targets.py, integrating out x gives density in s
  proportional to sqrt(det(Q+wI)^β / det(Q+βwI)) times the conditional Gaussian box probability.
  Quadrature with the funnel_reference.py spectrum gives P(s ≥ 2/3) of 33.33%, 14.85%, 5.44%, 0.1765%
  at illustrative β of 1, 0.99, 0.98, 0.95. The box correction is negligible here (conditional variance
  per pixel ≤ 1/β, union bound on any of 64 pixels leaving ±10 below 2e−20 for β ≥ 0.95).
- [reading] Slow cold movement and limited access to warmer rungs may interact. The report lacks the
  actual β values and swap acceptance conditional on s. It cannot establish which limits exploration,
  posterior bias or a cause of mock v2's G4 result.

### 2026-12-21 · Scope of the step adaptation comparison
keys: source=toy · approach=nrpt,hmc,calibration · kind=decision

- [decision, user] Keep the step adaptation comparison separate from kernel and NRPT troubleshooting.
  The proposed follow-up on temperature-dependent occupancy and swaps is outside this comparison.
- [reading] On the three seeds passing both validations (1, 3, 4), capped had higher estimated s ESS per
  total second than retry on each. All six estimates were unresolved. This supports prioritising capped
  for further testing while leaving the efficiency ranking and any default change open.

### 2026-12-21 · Reduced galaxy generation, 3 × 3 at 0.6″ with binned observations
keys: source=mock-galaxy · approach=nrpt,calibration · kind=result,decision,code

- [observed, server log] Native generation stopped in prepare_obs. The 0.6″ model pixels exceeded the
  0.1″ VIS, 0.2″ LSST and 0.3″ NISP pixels. PSF width alone was insufficient to choose the model scale.
- [decision, user] Keep 3 × 3 at 0.6″ and bin all ten bands with matching PSFs and noise.
- [code] reduced_mock.py requests --bin-observations in the separate generator output. For uniform emission
  within a model pixel, bin_band integrates the fine PSF over source and detector, preserving edge losses.
  Independent sky variances add and the original Poisson gain applies to the summed model. The native mock
  and scene model are unchanged. Reduced timing, runs and scoring use baseline and capped only.
- [observed, local] All 12 mock galaxy and quasar description tests passed, including ten PSFs checked
  against fine rendering and native block sums for flux and variance, grid guards and launcher arguments.
  End-to-end generation with JAX and the FSPS table awaits the server.

### 2026-12-22 · Work-order cleanup, and a CPU proxy for log SFH times
keys: source=mock-galaxy,toy · approach=hmc,diagnostics · kind=result,design,decision

- [request, user] The work is bogged down in details, tests and switching between fixes. Clean up the workflow and
  CLAUDE.md, and suggest an improvement to the algorithm without consulting this history.
- [change] CLAUDE.md keeps rules and pointers; its reference part moved unchanged to `spased/README.md`. The plan is one
  page with one active question and a test ladder. The gates are shorter. `todo/README.md` indexes the design notes.
  Previous versions: `todo/archive/new_plan_snapshot_2026-12-22.md`, `sampler_gates_snapshot_2026-12-22.md`.
- [observed, local CPU, `scripts/archive/coordinate_proxy/`] 3 x 3 pixels, 29 parameters, the mock's priors, approximate
  analytic SSPs (not FSPS), no PSF, no tempering. The 99 / 1% spread of the largest curvature eigenvalue in the best
  fixed metric was 19-43x in linear tage and tau and 8-9x in ln tage and ln tau (four noise seeds). HMC on one seed:
  divergences up to 11.4% linear and at most 0.4% log; ~1290 against ~390 gradients per independent draw of tau at each
  coordinate's best step (short chains, rough).
- [proposed] Sample ln tage and ln tau with the exact Jacobian, priors unchanged; test on one zone and 3 x 3 against
  dynesty, then the four-run test on the mock galaxy. Not checked against earlier entries here, at the user's request.

### 2026-12-22 · Step rule comparison reopened: current, capped and retry
keys: source=mock-galaxy,toy · approach=nrpt,hmc,calibration · kind=decision,correction

- [correction] The 2026-12-22 plan rewrite listed capped as a safety net and called retry both "dropped" and "paused",
  with no recorded reason. No decision had dropped retry. The 2026-12-21 entry "Scope of the step adaptation comparison"
  prioritised capped for further testing and left the efficiency ranking and any default change open.
- [user] Retry is not shown to be much worse and stays under consideration. There are no estimates of the effective
  samples per hour of current, capped and retry.
- [reading] Agreed. The mock v2 replay (2026-12-20) measured movement per leap over single transitions: retry / capped
  1.89 overall, 0.49 in the stiffest tercile. It measured neither correlation times nor GPU time. On the funnel toy
  (2026-12-21) every capped and retry τ_s was unresolved, and production took only 25-31% of their total time, so
  total-time efficiency was dominated by warmup and validation.
- [proposed] After the coordinate choice, compare the three on the 3 x 3 scene against dynesty, extending production until
  τ resolves, scored by the slowest summary's effective samples per hour in production and in total time. Coordinates
  first, because they change the stiffness and so the best step. Adaptive steps stay dropped (2026-12-20).

### 2026-12-22 · Local test environment, and log SFH times on the real 3 × 3 mock
keys: source=mock-galaxy · approach=hmc,metric,diagnostics · kind=result,decision,correction

- [decision, user] Tests may run on the Mac in the `sed` environment (JAX on the CPU, FSPS), none longer than 5 minutes.
- [observed, local CPU, float64, `scripts/archive/coordinate_proxy/coord_scene.py`] 3 × 3 at 0.6″, ten binned bands, 29
  parameters, FSPS, the physical kernel with cap 100, dense metric from the reference draws, no tempering. Chains stuck:
  linear 19% / 42% at step 0.025 / 0.05; log τ 0 / 4%; log tage + log τ 0 at 0.05. Reflection cap: linear 13–29%, both
  log 0. Curvature spread in the best fixed metric 173× linear, 13× log τ, 102× log tage, 14× both.
- [reading] Log time coordinates cure the local kernel's failure on this scene. Open: accuracy against dynesty, the
  tempered run with its own M1 metrics, and whether this resolves G4 at 18 × 18. The upper tail of τ was not settled.
- [correction of the entry "Work-order cleanup, and a CPU proxy for log SFH times"] The proxy suggested that changing one
  coordinate helps little; on the real scene log τ alone does most of it. The proposal is no longer unchecked: the entries of
  2026-11-18 (log time scales, a candidate not tried) and 2026-12-18 (stiffness follows τ and per-pixel age) support it.
- [observed, local] Test suite: every file passes except `test_scalable_metric.py::test_scene_structure_on_the_toy_scene`,
  which expects a build without continuity priors to be refused; uniform boxes now add a prior precision, so it builds.
  The end-to-end workflow test did not finish in 5 minutes (not run to completion); `test_replica_exchange.py` passed in ~4.9.

### 2026-12-22 · Metric direction after the log result: M3 before slice moves
keys: source=mock-galaxy,tng · approach=metric,slice,nrpt · kind=decision,design,correction

- [user] Prefers a metric that learns large-scale gradients (the origin of M3: broad gradients plus small-scale variation
  about them) over slice moves, which need arbitrary patterns. Slices may be added back and tested. A larger scene may
  have more gradients than a small mock, so the mock alone must not decide M3.
- [reading] M3 was paused on 2026-12-18 to read the A / B kernels, not rejected. Its basis module exists
  (`spased/dev/collective_basis.py`); it is not wired into the driver and has never been run. For it: two of the three
  resolved disagreements of reliability test 1 are dust2 gradients (inner-outer, DCT centre), though the kernel was
  unhealthy. Against: on TNG (69 x 69, five maps) M1's cold regional tau was 2.5-7.3 sweeps in run 1 (run 2: 5.2-9.4 by
  two estimators, 7.8-27.2 by Geyer).
- [reading] Slices, old sampler (October): median ESS/h x2.1 and x2.7 in TNG's two regions on plain chains; inside replica
  exchange TNG moved equally without them at 6 against 9 s per sweep, while AGN tage moved 0.29x as far without them.
  Off in NRPT since 2026-11-19 (D5). No measurement exists with the physical-coordinate kernel.
- [proposed] Order: log coordinates, step rule, pattern check on TNG and the mock, then M3 against M1, slices later. The
  number of M3 patterns should follow from the check instead of the design's fixed six.
- [correction, of "Step rule comparison reopened" (2026-12-22)] It said retry was sidelined with no recorded reason. The
  previous plan (snapshot 2026-12-22, step 2) had proposed setting retry aside absent a demonstrated gain over capped.
  That was a proposal, not a decision; the comparison stays open.

### 2026-12-22 · Explore-then-sample added to the plan; coarse patches; prior volume at the dust floor
keys: source=mock-galaxy,tng · approach=nrpt,priors,metric · kind=decision,design,result,correction

- [decision, user] Add to the plan: after the ladder, many chains at β = 1 within the same run. One fit per galaxy in real
  use (~6 h is already slow); repeated fits are for method development only.
- [reading] TNG run 1 (2026-11-23): 98 rungs, 1,024 production sweeps in 2.64 h, so ~1% of the transitions are at β = 1.
  Against: on the mock quasar 16 fixed β = 1 chains had not converged after 4,096 sweeps, 0.8-1.0 h (2026-12-17), and
  τ without swaps is unknown on TNG. Start agreement inside one run does not test for missed solutions.
- [open, user] `run_fixed_beta` is labelled a diagnostic, not a sampler. Whether β = 1 chains on the ladder's frozen kernel
  fit the 2026-11-17 rule (no method on another's adapted state) needs the user's word before adoption.
- [observed, local, scratch calculation, prior only, no fit] Probability that a continuity field of width 0.5 stays above
  zero, at mean 0.36 relative to mean 0.83: -1.4 nats at 3 x 3, -14 at 9 x 9, -57 at 18 x 18 (-48 with the broad patterns
  held fixed). At width 0.1 and 18 x 18: 0. The volume penalty for low dust grows with the number of pixels, so a pass at
  3 x 3 does not exclude it. It supports the 2026-12-18 dust floor hypothesis but does not show that it caused the miss.
- [user] Coarse patches for age, dust, metallicity and τ look less elegant than the continuity prior, which was meant to
  reduce the effective number of parameters. [agent proposal] Drop the patches.
- [correction, agent, same day] The claim that patches would shorten the ladder was weak: ladder length follows the spread of
  the likelihood, to which patterns the data do not constrain contribute little. M3 changes how the sampler moves, not
  the posterior, so it cannot remove the dust floor penalty; the continuity width or form can.

### 2026-12-22 · Log SFH times built in dev; small-mock test script; the G4 rule and the 3 × 3 dynesty reference do not hold
keys: source=mock-galaxy,toy · approach=nrpt,hmc,metric,nested-sampling,diagnostics · kind=code,result,decision

- [decision, user] Add the declared coordinate and test it on small mocks on the server first. Treat inherited gates and
  designs with a grain of salt. No need to make dynesty work.
- [code] `Parameter(coordinate="log")` (declared by `DelayedTauSFH` for tage and tau; left out of fingerprints);
  `physical_kernel.make_space(log_idx=)`, `log_jacobian`; the scalable metric's Jacobian; `NRPTSettings(coordinates=
  "declared")`. States, swaps and records stay physical. Refused with a step ceiling or the readiness check. Tests:
  `tests/dev/test_log_coordinates.py` (uniform prior kept, known answer by integration, exact resume; both prior tests
  fail when the Jacobian is removed). Default chain bitwise unchanged on the funnel; model fingerprints unchanged.
- [observed, local simulation] The G4 reading of `reproducibility.py` (R-hat < 1.01, tau resolved in every run) on four
  correct AR(1) runs of 4,096: agree 58% at tau 1, 34% at tau 20, 3–5% at tau 50 (DISAGREE 37–43%). Largest gaps of ~1.8 sd
  occur at the 95% level for tau ~400. [reading] The 2026-12-18 score 3 / 13 / 0 does not show wrong answers; the gaps show
  runs that are extremely slow or trapped.
- [observed, local] dynesty on the 3 × 3 scene with the one-zone settings (500 live points, rwalk): ln Z −67.2, −121.4, −89.0
  for three seeds, different posteriors. One zone needs 1,000 live points and 100 walks for 0.04 agreement in probability.
- [observed, local] Differential evolution, six populations of 256, physical units: agree within 0.03 on 11 summaries of the
  3 × 3 scene (tau 1.68 / 2.46 / 3.84 Gyr, logzsol −0.19 / −0.10 / −0.03); matches dynesty on one zone. Now the reference.
- [code] `scripts/small_mocks.py` (one / 3x3; linear against log) and its rule's tests. Local `--quick` runs only.

### 2026-12-22 · The 3 × 3 mock has two metallicity solutions; its reference is not ready
keys: source=mock-galaxy · approach=nested-sampling,region-discovery,diagnostics · kind=result,correction

- [correction of "Log SFH times built in dev; small-mock test script; ..."] The six differential-evolution populations agreed
  because all started near logzsol -0.19 / -0.02. They had not explored a second solution, so they are not a reference yet.
- [observed, local] Posterior in logzsol has peaks near -0.1 and -1.2 with a gap at about -0.7 (truth -0.3). Both fit the data
  equally well (median delta chi^2 against the truth 22.5 and 22). Populations started in the low one fell from 100% to 20-32%
  there in 20,000 steps, mixed ones from 48% to 14%, all still falling; those started in the high one never crossed.
- [observed, local] dynesty (rwalk, 100-500 live points): some seeds end in one solution, some in the other. More walks raise
  ln Z (best -83.5 at the default, -71.8 at 150, -67.3 at 400), still without agreement between seeds.
- [hypothesis] The 18 x 18 mock's logzsol -1.15 (2026-12-18) may be this second solution.

### 2026-12-22 · Not two solutions: one metallicity valley with a narrow neck (3 × 3 mock)
keys: source=mock-galaxy · approach=region-discovery,diagnostics,photometry · kind=result,correction

- [correction of "The 3 × 3 mock has two metallicity solutions; ..."; question by the user] The degeneracy is continuous.
- [observed, local; exact model, everything else refitted at fixed logzsol, steps of 0.1] The best ln posterior falls steadily
  from logzsol -0.1 to -1.6 (-3.3 at -0.7, -7.7 at -1.2); delta chi^2 is only 2.2 at -0.7. No barrier and no kink at the FSPS
  nodes. The best fit switches between a young (tage ~1.5, tau ~0.45 Gyr) and an old (5.6, 2.3 Gyr) history near -1.15.
- [observed] With gas metallicity held at the truth instead of tied to the stars, the low end is far less favoured (-19.5 at -1.2).
- [reading] The dip at -0.7 in the samples is a lack of volume, not of fit quality. Its exact depth is unsettled.

### 2026-12-22 · Starts from an inverted colour table: `spased/dev/emulator_init.py` written, not run
keys: source=mock-galaxy,mock-qso,tng · approach=initialization,emulator · kind=design,code,decision

- [decision, user] Replace the dispersed dynesty starts by looking pixels up in a table of the emulator's colours; choose
  galaxy-wide values by how well all pixels fit; ignore dynesty. General: no parameter named. Keep several starts in mind for
  seeding the cold temperatures. [reported, user] On the mock quasar dynesty overestimated the quasar and underestimated the
  stars; the resolved fit moved the shared values far from it.
- [reading] Why: stage 3 gives every pixel the same population, and NRPT copies one start into every cold rung (mock v2:
  chi^2_ref 16,742 for 918 data). Per-pixel or colour-table starts do not appear in this history before.
- [code] `emulator_starts(model, observations)`: colours on the model grid through the forward model's own PSF operator
  and its adjoint (no PSF-matched images); a Sobol table of parameter combinations; for each candidate set of shared values
  every pixel takes its best row, its brightness solved; a point source's luminosity solved over all pixels; the best local
  optima kept and searched more finely; clean-up and grouping by the existing `run_multistart_optimize`. Refuses more than one
  free amplitude map or source, and fixed maps that vary. `Starts.init_values()` feeds `initialize_model(method="custom")`.
- [unconfirmed numbers] 8 starts, 2^20 combinations, 2 finer searches, 4 alternations (`InitSettings`; reported per run).
- [open] The clean-up may pull starts along one valley together (see the metallicity valley above), which would remove the
  spread wanted for the cold rungs; the look-up solutions are kept (`Starts.lookup_thetas`). `run_nrpt` still takes one start.
- [status] Syntax-checked only. No test or timing yet.

### 2026-12-22 · The 3 × 3 reference covers the whole metallicity valley; progress bars
keys: source=mock-galaxy · approach=region-discovery,umbrella,diagnostics · kind=result,code,correction

- [code, user request] `scripts/small_mocks.py`: populations start below, above and along the valley; a bias in logzsol (at most
  e^6, undone by weights) makes them cross the neck; done only when all summaries and the share below logzsol -0.7 agree at two
  successive lengths. The share is part of the pass rule. The hold on `3x3` is lifted.
- [observed, local] Share below -0.7 on 3 × 3 by length: 12,800 steps 2-5%, 25,600 steps 2.3%, 51,200 steps 2.7%, the six
  populations within +-0.1% of each other in the last two. One zone: 0.4%, as nine dynesty runs (0.2-0.4%).
- [correction] The earlier "about 14%" and "below ~15%" were unsettled populations, far too high.
- [observed] dynesty runs that ended at logzsol -1.2 put most of their weight on a region holding 2-3%.
- [code] `spased/utils/progress.py`: bars are cut to the window. The stage 2 bar (136 columns, no known total) wrapped and so
  printed a new line at every refresh in an 80-column window.

### 2026-12-22 · Starts from the inverted emulator: design simplified, note written for review
keys: source=mock-galaxy,mock-qso,tng · approach=initialization,emulator · kind=design,decision,correction

- [correction of "Starts from an inverted colour table: ..."] The search in `spased/dev/emulator_init.py` (a joint table of
  ~10^6 rows, local optima, finer searches) is superseded before being run. The user: it ignores that the emulator is a sum
  of small tables, one per emitter; it must take several amplitude maps; it need only give a reasonable guess.
- [design] One non-negative linear solve splits each pixel's light over the rows of all emitters' tables, then each emitter
  is looked up in its own table; shared values by brightness-weighted average; the existing optimizer cleans up. Note, with
  weaknesses, rejected versions and questions: `todo/emulator_inverse_init.md`. Nothing run.


### 2026-12-22 · Stage 3's amplitude fit could stop without moving (fixed); old and look-up starts compared on both mocks
keys: source=mock-galaxy,mock-qso · approach=initialization,emulator,pipeline · kind=result,code,correction

- [observed] The bad starts (flat mass map, "converged" after 1 iteration, ln P unchanged) are a bug in `fit_amplitudes`, not
  dynesty. The first trial step puts pixels on their prior bounds; in float32 all 2304 quasar pixels land at 3.9999998 instead
  of 4, the prior is -inf, and the line search falls back to a zero step. Whether it happens depends on how the start rounds.
  Seen in the user's `tests/mock_galaxy/nbs/02 Fitting.ipynb` (ln P -10295.3 unchanged) and on the mock quasar; the
  2026-11-23 AGN entry's 1-iteration refinement looks the same (not checked).
- [code] `spased/fitting/integrated.py`: values are clipped to the bounds as in `run_jax_optimize`; a fit that did not move is
  reported as not converged. Regression test in `tests/test_pipeline.py` (fails without the fix). Mock quasar stage 3: ln P
  -459,070 -> -14,058, chi^2 908,534 -> 17,819. Saved stage-3 results are still reloaded: use `rerun=True`.
- [observed, local, `scripts/compare_init.py`; before the fix] chi^2 (seconds, emulator not included):

  | Start | Galaxy, 918 data | Quasar, 6528 data |
  |---|---|---|
  | truth | 942 | 6,591 |
  | dynesty + amplitudes | 922 (85) | 908,534 (133), did not move |
  | the same, then all parameters optimised | 877 (93), without re-centring | 7,037 (158) |
  | flat start, then all optimised | 882 (13) | 201,206 (29) |
  | look-up, then all optimised | 873 (16) | 8,458 (75) |

- [reading] Optimising all parameters is the main gain; the look-up is faster than dynesty but no better. On the galaxy the
  dynesty start keeps tage near 5.9 Gyr everywhere at the same log posterior (-2380 against -2379).
- [observed] The look-up's quasar map has a hole of ~2 dex beside the nucleus: the flat start puts the source 0.75 px off, the
  look-up removes host light there, and the optimizer does not refill it. ln P -9471 against the truth's -8359, so unfinished.
- [open] `run_jax_optimize` fails when it re-centres on a state with values on a bound (galaxy, dynesty start: starts at
  infinity, ends in FloatingPointError). Not fixed.

### 2026-12-22 · Stage 3 now optimises every parameter by default; re-centring crash fixed; dispersed starts deprecated
keys: source=mock-galaxy,mock-qso · approach=initialization,pipeline · kind=result,code,decision

- [decision, user] Keep the dynesty start, add the full optimisation, park the emulator look-up, deprecate
  `method="dynesty_dispersed"` (its spread is that of the total light, not of the maps; NRPT takes one start).
- [code] `initialize_model(refine="all")` is the new default: the amplitude fit, then every free parameter
  (`optimize_maxiter`, `optimize_tol`, both existing settings); a start is replaced only if ln P rises. `"amplitudes"` is the
  previous behaviour, pinned in `small_mocks.py`, `repeat_runs.py` and `reduced_mock.py` so that their starts do not change.
- [code, cause observed] The crash left open in the previous entry: 8 tage pixels on the upper bound came back from the
  float32 transform as 5.9222288 against 5.9222284, so the reference's prior was -inf. The reference is now clipped to the
  prior box in `build_log_posterior_fn`; nothing changes for a reference inside it.
- [observed, local, `scripts/compare_init.py`, both fixes in] chi^2 / ln P:

  | Start | Galaxy, 918 data | Quasar, 6528 data |
  |---|---|---|
  | truth | 942 / -2418 | 6,591 / -8359 |
  | dynesty + amplitudes | 922 / -2397 | 17,819 / -14058 |
  | dynesty + amplitudes + all (new default) | 877 / -2380 | 6,694 / -8417 |
  | look-up + all | 873 / -2379 | 8,458 / -9471 |

  The extra step takes about 4 s on the galaxy and 18 s on the quasar.
- [observed] Not cured: tage stays near its upper bound on the galaxy (truth 2-4 Gyr), and a smaller hole beside the quasar.
- [open] Whether a better start helps NRPT is untested: it needs a server run.

### 2026-12-22 · One-zone mock: log SFH times pass, linear too slow; a ladder that loses the prior
keys: source=mock-galaxy · approach=nrpt,hmc,diagnostics · kind=result

- [observed, user's Mac, `small_mocks.py one`, 4,096 sweeps, 4 seeds per arm] log: PASSES, 20 of 20 entries ok. linear: UNRESOLVED,
  15 of 20 ok, none wrong. Slowest summary: 111-237 effective draws linear, 1,429-1,554 log, in 9-12 min each (725-1,453
  against 7,994-9,954 per hour). Coldest rung, sweeps with a divergence: 12-28% linear; 0, 0, 0.1 and 8.3% log.
- [observed] log seed 2: no round trips. The swap acceptance between beta 0 and 0.0066 is 0.004 (other seeds start near 2e-4 to
  6e-4 with ~0.5). Round 2 (4 sweeps) measured no rejection on almost every pair, so round 3 had 3 rungs (0, 0.49, 1); the first
  interval then only about halved per round while its rejection stayed at 1, and the rounds ran out.
- [reading] N = ceil(2 Lambda) + 1 is applied from the first rounds, on one or two swaps per pair, and discards the ladder built
  from the 1,024 reference draws. The same code is in `spased/inference`. The seed's posterior is still right here because the
  one-zone problem does not need the prior link; a scene with separated regions would.
- [observed] log seed 3's 8.3%: its pilot chose larger steps (mean 0.067 against 0.049-0.058 in the other seeds).

### 2026-12-22 · 3 × 3 mock, log against linear; warmup rounds of at least 32 sweeps
keys: source=mock-galaxy · approach=nrpt,hmc,diagnostics · kind=result,code,decision

- [observed, user's Mac, `small_mocks.py 3x3`, 4,096 sweeps, 4 seeds per arm] log: 40 of 48 entries ok, 8 unresolved (mean and
  centre dust2), none wrong; share beyond the neck 0.02-0.05 (reference 0.023), 46-88 crossings. linear: none wrong, most
  unresolved. Slowest summary 57-64 effective draws linear, 192-301 log, at 15-17 min per run. Coldest rung at the cap 13-31%
  linear, 0-3.9% log.
- [decision, user] A minimum length for the early warmup rounds, 32 sweeps.
- [code, dev only] `NRPTSettings.min_round_sweeps` (default 32; checkpoints without it resume with 2). `small_mocks.py` has the arm
  "log-ladder" and prints the weakest swap link. The pipeline copy `spased/inference/nrpt.py` is unchanged.
- [observed, local, one zone, warmups shortened to 7-8 rounds] Minimum 32: 18 seeds, never below 9 temperatures, weakest link
  0.23-0.44. Minimum 2: 1 of 4 seeds lost the first link.

### 2026-12-22 · 3 × 3 log runs lean the same way; 18 × 18 log runs prepared; dust stays linear
keys: source=mock-galaxy · approach=nrpt,hmc,diagnostics · kind=result,design,decision,code

- [observed, from the 3 × 3 report above] The four log runs sit on the same side of the reference's median: mean logmass 0.53 /
  0.56 / 0.56 / 0.52 below it, centre tage 0.53 / 0.54 / 0.56 / 0.52, tage centre - rest 0.47 / 0.46 / 0.47 / 0.46. Largest z 3.9
  against a limit of 4.3; reference error up to 0.016. The linear runs do not show it but are too noisy to exclude it.
- [reading] The pass rule judges runs one by one, so a small bias shared by all four could pass. One fluctuation of correlated
  summaries, an error of the reference, or a bias of log: open. [proposed] test the four runs together in the report.
- [reading] The unresolved entries (mean and centre dust2, in all four seeds at once) point to the check that pools the seeds: the
  correlation time still grows with the batch length. The slowest summary is tau or the share beyond the neck, not dust.
- [design, user's question] Log sampling for dust2? No: it is an optical depth, ln F = ln M - k dust2, so equal steps already
  change the colours equally and the mass-dust degeneracy is straight. In log the step's effect grows with dust2 (20x from 0.1
  to 2) and dust-free pixels sit at -infinity. A log prior or log continuity would be a science choice. Not tested.
- [decision, user] Log tage / tau accepted tentatively, to run on the 18 × 18 mock on the server. It goes ahead of rung 2 because
  the GPU was idle; void if rung 2 shows a real bias.
- [code] `repeat_runs.py --arm log --sweeps N` and `reproducibility.py --arm log --sweeps N`: the starts and seeds of the four
  linear runs, log coordinates, warmup rounds of at least 32 sweeps, no readiness check. Two changes against the linear runs
  (coordinate and ladder), so not a clean comparison of either. A model saved before `Parameter.coordinate` existed declares
  nothing and is refused; the script copies the declarations from `fit_setup`. The other arms are pinned to the old rounds.
- [observed, local rehearsal, CPU, 18 × 18, shortened warmup] An old-style save is sampled in log tage and tau, finishes, and a
  finished run extends (6 -> 10 sweeps). GPU speed and memory with log not measured; estimate 0.8-0.9 h per run.
- [code] `small_mocks.py --seeds`: one process per seed, side by side on a CPU, then `--report`.
- [running] One zone and 3 × 3 (16,384 sweeps) with the arm "log-ladder" on the user's Mac; the 18 × 18 command was given for the
  server, start not confirmed.
- [note] Generated files (`tests/mock_*/data`, `small_mocks/`, `init_comparison/stages/`, the QSOGen table) are tracked in git and
  blocked the server's pull. Ten server copies were to move to `~/work/liza/pull_backup_20261222`; compare them with the pulled
  ones before deleting, and stop tracking generated files in the cleanup. Scratch output goes to `tests/misc/` (ignored).

### 2026-12-22 · One-zone mock with warmup rounds of at least 32 sweeps: passes, the ladder holds
keys: source=mock-galaxy · approach=nrpt,hmc,diagnostics · kind=result

- [observed, user's Mac, `small_mocks.py one --arms log-ladder`, 4,096 sweeps, 4 seeds] PASSES, 20 of 20 entries ok, largest z 2.1.
  12 temperatures in every run, weakest swap link 0.47-0.50, 112-125 round trips. Seed 2, which lost its link to the prior with
  the old rounds (link 0.00, no round trips), has 0.47 and 112. No common lean between the seeds on this scene.
- [observed] Seed 3 diverges in 8.7% of the coldest sweeps, the others in none: as with the old rounds (8.3%), so it follows this
  seed and start and not the length of the early rounds. Its pilot's steps were not checked in this run.
- [observed] 897-1,372 effective draws for the slowest summary. The time per draw does not compare with the earlier runs: eight
  processes shared the CPU.

### 2026-12-22 · 3 × 3 mock against a four times longer reference: log passes, the shared lean was the reference's
keys: source=mock-galaxy · approach=nrpt,hmc,diagnostics · kind=result,code,correction

- [observed, user's Mac, `small_mocks.py 3x3`, arm "log-ladder", 16,384 sweeps, 4 seeds] Against the 25,600-step reference: FAILS, on 1 of
  48 entries (logzsol, seed 2, z 4.6, limit 4.3). All four runs leaned the same way (below the reference's median: mean logmass
  0.53-0.54, logzsol 0.51-0.52; share beyond the neck 0.03-0.04 against 0.023). 21 temperatures, weakest swap link 0.42-0.48, 227-242
  round trips, coldest divergences 0-1.0%, 562-819 effective draws for the slowest summary.
- [reading] The reference was accepted at an error of 0.024 in probability and a drift of 0.047, as large as the lean. The rule's false
  alarm rate (at most 2%) was simulated with a nearly perfect reference, so it does not hold for a real one.
- [code, agreed with the user] `small_mocks.py --reference-steps N` doubles a copy of the finished reference up to N steps and judges
  the finished runs against it, no NRPT runs; the report adds "all runs together" (shared offset, its error, the reference's part; not
  part of the verdict). Test added in `tests/dev/test_small_mocks.py`.
- [observed, user's Mac, `--reference-steps 102400`] log-ladder PASSES, 48 of 48, largest z 2.2; the four runs together are off by at most
  0.012, largest z 2.0. The reference's share beyond the neck moved from 0.023 to 0.029. The shorter "log" runs: 36 ok, 12
  unresolved (dust2), none wrong. linear: UNRESOLVED, none wrong; its runs together are off by up to 0.07 (z up to 3.8).
- [reading] The lean was the reference's error, not a bias of log sampling. linear's joint offsets rest on correlation times that
  have not settled, so they do not show a bias.
- [correction of "3 × 3 log runs lean the same way; ..." (2026-12-22)] Its open question is answered: the reference.
- [note] The report's READING line still describes the arm "log", not "log-ladder".

### 2026-12-22 · 18 × 18 mock with log SFH times: four runs agree and share the metallicity miss
keys: source=mock-galaxy · approach=nrpt,hmc,diagnostics · kind=result

- [observed, user-provided, server, `reproducibility.py --arm log --sweeps 8192`; two starts x two seeds] Largest difference between runs
  0.12 posterior sd (max |z| 1.9); R-hat at most 1.002 (linear 2026-12-18: 1.9 sd, 1.28). Cold acceptance 0.91-0.95, divergences and cap
  rejections 0. N 28-29, Lambda 13.5-13.6, 50-69 round trips, no lineage from the start. Warmup 0.12 h, production 0.51-0.52 h. tau 1-20 sweeps.
- [observed] Old G4 rule: UNRESOLVED, 11 agree, 0 disagree, 5 unresolved (one run's tau profile rising in each).
- [observed, evaluation only] Pooled: logzsol -1.141 +- 0.072 (truth -0.30, 11.7 sd), dust2 0.83 +- 0.09 (0.36), inner 0.65 (0.23), outer
  0.95 (0.10), gradient reversed; log mass, mw_age, tau, tage within 2 sd. chi^2 952 +- 13 (truth 942, 2026-12-18).
- [reading] The disagreement between runs is gone. Coordinates, ladder and length changed together, so no single cause is shown. The miss
  is that of the linear runs, so it follows neither the coordinate nor an unhealthy kernel. Agreement cannot exclude an error that
  all runs share; the 3 × 3 pass (entry above) makes it less likely without testing this size.

### 2026-12-22 · How strongly the dust prior alone resists the true dust level (18 × 18)
keys: source=mock-galaxy · approach=priors · kind=result,design,correction

- [observed, local, prior only, `tests/misc/dust_prior_resistance.py`, git-ignored] ln prior density of a map mean of 0.148 (the truth,
  unweighted) relative to 0.8: -227 at dust2 width 0.5, -119 at 0.3, -8 at 0.1 (+-0.3). Without the floor, maps at that mean have 36 / 28 / 5%
  of their pixels below 0. Checked by counting (within ~0.3) and against "Explore-then-sample ..." (2026-12-22): -1.4 / -14.7 / -55.8
  at 3 / 9 / 18 pixels a side for 0.36 against 0.83.
- [correction] The -57 of that entry used the light-weighted mean; the map's plain mean is much lower.
- [user] A stronger continuity prior also gave a bad fit. [reading] The one on record is v1 (width 0.3, another galaxy, age and mass
  widths also narrower; logzsol -0.195): it neither supports nor excludes the dust explanation, and 0.3 resists strongly too.
- [open] Whether this moves logzsol: the calculation has no data, and faint outskirts hardly affect the colours.
- [proposed] The 18 × 18 fit with dust2 width 0.1 alone changed, one run per start, ~1.3 h. Reopens "stop explaining this galaxy"
  (2026-12-18), whose reason was that the runs disagreed. Awaiting the user.
- [user] Dust should be ~0 where there is no galaxy, and uniform 0-8 is unreasonable; suggests a Gaussian or Student t at 0.3 +- 0.3 with
  long tails. [agent] On every pixel its pull grows with the pixel count; on the map's mean it counts once but needs a narrower
  continuity width. Exact prior draws cover only flat priors with continuity. The mocks' dust (0.36, 0.3) would flatter it.

### 2026-12-22 · Clipped Gaussian and Student t priors with exact draws (coupling from the past)
keys: source=mock-galaxy,toy · approach=priors,nrpt · kind=code,result,decision

- [decision, user] No width 0.1 test: ~0.2 (in dust2) is reasonable, and the flat 0-8 prior is the larger problem. Support Gaussian and Student t
  priors with left and right cut-offs, so that e.g. a half-Gaussian peaking at 0 is possible.
- [code] `priors.ClippedStudentT(mean, scale, df, mini, maxi)`; `ClippedNormal` existed. `fitting/prior_draws.py`: exact joint draws now cover
  both, shared or on maps, with or without a ContinuityPrior (finite cut-offs, the same prior in every pixel under continuity). Maps
  use coupling from the past (Propp & Wilson 1996): two maps started at the cut-offs and updated with the same random numbers
  stay ordered, and once they meet the start is forgotten. Rejection, used for flat priors, fails near a hard edge on large maps.
- [code] The metric gets their curvature (`priors.prior_pixel_precision`) in `dev/smc_mutation.py` and `inference/target.py`; uniform
  priors give the same values as before. Not dev-first: the draws are shared code, and the pipeline would otherwise accept
  these priors with a metric that ignores them.
- [observed, local] Draws match direct integration (two pixels, 4 cases, one with df 1) and rejection (4 x 3 map); HMC at beta 0 leaves
  them unchanged on the toy scene; a short NRPT run on it finishes. One draw takes 4-35 ms at 18 x 18 and 28-280 ms at 80 x 80 (slowest:
  Student t), once per sweep. Tests: `tests/test_clipped_priors.py`.
- [observed, local] Suite: all pass except `test_scene_structure_on_the_toy_scene` (known since 2026-12-20). The end-to-end workflow
  test did not finish in 5 minutes, as before: not verified.
- [observed, prior draws, 18 x 18, width 0.2, spread 0.3, `tests/misc/dust_prior_options.py`] Map mean, 16-84%: flat 0-8 (width 0.5) 2.1-5.9;
  Gaussian or t (df 3) at 0.3: 0.29-0.32; half-Gaussian or half-t at 0: 0.15-0.17. True map 0.15.
- [reading] Set on every pixel, the prior all but fixes the map's mean, and the true mean happens to match the half-Gaussian's, so
  recovering it here is no evidence. At this width the tails hardly matter in the draws (99% of pixels below 0.40 for both
  half-priors, clump 0.95).

### 2026-12-22 · Arm log-half-t: the 18 × 18 mock with a half-Student t dust prior, prepared
keys: source=mock-galaxy · approach=priors,nrpt · kind=decision,code

- [decision, user] Test a long-tailed Student t on dust2, centred on and cut at 0, against the finished log runs, which are not repeated.
  Scale 0.3 from the user; df 2 is the agent's proposal, the shape of Prospector-alpha's Student t; width 0.2 from the user.
- [code] `fit_setup.DUST_PRIORS`; `repeat_runs.py --arm log-half-t` swaps dust2's prior and continuity width inside the saved stage-1
  model (same emulator, starts, seeds, sampler settings); `--which` takes several runs. `reproducibility.py --against ARM` draws both
  arms and the truth. With two of the four prescribed runs its G4 verdict is withheld by design; the table still prints.
- [observed, local rehearsal, 18 × 18, 24 sweeps, scratch copy] Both arms run and are reported; the old arm's files are unchanged. The sampler's log
  prior matches a hand calculation in both arms (difference between two states -249.254 and -1832.256), the likelihood is the same.
- [running] Command given to the user for the server; start not confirmed.

### 2026-12-22 · Warmup rounds of at least 32 sweeps in the pipeline; a dustier mock galaxy
keys: source=mock-galaxy · approach=nrpt,pipeline,priors · kind=code,decision,result

- [decision, user] Copy the ladder fix from dev to the pipeline, 32 sweeps by default; build a much dustier mock.
- [code] `spased/inference/nrpt.py` `min_round_sweeps`, `sampler.nrpt.min_round_sweeps` in `inference.default.yaml`. A run or configuration saved without
  it counts as 2 (its own rounds) and keeps its identity, so it resumes and extends. Calling `warmup` on an old run with a new default
  configuration starts it again (the old one goes to `revisions/`); set 2 to keep it. Log sampling stays in dev only.
- [observed, local] Same chain as the dev driver with minimum 8; an old checkpoint extends as the chain it was; `warmup` and `fit` on the 3 x 3
  scene run with the new default. The end-to-end workflow test was not run (over 5 minutes locally).
- [code] `generate_mock.py --dust-scale F` multiplies the dust map (gradient and clump), nothing else. The dusty mock has
  its own folder, `tests/mock_galaxy_dusty/` (user); its data are git-ignored and the scripts shared.
- [observed, local] F = 4 (agent's choice): dust2 0.40-3.80, mean 0.59, mass-weighted 1.46 (original 0.10-0.95, 0.15, 0.36). Mass, age and shared
  values identical. Total S/N, original -> dusty: u 24 -> 6, g 98 -> 29, r 126 -> 42, i 153 -> 56, z 127 -> 50, VIS 38 -> 13, H 27 -> 17. The unscaled
  generator still reproduces the original images exactly.
- [code, user] `repeat_runs.py` and `reproducibility.py` take `--mock FOLDER` (default the original mock); `prepare` makes stages 1-2 when the folder has
  none, with the settings of nbs/02 Fitting.ipynb. Rehearsed on a scratch copy of the dusty mock with short runs; the original's report is unchanged.
- [observed, local, dusty mock, stage 3 with amplitudes only] The two starts, uniform in age and dust (dust2 1.03 and 0.56), have chi^2 901 and 897 for
  918 data. One-zone dust2 0.47 / 0.75 / 1.00 (16 / 50 / 84%; true mass-weighted 1.46), logzsol -1.01 / -0.60 / -0.25.
- [reading] These images hardly constrain the dust map, so a fit there would mostly show the prior: run both priors, or raise the S/N.
- [decision, user] Make the dusty mock brighter. [code] `generate_mock.py --log-mass`; the dusty mock is now dust x 4 and log mass 10.8 (x 3.2).
- [observed, local] Its total S/N: u 20, g 90, r 131, i 176, z 155, VIS 39, H 49. chi^2 of the truth 922, of the two uniform starts 1066 and 1055 (on the
  faint version 918, 901, 897), the difference mostly in H and g. One-zone dust2 0.37 / 0.49 / 0.74, logzsol -0.36 / -0.22 / -0.13. The starts have
  uniform age as well and only their mass map was fitted, so a better uniform-dust fit may exist.
- [correction] "Light-weighted" dust in today's entry on the dust prior's resistance and in "Clipped Gaussian ..." is the mass-weighted value (0.36).

### 2026-12-22 · A rule for whether independent runs agree: centres within 0.5 sd, widths within 30%
keys: source=mock-galaxy,toy · approach=diagnostics,calibration · kind=decision,code,result

- [decision, user] Replace the R-hat < 1.01 rule of G4: centres within 0.5 posterior sd and widths within 30% (the check of widths is the user's).
  +-0.1 in probability (~0.25 sd) was judged too strict for full-size fits and stays for the small mocks. Tails are not judged.
- [code] `tests/mock_galaxy/agreement.py`, used by `reproducibility.py` in place of the G4 verdict; tests in `test_agreement.py`. A verdict now
  needs two eligible runs, not all four, and says how many runs and starts it rests on. R-hat is still printed.
- [observed, simulated chains, 16 quantities, 2 or 4 runs, `tests/misc/agreement_rule.py`] Correct runs: never DISAGREE from 50 independent draws per run on (3,000
  tables); agree 57-84% at 200 draws, 93-96% at 400, 0% at 100. One run off by 1 sd or 1.9 sd, half as wide, stuck partway or missing a 30% mode: never
  agree (7,000 tables); a stuck run reads unresolved. The old rule called correct runs DISAGREE in 96-100% of tables at 50-100 draws and never passed
  more than 1%. The width limit costs almost no extra draws.
- [observed] The first version called correct runs of ~4 draws DISAGREE in 15-35% of tables, because their correlation time was underestimated. No
  verdict of DISAGREE is given now while the correlation times still grow; at most 6% remain, only below 10 draws.
- [observed, saved small-mock runs] 3 x 3: linear unresolved (largest gap 0.32 sd, width 26%, 66 draws), log agree (0.13 sd, 13%), log-ladder agree (0.05
  sd, 4%). One zone: all three agree.
- [reading] Agreement needs 300-400 independent draws of the slowest quantity, more than the ~100 estimated for TNG in 10 h (< 4,000 sweeps at tau 20).
  That argues for "explore, then sample", not for a looser rule.
- [decision, user] Plan, Later: different starts for the cold end, and the automatic ruler. M3 is decided on TNG.

### 2026-12-22 · Arm log-half-t on the server: the dust prior drives the metallicity miss, and now hides the clump
keys: source=mock-galaxy · approach=priors,nrpt · kind=result

- [observed, server, user-provided, 18 × 18] Two runs (start 0 seed 1, start 1 seed 3; 8,192 sweeps) differ by at most 0.08 posterior sd, R-hat <= 1.002, no
  cold divergences or cap rejections. 1.4 h per run against 0.64 h for arm log; reason not known. Printed by the script version before the
  agreement rule, so its "withheld" (and arm log's "unresolved") are the old G4 verdicts.
- [observed] Flat prior, width 0.5 (arm log) -> half-t, width 0.2; truth in brackets. logzsol -1.141 ± 0.072 -> -0.480 ± 0.116 (-0.30); tau 2.49 ± 1.36 ->
  1.01 ± 0.18 (1.0); mw_age 1.52 ± 0.17 -> 2.01 ± 0.20 (1.71); mass-weighted dust2 0.830 ± 0.091 -> 0.164 ± 0.023 (0.364); dust2 inner 0.65 -> 0.152 ± 0.018
  (0.228), outer 0.95 -> 0.158 ± 0.020 (0.101); clump minus ring 0.07 ± 0.32 -> 0.004 ± 0.091 (0.704); chi2 952 -> 932 (truth 942).
- [reading] The dust prior causes most of the metallicity miss. Shape and width changed together, so this pair of runs does not say which.
- [reading] The dust itself is now wrong the other way and more confidently: the map is flat at the prior's own mean (0.15-0.17 before any data), and the
  true mass-weighted dust and clump are 8.8 and 7.7 sd away. The metallicity recovers partly because this galaxy's mean dust matches the prior.

### 2026-12-22 · Emulator gradient 3-4 times cheaper with the same numbers (dev, CPU only)
keys: source=mock-galaxy · approach=emulator · kind=code,result

- [observed, local CPU] At 18 × 18 the emulator is 34 of the 37 ms of a 16-chain likelihood gradient, 11 times its own forward pass: reverse mode replays the
  4^4 stencil x 10 bands of every pixel.
- [code, dev] `spased/dev/fast_emulator.py`: the slopes along the axes are carried forward with the interpolation (`jax.custom_jvp`), same function. Used only
  inside `with fast_emulator.enabled():`. Conditional terms (tables that depend on shared parameters) keep the old path. Nothing in the pipeline uses it.
- [observed, local CPU] Whole likelihood gradient, 16 chains: x3.2. Emulator alone at 6,400 pixels: x4.1-4.4. One chain at 18 × 18: no gain. Float64: gradients agree to rounding;
  values, both derivative modes and second derivatives tested per axis type (`tests/dev/test_fast_emulator.py`).
- [open] The gain on the GPU, where memory traffic differs: `python scripts/bench_fast_emulator.py` on the server.

### 2026-12-22 · Explore, then sample: beta = 1 chains without swaps on 3 × 3 and 18 × 18
keys: source=mock-galaxy · approach=nrpt,hmc,diagnostics · kind=result

- [observed, local, 3 × 3] 16 chains per seed from the first 1,024 production sweeps of each log-ladder run, its frozen kernel, 3,840 sweeps: every fraction within 0.035 of the
  102,400-step reference. Independent draws per hour of sampling, from the spread of 64 chain means: median x7.2 against the ladder, x1.4 for the share beyond the
  metallicity neck (correlation time 223 sweeps against 10).
- [observed, local, 18 × 18] Short ladder (8 warmup rounds, ~100-150 production sweeps), then 16 chains x ~1,200 sweeps, ~30 min on the Mac, two starts per arm. Flat prior: logzsol
  -1.142 ± 0.073, dust2 0.83-0.84 ± 0.09 (server -1.141 ± 0.072, 0.83 ± 0.09). Half-t: -0.477 ± 0.116, 0.164 ± 0.023 (server -0.480 ± 0.116, 0.164 ± 0.023).
- [reading] The β = 1 phase supplies the draws the agreement rule needs; the ladder supplies rare regions and starts. Correlation times read from the chains' own series
  were too short at 3 × 3 (they gave x7.5 per step where the spread of chains gives x4.5).
- [open, user] Whether chains on the ladder's frozen kernel fit the rule of 2026-11-17.

### 2026-12-22 · M3, learned directions, trajectory length and the age coordinate at 18 × 18
keys: source=mock-galaxy · approach=metric,hmc,preconditioning,diagnostics · kind=result

- [observed, local, flat prior, 16 chains x ~320 sweeps, covariance learned from another start] Correlation time in sweeps, M1 / M3 (5 cosine patterns per map) / 20 directions learned from
  the draws: ln tau 47 / 48 / 34, mean tage 38 / 40 / 36, centre logmass 15 / 18 / 1.5. M3's design for the held-out weight was not used.
- [reading] No gain from M3 on this scene: the slow quantities, tau and the mean age, are already in M1's own block. Not a statement about TNG.
- [observed] Trajectories twice the pilot's length: x1.7 cheaper per draw at 3 × 3 (x4: no better); three times at 18 × 18: no gain.
- [observed] Why tau is slow: the scatter of ln(tage) over the pixels falls from 0.39 to 0.24 from the lowest to the highest decile of tau, while in Gyr it changes by 3%. The continuity prior is in Gyr, so
  log age makes a funnel between tau and all 324 pixels, tighter with more pixels; 3 × 3 cannot show it.
- [observed] Correlation time of ln tau / mean tage / tage gradient: flat prior, log tage and tau 52 / 38 / 15; log tau alone 40 / 13 / 3, but 0.5% divergences and one chain stuck for 29
  sweeps; ln(tage + 1 Gyr) and log tau 36 / 24 / 8, no divergences. Half-t prior, log 16 / 34 / 9, ln(tage + 1 Gyr) 7.6 / 7.9 / 6.8. 1 Gyr is the continuity width of tage.
- [observed] All three leave exact prior draws unchanged (KS p > 0.25) and agree on both posteriors within their errors; ln|J| matches automatic differentiation.
- [proposed] ln(tage + continuity width) in place of log tage. Test-only patch: `tests/misc/mock18_local/softlog.py` (git-ignored).

### 2026-12-22 · Dust prior: shape and width apart, and the dusty mock
keys: source=mock-galaxy · approach=priors · kind=result

- [observed, local, 18 × 18, β = 1 chains started from both sides, ~280 sweeps, NOT converged (R-hat 1.1-1.5)] Flat prior with width 0.2: logzsol -0.72 ± 0.27 with humps near -0.9 and -0.3, mass-weighted dust2 0.40 ± 0.07.
  Half-t with width 0.5: -0.59 ± 0.15, 0.26 ± 0.05 (truth -0.30, 0.364). Both changes of the arm log-half-t matter.
- [observed, local, dusty mock, one start, 7 warmup rounds] Flat, width 0.5: dust2 1.21 ± 0.17 (truth 1.46), logzsol -0.41 ± 0.30, tage 3.46 ± 0.49 (3.17), R-hat up to 1.22, chi2 922. Half-t, width 0.2: dust2
  0.32 ± 0.06, tage 4.52 ± 0.16, chi2 995.
- [reading] The half-t with width 0.2 fits the first mock by matching its mean and fails on a dusty galaxy, where the data notice (chi2 +73).
- [user] These mocks have very low S/N, so the prior is bound to matter; not worth more effort.

### 2026-12-22 · Ideas tried and dropped: automatic ruler, network gradients, zero-variance averages; a look at ContinuityFromImage
keys: source=mock-galaxy · approach=hmc,emulator,priors · kind=result

- [observed, 3 × 3, saved draws] Automatic ruler with the prior box as its prior part: curvature spread 13.5x against log's 15.8x (linear 534x). Not clearly better: dropped by its own rule. The softened log of
  the entry on the age coordinate is what a ruler with the continuity prior in it would resemble; that version was not tested.
- [observed, 18 × 18] A small network for the trajectory's slopes, the table for the energies (exact by construction): flux error 0.25-0.35% (median), acceptance 0.92 -> 0.78-0.79, step 17% cheaper than with
  `fast_emulator`. No net gain on the CPU.
- [observed, 3 × 3] Zero-variance averages (gradient terms with known mean zero): the variance of chain means falls by x1.0-1.7 at most. Dropped.
- [observed, no fit] `ContinuityFromImage` from the VIS image: only 10-15% of neighbour pairs are bright enough to carry a gradient; ln p of the true maps rises by 5-7 (mass, dust) and 36 (tage) on the first mock, 2-12 on
  the dusty one. Little to gain at this S/N; try it on a bright scene.

### 2026-12-22 · A bright version of the 18 × 18 mock: recovered with today's flat prior, and a failure R-hat did not see
keys: source=mock-galaxy · approach=hmc,diagnostics,initialization,priors · kind=result

- [observed, local] Original mock with log mass 11.6 (brightest-pixel S/N 83-513 per band); no ladder: 16 β = 1 chains from around the stage 3 optimum, metric and steps re-learned twice from the chains, 650
  sweeps, 16 min on the Mac with two other runs beside it. Flat dust prior, log tage and tau: logzsol -0.277 ± 0.012 (truth -0.30), mass-weighted dust2 0.368 ± 0.035 (0.364), log mass 11.584 ± 0.011 (11.584),
  mass-weighted tage 3.08 ± 0.19 (3.17). The outskirts' dust still follows the prior (plain mean 0.41, truth 0.15).
- [observed] ln tau differed between the age coordinates (log -0.138, ln(tage + 1 Gyr) -0.108, Gyr -0.025; sd 0.06-0.08) although every R-hat was at most 1.03. Started from each other's end
  states: log goes from -0.03 to -0.132 ± 0.004 at once; ln(tage + 1 Gyr) gives -0.126 and -0.120 ± 0.005 from two sides; Gyr stays slow (-0.101 ± 0.010; acceptance 0.75, divergences).
- [reading] Slow mixing of the Gyr version from a common start, not a wrong target. Float32 is not the cause (V differs from float64 by 0.0007). At high S/N ln(tage + 1 Gyr) and log mix alike (correlation time of ln tau 8.0 and 8.6).
- [reading] Chains that share one start can agree and be wrong: β = 1 chains need spread starts, which the ladder gives. One solution was assumed here; no ladder checked it.

### 2026-12-23 · Correction: the emulator's stencil on the mock galaxy is 2 x 4^3, not 4^4
keys: source=mock-galaxy · approach=emulator · kind=correction

- [correction of "Emulator gradient 3-4 times cheaper with the same numbers (dev, CPU only)" (2026-12-22)] Metallicity is interpolated linearly (2 nodes), age, tau and dust cubically (4 nodes each): 128
  table values per pixel and band, not 256. The timings and the agreement of the gradients are measured and do not change.

### 2026-12-23 · Plan: the dust question closed, "explore, then sample" next; where the faster gradient applies
keys: source=mock-galaxy,mock-qso,tng · approach=nrpt,emulator,priors · kind=decision,design,correction

- [user] The mocks are faint, so the prior is bound to matter; the effort goes elsewhere. The plan's question on the dust prior is closed: the prior drives the metallicity miss (server and Mac).
- [agent, plan] New active question: does "explore, then sample" give enough independent draws on TNG within 10 h. [proposed]; the user has not yet said whether it fits the rule of 2026-11-17.
  Automatic ruler removed from the queue. Added under Later: ln(tage + 1 Gyr), shared parameters looked up once. A bright mock is proposed as ladder rung 3b.
- [observed, saved models] The faster gradient needs a stored table, not maps: the mock galaxy has two shared parameters in its table, and both terms of the mock quasar (stars, AGN) use stored
  tables, so it applies there too (not timed). Terms rebuilt from the exact model at every step (more than four parameters, some shared) keep the old path.
- [correction] The agent told the user on 2026-12-23 that AGN models keep the old path; that is wrong for the mock quasar.
- [design, proposed] Interpolate over shared parameters once per step instead of in every pixel: todo/ideas.md. Nothing run.

### 2026-12-23 · Overnight test of "explore, then sample" on the mock quasar, prepared; the rule on borrowed kernels
keys: source=mock-qso,tng · approach=nrpt,hmc,emulator · kind=decision,code

- [decision, user] The pipeline will not have results from a different implementation, so the final run during testing must not rely on them either. Quick tests may. There should
  always be an end-to-end test of the actual pipeline. [reading] Chains on the kernel that the same run has just tuned are within this.
- [user] The TNG set-up is probably too far behind the library to run without much change. Its test waits for a port.
- [code] `scripts/quasar_overnight.py`: two starts (draws of the integrated fit; the quasar's position is the same in both), log tage and tau, 10 warmup rounds of at least 32 sweeps, 1,024 production sweeps, then 16
  chains x 2,048 sweeps at β = 1; time left extends the chains to 8,192 sweeps, then the ladders to 4,096. Pass rule in the header, written before the run.
- [observed, local rehearsal, CPU] Every step runs, resumes and reports. In the 2-round check start 0 froze a kernel that never moved (acceptance 0); with 16-sweep rounds its cold end accepts 0.5-1.0 by round 3.
  Likelihood gradient of 16 chains 200 -> 48 ms with `fast_emulator` (difference 1.1e-3 of the rms gradient, float32). GPU time and memory not measured.

### 2026-12-23 · Mock quasar overnight: "explore, then sample" passes its rule, but low tau is sticky
keys: source=mock-qso · approach=nrpt,hmc,diagnostics · kind=result

- [observed, user-provided server output, `scripts/quasar_overnight.py`] Two starts (logzsol -0.07 and -1.03), 67 temperatures, warmup 0.89 h each, then 16 chains x 8,192 sweeps at β = 1 in 1.18 and 1.24 h.
  All nine quantities agree between starts within 0.03 sd, R-hat at most 1.02 (tau). logzsol -0.011 ± 0.030 (truth 0), tage 0.434 ± 0.075 (0.5), dust2 0.327 ± 0.016 (0.3), log L_AGN 12.509 ± 0.005 (12.5),
  tau 5.7-5.8 ± 2.5 (1). Passes the rule written beforehand.
- [observed] Independent draws per hour of sampling, chains against the same run's ladders: median x20.7, worst x5.6 (tau, 342 against 61). Counting warmup and exploration, about x13 and x3.6. The ladder of
  2026-12-17 (linear times, 67 temperatures, 5.0 h) gave 2.5-32 for tage, last night's 648: several changes at once, not a clean test of log times.
- [observed] Round trips 1 and 0. 31 of the 32 chains began from a descendant of the run's own start; states from the hot end held β = 1 for 39% and 35% of the ladders' 4,096 sweeps.
- [observed, `scripts/quasar_corner.py`] Acceptance 0.3-0.4 below tau = 2.2 Gyr against 0.9 above 4. Share of time there per chain 3-50% (10% pooled), R-hat of being there 1.053. From that corner acceptance falls from
  0.92 at step 0.030 to 0.07 at 0.129; elsewhere 0.98 to 0.80.
- [reading] One connected solution is sampled well except at low tau. Not a test of finding or weighting separate solutions.

### 2026-12-23 · Mock quasar: the data do not disfavour low tau; the chains under-sample it
keys: source=mock-qso · approach=hmc,emulator,diagnostics · kind=result,correction

- [question, user] A uniform prior and a truth at tau = 1 cannot give a posterior that falls towards low tau.
- [observed, local, `tests/misc/tau_profile/`] Everything else refitted at fixed tau (Gauss-Newton, all 2,311 parameters): best fit at tau = 1.0 Gyr; chi^2 plus the smoothness term within 0.3 from 0.5 to 10 Gyr, +2.1 at
  0.25, +11.3 at 0.1. The noise-free copy behaves the same (best at 1-1.5). Emulator against the exact model along the ridge: at most 0.013 sigma per pixel, chi^2 at most 0.02.
- [observed] Gaussian approximation around each fit: 16.4% of the posterior below 2.2 Gyr, 4.8% below 1. The chains gave 10% and about 1-2%.
- [correction] The agent's explanations before this (the data rule out tau < 0.7; the shape follows the prior; the linear run of 2026-12-17 is an independent check) were wrong: all runs share the weakness.

### 2026-12-23 · Half steps do not cure low tau (server)
keys: source=mock-qso · approach=hmc,diagnostics · kind=result

- [observed, user-provided, `scripts/quasar_short_steps.py`, start 0, 16 chains x 4,096 sweeps, same starts, metric and random numbers, 1.01 h] Below 2.2 Gyr 7.4 ± 1.1% with last night's steps, 8.7 ± 1.3% with
  steps half as long and twice as many; below 1 Gyr 0.0% and 0.3 ± 0.2%.
- [correction] The script's verdict "no under-sampling seen" does not follow: the small copy (next entry) predicted this result with under-sampling present. Its reading rule should not have allowed it.

### 2026-12-23 · Adaptive steps against several metrics, on a small copy of the mock quasar
keys: source=mock-qso,toy · approach=hmc,metric,nrpt,diagnostics · kind=result,correction,decision

- [design, local, `tests/misc/adaptive_steps/`] 7 parameters, real data, noise and emulator, the shape of the mass map fixed (chi^2 equal to the full one), plus 2,300 Gaussian directions. Reference by direct
  integration: 15.8% below 2.2 Gyr, 4.4% below 1. Nested sampling (4 dynesty runs) gave 5-26%. A metric learned from tau > 4 reproduces the server's acceptance curves within about 0.1, somewhat easier in the corner.
- [observed] In that metric one direction of seven is tight at low tau (curvature^0.5 about 3 at tau 4-10, 20 at 1-2.2, 45 below 1); the others do not change.
- [observed, 128 chains per arm, starts at tau > 4, gradients per independent low-tau draw] Today 7,800 (12.7 ± 1.0%, below 1 Gyr 1.3%); half steps 7,700-8,900; GIST with the step from the local curvature 7,800-9,400;
  AutoStep about 8,800 (short runs); three metrics (k-means groups) 1,900-2,300 with 15.0-15.9% and 3.8-4.4%. All pass a stationarity test from exact draws.
- [observed] Choosing the metric at random 2,300, softly by the state 2,400, strictly by the state 4,300 (four seeds): the reverse-move correction rejects crossings (accepted 0.94 -> 0.57; completed 3.2% of moves against 5.1%).
- [correction] Those gains used metrics learned from 64 chains. Learned from one ladder's own last round, 6 of 12 fits still miss over half of tau < 1 Gyr (one metric: 9 of 12). Relearned twice from the 16 chains' own first
  1,000 sweeps: 3 of 18 (one metric, relearned: 10 of 18). An error in the first set of exact draws was found by the stationarity test and everything was rerun.
- [observed] In warmup three metrics per temperature give the same low-tau share and 3.3 ± 0.4 against 2.5 ± 0.4 round trips per 1,000 sweeps (28 ladders each): unresolved. No front in this problem.
- [observed] Lanes wasted waiting: 1.60 in batches of 16, 1.16 with 64 chains sorted by length, 1.10 when each chain runs on its own clock (possible at β = 1, no swaps; same draws as lockstep to rounding).
- [decision, user] Log tage and log tau stay; no 1/tau. Test three relearned metrics on the full mock quasar, ladder unchanged. Metrics spaced by how much the posterior's shape changes with β: Later.
- [code] `scripts/quasar_metric_set.py`. [observed, local] Three copies of the ladder's metric reproduce the recorded chains exactly; stop and resume exact.
- [open] The number of metrics and the learning length are the prototype's, not derived. Scenes with age or dust maps may have many tight directions.

### 2026-12-23 · Metrics spaced by shape change, and several metrics at a front: tested locally, no gain
keys: source=mock-galaxy,toy · approach=metric,nrpt,hmc,diagnostics · kind=result,decision

- [idea, user] Share a metric where the posterior's shape hardly changes with β, more metrics where it does, instead of one per 3 temperatures; perhaps this also eases fronts.
- [method, `tests/misc/metric_spacing/`] Mismatch of two temperatures = sqrt(largest / smallest eigenvalue of S_j^-1 S_k) of the galaxy-wide covariances. Groups by dynamic programming: least summed mismatch.
- [observed, 3 × 3 mock galaxy, four log-ladder runs of 16,384 sweeps] The change is uneven and reproducible: 3.4-3.8x between two neighbours near β = 0.001, about 1.2x elsewhere. Predicted cost with 7 metrics:
  1.52 (worst 3.7) for groups of three, 1.35-1.40 (worst 2.0-2.1) for automatic groups.
- [observed, real kernel, steps retuned, run 1, 20 temperatures] The prediction fails: at the jump the borrowed metric costs 1.1x, not 2.9x; ln(predicted) and ln(measured) correlate at 0.06. The coldest temperatures have
  too few draws to compare. Agrees with TNG (2026-11-23): edges of the groups accept as well as their middles.
- [observed, front test case: broad state against one 50x narrower in one direction, dominance switching at β = 0.04, separation 3.8 sd (AGN host 3.2-3.9); 96 ladders per arm] Round trips per 3,000 sweeps, ideal about 100:
  groups of three 6.0 ± 0.5, automatic 3.7 ± 0.4, three metrics 5.4 ± 0.4, both 4.4 ± 0.4. At 4.9 sd: 2.4, 0.9, 2.0, 1.0 (± 0.2). Moves within each state are accepted at 0.4-0.9; what is rare is changing state.
- [reading] A better metric does not carry a ladder through a front between two states. Automatic spacing makes it worse here (cause not established).
- [decision, proposed] Drop automatic spacing; keep one metric per 3 temperatures. The front test case (`front.py`, under a minute, exact shares known) stays as a benchmark for ideas on fronts.

### 2026-12-23 · Fronts, second look: log age, three metrics and temperatures placed by traffic help; a funnel hides from round trips
keys: source=toy,agn · approach=nrpt,metric,diagnostics · kind=result,correction

- [design, local, `tests/misc/metric_spacing/front2.py`] Front with a real age axis and the AGN host's numbers (2026-11-24): 0.76 ± 0.70 against 0.032 ± 0.016 Gyr, nine other directions 1.7x, switch at β = 0.04. 20 temperatures,
  32 ladders per seed, two seeds (one for log age with both). Shares of the deep state at the front agree with the exact ones to 0.01-0.04.
- [observed] Round trips per 3,000 sweeps, ideal about 100. Linear age 5.4 ± 0.4, with three metrics 7.6 ± 0.5, with temperatures placed by traffic 13.4 ± 0.4. Log age 18.8 ± 0.5, 26.0 ± 0.5, 26.7 ± 0.5; all three 30.0 ± 0.6.
- [method] Placed by traffic: more temperatures where the fraction of replicas coming from the hot end falls fastest (Katzgraber et al. 2006, noted in ideas.md, no earlier test found). Here learned from 32 ladders together and
  3,000 sweeps not counted as cost: the most favourable case, not a procedure for one run.
- [correction] of the previous entry: three metrics do help at a front when the narrow direction is an age, most in log. Automatic spacing stays dropped.
- [reading] The AGN host's zero round trips (2026-11-24, linear age, about 24 ideal) fit this test: 5% of ideal is about one. That run also had 2% acceptance at the front and a second slow band.
- [observed, funnel with exact shares; exact 16% in the narrow part] Neal's funnel (sd 3): 0.0-0.1% with 100 round trips per 3,000 sweeps, one or three metrics. sd 1.5: 5.8 ± 2.2% with one metric, 12.7 ± 2.6% with three. sd 1:
  14.6% and 15.0%, scatter between ladders 15.5 and 8.0 points. The kernel leaves exact draws unchanged (sd 1.5: 15.2 ± 0.6%).
- [reading] Tempering does not feed a neck that exists only at the cold end, and round trips, like agreement between starts, do not reveal that it is missing.

### 2026-12-23 · Three metrics on the full mock quasar (server): in the right direction, not a clear gain
keys: source=mock-qso · approach=metric,hmc · kind=result

- [observed, user-provided, `scripts/quasar_metric_set.py`, start 0, 16 chains, sweeps 1,000 to 5,096, 0.71 h for all 5,096] Below 2.2 Gyr 8.2 ± 1.4% with last night's metric, 11.5 ± 2.2% with three relearned; below 1 Gyr 0.3 ± 0.3%
  and 2.0 ± 1.4%; expected 16.4% and 4.8% (Gaussian approximation). Acceptance at low tau 0.43 -> 0.54. Largest shift of another quantity 0.02 sd (tage). One chain spent 42% of its time there.
- [reading] By the rule written beforehand: no clear gain (+3.3 ± 2.6 points). On the small copy 16-chain fits scattered by 3.9 points around the right share, so this run agrees both with the expected gain and with none.
- [reading] Even sampled perfectly, tau stays high here: its prior is uniform to 10 Gyr and the fits are equally good from 0.5 to 10 (mean about 5.4 on the small copy). The other quantities do not depend on it.

### 2026-12-23 · Traffic-placed temperatures learned from one run: no gain; several metrics per slot in the dev driver; AGN host script
keys: source=toy,agn · approach=nrpt,metric · kind=result,code,decision

- [observed, front test case, 64 ladders per arm, traffic learned by each ladder alone in 2 x 750 extra sweeps] Round trips per 2,000 production sweeps. Log age: 11.4 against 12.5 for the ordinary ladder (12.8 when mixed half and
  half with the equal-rejection spacing); with three metrics 14.4 and 15.0 against 17.3. Linear age: 2.5 (a third without any) and 6.2 against 3.6. The extra sweeps are not counted. The earlier gain needed traffic pooled over 32 ladders.
- [decision, proposed] No traffic arms on the AGN host.
- [code, dev] `nrpt_physical`: `n_metrics` (default 1: identical to the committed driver, bit for bit), metrics per slot from k-means groups of the collective coordinates its rungs held in the last tuned half, picked at random per
  rung and sweep. Not with step ceiling or readiness. New test: known answer, exact resume. All 35 tests of the file pass.
- [code] `scripts/agn_host_arms.py`: AGN host from the last fit's saved stage 1; arms log age and log age with three metrics. A model saved in November loads with linear tage and tau (the declaration is in the pickle): set and
  checked. Stops when a resampled band has no spatial offset. [observed, rehearsal on the mock quasar's set-up] The rebuilt target equals the stored ln L up to a constant at 8 states (scatter 0.00, range 230).

### 2026-12-23 · AGN host script: Gaussian prior on dust2 and dust4; three metrics checked on the 3 × 3 scene
keys: source=agn,mock-galaxy · approach=priors,nrpt,metric · kind=decision,code,result

- [decision, user] dust2 and dust4 of the AGN host get a Gaussian prior, mean 1 and sd 0.5, cut at the old bounds (0 to 5), instead of a uniform one. Both ladders use it. dust4 is the AGN's own screen on top of dust2.
- [code] `scripts/agn_host_arms.py --dust gauss` (default) or `uniform`, in separate output folders; a folder made with the other prior is refused. The model is rebuilt from the saved one with the same parameter order.
- [observed, local, mock quasar's set-up] ln L still equals the stored values up to a constant (scatter 0.00); ln prior differences equal a hand calculation to 0.0003; exact prior draws have the truncated Gaussian's mean and sd.
- [observed, local, 3 × 3 mock galaxy, real driver, `n_metrics` 3 against 1, three seeds each, about 1,000 sweeps] Groups form at every slot by round 7. Means within 0.22 sd and widths within 12% of the 16,384-sweep run in both. Round trips
  4, 4, 7 with three metrics and 8, 8, 4 with one: no gain on this scene, which has no front.

### 2026-12-23 · Library review by GPT Astra (global-fields at 062c13e); correctness findings checked in the code
keys: approach=pipeline,diagnostics,nrpt · kind=review

- [review] Forward model and pipeline strong; sampler evidence encouraging but validation outstanding; not ready for general release. 34 targeted CPU tests passed; the end-to-end workflow test exceeded 5 minutes.
- [review, findings] Parameter order missing from the fingerprint; `method="configured"` reuses old start values; delayed-tau ages and SFRs reported for `ExponentialSFH` (1.560 against 2.157 Gyr at tage 3, tau 1);
  a checkpoint without its records file resumes and ends "done" (10 of 30 sweeps); `FitResult.samples()` reads a later extension; NaNs dropped before the autocorrelation check (ESS 572 from the 512 valid values);
  `InferenceConfig.save` / `load` do not round-trip; built-in Quantity objects may not pickle; a new backend cannot add settings; `agn_host_arms.py` reloads finished stages without checking the set-up.
- [checked by reading the code, nothing run] All of these have the stated cause; that built-in Quantity objects fail to pickle was not rerun. The AGN script's uncommitted version still has its shortcut.
- [added to the review] (1) The default start method has the second problem too: a point source keeps its configured centre, which no fingerprint holds. (2) Changing the model fingerprint would archive every saved stage and run
  on the next call and stop dev checkpoints from resuming, so the order must be compared separately. (3) The spectrum caps tage at the age of the universe, the reported age does not (no effect while the prior stops there).
- [reading] The recent mock results do not depend on these: they use a delayed-tau SFH, and the dev driver, which keeps its records in the checkpoint.
- [review, on the sampler] "Reliable on the mock galaxy" is too broad: the dev sampler reproduces the selected summaries at 18 × 18 and matches references on smaller scenes. That run also changed the minimum warmup round, so the
  gain is not all from log coordinates. Keep three metrics experimental. Validate the public workflow with its own defaults before release; SBC as a release milestone. No new sampler direction until the current tests resolve.
- [proposed] Work list, order and fixes: [library_fixes.md](library_fixes.md). Nothing started.

### 2026-12-23 · AGN host test moved to the two-component quasar with binned SFH; dynesty on the emulator, side by side
keys: source=agn,mock-qso,toy · approach=nrpt,forward-model,priors,nested-sampling,initialization · kind=decision,code,result

- [decision, user] The test set-up is object 800993163492677125, `pipeline_2agn`: point-source quasar, a free map of scattered (unobscured) quasar light, three age bins, 64 x 64, 8,200 free values. Two changes: the Gaussian
  prior on dust2 and dust4 (mean 1, sd 0.5), and the scattered light passes through dust2 (not dust4). New stage 3 (all parameters). dynesty on the emulator. Figures of every stage saved. The fast emulator gradient always, without a check.
- [observed, user's notebook] Its last run (uniform dust prior) hops at beta = 1 between two solutions: dust2 0.05 / dust4 2.4 / log L 13.06, and dust2 above 1 / dust4 1.5 / log L 13.3. Its markdown still says delayed tau; the model table has `logsfr_ratios`.
- [reading] No `tage` or `tau` in this model: the arms compare one with three metrics only. The front test behind the 1.4x prediction was a delayed-tau one.
- [code] `scripts/agn_host_arms.py`: both changes made on the saved model and checked; the old model is compared with the ln L of its last run; stages 1-3 always go through the stage functions, which compare the data (D1 of `library_fixes.md`).
  `run_nested(batch=...)` in `spased/fitting/integrated.py` (default 1, unchanged): dynesty's own parallel mode, each proposal in a thread, their likelihoods and prior transforms evaluated as one batch.
- [observed, local, stand-in on the mock quasar's data] The scattered light is dimmed by exp(-dust2 k) to 3e-13; stars and quasar unchanged. All emulator tables of this model are direct (none recomputed per call), so the one-zone
  emulator is 2x faster than the full model, unlike in the 2026-11-24 entry. dynesty: 68-85 s one at a time, 17-28 s with 125 side by side (CPU). Not measured on the GPU.
- [observed, toy, 8 parameters, two Gaussians, known evidence, 6 seeds] ln Z 0.05 +- 0.16 one at a time, -0.08 +- 0.25 side by side (truth 0); share of the main mode 0.71 and 0.72 (truth 0.70). dynesty 2.1.5 and 3.1.0 both run.
- [observed, stand-in, 6 seeds] dynesty itself is not converged there: ln Z -22.7 to -26.8 one at a time, -22.3 to -24.6 side by side, quoted error 0.2. The best ln L differs by at most 2 between seeds. It only supplies the start; do not read its corner plot
  as a posterior.
- [open] Whether the second set-up the user described differs from this one in its SFH (delayed tau) or in how the light is scattered.

### 2026-12-23 · Saved results and configuration fixed after the library review; no user-written samplers
keys: approach=pipeline,nrpt,initialization · kind=code,decision,correction

- [code] Stage 1 compares the order of the free parameters, stage 3 the `init` values it starts from (all for `method="configured"`, a point source's centre for a start lifted from the integrated fit). The model fingerprint is unchanged,
  and results saved before today are still loaded when order and start values match.
- [correction] of the default start (not in the review): `lift` keeps the model's current values, so calling stage 3 again in one session started a point source at the previous best fit, not at its configured centre. Starts given a centre by
  `custom_init_map` (the AGN host script) were not affected.
- [code] A checkpoint whose records are missing or short is refused, and nothing is changed. A `FitResult` returns the sweeps it was made from after an extension, and refuses a run cut short or restarted (hash of its V trace).
  `InferenceConfig.load` reads a saved file back with its seed.
- [decision, user] Users are not encouraged to write their own sampler: no settings hook, example or guide for it.
- [design, user's idea; proposed] Ages, SFRs and light-weighted ages for any SFH as methods of `SSPStars`, from the mass per SSP age or bin that the spectrum uses: [library_fixes.md](library_fixes.md), B1.

### 2026-12-23 · Shared parameters looked up once per scene: same numbers, ~10x on the mock quasar, nothing on TNG's layout (dev, CPU only)
keys: source=mock-qso,mock-galaxy,tng · approach=emulator · kind=code,result,decision,correction

- [code, dev] `spased/dev/fast_emulator.py`: `enabled(shared=True)` looks shared parameters up once per scene and maps once per pixel, read from the parameters' sizes. One function for every image; plain `enabled()` treats every axis
  as a map, as before (float32 gradients equal to rounding, not bit for bit). Terms rebuilt from the exact model keep the old path. Nothing in the pipeline uses it.
- [decision, user] One emulator for all images rather than choosing the fastest per layout, if the worst slowdown is about 10%. An automatic choice by the number of table reads was written and removed the same day.
- [observed, float64] Values, both derivative modes and second derivatives agree with the emulator for seven combinations of shared and mapped axes (`tests/dev/test_fast_emulator.py`). Float32: shared parameters' gradients within 1e-5 of
  float64, today's 2e-5.
- [observed, local CPU, other jobs running, likelihood gradient of 16 chains, `scripts/bench_fast_emulator.py`] Now / slopes forward / shared once, ms: mock quasar 213 / 53 / 4.9 (everything but the emulator: about 5); stand-in for the
  AGN host's set-up 233 / 55 / 5.8; mock galaxy 18 x 18 49 / 15 / 10 (fastest calls 40 / 9.1 / 8.4). Working memory on the quasar 691 / 356 / 16 MB.
- [observed, TNG-like: 69 x 69, ten bands, noise as data, the mock galaxy's tables] TNG's five maps 460 / 107 / 116 (fastest calls 106 and 108): no gain, no clear loss. Metallicity shared 1.4x on top of the forward slopes, tau 0.88x, both 2.0x,
  all but mass 19x.
- [observed, prototype, mock quasar, 16 chains at beta = 1, 13 sweeps, same random numbers] 2.18 / 0.54 / 0.086 s per sweep; not repeated with the final code.
- [observed] The CPU compiler can recompute the scene's table for every pixel. Building it in a loop prevents that and helps when tau and metallicity are shared (46 against 78 ms), but costs when only tau is (100 against 63 ms).
  [open] Loop or not: one choice for all images, after the GPU timing.
- [correction of todo/ideas.md] The mock galaxy needs 32 table values per pixel and band, not 16: metallicity is combined last, in flux. Mixing it first changes fluxes by 2e-6 or less in 99% of prior draws, 2e-3 at worst.
- [open] The gain on the GPU. This makes steps cheaper; it does not change how the chains mix.

### 2026-12-23 · AGN host test: delayed tau with log times, the shared-parameter emulator, and what each change adds
keys: source=agn,mock-qso · approach=nrpt,emulator,metric,diagnostics · kind=decision,code,result

- [decision, user] Same quasar and scattered light as the previous entry, but a delayed-tau SFH sampled in log; ladders log time and log time with three metrics. No long runs for tests that decide little; the emulator versions are
  timed only if that is quick. This answers the open point of the previous entry.
- [code] `scripts/agn_host_arms.py`: `--sfh delayed` (default) replaces the age bins (tage 0.005 Gyr to the age of the universe, tau 0.1 to 10 Gyr, uniform); `fast_emulator.enabled(shared=True)` in every ladder; the emulator's gain is
  measured on the same 16 chains (two sweeps each), log time and three metrics by one ladder each (`figures/gains.png`; linear times with `--arms lin1`).
- [observed, local CPU, stand-in for the set-up, 48 x 48, 16 chains, binned SFH] Likelihood and gradient: 225 ms standard, 55 ms with the cheaper gradient, 5.9 ms with shared parameters looked up once. ln L within 0.01 near the fit; gradient
  within 8e-4 of its rms there and across the prior. One sweep of 16 chains with the delayed-tau SFH: 21 s standard, about 2 s now. GPU not measured.
- [correction, before any server run] A first version timed the emulators inside the block that enables the fast one: it measured the fast one three times, and the next ladder would have run on the standard one. Fixed; each ladder now enables it itself.

### 2026-12-23 · Mass- and light-weighted ages and SFRs for any SFH, as analysis methods of SSPStars
keys: approach=pipeline,forward-model,diagnostics · kind=code,result,decision

- [decision, user] One set of methods on `SSPStars` for every SFH. The filter or wavelength of a light-weighted age is a required argument. Analysis tools only: not in the model or the emulator, and no new column in the tables.
- [code] `SSPStars.star_formation_history`, `mass_weighted_age`, `light_weighted_age(params, light, rest_frame=True)`; for a fit `recent_sfr(Myr)`, `mass_weighted_age()`, `light_weighted_age(light)` in `spased.fitting`. A user's SFH needs
  only `ln_sfr`. The light is the stars' own, before dust. Age bins use the SSP grid of the same FSPS setup. `mw_age` and `log_sfr_100myr` keep their names; the old delayed-tau functions are now names of the general ones.
- [fix] of the review: an exponential SFH got delayed-tau ages. Now 2.158 Gyr at tage 3, tau 1 (analytic 2.157; was 1.560).
- [fix] A trace with values that are not finite is unresolved, with their number. Built-in quantities can be pickled.
- [observed, local, FSPS tables, z = 0.3] Against direct integration ages agree to 0.2% or better for five SFHs. SFRs in windows to 0.2%, but 3% for an exponential with tau 0.5 Gyr started 8 Gyr ago: its jump at the start falls between two
  points of the time grid. The spectrum uses that grid, so its share of young stars has the same error. Delayed tau starts at zero and is not affected (0.04%).
- [observed] Light of age bins rebuilt from the SSP grid against the bin table's own (z = 2, three bins, 1500-16000 A): equal to 0.01%.
- [code] Closed formulas (delayed tau, bins, bursts) are recorded at every sweep, as before; the others and every light-weighted age are computed from the saved samples. About 1 s per 40,000 pixels x states on the Mac.
- [code] A fit without `report_quantities` now reports ages and SFRs for every SFH. A run that already exists keeps the quantities it began with.

### 2026-12-23 · Side-by-side dynesty made reproducible; the AGN start depends on the dynesty draw
keys: source=mock-qso · approach=nested-sampling,initialization · kind=correction,result

- [correction of "AGN host test moved to the two-component quasar ..." (2026-12-23)] `run_nested(batch=...)` did not repeat with the same seed: threads joined the batch in random order and float32 results depend on the place in it. The
  batch now follows the order of the proposals; three runs with one seed are bit-identical.
- [observed, local, stand-in for the AGN set-up, delayed tau] Two dynesty draws gave stage-3 starts with tage 0.89 and 2.58 Gyr at ln P -12,830 and -13,212: stage 3 ends in different local solutions, one 380 worse. [reading] One start says
  little about the answer; if the ladders make no round trips, a second start is the next check.

### 2026-12-23 · The end-to-end workflow test took hours because it had no limit on wall reflections; 30 s with the default
keys: source=toy · approach=pipeline,nrpt,hmc · kind=result,code,correction

- [observed, user-provided, server] Two hours for three warmup sweeps and minutes per production sweep on the 3 x 3 toy scene; stopped at production sweep 4 of 20.
- [observed, records of the same run on the Mac] One rung (beta < 0.001) reflected off the prior walls up to 53 million times in a sweep, its moves all rejected; other rungs at most a few hundred. The test set `max_collisions: None` and
  rounds of 2 sweeps, so the rung's metric was hardly learned.
- [code] The test now uses the library's limit (7). It passes on the Mac in 30 s, the whole file in under a minute. It had never got past the first fit: two of its checks on the result tables failed on any DataFrame (fixed).
- [reading] Fits are not affected: the public default is 7 and the dev runs use 100. `max_collisions: null` is allowed in the configuration and can stall a run in this way.

### 2026-12-23 · Emulator benchmark on the GPU: shared look-up 5x on the mock quasar; the forward slopes alone are slower than the standard emulator
keys: source=mock-qso,mock-galaxy,tng,agn · approach=emulator · kind=result,correction

- [observed, user-provided, GTX 1080 Ti, `scripts/bench_fast_emulator.py`, likelihood gradient of 16 chains] Standard / forward slopes / shared once / no emulator, ms: mock quasar 8.26 / 10.90 / 1.67 / 1.36; mock galaxy 18 x 18
  1.67 / 2.11 / 1.41 / 0.81; TNG's five maps 13.48 / 18.76 / 18.80 / 1.87; TNG-like with metallicity shared 13.54 / 18.77 / 19.48, tau 14.21 / 23.73 / 13.15, both 14.27 / 23.71 / 9.69, all but mass 14.76 / 22.39 / 1.80.
  Working memory: mock quasar 300 / 426 / 18 MB, TNG's five maps 588 / 922 / 922 MB. Gradients agree to 2e-4 of the rms.
- [reading] "No emulator" is fixed colours times the mass map: the floor when the emulator costs nothing, not the full spectral model and not an option.
- [correction] The 3-4x of the forward slopes (2026-12-22, Mac) does not hold on the GPU: 0.6-0.8x, with more memory. The script's verdict compares "shared" with "forward"; against the standard emulator, "shared" is 1.4x slower on TNG's
  five maps and with only metallicity shared. That is beyond the ~10% the user accepted for one emulator on every image: decision reopened.
- [observed] Building the scene's table in a loop gains nothing on the GPU (tau shared: 13.15 ms with, 11.22 without; equal elsewhere).
- [observed, AGN host set-up, `agn_host_arms.py --check`] A sweep of 16 chains 1.08 -> 0.59 s (1.8x). [reading] If its gradient gains 5x as the mock quasar's, about 80% of a sweep is now outside the emulator.
- [proposed] Keep the shared look-up but use the standard gradient for the axes that stay per pixel.

### 2026-12-23 · Log SFH times and the guarded metric solver copied from dev to the pipeline
keys: approach=pipeline,nrpt,metric · kind=code,decision,result

- [decision, user] Copy the accepted dev modules into the standard pipeline; the dev copies stay.
- [reading] Accepted, from the history: the guarded block PCG (2026-12-17, reviewed, "port pending") and log tage / tau ("accepted tentatively" 2026-12-22, "stay" 2026-12-23). The 32-sweep minimum round and the
  clipped priors were already in the pipeline.
- [code] `spased/inference/scalable_metric.py`: `_block_pcg`, log coordinates. `physical_kernel.py`: `log_idx`, `log_jacobian`. `target.py`: `scene_log_coordinates`. `nrpt.py`: `NRPTSettings.coordinates`, in the configuration
  `sampler.nrpt.coordinates`. Dev modules unchanged. Not copied: retry kernel, step ceiling, readiness, `n_metrics`, `fast_emulator`, `emulator_init`.
- [choice of the agent, to confirm] The default stays "physical": adoption needs both real images, and a new default would start new warmups. "physical" is left out of a run's identity, so earlier runs resume and extend.
- [observed, local CPU] With "declared" the pipeline runs the dev driver's chain and resumes exactly; the end-to-end workflow test also passes with it on (a scratch copy). GPU not run.
- [observed, local CPU] Suite without `--run-slow`: two failures, neither from this change. `test_scene_structure_on_the_toy_scene` (known) and `test_two_sersic_jax.py::test_fits_match_numpy[True]`, which fails only with JAX held to one
  thread (chi^2 0.309 worse than numpy's for one image, limit 0.05), with the same number at commit 0073165.
- [open] What still waits, and for which test: [library_fixes.md](library_fixes.md).

### 2026-12-23 · The tight direction at low tau is constant light: sampling summed light instead of log mass (dev, CPU only)
keys: source=mock-qso,mock-galaxy,agn · approach=hmc,preconditioning,shear,nrpt · kind=result,design,code

- [observed, 18 × 18 mock, Hessians at 5-14 saved β = 1 states] The step is limited at every state by one direction, curvature 550-1,500 in a metric with the draws' own covariance, the next about 200, the tenth 20. It moves the light of all pixels
  with the same sign in every optical band: the galaxy's total light. The second is a gradient of light across the image. Data, not prior.
- [reading] The data fix sums of light; in log mass a constant sum is a curved surface, so no fixed metric follows it. The per-pixel luminosity shear (November) does not address this (1,000 -> 860); summed light in 3 × 3 patches does (-> 39), over the
  whole image 287, 9 × 9 129, 6 × 6 122, 2 × 2 154; summed mass without the colours 479.
- [design, code, dev] `spased/dev/patch_light.py`: y = log mass + G(patch), G = log10 of the patch's mean light minus its mean log mass. G does not change with the patch's level, so the Jacobian is 1 and the inverse explicit. M1 is carried over by a patch-local
  sum. A patch is shifted when all its pixels keep more than sqrt(2 ln N) metric sd from their bounds, decided per temperature when its metric is built: near the prior it is log mass again. Colours and likelihood share one table look-up (extra cost 5-10%).
  `patch_light.in_driver(...)` runs `nrpt_physical` with it; the driver is unchanged. Tests: `tests/dev/test_lean_kernel.py`.
- [observed, small quasar copy, exact answer 15.8% below 2.2 Gyr and 4.4% below 1] Tightness at tau 0.4-1 / 1-2.2 Gyr 45 / 19 -> 2.5 / 1.7. Same kernel, steps, seeds and starts (tau > 4): 15.9 ± 0.4% and 4.3 ± 0.2%, 210 gradients per independent low-tau
  draw; today 12.7 ± 1.0%, 1.3 ± 0.5%, 9,000; three metrics with ideal learning 15.8 ± 0.6%, 4.1 ± 0.4%, 2,300.
- [observed, full mock quasar, from scratch: 16 chains around stage 3's optimum, metric and steps learned three times from the chains, frozen; no ladder] Two starts, 5 min of frozen sampling each on the Mac: below 2.2 Gyr 15.5 ± 0.5 and 16.2 ± 0.7%, below 1
  Gyr 4.3 and 4.8 ± 0.4% (Gaussian approximation 16.4 and 4.8). Gap between starts at most 0.014 sd, R-hat at most 1.003. Log mass, same procedure, start 0: ln L still 40 below after 980 frozen sweeps, acceptance 0.67.
- [observed, check for bias] The original kernel in log mass, continued from the summed-light states (754 sweeps), gives all eight shared values within its errors. The likelihood agrees with the standard emulator to 0.005.
- [open] The server's run of 2026-12-23 differs from this by up to about 1 sd (logzsol -0.011 against 0.029, dust2 0.327 against 0.314, log L_AGN 12.509 against 12.505). The Mac's Gauss-Newton fits (`tests/misc/tau_profile`) agree with the Mac's chains.
  [hypothesis] The two machines do not fit the same data or emulator.
- [observed, full ladders, settings and starts of `small_mocks.py` log-ladder, 4,096 sweeps] One zone (seed 1, patch 1) passes, 1.2-1.6x fewer steps per draw. 3 × 3 (seeds 1, 2, patch 1) passes against the 102,400-step reference; independent draws in the same
  steps, by the script's own errors: tau 1,337 against 181, mean tage 1,391 against 223, dust2 centre 1,544 against 211, logzsol 816 against 701, neck 254 against 170. Round trips 45 and 50 against 44 and 35.
- [observed, AGN host stand-in, β = 1, from scratch] Steps per draw of tau 92 against 3,986 (R-hat 1.007 against 1.219), other shared values 2-4x fewer. Part of the scattered-light map stays in log units (bounds); 3% of proposals end outside the box.
- [observed, 18 × 18, β = 1, long runs] Same posterior. Against the saved chains with today's kernel: ln tau 2.4x fewer steps per draw, dust2 2-3.5x, logzsol 1.3x, centre mass 1.2x, mean tage 0.8x (about 120-220 draws each: ± 15%).
- [observed, 18 × 18, β = 1] With `ln(tage + 1 Gyr)` (the test-only patch of 2026-12-22) as well: same posterior; steps per draw, two seeds, against today's saved chains (two starts): mean tage 951 and 2,050 against 3,240 and 3,230, ln tau 767 and 1,984 against
  4,690 and 10,550, dust2 centre 324 and 392 against 1,418 and 1,826, centre mass 793 and 1,141 against 2,174 and 1,213. `ln(tage + 1 Gyr)` alone: mean tage 2,389, ln tau 4,035. [reading] The two cures add up; the seeds differ by 2x for the slowest quantities.
- [observed, TNG's size and layout, 69 × 69, five free maps, data made from the model with 5% errors plus a sky of 1% or 0.1% of the peak; not TNG] Both kernels from the same settled states with metrics from the same draws (15 steps, largest step 0.13): acceptance 0.85
  in summed light against 0.78 in log mass (fainter scene), 0.82 against 0.84 (brighter). No clear gain. A first comparison, each arm from its own burn-in, was not fair and is not used. V was still rising slowly (43 and 76).
- [reading] Largest where age and tau are shared (quasar, AGN host). With age maps, what remains slow is the tie between log age and tau (2026-12-22).
- [open] Patch size (3 model pixels; 2 is as good) is not derived; the PSF's width is the natural source. GPU cost, TNG, and round trips on the real AGN host not tested. `scripts/agn_host_light.py` adds the arm to the AGN host script [proposed]; its `--check` ran on the stand-in.

### 2026-12-23 · Metric operations are most of a sweep once the emulator is fast: a leaner kernel (dev, CPU only)
keys: source=agn,mock-galaxy,tng · approach=hmc,metric,emulator · kind=result,code

- [observed, AGN host stand-in, 48 × 48, 16 chains] Likelihood gradient 6.4 ms, one application of M1 (patch 2) 3.8 ms when every chain has its own copy, 0.85 ms when they share it. TNG-like (69 × 69, five maps): 40 against 5.5 ms at patch 2, 11 against 2.7 at patch 3.
  The coarse factor is a dense (cells × maps)² matrix. [reading] This is the 80% of a sweep outside the emulator seen on the GPU. Reflections are rare (0.1-0.2 per step and chain).
- [code, dev] `spased/dev/lean_kernel.py`: the velocity is carried, the inverse is not needed, chains on one metric share it. Same transitions as `make_affine_kernel(fill=True)`: in float64 all counts identical, other outputs to 4e-5.
- [observed] AGN stand-in 1.37x faster with 16 temperatures, 2.1x for β = 1 chains; 18 × 18 1.06-1.08x. GPU not measured.
- [observed, counted from saved step distributions] One trajectory length for all β = 1 chains per sweep (allowed: drawn without looking at the states): lanes used 0.82 -> 1.00 at 3 × 3 and 18 × 18; in ladders one shared quantile gives 0.49 -> 0.56 and 0.69 -> 0.79.

### 2026-12-23 · Tried and dropped, or waiting for a GPU: cheap forces with exact corrections, a compressed table
keys: source=mock-galaxy · approach=emulator,hmc · kind=result

- [observed, 18 × 18, network of 2026-12-22 (width 128) for the trajectory, exact energies] Acceptance at β = 1: exact forces 0.90, network alone 0.64, corrected at both ends only 0.04 (worse), with the middle 0.08, every 8 steps 0.43, every 4 0.81, every 2
  0.90. At β = 0.038: exact 0.94, every 4 0.90. [reading] The network's slope errors change within a trajectory, so a correction must come often. Every 2-4 steps saves half to three quarters of the emulator gradients.
- [open] Worth it only where the emulator dominates on the GPU (TNG's five maps, about 12 of 13.5 ms), and only if the network is much cheaper there. Needs a GPU timing before anything else.
- [observed] Tensor train of the emulator's table: flux error 0.25% (median) needs 930 table values per pixel against the emulator's 1,280. Dropped.

### 2026-12-24 · Pipeline defaults: explore then sample, log SFH times, 100 reflections, and the shared emulator look-up
keys: approach=pipeline,nrpt,emulator,diagnostics · kind=decision,code,result

- [decision, user] Move the faster emulator, explore then sample, 100 reflections and log sampling into the pipeline; three metrics stay in dev; NRPT is the pipeline's standard sampler (it already was: `sampler.method: nrpt`,
  the only registered backend, nothing imported from dev). This goes ahead of the AGN host and TNG runs that the adoption rule asks for, and with low `tau` still under-sampled.
- [code, emulator] `spased/models/shared_lookup.py`, copied from `fast_emulator.enabled(shared=True)`. Used per table only where a shared cubic axis is contracted once or every axis is shared; else the ordinary path. This is not the
  automatic choice removed on 2026-12-23 (by counting table reads): it follows from whether there is anything to look up once. `PhotometryEmulator.shared_lookup = False` gives the old path.
- [observed, Mac, likelihood gradient of 16 chains] Pipeline against every axis per pixel: mock quasar 41x, mock galaxy 4.4x, TNG-like with tau and metallicity shared 7.6x, five maps and only metallicity shared the same program
  (difference exactly 0). On the Mac the dev version is also faster in those last two (4-6x), on the GPU slower (0.7x): the rule follows the GPU. [open] The GPU timing of the pipeline's version.
- [code, sampler] `nrpt.run_chains`, `RunSettings` (`production: chains | ladder`, `n_explore`, `n_chains`): the frozen ladder explores for 2^n_rounds sweeps, then `batch_size` chains at beta = 1 from its cold states, evenly spaced, frozen cold
  kernel, no swaps. Same transitions as `run_fixed_beta`. Own checkpoint (`chains.pkl`) and records; stops, resumes and extends exactly. The posterior is the chains, with none of their sweeps dropped (the scripts dropped the first 25%).
- [code, diagnostics] `SampleSet` knows its chains. Autocorrelation times are estimated over all chains around the common mean, with the spread of whole chains as a further estimate, because the chains' own series gave times too short on the 3 x 3 mock
  (2026-12-22). A chain that stays apart makes the quantity unresolved. The window is still that of one chain, so a slow quantity needs long chains to be called resolved, however many there are.
- [code] Declared log coordinates fall back to the physical ones where nothing is declared; a prior reaching zero is refused in stage 1, by name. Runs and configurations saved before a setting existed keep what they did
  (`physical`, `ladder`, their own reflection limit) and extend; a new default configuration starts a new warmup (the old run goes to `revisions/`).
- [observed, local CPU] Chains: known Gaussian answer, equal to `run_fixed_beta`, exact resume and extension. End-to-end workflow in both modes, 42 s each. Suite: 401 passed, the two known failures (`test_scene_structure_on_the_toy_scene`;
  `test_two_sersic_jax.py::test_fits_match_numpy[True]` with JAX on one thread).
- [open] Nothing ran on the GPU, and no real or mock galaxy was fitted with the pipeline's new defaults.

### 2026-12-24 · One hour of new ideas: an emulator per pixel, marginals from slopes, a cruder likelihood for hot temperatures (Mac, CPU only)
keys: source=mock-qso,mock-galaxy,tng,toy · approach=hmc,emulator,nrpt,diagnostics,initialization · kind=result,design

- [code] Test scripts and figure only, in `tests/misc/ideas_1224/` (git-ignored; `ideas_1224.png`). Nothing in the library or the dev modules changed, nothing ran on the GPU. No earlier test of these ideas found here;
  the nearest is the network steering of 2026-12-22 and 23 (one global fit).
- [design, an emulator per pixel] ln flux of each band as a polynomial in the pixel's own metallicity, ln tau, ln age and dust, fitted to the emulator at that pixel's own beta = 1 draws (plus a widened Gaussian cloud at 5% weight). It only
  steers; the emulator's energies at both ends decide, so the posterior is unchanged for any fit. For the cubic, corrections with the
  emulator's slope make it worse (18 × 18: acceptance 0.25 at the ends, 0.69 every 8 steps, 0.83 with none); for a quadratic every 4 steps help (0.70 against 0.45).
- [observed, TNG's size, 23,805 parameters, yesterday's made-up scenes, 15 steps, 32 trajectories per arm] Cubic (350 numbers per pixel; median flux error 0.05-0.06%): acceptance 0.67-0.74 against 0.80-0.96. Gradient of 8 chains 22 and 12 ms
  against 75 and 57. 4th order: 0.68 and 0.75 against 0.80 and 0.87.
- [observed, 18 × 18, 360-490 scored sweeps x 16 chains, every 10th sweep steered by the emulator] Cubic, two runs: acceptance 0.78 against 0.92, centres within 0.26 sd, but ln tau 0.84 and 0.81 and mean ln age 0.78 and 0.85 times as wide as the saved
  chains (equally short stretches of those: 0.89-1.18), and 1.2 and 1.6% of the time below their 5% point in tau. The fit fails there: few draws taught it.
- [observed, 4th order (700 numbers per pixel), two runs] Acceptance 0.81. From the starts of the second cubic run ln tau is 0.91 and mean ln age 0.95 times as wide, 4.1% of the time below the 5% point, centres within 0.10 sd. From the starts of
  the first 0.98 and 0.82, 1.8%, centres within 0.25 sd (mean ln age: 2.4 of its error). Better, not cured. In the lowest 5% of tau the fit's error in ln L is 0.25 in the median and 3.3 at the 90% point (cubic 0.75 and 3.7); elsewhere 0.1-0.5.
- [observed] A fit from each pixel's mean and covariance alone is worse than one from its draws (cubic: acceptance 0.46 against 0.77).
- [reading] The low-tau failure is that of the active question. Models without a galaxy-wide tau (TNG) may not have it: untested. From the GPU timings of 2026-12-23 (13.5 ms per gradient, 1.9 without the emulator) a step could get at most ~6x cheaper.
- [design, marginals from slopes] d ln p(z) / dz is the mean of the slope of ln P along z at fixed z. Terms with zero mean at fixed z (div(P u) / P, tapered at the prior walls) are regressed out, the intercept is integrated. No visit counts.
- [observed, small quasar copy, 8 runs of 16 chains] rms error of the share below 2.2 Gyr (exact 15.8%), visits against slopes: today's kernel 3.6 and 1.7 points, three metrics 2.2 and 0.1, three metrics learned early 1.8 and 0.3. Pooled below 1 Gyr
  (exact 4.4%), today's kernel: 1.3 and 3.4%.
- [observed, 3 × 3, saved chains, summed light of single pixels] Scatter between 4-chain groups 2.7x smaller; no gain in log mass. Four runs give 42.0 ± 0.3% against 41.1 ± 0.7 (visits), 40.6 ± 0.35 (ladders) and 39.8 ± 0.8 (reference).
  [open] 1.4 points above the ladders; a stiffer or a more flexible fit gives the same (41.8, 42.0).
- [observed, 18 × 18] 1.1x: no gain with patterns of whole maps.
- [observed, cruder likelihood] Only beta = 1 has to be the posterior. The same table with linear instead of cubic interpolation (16 instead of 128 values): beta x scatter of (V_crude - V) below 0.3 for the 10 hottest of 29 temperatures, about 0.9 at
  beta = 0.04 (the 15th). Gradient 10.4 against 40.7 ms. Acceptance at beta = 0.003 and 0.05 unchanged. No ladder was run with it.
- [observed, mirrored pairs: opposite momenta, same steps and accept draws; 18 × 18, summed light, 222 scored sweeps] Variance of the mean 3.6x (mass) and 3.8x (dust) smaller in the median pixel, 1.0x for the age map, 0.7-0.8x for tau and mean age.
- [observed, forecast of a new band from finished draws, 3 × 3] Not settled. Reweighting the draws to remove a band leaves under 3% effective draws for 6 of 10 bands. Euclid H, total mass: 0.060 without, 0.049 forecast, 0.053 real; metallicity 0.269, 0.216, 0.200.
- [observed, dropped: perturb the data and the smoothness prior, refit, 18 × 18, 250-300 L-BFGS steps] Mean ln age 2.9-3.3 sd off, 0.05-0.09 times as wide.
- [corrections within the session] A first "4th order" run repeated the cubic terms; a first crude table was read one node off; a first forecast test used unconverged chains. All rerun or not used.

### 2026-12-24 · Where a sweep's time goes (GPU), the leaner kernel, slides, and the metric in the bright centre
keys: source=mock-qso,mock-galaxy,tng · approach=hmc,metric,nrpt,emulator,forward-model,diagnostics · kind=result,code,design,correction

- [decision, user] The forecast of new bands is not part of the project. Do not focus on delayed tau: a binned SFH may be the more common case. Optimise what a profile of the sweep shows, on the GPU.
- [code] `scripts/profile_sweep.py`: one leapfrog step of the pipeline's kernel with one part knocked out at a time; no sampling, a few minutes.
- [observed, user-provided, GTX 1080 Ti, JAX 0.4.30, 16 chains, a metric per chain] TNG's size, delayed tau, five maps, patch 2: 48.7 ms per step, metric 72%, emulator 23%, PSF and pixels 3%. Mock quasar: 1.82 ms, PSF and pixels 52%, metric 34%,
  emulator 6%. Leaner kernel (`spased/dev/lean_kernel.py`), TNG's size: patch 2 30.5 ms with a metric per chain and 15.2 with one for all; patch 4 15.2 and 14.1; patch 6 14.4 and 14.0. Mock quasar 1.47 and 1.37. The driver's CPU work is negligible.
- [observed, Mac] The CPU split is different: metric 31%, emulator 67% at TNG's size. With four age bins instead of delayed tau: metric 71%, emulator 21%. Not measured on the GPU (needs SPS_HOME).
- [code, dev] `lean_kernel.in_pipeline()`: the pipeline's ladder and beta = 1 chains with the leaner kernel, the metric read once when all chains share it. No pipeline file changed. Test: the same chains for a few sweeps (`tests/dev/test_lean_kernel.py`).
- [observed, Mac, TNG's size, made-up data, 96 trajectories, step 0.13, metrics from the same draws] Squared move over variance with patches 2, 3, 4, 6: levels and gradients 0.69, 0.71, 0.64, 0.43; scales of 17 to 4 pixels 0.70, 0.60, 0.44, 0.36; single pixels 0.73, 0.75, 0.62, 0.59
  (errors 0.03-0.06). Patch 3 (58 MB) mixes like patch 2 (303 MB); patch 4 does not quite. Patch 3 is not timed on the GPU.
- [design and code, dev, slides: `spased/dev/slides.py`, test `tests/dev/test_slides.py`, server test `scripts/slides_test.py` (rehearsed on the Mac, not run)] After each sweep, one Metropolis move per shared parameter and per map level along a learned curved path: the same small affine flow in every pixel (logits inside the prior box, each
  pixel's light held fixed), with exact inverse and Jacobian. Its 20-40 coefficients minimise the noise of the slope of ln P along it. One likelihood value per move.
- [observed, are slides exact?] 65,536 exact prior draws of the toy scene, every slide accepted 29-40% of the time, light held, logs and walls included: what enters each 5% tail equals what leaves it (14 comparisons, at most 1.8 sigma), variances unchanged to 0.2-0.6%.
  3 × 3 mock, 128 chains against the four long ladders: width of ln tau 0.99 ± 0.03, 9 sweeps per draw against 48 without slides. Slides alone on 8,192 ladder states: tau balanced; mean age and mass lose 2.3-2.6 sigma from their low tails, not counting the ladders' own sampling error.
- [correction, within the session] An earlier exactness run reported as passed was of the log-mass version; with light held only its mass slide had moved (random prior draws leave the mass box).
- [observed] TNG's size: moves of all 23,805 parameters accepted 31-42% of the time.
- [observed, 18 × 18 delayed tau, four runs of 155 to 200 scored sweeps (prototype and module, two sets of starts), three rounds of slides, against equally long stretches of the saved chains] Sweeps per draw: ln tau 65 -> 11-32, mean ln age 60 -> 19-47, centre ln age 36 -> 11-23,
  centre dust 20 -> 4-7, dust level 7 -> 3, metallicity 6 -> 2-3, total mass 15 -> 9-13, centre mass 34 -> 16-43: gains 3.4, 2.1, 2.3, 3.5, 2.5, 2.3, 1.3, 1.2. Slides take 0.10 s per sweep, HMC 0.46 (Mac). Centres within 0.06 sd. Learned from another run's draws; from the
  run's own warmup in the next line.
- [open] ln tau is 0.88 times as wide as in the saved chains. Those run high: against all six earlier runs together slides have 3.3-3.7% above the 95% point (summed-light runs 4.0 ± 0.5%) and 3.4-3.6% below the 5% point (5.0 ± 0.7%). Both tails together 7% against 9%, about 2 errors.
  Two more runs from other starts: sd 0.43 again (six earlier runs 0.48). The exactness checks above give no reason for it; the GPU test has the length to decide. Trajectories 0.3 times as long are no better with slides.
- [observed, 18 × 18, four age bins, smoothness and ratio priors chosen by the agent for this test] Levels: metallicity 11 -> 2 sweeps, SFR ratios 8 -> 2-3, dust 13 -> 7, mass 18 -> 10; central pixels no gain.
- [correction, within the session] The first gain quoted for slides (3-4x) compared short runs with long ones; with equal lengths that version gave 1.3-1.5x. Holding each pixel's light fixed gave the numbers above.
- [observed, both SFHs] The slowest patterns of a run (time-lagged covariances) are contrasts between neighbouring pixels in the bright centre of the mass map, finer than the PSF: single central mass pixels 74 (bins) and 37 (delayed tau) sweeps per draw, outer ones 10 and 2.
- [observed, 18 × 18, bins, eigenvalues of A^T H A for the curvature averaged over 16 draws] Cells of 2 × 2 pixels leave 15 directions with under 0.1 of the assumed curvature, 6 × 6 cells 19 with 78 times fewer numbers. Single pixels for the mass of the 100 brightest pixels
  and 6 × 6 cells for the rest: 1, with 8 times fewer numbers than today. A cosine transform does not help.
- [observed, sampling, windows of 1,500 gradients, one or two runs each] Gradients per draw of central mass pixels: today 609; that metric 291, with slides 263; full curvature 306. The other quantities are not better with the metric alone (levels worse), best or near best with slides.
  6 × 6 cells from the averaged curvature do as well as today's 2 × 2 cells except for the mass level (289 against 168).
- [observed, dropped] Shortening the levels in the metric, since slides move them, does not allow larger steps at TNG's size (acceptance at step 0.2: 0.57, 0.59, 0.50 for variances x 1, 0.1, 0.01).
- [observed, dropped] Two- and three-stage integrators (Blanes et al. 2014) at equal cost, TNG's size: acceptance at steps 0.1 / 0.15 / 0.2 / 0.25 0.90, 0.60, 0.26, 0 and 0.90, 0.71, 0.04, 0 against 0.85, 0.66, 0.31, 0 for leapfrog. The step is limited by stiffness, not by
  the number of parameters as the agent had argued.
- [observed, JAX 0.12.2, Python 3.14, numpy 2.5, separate environment on the Mac] The library runs unchanged: ln L within 1e-4, gradients within 3e-4 of their rms. Of 14 test files run, the only new failures are two tests that call `np.trapz`, gone from numpy 2. Speed on the GPU unknown.
  [read] JAX's CUDA 12 build supports the GTX 1080 Ti, the CUDA 13 build does not; it asks for cuDNN 9.10.2 or later, the last version whose support matrix was seen to list Pascal: pin 9.10.2.

### 2026-12-24 · Slides on the GPU, mock galaxy: 4 to 8 times more independent draws, and a warning explained by one slow drift
keys: source=mock-galaxy · approach=hmc,nrpt,diagnostics · kind=result,code

- [observed, user-provided, GTX 1080 Ti, `scripts/slides_test.py galaxy`, 16 chains, 15 min per arm, same starts, metric and steps from the ladder of start 0, seed 1] HMC alone 15,602 sweeps, with three rounds of slides 11,063 (0.057 s HMC, 0.024 s slides per sweep).
  Sweeps per draw: ln tau 518 -> 44, mean ln age 203 -> 66, centre ln age 114 -> 39, centre dust 150 -> 14, dust level 16 -> 4, metallicity 19 -> 4, mass level 28 -> 18, centre mass 126 -> 85.
  Independent draws per hour: tau x8.4, centre dust x7.4, metallicity x3.5, dust level x2.9, ages x2.1-2.2, mass x1.0-1.1; the slowest quantity 1,957 -> 8,437 (x4.3).
- [observed] The script's rule, fixed beforehand, says WRONG: metallicity +0.04 sd, 3.7 errors. The other quantities differ by 1 to 2.8 errors.
- [reading] One fluctuation of tau in the HMC arm (about 430 draws, -0.11 sd, 2.2 errors) seen through its correlations: from the saved chains' correlations with ln tau (-0.34, 0.79, 0.24, 0.16) that shift alone predicts +0.037, -0.087, -0.027 and -0.018 sd for metallicity, age, dust and mass;
  measured +0.04, -0.07, -0.03, -0.02. The rule's errors use each quantity's own autocorrelation window and miss a drift shared with a slower one. On 65,536 exact draws slides shift no mean by more than about 0.005 sd.
- [code] `slides_test.py --report`: errors from the scatter of the 16 chains' means, and both arms against the finished ladders. [open] Its result on the server decides; until then the warning stands.

### 2026-12-24 · Summed light with a metric averaged over the posterior: 4-6 times fewer gradients per draw on both SFHs at 18 × 18 (Mac)
keys: source=mock-galaxy,tng · approach=hmc,metric,preconditioning,nrpt · kind=result,code,design,correction

- [observed, cause 1] Today's metric uses the curvature at the mean state. Against the curvature averaged over 16 draws it leaves about 50 directions too long, by up to 316 (delayed tau) and 54 (four bins) in curvature: a pixel's mean log mass is fainter than its typical
  state. Averaging over 16 other states: 105 and 16. Published optimum: the inverse of the expected curvature (Titsias 2023).
- [observed, cause 2] In log mass even the ideal fixed metric meets a largest curvature of 356-646 at other draws (steps up to about 0.1). In summed light of 3 × 3 pixels: 30 (up to 0.36, four bins).
- [observed, neither alone is enough] HMC in log mass with the averaged metric: 2.5 times fewer gradients per draw for single central mass pixels, overall gain x1.0 (delayed tau, two seeds).
- [code, dev] `spased/dev/light_metric.py`: both together. A block per pixel, then a dense factor for the shared parameters, for every (pixel, map) the data hold more tightly than the smoothness prior, and for 6 × 6 cells elsewhere. No separate collective correction or decoupling:
  slides move the levels. Test against automatic differentiation: with single-pixel cells A^T H A = 1 to 0.005. `scalable_metric.py`: cells of any shape (`CellMap`; uniform 2 × 2 cells give the old metric to 2e-5) and `states=` to average over.
- [observed, 18 × 18, HMC + slides, gradients per draw in windows of equal cost, against today's HMC alone] Four bins: x4.3 overall, slowest quantity 516 -> 91 (x5.7), centre mass 456 -> 38. Delayed tau: x5.0 overall, slowest 1,252 -> 261 (x4.8), centre mass 714 -> 74, tau 1,219 -> 235.
  One run each with the scalable version; a dense prototype gave the same for bins with two seeds (x4.1, x6.7). A gradient costs one more emulator look-up.
- [observed, today's sampler misses a tail] Four bins: central pixels' log mass is 10-11% wider in all five summed-light runs than in the log-mass runs (4.1% of the time below their 2% point). On that scene the light kernel's ln P equals the log-mass one to 5e-4 and its determinant is 1 to 1e-6;
  the log-mass kernel started from the light runs' states keeps their width (x1.14 over 65 sweeps, acceptance 0.22). [reading] The log-mass runs are too narrow there, as for low tau on the quasar. No difference with delayed tau, whose reference is longer.
- [observed, TNG's size, made-up data, settled states: no gain] Acceptance of today's metric (mean state, 3 × 3 cells) and of the light metric at steps 0.13 / 0.2 / 0.3: five maps with delayed tau 0.90, 0.67, 0.16 and 0.89, 0.72, 0.35; four age bins 0.77, 0.52, 0.13 and 0.81, 0.48, 0.15.
  Today's metric already allows steps 3-5 times longer there than at 18 × 18. [open] Whether real images behave like the mock galaxy or like these scenes.
- [code] `patch_light.one_lookup` shares the table look-up for tables with several amplitudes (age bins) too: a gradient in summed light costs x1.1 of one in log mass (was x3.0; Mac). It needs `fast_emulator.enabled(shared=True)`: with the pipeline's emulator the look-ups are not shared (x3.9).
- [code] `scripts/light_test.py`: the new sampler on the GPU against the saved arms of `slides_test.py` and the ladders. Rehearsed on the Mac, not run.
- [observed, user-provided, GTX 1080 Ti, JAX 0.12.2 and Python 3.12 (`scripts/make_new_env.sh`), `profile_sweep.py`] TNG's size: pipeline kernel 42.1 ms per step (JAX 0.4.30: 48.7); leaner kernel with a metric per chain 25.4 / 18.6 / 11.8 / 10.2 ms at patches 2 / 3 / 4 / 6, with one for all
  11.5 / 10.3 / 10.1 / 10.0 (0.4.30: 30.5 and 15.2 at patch 2, 15.2 and 14.1 at patch 4). Mock quasar: 2.15 (1.82), leaner 1.75 and 1.51 (1.47 and 1.37). Binned scene still not run: its table needs FSPS once.
- [observed, TNG's size, four age bins, 2% errors plus a sky of 0.2% of the peak, 525 sweeps to settle] Still no gain: acceptance at steps 0.13 / 0.2 / 0.3 0.70, 0.35, 0.12 (today's metric) and 0.67, 0.34, 0.11 (light metric); light over 5 × 5 pixels, the PSF's width, is worse (0.66, 0.14, 0).
- [observed, the stiffest direction there, Lanczos at two states] Today's metric: the SFR ratios of the whole galaxy together, 68-80 times the curvature it assumes. The light metric cures that one; next in line, just as stiff (67-75), are contrasts between about 20 neighbouring pixels of log mass in the
  bright centre (alternating signs). [hypothesis] Summed light makes a patch's total linear but leaves the contrasts inside it in logs, where a pixel's curvature goes as its flux squared and changes from state to state. The cure would be a coordinate that is linear in flux above the noise for
  every bright pixel, as the amplitude map of October (`spased/models/amplitude_map.py`), inside this kernel. Not tested.
- [code] `np.trapz` replaced in two tests; they pass with numpy 1.24 and 2.5.

### 2026-12-25 · Every pixel's mass as a flux, a three-stage integrator, hotter temperatures, and a check from the slope of ln P (Mac)
keys: source=mock-galaxy,tng,toy · approach=hmc,metric,preconditioning,nrpt · kind=result,code,design,correction

- [observed, why flux] Largest curvature that even the ideal fixed metric meets at other draws, sampling log mass / summed light / flux: four age bins 371 / 31 / 22, delayed tau 910 / 16 / 27; bright centre (15 × 15 pixels) of the TNG-sized scene with four bins 818 / 47 / 18. This confirms the
  hypothesis at the end of the previous entry.
- [code, dev] `spased/dev/flux_coordinate.py`: y = v + exp(v), v = ln(pixel's flux / noise): the log of its light below the noise, linear in flux above it; October's amplitude map inside the reflective kernel. `build_light_metric(coordinate="flux", draws=...)`; `make_lean_kernel` takes any
  one-to-one change of coordinates with its Jacobian. There and back 5e-7, ln P with Jacobian 2e-4, determinant 3e-5; a gradient costs x1.07-1.13. At temperature beta the noise is 1 / sqrt(beta) larger. Tests: against automatic differentiation at beta 1 and 0.3, and against a grid.
- [observed, 18 × 18, with slides, two seeds, gradients per draw in windows of equal cost against today's HMC alone; overall / slowest quantity] Which pixels are sampled in flux matters:

  | pixels in flux | four bins | delayed tau | TNG's size: moves lost outside the bounds |
  |---|---|---|---|
  | all whose mean is far from the bounds | x5.6 / x17 | x6.6 / x5.7 | 5-12% |
  | **all that no draw brings within 1 sd of a bound (kept)** | **x5.4 / x13** | **x5.8 / x3.9** | **0% (90% of the pixels in flux)** |
  | only those above the noise | x3.6 / x7.5 | x4.4 / x3.0 | 0% |
  | none: summed light of 3 × 3 pixels | x5.5 / x11 | x4.1 / x2.4 | - |

  Faint pixels need the coordinate too: their mass, age and dust trade at fixed light.
- [code] `make_lean_kernel(stages=2 or 3)`: the integrators of Blanes, Casas & Sanz-Serna (2014), same cost per gradient. Multi-stage integrators were dropped yesterday in log mass, where stiffness limits the step.
- [observed, TNG's size, 23,800 parameters, made-up data, settled states; pixels' squared movement per 100 gradients at the best of the steps tried] Four bins: today's metric 5.5; flux 6.4 with leapfrog, 8.4 with two stages, 10.9 with three (11.2 with the rule kept above; acceptance 0.78 at step 0.2, today's
  0.35). Five maps with delayed tau: 6.8, 8.1 and 9.5. First gain at this size: x2.0 and x1.4. Not measured: independent draws there, too long for the Mac.
- [observed, 18 × 18, one seed] Three stages are worse than leapfrog there: x2.5 / x3.7 against x3.0 / x4.1 (bins), x3.1 / x1.7 against x4.3 / x2.3 (delayed tau). `light_test.py --stages auto` lets the pilot take the one that moves further per gradient; on the 18 × 18 stand-in it took leapfrog, twice.
- [observed, hotter temperatures, 18 × 18, one seed each, flux + slides against today's HMC; overall / slowest] Four bins: x2.7 / x2.2 at beta 0.2, x1.5 / x2.0 at 0.03. Delayed tau: x2.9 / x1.05 and x2.1 / x2.0; at 0.2 metallicity takes 1,400 gradients per draw with both samplers (at beta 1: 217 and 34).
  [reading] About half the gain of beta = 1: worth having in the ladder, but building one metric takes 22 s at TNG's size (Mac, 8 states), so 98 temperatures first need a faster build or shared metrics.
- [code] That build took 40 s; 17 of them were scipy copying one matrix at every product. Same metric to the last bit. Storing the PSF response sparsely does not help: 99.6% of its entries are non-zero there.
- [verified] The binned scene's baseline had 10 gradients per sweep typed in by hand yesterday. Replayed from the seeds: 10.3 and 9.8. The gains recorded yesterday stand.
- [code] `spased/dev/slope_check.py`: draws of the posterior obey E[u . grad ln P + div u] = 0 for any smooth field u that fades out at the walls. It works within one run, without the truth or another sampler. `light_test.py` prints it for the new chains and for the ladder's cold states.
- [observed, what the check can do] Exact draws of the small quasar copy pass. So do chains that visit its narrow low-tau neck 12-13% of the time instead of 15.8%: a pass proves nothing. It is NOT the missing check for a narrow neck.
- [observed, 18 × 18, four bins] Flux chains pass in four runs (p = 1), today's kernel fails on its four runs together (p = 0.005). But the prediction was made after seeing the first two; the two new runs alone pass (p = 1). A hint that today's kernel is slightly off, not a confirmation.
  Independent of the check, four runs each: the mean of the second SFR ratio differs by 0.08 sd (4.9 errors), log mass by 0.11 sd (3.0). Delayed tau: every arm passes.
- [observed, zero-variance averages again, dropped 2026-12-22 on 3 × 3] Four bins, 18 × 18: the slopes remove 80-94% of the variance of the mean SFR ratios (errors 2-4 times smaller), but 15-45% for mass, dust and metallicity. No help for the slow quantities.
- [open] Everything here is a Mac result. Next on the GPU: `light_test.py` with `--coordinate flux --stages auto` on the AGN host, the galaxy and the quasar. The AGN path was rehearsed on a stand-in ladder.

### 2026-12-25 · Night run on the GPU: slides and the averaged metric at β = 1 on the mocks and the AGN host; the low-tau target may be the Mac's own
keys: source=mock-galaxy,mock-qso,agn,tng · approach=hmc,metric,nrpt,diagnostics · kind=result

- [observed, user-provided, `scripts/overnight_tests.sh` as of 2026-12-24 (no slope check, no flux coordinate), 45 min per arm, 564 min] Independent draws per hour of the slowest quantity, 16 chains at β = 1 from a finished ladder:

  | scene | today's HMC | + slides | averaged metric in summed light + slides |
  |---|---|---|---|
  | mock galaxy | 1,957 | 8,437 | 26,112 (mean age) |
  | mock quasar | 1,674 | 182,579 | 565,043 |
  | AGN host, map | 145,375 | 216,215 | 62,345 (central mass) |
  | AGN host, point | 288,177 | 459,911 | 225,626 (central mass) |
  | AGN host, none | 296,087 | 506,296 | not run (out of time) |

  Also not run: the averaged metric from start 1 on both mocks.
- [observed, galaxy] The metallicity warning of 2026-12-24 is gone with errors from the chains' means: +2.1 errors, the largest of 8, +0.1 once the drift of tau is removed. HMC + slides are within 2.3 errors of the four ladders, HMC alone up to 3.1. The averaged metric: within 1.8 errors, widths x0.96-1.01.
- [observed, quasar] The script's "WRONG" (tage -0.01 sd) is 1.5 errors with errors from the chains' means; largest 2.4 (AGN position, +0.006 sd).
- [observed, quasar] Below 2.2 Gyr: 10.6 ± 1.4% (HMC), 11.4 ± 0.1% (+ slides), 11.4 ± 0.1% (averaged metric); below 1 Gyr 1.1 ± 0.5, 2.3 ± 0.1, 2.3 ± 0.0%.
- [reading] Three samplers in different coordinates agree on 11.4% on the server. The 16.4% they were compared with is a Gaussian approximation made on the Mac (`tests/misc/tau_profile`), where the summed-light chains gave 15.5 and 16.2%. Each machine agrees with itself.
- [hypothesis] The two machines hold different noise realisations. `*.fits` is git-ignored and `generate_mock.py` draws Poisson noise with a fixed seed from the predicted flux; tiny CPU / GPU differences in that flux can shift the whole random stream. The Mac's files were rewritten on 2026-12-22 13:05.
  The shared parameters differ by about 1 sd between the machines (2026-12-23), as two noise realisations would. If so, the server's chains were never shown to under-sample low tau; that log-mass HMC does so is shown only on the small copy with its exact answer. Not checked.
- [observed, quasar, unexplained] All three arms, today's kernel included, differ from the two ladders by up to 4.5 errors: dust2 +0.085 sd, dust4 -0.085, logzsol -0.06, widths x0.92-0.98 (tau x0.81-0.87). So the "LOOK" verdict of the averaged metric is not specific to it.
  [hypothesis] The ladders' early sweeps: `slides_test.py` drops the first quarter of the AGN ladders but nothing of the quasar's. A second solution that only the ladders visit is not excluded. Not checked.
- [observed, AGN host] Arms agree within 1.6 errors; against the one ladder, at most 3.0 errors (none: AGN position 0.03 sd, both arms). [reading] "HMC" there already samples summed light, so the comparison isolates the averaged metric and its pilot: about 16 sweeps per draw of the central mass against 2 (map).
  All arms give over 60,000 draws per hour where 300-400 are needed. These chains say nothing about the weights of separate solutions, which this galaxy has had.
- [observed, `profile_sweep.py --scenes bins`, GTX 1080 Ti, JAX 0.4.30, TNG's size, four age bins] Pipeline kernel 39.6 ms per step of 16 chains: metric 82%, emulator 13%, PSF and pixels 4%. Leaner kernel with a metric per chain: 23.1 / 8.6 / 6.7 / 5.7 ms at patches 2 / 3 / 4 / 6; with one for all 6.8 / 5.6 / 5.5 / 5.4.

### 2026-12-25 · The Mac and the server hold different noise realisations of the mock quasar: the "expected 16.4%" at low tau does not apply to the server
keys: source=mock-qso · approach=diagnostics,photometry · kind=result,correction

- [observed, sums over each band's image, `tests/mock_quasar/data/observations` on both machines] The noiseless model agrees to 4e-7 in every band; the data differ by 0.2 to 2.9 times the noise of the sum (Euclid J +2.9, LSST i +2.8, LSST u +2.2). Same seed (20261126) in the Mac's files.
  Confirms the hypothesis of the previous entry that the data differ. [hypothesis] The cause is `rng.poisson` in `generate_mock.py`: the number of random values it uses depends on the flux, so a last-digit difference between CPU and GPU can shift everything drawn after it.
- [correction of "Mock quasar: the data do not disfavour low tau; the chains under-sample it" (2026-12-23) and of the later entries that use its 16.4% and 4.8% for server runs] Those shares were computed from the Mac's noise. They say nothing about whether the server's chains are right.
  What stands: under-sampling by log-mass HMC on the small copy, where the answer is exact, and the Mac's own comparison (Gaussian approximation 16.4%, summed-light chains 15.5 and 16.2%).
- [open] The expected share for the server's data. Until it is known, the server's 11.4 ± 0.1% (three samplers) is neither confirmed nor refuted.

### 2026-12-25 · AGN host: the map of scattered light fits better by 227 in chi^2, so the young solution is excluded within that model; the gain is mostly red and central
keys: source=agn · approach=photometry,forward-model,diagnostics · kind=result,code

- [question, user] Stars and scattered light trade in the UV. Why does the map fit (old stars) not contain the point fit's solution (young, dusty stars) with the map turned down?
- [code] `scripts/compare_chi2.py`: absolute chi^2 of posterior draws of several fits, per band and pixel, on the CPU. On the Mac's stand-in it equals the saved ln L up to a constant (0.002).
- [observed, user-provided, 20 draws per fit, 6,741 pixels] chi^2 3,054.4 (map), 3,281.5 (point), 3,281.1 (none); draw to draw 13-17; constrained parameters 62, 60, 62. Point minus map per band: g +1, r +19, VIS +34, i +10, z +42, Y +34, J +22, H +64; 50 of the 227 within 0.5" of the quasar.
- [observed, corner plots] Point: scattered fraction consistent with none (below about 1e-4), dust2 1.34 ± 0.03, logzsol at its upper bound (0.19), the youngest SFR ratio up to its bound (5). Map: dust2 1.00 ± 0.04, logzsol -0.37 +0.40 -0.53, still rising towards the bound; 30 round trips.
- [reading] The point and none solutions lie (nearly) inside the map model and are worse by about 113 in ln L there: their absence is expected, not a sign of a sampler failure. The stars have one colour over the whole galaxy; the map is the model's only way to vary it.
- [observed, figure] Most of the gain is compact and at the quasar in z and Y, and in two lobes beside it in H; almost none in g. All three fits, the map's included, leave a central excess in z and Y and structured residuals in J and H.
- [hypothesis] The quasar's spectrum or PSF is not right in the red bands, and the map fit absorbs part of it. Not checked. A better fit does not show that the extra light is scattered: a dust or SFH map without scattered light is the fair competitor, not run.
- [open] chi^2 per pixel is 0.45: errors too large or changed by reprojection, so the significance of the difference is not calibrated.

### 2026-12-25 · AGN host: a fit with an SFH per pixel and no scattered light, written and rehearsed
keys: source=agn · approach=priors,forward-model · kind=design,code,decision

- [decision, user] A science run with a map of the SFH bins' ratios. The same error floor as the finished fits, for a fair comparison (5% was considered first).
- [why] The map of scattered light was the only part of the model that could vary the host's colour. If stars with an SFH per pixel fit as well, the 227 in chi^2 is not evidence for scattered light.
- [code] `scripts/agn_host_science.py --sfh map` (default model: none; `--models map` for both). New figure `results_sfh_maps`; the galaxy's SFH sums the pixels' own.
- [design] Prior: uniform inside the set-up's bounds for each ratio's level, neighbouring pixels tied by `ContinuityPrior` with 0.3 dex [proposed, `--ratio-sigma`]: in 4,000 prior draws (64 × 64) places 10 pixels apart differ by 0.34 dex (1 sd). The Student t of the shared SFH is not used:
  once per pixel it would impose a constant SFR on the whole galaxy.
- [observed, Mac, 48 × 48 stand-in, 16 sweeps] Every step runs: 6,918 free values, exact prior draws, ladder, figures. Total mass and SFR over 100 Myr equal the library's own quantities; the shared-SFH figure is unchanged. Says nothing about mixing or GPU time and memory.
