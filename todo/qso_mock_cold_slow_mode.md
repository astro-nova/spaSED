# QSO-host mock: one slow direction at NRPT's cold rung (for review, 2026-12-10)

Labels as in [new_plan.md](new_plan.md): **[observed]** measured · **[reported]** user report, not yet in history ·
**[hypothesis]** untested · **[proposed]** not authorized. Nothing below has been recorded in
[history.md](history.md) yet; history's last entry is 2026-11-25. **Outcome of the fixed-β test (X1/X2) and the
mass-map check: history 2026-12-17** (the cold metric frozen mid-relaxation; production not stationary along PC1).

## Question for the reviewer

The cold rung of an NRPT fit to a mock QSO host (known truth) mixes very slowly along one direction in the shared
parameters plus total mass. Is the reading below right (a flat, untraversed valley, not relaxation and not a second
configuration)? Which of the proposed tests should come first? Is the luminosity shear worth a test on this image,
given that it helped on the toy and hurt on TNG?

## Set-up

- **Target:** a mock QSO host from `generate_mock` (truth = `true_model`), fitted with the dev NRPT driver
  `spased/dev/nrpt_physical.py` (reflective HMC in physical θ with the scalable M1 metric, DEO swaps, frozen
  production). Checkpoint: `{WORKDIR}/fit_results.pkl`, analysed in notebook "03 Results".
- **Free parameters (ndim 2312):** 8 shared (logzsol, tage, tau, dust2, dust4, log_lagn_5500_total,
  log_lagn_5500_yc, log_lagn_5500_xc) and a logmass map (2304 pixels). All stellar-population and dust parameters
  are galaxy-wide, as on the toy and unlike TNG (where all five are spatial).
- **Run:** 67 rungs (66 swap pairs), 4096 production sweeps, cold states kept every sweep.
- **To fill in (not known to me):** wall time, warmup rounds, Λ, round trips, driver VERSION, noise level of the mock,
  whether `metric_bands` was set.
- **[reported]** A second start converges to the same β = 1 state on a QSO host (the user, 2026-12-10). This is
  newer than history, whose last AGN-host second start (2026-11-25, with misplaced native bands) was start-dependent.
  Start dependence is therefore not the question here.

## Observations (CPU, from the 4096 cold states) [observed]

### 1. One slow direction

τ is the larger of the batch-means and Tukey–Hanning estimates. The ESS column is from `nrpt_report`, matched to
each quantity through its summary column (|r| = 1.00; log M_total through s17, |r| = 0.98).

| quantity | τ (√P batches) | ESS (`nrpt_report`) |
|---|---|---|
| tage | 16.4 | **10** |
| log M_total (log10 Σ 10^logmass) | 17.0 | **10** |
| dust2 | 14.0 | **12** |
| dust4 | 10.7 | **17** |
| log_lagn_5500_total | 9.8 | **21** |
| logzsol | 4.6 | 74 |
| tau (SFH) | 5.8 | 279 |
| log_lagn_5500_yc / xc | 1.8 / 2.3 | 1115 / 844 |

PCA of the standardized shared parameters plus log M_total gives one dominant slow component:

- **PC1** (var 4.40 of 9, τ 15.7): tage −0.45, log M_total −0.45, dust2 +0.46, dust4 −0.41, logzsol −0.31,
  L_AGN +0.34. Physically, an older, more massive, metal-richer host with less diffuse dust trades against a younger,
  less massive, dustier one, and L_AGN goes down with age. The AGN sees dust2 + dust4, so dust4 moves against dust2.
- **Two stiff directions:** tage vs log M_total (var 0.01; this is mass-to-light) and dust2 + 0.75 dust4 − 0.5 L_AGN
  (var 0.00; roughly the AGN's total attenuation together with its luminosity).
- **Correlations:** tage–M_total +0.97, dust2–dust4 −0.89, tage–dust2 −0.85.
- **Not on the slow direction:** the SFH timescale tau (corr with tage +0.20, τ 5.8). This is *not* the delayed-τ
  tage–tau ridge of the toy (history 2026-11-18).

### 2. τ is not resolved by the record

Batch-means τ against batch length b grows linearly in b, so the batches are shorter than τ, or there is a trend:

| b | 32 | 64 | 128 | 256 | 512 |
|---|---|---|---|---|---|
| tage | 8.8 | 16.4 | 30.6 | 60.0 | 113.6 |
| dust2 | 7.8 | 14.0 | 25.5 | 49.8 | 94.0 |
| log M_total | 9.2 | 17.0 | 31.7 | 62.6 | 119.8 |
| PC1 | 8.6 | 15.7 | 29.2 | 57.3 | 108.7 |

So τ ≳ 100–200 sweeps (a lower bound), and ESS along PC1 is at most ~10–20 over 4096 sweeps. This agrees with the
report's ESS (which takes the largest of Geyer, batch means and Tukey–Hanning).

### 3. The cold rung drifts along PC1 without gaining density

PC1 by eighths of production, in units of the whole-run sd:

| eighth | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| mean PC1 | −1.22 | −0.73 | −0.09 | +0.27 | +0.36 | +0.23 | +0.56 | +0.62 |
| within-eighth sd | 0.97 | 0.95 | 0.73 | 0.55 | 0.56 | 0.90 | 0.84 | 0.71 |
| mean V (centred) | −0.6 | −0.3 | −0.4 | +0.8 | +1.0 | −1.3 | +0.6 | +0.3 |
| sd V | 8.3 | 8.4 | 8.0 | 7.6 | 8.2 | 7.6 | 7.2 | 8.0 |

- corr(V, PC1) = 0.12. `V` is the data term only: the driver's density is `log_ref(θ) + β·V(θ)`
  (`smc_mutation._slice_finish` and the kernel). The log-likelihood stays flat to about ±1 nat while PC1 moves
  about 1.8 sd.
- **Trace against truth** (tage 0.5, dust2 0.30, log M_total 10.78):
  - Sweeps 0–1500: tage ≈ 0.6 → 0.5, M_total ≈ 10.80 → 10.76, dust2 ≈ 0.29 → 0.31.
  - Sweeps 1500–2800: a tight phase near tage 0.5 (within-eighth sd 0.55).
  - From about sweep 2900: tage ≈ 0.45, M_total ≈ 10.72, dust2 ≈ 0.32, with short spikes back to tage 0.6–0.7
    and M_total 10.85. The chain moves through the truth and past it.
- The prior part is not in V. A uniform shift of the logmass map costs nothing under the continuity prior, and the
  shared priors are box priors, so the full log density along this path is very likely flat too. This is not checked
  numerically.

### 4. The top swap and the jumps — **counts invalid, superseded by "Results of checks 1 and 2"**

`P["swap"]` holds swap acceptance *probabilities* (NaN = not attempted; `nrpt_physical._swap`), not decisions. The
counts below used `== 1`, i.e. only swaps with probability exactly 1. They are a subset of the accepted swaps, so
the association stands but the rates do not. Accepted swaps are exact from `P["rep"]`.

- Upward jumps (Δtage > 0.05 between sweeps): 221. A top-pair swap with probability 1 happens on 15% of all sweeps
  and on 48% of jump sweeps (107 of 221).
- The rest are local moves.
- The spikes are short excursions to older, more massive states that come back. They match a state swapped in from
  rung N−2 and swapped out again. That neighbour rung presumably lags along the same direction (not checked).

## Reading [hypothesis, from 1–4]

1. **A flat, degenerate valley that has not been traversed.** The cold rung random-walks along PC1 with τ ≳ 100–200
   sweeps. The flat V rules out relaxation toward a better *fit*. Whether the early segment is relaxation of the
   mass map or a long excursion stays open (see Review); do not discard it on this evidence.
2. **Not two configurations.** There is no V step, no gap in PC1, and the within-segment spread is similar
   throughout. A [reported] second start converges to the same β = 1 state.
3. **The ground-truth tests on the shared parameters and total mass cannot be read yet.** The truth lies inside the
   visited range. Significance scores built on ~10–20 effective samples along an untraversed valley say nothing
   either way, and the posterior width along PC1 is likely underestimated. The logmass map's pattern, tau and the
   point-source centre have ESS in the hundreds and are not affected.
4. **The same direction as the AGN host's.** History 2026-10-15 (K1a on the AGN host) recorded: "One slow direction
   remains: dust4 / core AGN / tage / dust_bump / dust1 / logzsol … τ (about 100 sweeps, still growing with the
   record length)", with the populations overlapping along a continuum. The mock adds two things: along this
   direction the likelihood is flat, and the truth sits inside the walk. The earlier mock (history table, "Mock",
   **partial**) was offset 0.5–1.4 sd along an age–dust–metallicity direction, read then as unfinished relaxation.
   In hindsight it may have been the same walk.

## Review (2026-12-10) and resulting changes

- **Interpretation softened:** a slowly explored continuum is the leading reading. Whether the early part is
  relaxation or a long excursion stays open. A flat full density along a path can coexist with changing marginal
  probability if the range of compatible mass maps varies along it. Do not discard the early draws on this evidence.
- **No firm ESS bound:** at b = 512 there are only eight batches. The rising τ is a reason to distrust precise
  intervals on age and mass, not a numerical bound.
- **Metric check, revised:** M1 uses the mean of the pixel log masses; the note's PC1 uses the log of the summed
  linear mass. Measure their correlation, rebuild PC1 in the metric's coordinates (same standardization), and take
  the production-to-frozen variance ratio along that direction, by time block, and on the second run if it has the
  same target. A reproducible scale deficit justifies a rebuilt metric. A ratio near 1 clears only the collective
  scale: the map may still have to change shape as age moves.
- **Swap decomposition (new):** `P["S"]` is recorded after each sweep's swaps, together with `P["rep"]`. Undoing the
  sweep's swaps recovers the post-HMC, pre-swap cold value. Compare the cold value before HMC, after HMC and after
  the swap. This shows whether the cold kernel itself moves along the valley and whether incoming states persist.
- **Shear eligibility (reviewer checked `physical_kernel.py`):** the shear acts on `logmass` here. The shared
  `log_lagn_5500_total` is ineligible, so the dust–AGN luminosity trade-off remains. If local motion is slow, adapt
  the toy cell's M1 shear on/off comparison (`smc_standalone_toy_cell.py`) at β = 1:
  - the same starting states spanning PC1, separate tuning per arm, one fixed PC1 definition for scoring;
  - judged by repeated younger ↔ older movement, PC1 ESS/s once estimable, and boundary rejections;
  - longer than the historical 80–160-state screens, which cannot resolve this τ.
- **Decision rule (reviewer):**
  - If the cold kernel makes sustained moves both ways and the two runs give compatible PC1 distributions, extend
    the frozen run to 8,192 sweeps.
  - If the returns come mostly from top swaps that reverse promptly, spend the next GPU time on the shear comparison.
- **Script for checks 1 and 2:** [qso_mock_cold_checks.py](qso_mock_cold_checks.py) (numpy only, tested on a synthetic
  checkpoint).

## Results of checks 1 and 2 (CPU, user, 2026-12-10) [observed]

**Check 1, the frozen cold metric** (slot 21, shared by a band of rungs, built at rung 65 of 66):

- mean logmass vs log M_total: r = 0.94. PC1 rebuilt in the metric's coordinates correlates 0.997 with the note's
  PC1 and has the same loadings.
- **The metric was built far from where the chain lives.** Its centre lies 8.2 production sd along PC1 from the
  production mean, toward the older, more massive, less dusty end. Every eighth of production sits 11.7–14.8
  frozen sd from it.
  - The per-pixel blocks use photometry Jacobians evaluated at that centre (`scalable_metric.py:1134`).
  - Production continued from the freeze state (−1.7 production sd at sweep 0; an earlier "−10" was a single
    excursion in the plot, corrected after the freeze check).
- **Scale:**
  - Along PC1, production variance is 2.81× the metric's (0.9–2.7 within eighths).
  - The largest deficits are 12.2× and 7.0×, along a tau / dust2 / mean-logmass direction.
  - Per-coordinate sd ratios: tau 2.61, mean logmass 1.85, dust2 1.78, dust4 1.68, others 0.86–1.17.

**Check 2, local moves vs the top swap** (exact, from `P["rep"]`):

- **Swap rates:** the top pair is attempted on 50% of sweeps and accepted on 30% (mean probability 0.59). Only 15%
  had p = 1, so the earlier counts were a subset.
- **tage:** the cold kernel's own step is rms 0.005–0.009 per sweep. 445 of 447 steps with |Δtage| > 0.05 are
  swaps. Swaps carry 5.45 of the sum of squares, local moves 0.17.
- **Visits:** 66% of visits to the cold rung last ≤ 2 sweeps, the DEO minimum. That holds whatever jump the visit
  arrived with (61–70%). So the swaps mostly alternate the cold slot between two replicas.
- **Net transport (weak evidence, per review):** PC1 net +5.9 = local +4.9 + swap +1.0. This is one start-to-end
  displacement with much larger excursions cancelling, so slow local motion is established but the long-run share
  of the swaps is open. Along PC1 the metric is too narrow by only 1.68× in sd (2.81× in variance). The 12.2× and
  7.0× deficits concern other combinations. The centre offset gives a mechanism but does not measure the slowdown.
  - In the cumulative plot the local and swap curves mirror each other (±15–20): that is the alternation, not
    transport.
  - Cold and rung N−2 means agree within 0.01–0.02 in tage per eighth. The top of the ladder drifts along the valley
    as a block.

**Reading [hypothesis]:**

- The cold rung's motion along the valley comes from its local kernel, in small steps. Swaps add large but
  immediately reversed jumps.
- The kernel's metric was built from warmup states that had not relaxed along PC1.
- The early production is therefore probably the tail of relaxation, as the reviewer cautioned. Relaxation along a
  direction flat in V points to prior volume (the range of compatible mass maps), not the fit.
- History has the same hypothesis for TNG run 2 ("kernels tuned on still-relaxing states", cold ESS 19–65 vs
  70–205). Lesson 7 (freeze mismatch minor) was measured on TNG run 1, where the metric's centre was not this far
  off.

**Proposed next step (revised by the review, 2026-12-10):** first the CPU check
[qso_mock_freeze_check.py](qso_mock_freeze_check.py). It projects the metric source, the warmup rounds' top rungs,
the snapshots and early production onto one PC1 axis, to see where the offset appears (source window, sharing of the
cold slot, warmup length). Then, at fixed β = 1 from the same younger / middle / older production states: (1) the
exact frozen kernel (`run_fixed_beta`) as the control; (2) M1 rebuilt from representative production states, shear
off, fresh pilot (a gain = rebuild + retuning; separating centre / covariance / tuning can wait); (3) shear against
(2) if still slow. Score: repeated crossings of fixed PC1 levels per wall hour; PC1 ESS/h once estimable.
The earlier version of this step follows:

Earlier version: a fixed-β comparison at β = 1 on this target, on the existing toy-cell machinery ([S8]), not
the NRPT driver. Each arm builds its own M1 metric from the late production cold states and runs its own pilot.

- Arms:
  - M1 no shear, rebuilt: isolates the stale metric.
  - M1 shear: the reviewer's comparison.
  - Optionally the NRPT frozen kernel through `run_fixed_beta`, as a control.
- Starts: states spanning PC1.
- Score:
  - the local tage step per sweep, against the frozen kernel's 0.005–0.009;
  - repeated younger ↔ older movement and PC1 τ;
  - boundary rejections and energy divergences.
- Length: set from the measured local step and the visited range (to agree with the user).
- If the rebuilt no-shear arm already moves much further, the fix lies in warmup / freeze: an automatic check that
  the cold metric's source states agree with the frozen-time states along the leading collective direction, then a
  clean restart.

## Freeze check: where the offset appears (CPU, user, 2026-12-10) [observed]

[qso_mock_freeze_check.py](qso_mock_freeze_check.py); one PC1 axis, in units of the cold rung's production sd, with
the production mean at 0.

- **Metric:** slot 21 (rungs 64–66) was built at rung 65 (β 0.906). Centre −8.19, width along the axis 0.60.
  Consistency check: round 9's tuned half at the source rung (63) gives −8.23.
- **Cold rung, by warmup round** (pilot half → tuned half; round 10 recorded only its pilot half, split in two):

| round | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| sweeps | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 | 512 | 512 |
| pilot half | −24.4 | −23.0 | −20.4 | −15.4 | −8.1 | −20.1 | −18.7 | −17.3 | −9.1 | −3.7 |
| tuned half | −24.4 | −21.6 | −17.7 | −16.6 | −18.1 | −18.7 | −18.5 | −10.6 | −8.1 | −0.8 |

- **Snapshots** agree: −24.7 at the end of round 1, −18.6 at round 7, −9.4 at round 8, −8.3 at round 9, then −1.8
  at the freeze. Production snapshots: −2.3 (sweep 128), −1.8 (256), −1.5 (384).
- **Early production** (mean over sweeps from 0): sweep 0 −1.71; 0–15 −2.39; 0–63 −1.21; 0–255 −1.11;
  0–1023 −0.97.
- **Rung N−2 tracks the cold rung** in rounds 7–10, and the source rung matches it. So neither the source window nor
  the sharing of the slot causes the offset.

**Reading [hypothesis]:**

- Warmup was one long relaxation along PC1, about 24 production sd, from the older, more massive end where the run
  started. It stalled at about −18 for rounds 5–7, then moved 8 sd in round 8 and 7 sd between round 9's tuned half
  and the end of round 10's pilot.
- Each round's metric comes from the previous round's tuned half. It lags whenever the chain moves more per round
  than the metric's width, and here the chain moved 3–8 sd per round against a width of 0.6.
- The freeze came mid-relaxation, and production continues the approach, from −1.7 to the long-run mean.
- So the cause is **warmup length / the freeze rule, not the source window or slot sharing**. A freeze criterion
  could require that the last round's collective means agree with the source moments within Monte Carlo error. Its
  threshold needs the user's confirmation.
- Whether production has itself finished relaxing is not decided: the late eighths still trend slightly.

**Cold V by warmup round and origins (CPU, user, 2026-12-10) [observed]:**

- **Cold-rung V** (data term, relative to the reference; pilot → tuned half):
  - round 1: 0
  - round 2: +1,254 → +2,508
  - round 3: +2,937 → +3,735
  - round 5: +4,990 → +5,374
  - round 7: +5,925 → +5,985
  - round 8: +6,056 → +6,119
  - round 9: +6,193 → +6,202
  - round 10: +6,210 → +6,214
  - production: +6,216.6 (first 256 sweeps), +6,216.9 (all)
- **Origins:** the top 3 rungs are held by the start's lineage on 94–96% of production sweeps, and by lineages
  founded by rung-0 exact draws on 4–6%.
- The truth's position on the axis was not printed: `true_model.theta` has a different shape from `model.ndim`.

**Reading:**

- The warmup was **ordinary burn-in from a poor start**: about 6,200 nats, mostly in rounds 2–7. The reviewer's
  prior-volume hypothesis is not needed for the warmup.
- **V is a poor convergence signal for PC1.** In rounds 9–10, V rose only ~20 nats (production sd of V ~8) while PC1
  moved ~7 production sd. Into production V rose 2.5 nats while PC1 moved a further ~1.7 sd.
- A freeze rule should therefore test the collective coordinates (or summaries), not V.
- Some prior-born lineages reached the cold end (4–6%). Whether they sit at the same PC1 as the start's lineage is a
  cheap within-run check.

**Lineages and truth on the axis (CPU, user, 2026-12-10) [observed]:**

- **Start's lineage:** 96% of production sweeps at the cold rung, mean +0.05 (sd 0.97).
- **Lineages founded by rung-0 exact draws:** 4 of them, 4% of sweeps, between sweeps 719 and 3,490; mean −1.24
  (sd 1.03).
- **Truth:** −0.31.

**Reading:**

- The truth lies inside the production bulk.
- Lineages started independently from the prior reach the same region, about 1.3 sd toward the older end. That is
  roughly 2σ with 4 strongly autocorrelated lineages, so weak evidence.
- So there is no sign of a separate configuration. The posterior along PC1 may extend further toward the older end
  than the start lineage's production samples show.
- Taken together, the run is near the right place but under-mixed along PC1, so the shared-parameter intervals are
  not reliable yet.

## Luminosity shear: what has been tried [observed, history 2026-11-17 → 19]

The shear is a coordinate u_i = m_i + g_i(φ), where g_i is the log10 noise-weighted flux response of each declared
log10 amplitude. It removes the dependence of the mass normalization on the shared parameters (the mass-to-light
trade-off). Implemented in `spased/dev/physical_kernel.py` (switch `amplitude_shear`; strength "full" / "per_pixel"
/ "pooled").

- **Toy (tage / tau / logzsol shared; logmass and dust2 spatial), SMC-S, fixed β 0.044:**
  - Pre-check: the mass normalization's dependence on every shared parameter is almost entirely the flux
    normalization, which the shear removes. The colour degeneracy among tage, logzsol and dust2 remains.
  - Fixed-β test: τ of the galaxy-wide quantities 75–91 → 17–21, ESS/s 5.9–6.6×, fewer numerical rejections.
  - End to end: the standalone SMC with the shear reached β = 1 in 1.1 h and passed the toy against truth and NRPT.
- **TNG (all five parameters spatial), SMC-S:**
  - At the prior: 90–130× worse ESS/s. The audit found no bug. The cause is the coupling through g: a galaxy-wide φ
    move at fixed u roughens logmass against its continuity prior.
  - At β 1.5e-3: τ 43–72 against 9–21 without the shear; the adaptive strengths (τ 41–66) did not help either.
  - Parked for TNG: "The toy's shear gain (shared tage / tau / logzsol) does not transfer to TNG's spatial
    parameters".
  - The recorded mechanism (2026-11-18, corrected reading) explicitly names the **parameterization**, not pixel
    count: a shared tage move shifts g almost uniformly (mild), a spatial one by pixel-dependent amounts (harmful).
- **Never run:**
  - In NRPT: `nrpt_physical` builds no shear (`nrpt_physical.py:407`: "no shear here").
  - On the AGN host or this mock.

Why it may apply here [hypothesis]:

- This mock has the toy's parameterization (all stellar-population and dust parameters shared).
- One of the two stiff directions is exactly tage vs M_total.

Limits:

- The shear does not touch the dust2/dust4/L_AGN stiff direction: it acts on `logmass` only, and the shared
  `log_lagn_5500_total` is ineligible (checked by the reviewer).
- The colour part of PC1 (logzsol, dust) is not a normalization either.
- Under the tandem rule, a kernel that helps here and hurts on TNG needs an automatic per-image or per-stage choice.
  That is option (c) of the 2026-11-18 review list, not implemented.

## Other recorded attempts relevant to this direction

- **Fixed photometric `shared_coupling` (K ≠ 0):** neutral against K = 0 on the AGN host at β ≈ 0.02 and 1
  (CLAUDE.md, 2026-10-06).
- **Fixed-ridge transport and compensated collective moves:** history; not repeated here.
- **The M1 metric's dense collective block already contains this direction linearly:**
  - The block covers the collective coordinates a = [8 shared values, grid mean of logmass] (`scalable_metric`).
  - Its covariance C_a comes from the source rung's states at the freeze, stored in `st["sources"]`.
  - So the kernel sees the tage–mass correlation if those states spanned it. Whether they did is test 1.

## Proposed tests

### 1. CPU: does the frozen cold metric cover the valley?

If C_a came from states spanning only part of the valley, the metric's scale along PC1 is too small, trajectories
are too short, and τ is long. That is cheap to fix by rebuilding the metric, with no new method.

```python
import numpy as np
from scipy.linalg import eigh

N = len(st_n["betas"]); slot = int(st_n["slot_of"][N - 1])
kind, mom = st_n["sources"][slot]; c, Ca = mom
idx = np.arange(model.ndim)
names = sorted([n for n in model.theta_index if n != "logmass"], key=lambda n: idx[model.theta_index[n]].min())
sh = np.concatenate([idx[model.theta_index[n]].ravel() for n in names])
pix = idx[model.theta_index["logmass"]].ravel()
a = np.column_stack([samples[:, sh], samples[:, pix].mean(1)])
assert Ca.shape == (a.shape[1],) * 2, (Ca.shape, a.shape)
Cp = np.cov(a.T)
lab = names + ["mean logmass"]
print("slot", slot, "built at rung", st_n["slot_rung"][slot], "of", N - 1)
print(f"{'':22s} {'sd metric':>10s} {'sd prod':>10s} {'ratio':>6s} {'offset':>7s}")
c_a = np.concatenate([c[sh], [c[pix].mean()]])
for i, n in enumerate(lab):
    sm, sp = np.sqrt(Ca[i, i]), np.sqrt(Cp[i, i])
    print(f"{n:22s} {sm:10.4g} {sp:10.4g} {sp / sm:6.2f} {(c_a[i] - a[:, i].mean()) / sp:+7.2f}")
ev, W = eigh(Cp, Ca)                       # Cp w = ev Ca w: production variance / metric variance per direction
print("production / metric variance, generalized eigenvalues:", np.round(ev[::-1], 2))
w = W[:, -1] / np.linalg.norm(W[:, -1])
print("largest:", ", ".join(f"{n} {v:+.2f}" for n, v in zip(lab, w) if abs(v) > 0.2))
r = lambda C, i, j: C[i, j] / np.sqrt(C[i, i] * C[j, j])
it, im = lab.index("tage"), len(lab) - 1
print(f"corr(tage, mean logmass): metric {r(Ca, it, im):+.3f}, production {r(Cp, it, im):+.3f}")
```

- **Reading:** if the largest eigenvalue is ≳ 4 and its direction resembles PC1, the metric is too narrow along the
  valley, and a metric rebuilt from production states is the first fix.
- If every eigenvalue is ~1, the metric is not the cause. The valley is then curved or non-Gaussian beyond what an
  affine metric follows, and the step size is set by the two stiff directions.
- Either result decides between tests 2 and 3.

### 2. GPU: extend production (exact resume)

- **How:** `run_nrpt` on the checkpoint with `n_production` 8192.
- **Cost:** the same per sweep as the first 4096 sweeps.
- **Success:** PC1 turns back, and batch-means τ stops growing with b (a plateau at b 256–512 in a two-batch-length
  check).
- **Stop:** still a one-way walk at 8192 sweeps. Then the remedy is the kernel, not the record length.

### 3. GPU: cold-rung kernel test, with and without the shear (needs a driver change)

- **Design:** a fixed-β test at β = 1 from the stored cold states, each arm with its own metric and pilot tuning
  (the [S7] design). Score by ESS/s of PC1 and the two stiff directions, energy divergences and boundary rejections.
- **Prerequisite:** nrpt_physical has no shear, so the test needs either the SMC-S fixed-β cell on this target
  (shared kernel, no NRPT driver) or a shear switch in `run_fixed_beta`. Per the design rules, the reviewer should
  say which is the cleaner attribution.
- **Tandem counterpart on TNG:** already measured (the shear hurt). Adoption would need an automatic choice that
  switches the shear off on TNG.
