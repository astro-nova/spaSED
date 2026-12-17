# When to freeze the physical NRPT sampler

17 December 2026 · Proposed statistical design for arms B and C of the
[mock-galaxy comparison](12_17_plan.md#required-end-to-end-comparison-on-the-mock-galaxy).
Arm A retains the current driver. The [M3 construction](nrpt_m3.md) uses this same policy.
No results from the extended X2 run are assumed here.

## Decision (user, 2026-12-17): two simple tests act; the scores below are diagnostics

The calibrated seven-score rule below was judged too complicated, and its thresholds must never come from one
image. What acts instead (`spased.dev.readiness.check`, driver setting `readiness`):

| Test | Question | Statistic |
|---|---|---|
| Trend | Is the mean still drifting at the cold rung? | Spearman rank correlation of time and the batch means (batch length: the √n rule) of each collective coordinate; Bonferroni over coordinates |
| Centre | Was the metric built where the chain now is? | Mahalanobis distance of the build rung's window mean from the metric's centre **in the metric's own covariance** (the widths the sampler uses), against χ² with k degrees of freedom; the distance in the window's own covariance is printed as a diagnostic |

Both are reported with their p-value and the equivalent two-sided σ. **Beyond 2σ: a warning. Beyond 3σ: act**
(user's levels): arm B rebuilds from the late half (trend) or the whole window (centre only), recalibrates and
looks again within the budget; with the budget spent the run pauses as "warmup unresolved", and the user may resume
with a larger budget or with `readiness_accept=True` to continue regardless (warnings kept). "diagnostic" mode
reports and warns only. A long correlation time makes the trend test fire more readily than nominal (extra rebuilds,
never a silently stale metric). The centre test compares a mean with a single-draw χ² reference: conservative, no correlation time needed; a too-narrow metric inflates it (caught), a too-wide one shrinks it. (Measured in the window's covariance it missed the quasar's round 10: 1.8σ, while the chain sat 13.5 metric widths away.)
Replay on the quasar's round 10: [R3] of scripts/cells/qso_mock_readiness_replay_cell.py.

## What the check decides

Can we freeze this ladder, metric and step distribution together, or has the region visited
during calibration moved far enough to warrant another look? A **ready** result only ends
adaptation. A chain stuck within one of several solutions can look very stable. Keep the
independent-start, transport, mode-weight and production precision checks.

The check distinguishes continuing movement from a metric built in the wrong region.

| Observation | Interpretation | Action |
|---|---|---|
| Early and late parts of a single temperature window disagree | Still moving, changing spread or changing orientation | Rebuild from the window's late half, recalibrate and reassess, within budget |
| A stable window at the metric build temperature disagrees with the source | Stale centre, covariance or source temperature | Rebuild from that window at the actual build temperature, recalibrate and reassess |
| No drift or mismatch detected, but too little information to establish stability | Possibly a slow but settled posterior | Freeze, with an explicit **information-limited** warning carried into the result |
| Immobile chain, invalid covariance or numerical failure | Cannot assess or rebuild | Block the freeze: resumable **warmup unresolved** |
| The checks pass | No detected need to rebuild | Freeze the already calibrated combination |

**Revision (2026-12-17, review).** The first version collected more sweeps under the unchanged kernel
while drift continued and rebuilt only from a stable window. That is circular: the stale metric can
itself cause the slow drift (quasar X1 still drifted after 1,024 fixed-β sweeps), whereas a metric
rebuilt from not-yet-settled states moved age 4.4× further per sweep (X2). Every warmup round already
rebuilds from moving states. **Stability is required for the freeze, not for a rebuild.** A slow but
stationary posterior may need thousands of sweeps to establish stability statistically, so lack of
information alone no longer blocks production. Production convergence stays a separate assessment,
and warned results cannot be reported as reliable without it.

### What is available at the decision

Read [run_nrpt](../spased/dev/nrpt_physical.py#L597),
[_end_round](../spased/dev/nrpt_physical.py#L1058) and
[_freeze_for_production](../spased/dev/nrpt_physical.py#L1027) together.

- A slot is built at the middle rung of its band. Its **source** can be a different rung on
  the previous ladder, selected by closest log temperature parameter β, or an older fallback.
  Save source round, rung, β, sweep range, count, source type and fallback ancestry alongside
  build rung, build β, centre and covariance. Rung numbers change on respacing.
- With ten rounds, round 9 supplies 256 tuned sweeps. The last Buchholz pilot has 512 sweeps
  and currently goes straight to freeze. Its random step ranges are fixed within the pilot.
  The tuned moment buffer is empty there. Record the pilot's post-swap summaries from sweep one,
  **and accumulate the full centres and collective moments per rung during the final pilot**, by
  half, so that a rebuild needs no extra collection window. Reuse this window for the initial
  assessment without adding sweeps on a passing run.
- For dual averaging, assess the final pilot for diagnostics, then use a separate fixed-step
  validation window with the final averaged step sizes and pilot length distributions. The
  adapting half changes its kernel during the window. Do not count it as fixed-step evidence.
  Charge this cost to the dual-averaging arm. The first benchmark uses Buchholz.

## 1. Inputs and projections

The blocking check covers the band containing β = 1. Assess **each rung of that band separately**,
including the build rung. Measure time drift within each rung. Compare source geometry only at
the build rung. Record the same diagnostics for the other slots where possible, without making
every intermediate-temperature transition a veto on freezing. Keep rung zero as exact draws.
If the band has one rung, perform the comparison once.

Use one post-swap observation per sweep in time order, including repeats. Do not count filled
transitions as additional observations or pool adjacent temperatures as independent chains.
Preserve alternating swap parity. All windows and batches below contain whole pairs of sweeps.

Let $D$ extract the shared coordinates and the mean of each free map in physical coordinates.
The current slot's source is $(c,C_a)$, in the order of [the metric rows](../spased/dev/scalable_metric.py#L178).
With $L L^T=C_a$, use

$$
a_t=D\theta_t,\qquad z_t=L^{-1}(a_t-Dc).
$$

Use Cholesky solves. An invalid base covariance is a failed build. Apply the same check to B and C
with the original $D,C_a$ so learning extra rows cannot itself increase the number of readiness tests.
Track the five [DCT detail coefficients](nrpt_m3.md#1-coordinates-and-scope) per map separately
in B and C as **diagnostics only: they never enter the decision**, so B and C share one gate. The map
mean already supplies the sixth mode. The mock's readiness check keeps its five original collective
coordinates, while C estimates a 20-coordinate covariance. For C, also record $g$ and $h$ for $E\theta$
against the selected $C_\lambda$ as a diagnostic of the expanded geometry's staleness.
Accumulate all moments with one numerically stable float64 method (centred sums merged by the
pairwise formula of [nrpt_m3](nrpt_m3.md#statistics-and-timing)), for M1's moments as well as M3's.
Detail time dependence affects the training gap and validation score in C. No production PC1,
truth or integrated-fit curvature enters adaptation.

Monitor scalar traces for each component of $a,z$ and a fixed list of physical summaries.
Include total formed mass $\log_{10}\sum_p10^{m_p}$ evaluated with a shifted exponent,
mass-weighted age and dust $\sum_p w_p f_p$ with $w_p=10^{m_p}/\sum_q10^{m_q}$ when those
fields exist, and the shared AGN parameters when present. Log mass averaged over pixels is
a different quantity. Deduplicate identical traces by definition. Skip only quantities known
to be structurally constant. An unexpectedly constant free coordinate is unresolved.

Store the small trace even with diagnostic recording off. The existing [summary matrix](../spased/dev/smc_mutation.py#L1051)
only gives linear summaries. For historical replay validate the collective columns by name and
pixel indices against snapshots. Mark missing nonlinear summaries as unavailable. A proxy is
permitted for a labelled retrospective check only.

## 2. A deterministic screen for the first experiment

### Within a rung

Take a fixed window of $W$ sweeps and split it into two equal halves $E,F$ of length $n=W/2$.
Use $W=2^{R-1}$ for the final pilot of round $R$. For shorter replay records use the largest
trailing multiple of four and report the discarded count. Do not join different rounds or kernels.

For each scalar $x$, with ordinary sample variances $v_E,v_F$, form

$$
s^2=(v_E+v_F)/2,\qquad
d_x=|\bar x_F-\bar x_E|/s,\qquad
d_{v,x}=|v_F-v_E|/(2s^2).
$$

The denominator excludes between-half drift. For a linear ramp with negligible noise the
half-mean gap is about $\sqrt{12}$ within-half standard deviations. Using the full-window
spread would mask part of that movement. Also compute $r_{ij}=|\rho_{F,ij}-\rho_{E,ij}|$
for pairs of original $a$ coordinates. This catches a rotation that leaves their means and
variances unchanged. Check finite data and nonzero variance in both halves before dividing.

### At the build rung

Let $S$ be the full-window sample covariance of $z$. Record

$$
g=\|\bar z\|_2,\qquad
h=\tfrac12\max_i |\log\lambda_i(S)|.
$$

$g$ is the largest centre displacement over all unit-variance directions of the source metric.
The maximising physical projection is proportional to $C_a^{-1}(\bar a-Dc)$.
The largest multiplicative change in directional standard deviation, in either direction, is
$\exp(h)$. Compute eigenvalues from a symmetrised float64 matrix. Require full numerical rank
using the existing covariance rank check. Report the directions as well as the extrema.

Compare the actual metric with the states it must serve at its build β. A change of β between
source and build can produce genuine displacement. Label this a geometry mismatch, never a
measurement of time drift. Never compare the neighbouring β = 1 mean directly with a β = 0.906
centre to decide readiness. A same-β rebuild removes the old source-temperature ambiguity.

### Dependence and information

Use even block lengths $b$ and $2b$, where $b$ is the largest power of two at most $\sqrt n$.
For the usual final pilot these are 16 and 32 sweeps, with 16 and 8 blocks per half. For either
length $\ell$, take $m=\lfloor n/\ell\rfloor$ whole blocks from the end of each half. Require
$b\ge2$ and at least four blocks at each scale in each half for this trial. Flag shorter
records as information-limited (§ 3). This minimum is a feasibility guard, no claim of accurate tails.

For each trace in each half, compute

$$
\widehat V_\ell(x)=\ell\,\mathrm{var}_{j=1}^m(\bar x_j),\qquad
u_\ell(x)=\sqrt{\widehat V_\ell(x)/(m\ell\,v_x^{\rm half})}.
$$

Here $v_x^{\rm half}$ denotes the sample variance of that half.
$u_\ell$ estimates the uncertainty of the mean in units of its spread.
Repeat for centred squares and cross-products of $z$ to assess information on covariance.
Skip an exactly constant product if the underlying free traces vary. A vanishing block variance
with varying observations at both scales counts as unresolved periodicity.
Record the larger $u$ and the growth $\max(0,u_{2b}-u_b)$ across scales. Large values flag
weak information. A long correlation time can exceed both scales.

This uses the [driver's batch-means convention](../spased/dev/nrpt_physical.py#L70),
$2\tau=\widehat V/\mathrm{var}(x)$. [Flegal and Jones](https://arxiv.org/abs/0811.1729)
give conditions for long-run variance estimates. Here they are **diagnostics on potentially
drifting data**. We make no stationary confidence-interval claim for a warmup window.

## 3. From measurements to a decision

**First implementation: diagnostic mode (2026-12-17, review).** Compute and store every score
below on arm-A runs, the quasar replay and the mock galaxy before any threshold acts. Choose the
first operating point from those diagnostics, with the user's confirmation, and keep it labelled
experimental. The control-bank calibration further down is deferred: adopt it only if the simple
version misfires (unnecessary rebuilds on settled runs, or missed drift).

1. For an entire decision take maxima over eligible traces and rungs, giving seven scores
   $T=(\max d_x,\max d_{v,x},\max r_{ij},g,h,\max u,\max(u_{2b}-u_b)_+)$. Omit an empty
   correlation family by design. Keep the responsible traces and both half summaries. Avoid a
   fixed cutoff on each coordinate: adding coordinates would then raise the chance of an
   unnecessary rebuild, and the tests share states. Use one joint envelope $q\,s_j$ per look.

| Decision in priority order | Rule | Action |
|---|---|---|
| Invalid | Missing required trace, nonfinite statistic, rank failure, an immobile chain (a free collective coordinate constant over the window), unresolved periodicity | Block: **warmup unresolved** |
| Drift | Any of the first three scores above its $q s_j$ | Rebuild from the late half, recalibrate, reassess (§ 4) |
| Geometry mismatch | $g$ or $h$ above its $q s_j$ with stable halves | Rebuild from the window, recalibrate, reassess (§ 4) |
| Information-limited | Only the information scores exceed their envelope | Freeze with an **information-limited** warning |
| Ready | All required scores finite and inside the joint envelope | Freeze |

Record all reasons even when several scores fail. A short record that cannot form the minimum
blocks counts as information-limited if every other score passes, and as unresolved otherwise.
This screen can miss very slow movement. Use the tests below to reject an insensitive rule.

**Deferred calibration (adopt only if needed).** The original proposal, kept for reference:

2. Use independent **settled** control episodes from the known linear targets and simulated
   correlated traces with the same window lengths, source length, coordinate counts and band
   sharing. Include alternating swaps, near-collinearity, slow stationary traces and legitimate
   temperature offsets. Estimate the metric from the control source as in a run. Hold out
   entire starts, including their sources, for calibration and testing. Cover the initial
   pilot, collection and post-refresh schedules separately. Never relabel successive
   slices of one production trajectory as independent runs.
3. On a training bank fix each score's scale $s_j$ at its empirical 90th percentile. On a
   disjoint calibration bank compute $T_*=\max_j T_j/s_j$. A zero scale for a nonempty family
   requires better controls. Use sorted value number $\lceil(M+1)(1-\alpha)\rceil$ of the $M$
   calibration maxima, counting from one, as the joint cutoff $q$. If the index exceeds $M$,
   calibration is unavailable. Use nearest-rank empirical quantiles throughout. This is one
   threshold for a whole look. The rank argument assumes exchangeable control episodes and
   gives no false-alarm guarantee on a different galaxy or across repeated looks.
   For example, with 199 calibration episodes and α = 0.05, use the 190th ordered maximum.
4. Trial operating point **α = 0.05** targets roughly one unnecessary first extension in twenty
   comparable settled runs. The percentile for scaling, α, block minimum and retry budget are
   experimental choices. Compare actual unnecessary extensions, missed drift and total cost on
   untouched episodes. Lock a shared table by design dimensions before comparing B and C.
   Use no galaxy-specific tuning. Until calibrated, emit scores in shadow mode and leave arm A
   unchanged. An enabled gate with no matching calibration must report unresolved.

## 4. Bounded recovery before production

1. **Assess.** Intercept the two existing freeze sites after step selection. If ready or
   information-limited, freeze without a rebuild. Reuse the pilot and preserve the old production
   start for passing Buchholz runs. Otherwise hold ladder, band assignment and replica identities fixed.
2. **Rebuild.** On drift, rebuild the affected cold slot from the **late half** of the assessed
   window's build-rung states. On a mismatch with stable halves, use the whole window. Rebuild at
   the unchanged β with the selected arm's metric, if the window's covariance is numerically usable.
   Never reuse the stale source. If the M1 base itself cannot be rebuilt, return unresolved. Record a
   failed optional M3 update separately (M3 then keeps the rebuilt M1 factor for that slot).
3. **Recalibrate.** Keep the ladder fixed. Repeat the usual $W$-sweep pilot with fresh keys and
   the previous pilot's next ranges, recalibrating each rung under its active metric, accumulating
   moments by half as in the final pilot. Reuse the existing pilot failure rules. This pilot is the
   next assessment window. For dual averaging restart its state, repeat the calibrated half and
   assess with averaged steps as above.
4. **Repeat** assess → rebuild → recalibrate within the budget. Freeze as soon as a look is ready
   or information-limited.
5. **Budget.** Experimental. Size it from the evidence before fixing it: the extended X2 run shows
   how many sweeps a fresh metric needs to stop drifting on the quasar, and the mock galaxy's
   diagnostics show the cost on a settled run. Count every extra pilot against the cap. Give dual
   averaging a separate explicit cap. A wall-time pause saves the current phase. If the cap is
   reached while the last look still shows drift or is invalid, return resumable **warmup
   unresolved** with no production samples. An explicit budget extension resumes that phase and
   records the change.

Use separate phase, attempt and sweep identifiers for random keys, including swaps. Continue
global sweep count, lineage birth records and the next swap parity across each boundary.
The current freeze helper infers parity from the final phase length alone. Carry the actual next
parity instead. Save counters, completed decisions, source metadata, step ranges, selected
distributions, DA state, partial traces, moment accumulators, policy version and table digest.
Commit a rebuild and its source atomically. Replay decisions already committed without looking
at the next draw. Keep old checkpoints readable for analysis and reject incompatible resumes.
After freeze, never adapt on production or extension. Carry an information-limited warning into
the run's result and report it with the production convergence checks.

## 5. Checks before enabling the rule

- **Algebra.** Pure displacement $\delta$ gives $g^2=\delta^TC_a^{-1}\delta$. Multiplying
  the covariance by four gives $h=\log 2$. A correlation sign flip with unchanged marginal
  variances must appear in the pair statistic. Verify invariance of $g,h$ to nonsingular
  changes of collective coordinates. The component screens depend on the fixed row convention.
- **Statistical power.** Blind test stationary controls and injected drift separately. Include
  a ramp, late jump, covariance rotation, stale centre with stable new states, unequal stationary
  temperatures, stuck replicas, repeated states, and a slowly mixing two-mode example.
  Report missed problems, unnecessary extensions, unresolved fractions, extra time and final
  interval errors by case and independent seed. Compare with always adding the same number of
  sweeps on a bounded control to isolate the value of a rebuild.
- **Quasar replay.** Check the [historical rounds](qso_mock_cold_slow_mode.md#L224) without
  fitting cutoffs to them. At round 10 the recorded source is at −8.19 with width 0.60 along
  the retrospective axis. The pilot halves at −3.7 and −0.8 differ by about 4.8 such widths.
  This is a warning example only. For rounds 8–9 split each pilot or tuned half internally.
  Reconstruct source mapping where possible. Round 10 should call for a rebuild (drift and
  mismatch), not a freeze; expect warnings or insufficient information across rounds 8–9. Do not claim a complete replay for missing source records, extra summary columns
  or new phases. No comparison may use future production to construct a live statistic.
- **Lifecycle.** Pause at each phase boundary and mid-window, including an odd sweep. Compare
  with uninterrupted execution. Check no metric change after the last calibration, no duplicate
  pilot, no production after failure, and no change to disabled runs. Use the
  [existing NRPT tests](../tests/dev/test_nrpt_physical.py) as regression anchors.
