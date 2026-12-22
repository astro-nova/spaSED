# Sampler work order

Updated **2026-12-22**. One page, one active question. Previous version with all findings:
[snapshot 2026-12-22](archive/new_plan_snapshot_2026-12-22.md).
Labels: **[observed]** measured · **[hypothesis]** untested · **[proposed]** not authorized · **[authorized]** cleared to run.

## Goal

One automatic global sampler for scene fits, under 10 h per source (~80 × 80) on the 12 GB GPU, that works on both the
AGN host and the TNG galaxy. Rules: [CLAUDE.md](../CLAUDE.md). Evidence standards: [sampler_gates.md](sampler_gates.md).

## The problem

**On the mock galaxy (18 × 18, 974 parameters), independent NRPT runs give different answers. [observed]** Their means differ
by up to ~1.9 posterior sd (R-hat up to 1.28), so we don't know this mock's posterior yet, and its miss against the truth
can't be blamed on the sampler or on the degeneracies.

**Too slow or wrong is still open. [observed, simulation 2026-12-22]** The "3 disagree, 13 unresolved, 0 agree" score is not
evidence of wrong answers: that rule scores four *correct* runs with a correlation time of 50 sweeps as about 40% disagree,
55% unresolved, 5% agree. Gaps of 1.9 sd would need a correlation time of about 400 sweeps or more, or trapped runs.

**What we know about why. [observed]** The curvature of the posterior varies ~340-fold between states, and the stiffest
states are those with the smallest τ. One frozen metric and step distribution per temperature cannot suit all of them:
11–15% of cold transitions diverge, and 5 of 6 runs froze a poor cold kernel. Whether this causes the disagreement is open.

**What the toy funnel could not tell us. [observed]** Its curvature varied only ~6-fold in a common metric, so it was a
weak test of this failure.

## Active question

**Does sampling the SFH times in log (ln tage, ln τ) make independent mock-galaxy runs agree? [proposed]**

- **Why.** SFR depends on tage/τ, and light on fractional age. In linear Gyr the same fractional change is a tiny step at
  small τ or young age and a large one elsewhere. In log, the ratio is a straight line that the metric can follow.
- **Evidence so far. [observed, CPU]** On the 3 × 3 mock with FSPS spectra and spaSED's HMC kernel (no tempering, one noise
  draw), linear coordinates leave 19–42% of chains stuck even at small steps. Log ones leave none at step 0.05, with no
  divergences. The curvature spread falls from 173× to 14×. Log τ alone does most of this; log age removes the rest.
  Accuracy and efficiency are not measured yet ([numbers](../scripts/archive/coordinate_proxy/README.md)).
- **Tried before?** No. The history lists log time scales as an untested candidate (2026-11-18).
- **What changes.** Sampling coordinates only. Priors stay uniform in Gyr through the exact Jacobian. The continuity prior
  stays in Gyr. Both prior boxes stay axis-aligned, so the reflections are unchanged.
- **How.** Components declare the coordinate beside the parameter (as `Parameter.amplitude` does now), so it applies to
  every image. **Built in `spased/dev` (user, 2026-12-22):** `Parameter(coordinate="log")` on the delayed-τ SFH, used with
  `NRPTSettings(coordinates="declared")`. The default chain is bitwise unchanged and saved fingerprints stay valid.

## Test ladder

Today's sampler ("linear") against the change ("log"), same seeds, stop at the first failure. Rungs 1–2 are one script,
[small_mocks.py](../scripts/small_mocks.py), which prints the verdict; its pass rule is in its header.

| # | Scene | Reference | Pass | Status |
|---|---|---|---|---|
| 1 | One zone (5 parameters): `small_mocks.py one` | Gradient-free population sampler (agrees with dynesty here) | All four runs match the reference to ±0.1 in probability at 3σ | **Log passes; linear unresolved (too slow). [observed 2026-12-22]** ~7× the effective draws in the same time |
| 2 | 3 × 3 at 0.6″ (29 parameters): `small_mocks.py 3x3` | The same, started on both sides of the metallicity valley's neck (log Z ≈ −0.7): 2–3% lies beyond it | As rung 1, that share included | **[authorized]**, server |
| 3 | Mock galaxy, 18 × 18 | None: two starts × two seeds | Runs agree; the old R-hat rule must be replaced first | **[proposed]** |
| 4 | Mock quasar, then TNG and the corrected AGN host | None: independent starts | As rung 3, within 10 h | later |

- **Both arms pass at 1–2:** likely. In short local 3 × 3 trials the ladder ran without cold failures in either arm. It then
  shows only that log is correct, and rung 3 decides whether it helps.
- **Fails at 1 or 2:** a bug, or a local kernel problem small enough to debug. Fix it there.
- **Passes 1–2, fails 3:** the difficulty comes with size or coupling. If many transitions still fail numerically, the step
  size is the next suspect, otherwise the metric (both below).
- **Passes 3 and still misses the truth:** the posterior is degenerate. That is a science question about priors and bands.

## After the log result [proposed]

1. **Which step rule: current, capped or retry? Unresolved (user, 2026-12-22).** Capped limits the step to what stiff states
   tolerate. Retry repeats a rejected move with the capped step. In the replay retry moved ~1.9× further per leap than
   capped overall, but about half as far in stiff states. No resolved effective samples per hour exist for either.
   - **Test:** all three on the 3 × 3 scene, in the coordinates chosen above, same seeds, production extended until τ
     resolves. `reduced_arms.py` runs only current and capped, so retry has to be added.
   - **Score:** effective samples per hour of the slowest summary (production time and total time), among rules that agree
     with dynesty. Adaptive steps stay dropped: they fail in the stiff states.
2. **Metric: learn the broad gradients too (M3),** if few transitions fail but runs still disagree. The current metric (M1)
   measures how the galaxy-wide values vary from warmup samples, but calculates gradients from the model's local
   sensitivity. M3 also measures broad gradients, as cosine patterns (the continuity prior's own modes).
   - **Check first:** on the saved TNG runs and the log mock-galaxy runs, compare each pattern's variation in the samples
     with M1's, from broad to fine until they agree. The number of patterns comes from this, not a fixed six. A match
     pauses M3 for those scenes only.
   - **Then compare** M1 against M3, both with a better galaxy-wide estimate: pool the band's rungs and shrink towards the
     curvature (now one chain's 256 correlated sweeps). If only galaxy-wide values are slow, test that estimate alone.

**Rung 2 so far. [observed 2026-12-22]** Log: 40 of 48 checks ok, none wrong, the two dust means still too imprecise; ~4× the
effective draws of linear in the same time. Linear: none wrong, mostly unresolved. Next: log to 8,192 sweeps.

**Ladder collapse, fixed in dev. [observed]** Warmup rounds of 2–4 sweeps resized the ladder from one or two swaps per pair; 6 of 8
one-zone runs fell to ≤ 6 temperatures and one lost its link to the prior. Rounds now have at least 32 sweeps (user): no
collapse in 18 trial seeds. To confirm at full length: `small_mocks.py one --arms log-ladder`. Not yet in `spased/inference`.

## Later (not now)

- **Paused:** warmup readiness check, the funnel comparison, quasar warmup rerun, SBC.
- **Explore, then sample (user, 2026-12-22): [proposed]** after the ladder, spend the rest of the run on many chains at
  β = 1 with the same frozen kernel (on TNG only 1 of 98 temperatures samples the posterior). Gives R-hat within one run,
  not missed solutions. First check: chain mixing without swaps, on a saved TNG run (`run_fixed_beta`).
- **Starts (user, 2026-12-22):** the flat starts were a rounding bug in stage 3, now fixed, and stage 3 optimises all
  parameters by default. The emulator look-up is parked ([note](emulator_inverse_init.md)): no better than dynesty on
  either mock. Whether better starts help NRPT is untested.
- **Once the sampler works (user, 2026-12-22; [ideas](ideas.md)): [proposed]** (1) maps of which pixels and bands drive a
  result, from the posterior draws alone; (2) `ContinuityFromImage`, a continuity prior whose width varies over the galaxy
  with the gradients of one image. It is not a true prior and must warn the user. Changes the posterior.
- **One fit per galaxy (user, 2026-12-22):** repeated fits validate the method on mocks, never part of the product.
- **Slice moves:** off since 2026-11-19 to isolate the HMC kernel, untested with it. Test alone against M1 if large-scale
  values stay slow, along directions the metric has learned, not hand-chosen patterns (user, 2026-12-22).
- **Real images:** the AGN host needs corrected native-band offsets before any new run. TNG's β = 1 agreed from two starts,
  with a front at intermediate β. The AGN host's β = 1 depended on the start.
- **To do (user, 2026-11-25):** WCS geometry per band; emulator validation at the prior boundaries; metric grouping of
  adjacent rungs. **Proposed:** per-pixel ESS maps.
- **Parked, with the condition that reopens each:** SMC for scenes, multicanonical / biased moves, computed weights between
  configurations, per-band tempering, variational reference, collective moves. See the
  [snapshot's table](archive/new_plan_snapshot_2026-12-22.md#parked--revisit-only-under-the-stated-condition) and its
  [lessons](archive/new_plan_snapshot_2026-12-22.md#lessons-recorded-2026-11-19--12-17-details-in-history).

## Records

[History](history.md) · [design notes](README.md) · [active scripts](../scripts/cells/README.md) ·
[coordinate check](../scripts/archive/coordinate_proxy/README.md) · earlier plans in [archive/](archive/)
