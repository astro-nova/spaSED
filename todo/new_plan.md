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

## Active question

**Does sampling the SFH times in log (ln tage, ln τ) make independent mock-galaxy runs agree?** Accepted tentatively, for
this test only (user, 2026-12-22).

- **Why.** Light depends on fractional age, so the same step in Gyr is tiny for old stars and large for young ones. Dust
  stays linear: `dust2` is an optical depth, so it is already the log of the flux.
- **What changes.** Sampling coordinates only, through the exact Jacobian. Priors and continuity stay in Gyr.
- **How.** `Parameter(coordinate="log")` on the delayed-τ SFH, used with `NRPTSettings(coordinates="declared")`, in
  `spased/dev`. Not in `spased/inference`.

**Running since 2026-12-22, about 14:30.** Read these first:

| Run | Where | When it is done |
|---|---|---|
| 3 × 3, new ladder, 16,384 sweeps | user's Mac | `python scripts/small_mocks.py 3x3 --report` |
| 18 × 18, log and new ladder, 8,192 sweeps, the old starts and seeds | server (command given; start not confirmed) | in `tests/mock_galaxy`: `python reproducibility.py --arm log --sweeps 8192` |

## Test ladder

Today's sampler ("linear") against the change ("log"), same seeds, stop at the first failure. Rungs 1–2 are one script,
[small_mocks.py](../scripts/small_mocks.py), which prints the verdict; its pass rule is in its header.

| # | Scene | Reference | Pass | Status |
|---|---|---|---|---|
| 1 | One zone (5 parameters): `small_mocks.py one` | Gradient-free population sampler (agrees with dynesty here) | All four runs match the reference to ±0.1 in probability at 3σ | **Log passes with the old and the new ladder; linear unresolved (too slow). [observed 2026-12-22]** ~7× the effective draws in the same time |
| 2 | 3 × 3 at 0.6″ (29 parameters): `small_mocks.py 3x3` | The same, started on both sides of the metallicity valley's neck (log Z ≈ −0.7): 2–3% lies beyond it | As rung 1, that share included | **Log unresolved: 40 of 48 ok, none wrong, two dust means too imprecise; ~4× linear's effective draws in the same time. [observed]** Longer run going |
| 3 | Mock galaxy, 18 × 18: `repeat_runs.py run --arm log` | None: two starts × two seeds | Runs agree; the old R-hat rule must be replaced first | **[authorized]**, ahead of rung 2 because the GPU was idle. Void if rung 2 shows a bias |
| 4 | Mock quasar, then TNG and the corrected AGN host | None: independent starts | As rung 3, within 10 h | later |

**Check first: a possible shared bias at rung 2.** All four 3 × 3 log runs lean the same way (mean `logmass` 0.52–0.56 below
the reference's median, `tage` centre − rest 0.46–0.47; 0.50 is right). The rule judges runs one by one and cannot see it.
**[proposed]** an "all four together" line in the report. If the new runs lean too, find the cause before trusting rung 3.

**Ladder collapse, fixed in dev.** Warmup rounds of 2–4 sweeps could shrink the ladder until it lost its link to the prior.
Rounds now have at least 32 sweeps (user). Confirmed on one zone (weakest swap link 0.47–0.50 in all four runs); check it
in the runs above, then copy it to `spased/inference`.

## What rung 3 decides [proposed]

| Result at 18 × 18 | Next |
|---|---|
| Few failed cold moves (linear: 11–15% divergences, 8–61% at the reflection cap), runs agree | Rung 4. Step sizes are not needed |
| Many failed moves | Step rule: current, capped or retry, on the 3 × 3 scene by effective samples per hour. Capped and retry refuse log coordinates today, so that comes first |
| Few failed moves, runs disagree or are very slow | Metric: M3, which also learns broad gradients. First compare each pattern's variation in the samples with M1's, and test a better galaxy-wide estimate alone |
| Runs agree and miss the truth | The posterior is degenerate: a science question about priors and bands |

**Watch:** log seed 3 diverged more than the others on both small scenes (8.3% and 4.9%), and again with the
new ladder (8.7%, one zone). In the first run its pilot had chosen larger steps. If 18 × 18 shows it too, make the pilot's choice more reliable before adding a step rule.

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
