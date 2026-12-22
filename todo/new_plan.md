# Sampler work order

Updated **2026-12-22**. One page, one active question. Previous version with all findings:
[snapshot 2026-12-22](archive/new_plan_snapshot_2026-12-22.md); the log-coordinate question:
[snapshot b](archive/new_plan_snapshot_2026-12-22b.md).
Labels: **[observed]** measured · **[hypothesis]** untested · **[proposed]** not authorized · **[authorized]** cleared to run.

## Goal

One automatic global sampler for scene fits, under 10 h per source (~80 × 80) on the 12 GB GPU, that works on both the
AGN host and the TNG galaxy. Rules: [CLAUDE.md](../CLAUDE.md). Evidence standards: [sampler_gates.md](sampler_gates.md).

## The problem

**Independent runs on the mock galaxy (18 × 18, 974 parameters) now agree, but share a miss. [observed]** With the SFH times
sampled in log and warmup rounds of at least 32 sweeps, four runs differ by at most 0.12 posterior sd (linear: up to ~1.9), with
no cold divergences or cap rejections, at 0.64 h each. Two changes at once, so the gain is not attributed to either.

**The shared miss:** `logzsol` −1.14 ± 0.07 (truth −0.30), mass-weighted `dust2` 0.83 (0.36). The linear runs gave the same
`logzsol` (−1.09 to −1.15), so neither the coordinate nor the kernel's health causes it. Truth and draws fit equally well.

**The sampler is right on the small scenes. [observed]** Log matches the reference on one zone and on 3 × 3. That does not prove it
at 18 × 18, where the runs could share an error.

## Active question

**Does the dust prior cause the shared miss? [proposed]** It reopens the 2026-12-18 decision to stop explaining this galaxy: the runs
disagreed then and agree now.

- **Why. [hypothesis]** Pixel-scale dust is barely constrained, so the prior fills it with roughness, and a rough map cannot
  stay near the floor at 0. Its mean rises and metallicity falls to keep the colours.
- **Prior alone. [observed]** ln probability of the true map's mean `dust2` (0.15) relative to 0.8: −227 at continuity width 0.5
  (now), −119 at 0.3, −8 at 0.1. Not shown: that this moves `logzsol`; much of it may come from the faint outskirts.
- **Test. [proposed]** The 18 × 18 fit with the `dust2` width 0.1 and nothing else changed, one run per start, ~1.3 h GPU. The width
  is a diagnosis, checked against the truth, not a setting to adopt.

| `logzsol` | Next |
|---|---|
| Moves towards −0.3, dust drops | The prior is the cause: choose a physical dust prior (Later) |
| Stays near −1.1 | Not dust: fit mocks whose truths are drawn from the prior, which tests the sampler directly |
| In between | Look at the age and mass widths |

## Test ladder

Today's sampler ("linear") against the change ("log"), same seeds, stop at the first failure. Rungs 1–2 are one script,
[small_mocks.py](../scripts/small_mocks.py), which prints the verdict; its pass rule is in its header.

| # | Scene | Reference | Pass | Status |
|---|---|---|---|---|
| 1 | One zone (5 parameters): `small_mocks.py one` | Gradient-free population sampler (agrees with dynesty here) | All four runs match the reference to ±0.1 in probability at 3σ | **Log passes with the old and the new ladder; linear unresolved (too slow). [observed 2026-12-22]** ~7× the effective draws in the same time |
| 2 | 3 × 3 at 0.6″ (29 parameters): `small_mocks.py 3x3` | The same, 102,400 steps (`--reference-steps`) | As rung 1, and the share beyond the metallicity valley's neck (2.9%) | **Log passes: 48 of 48, no shared lean; linear unresolved. [observed 2026-12-22]** |
| 3 | Mock galaxy, 18 × 18: `repeat_runs.py run --arm log` | None: two starts × two seeds | Runs agree; the old R-hat rule must be replaced first | **Runs agree (R-hat ≤ 1.002). [observed 2026-12-22]** Old rule: unresolved, 5 of 16 summaries. The shared miss is the active question |
| 4 | Mock quasar, then TNG and the corrected AGN host | None: independent starts | As rung 3, within 10 h | later |

**Ladder collapse, fixed in dev.** Warmup rounds of 2–4 sweeps could shrink the ladder until it lost its link to the prior; they
now have at least 32 (user). It held in all 12 log runs (one zone, 3 × 3, 18 × 18). **[proposed]** Copy it to `spased/inference`.

**Not needed now:** step rules (current, capped, retry) and the M3 metric were the remedies for failed cold moves and disagreeing
runs, and neither occurs here. They reopen if the quasar or a real image shows either.

## Later (not now)

- **A physical dust prior (user, 2026-12-22): [proposed]** uniform 0–8 is unreasonable; user suggests a Gaussian or Student t at
  0.3 ± 0.3 with long tails. Open: on every pixel (its pull grows with the pixel count) or on the map's mean with a narrower
  continuity width; later, dust tied to stellar mass. Exact prior draws need new code. Both mocks have dust near 0.3, so also
  test a much dustier one.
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
