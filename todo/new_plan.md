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

**Does the dust prior cause the shared miss?** It reopens the 2026-12-18 decision to stop explaining this galaxy: the runs
disagreed then and agree now.

- **Why. [hypothesis]** Pixel-scale dust is barely constrained, so the prior fills it with roughness, and a rough map cannot
  stay near the floor at 0. Its mean rises and metallicity falls to keep the colours.
- **Prior alone. [observed]** ln probability of the true map's mean `dust2` (0.15) relative to 0.8: −227 at continuity width 0.5
  (now), −119 at 0.3, −8 at 0.1. Not shown: that this moves `logzsol`; much of it may come from the faint outskirts.
- **Built (2026-12-22):** `ClippedNormal` and the new `ClippedStudentT` (left and right cut-offs) now have exact prior draws, with or
  without continuity, so NRPT can use them. A half-Gaussian is the mean placed at the left cut-off.
- **Test. [authorized]** The 18 × 18 log runs with a half-Student t on `dust2` (centred on and cut at 0, scale 0.3, df 2; continuity
  width 0.2), nothing else changed: `repeat_runs.py run --arm log-half-t --sweeps 8192 --which 0 1`, one run per start, ~1.3 h. Then
  `reproducibility.py --arm log-half-t --against log --sweeps 8192` (figure). The log runs are not repeated.
- **Watch. [observed]** On every pixel such a prior fixes the map's mean almost completely before any data (0.16 ± 0.01; true
  map 0.15), so recovering this galaxy's mean is no evidence. Judge by `logzsol`, the mass-weighted dust and the dusty clump, and by a dustier mock.

| `logzsol` | Next |
|---|---|
| Moves towards −0.3, dust drops | The prior is the cause: settle its form on a dustier mock |
| Stays near −1.1 | Not dust: fit mocks whose truths are drawn from the prior, which tests the sampler directly |
| In between | Look at the age and mass priors |

**[Dustier mock](../tests/mock_galaxy_dusty/description.md), ready, not fitted:** four times the dust (mass-weighted 1.46) and 3.2 times the
mass, so that the S/N is near the original's and uniform dust does not fit. Use it if the half-Student t moves `logzsol`.

## Test ladder

Today's sampler ("linear") against the change ("log"), same seeds, stop at the first failure. Rungs 1–2 are one script,
[small_mocks.py](../scripts/small_mocks.py), which prints the verdict; its pass rule is in its header.

| # | Scene | Reference | Pass | Status |
|---|---|---|---|---|
| 1 | One zone (5 parameters): `small_mocks.py one` | Gradient-free population sampler (agrees with dynesty here) | All four runs match the reference to ±0.1 in probability at 3σ | **Log passes with the old and the new ladder; linear unresolved (too slow). [observed 2026-12-22]** ~7× the effective draws in the same time |
| 2 | 3 × 3 at 0.6″ (29 parameters): `small_mocks.py 3x3` | The same, 102,400 steps (`--reference-steps`) | As rung 1, and the share beyond the metallicity valley's neck (2.9%) | **Log passes: 48 of 48, no shared lean; linear unresolved. [observed 2026-12-22]** |
| 3 | Mock galaxy, 18 × 18: `repeat_runs.py run --arm log` | None: two starts × two seeds | Runs agree: centres within 0.5 sd, widths within 30% ([rule](sampler_gates.md)) | **Largest gap 0.12 sd, R-hat ≤ 1.002. [observed 2026-12-22]** New verdict: rerun `reproducibility.py` on the server. The shared miss is the active question |
| 4 | Mock quasar, then TNG and the corrected AGN host | None: independent starts | As rung 3, within 10 h | later |

**Ladder collapse, fixed in dev.** Warmup rounds of 2–4 sweeps could shrink the ladder until it lost its link to the prior; they
now have at least 32 (user). It held in all 12 log runs (one zone, 3 × 3, 18 × 18) and is now in `spased/inference` too (default 32). Log sampling is not.

**No failure left to fix at 18 × 18:** step rules reopen if failed cold moves return. M3 is decided on TNG, not on this mock: a
larger galaxy may have more gradients (user). Test it if broad patterns decorrelate too slowly for 10 h.

## Later (not now)

- **Dust prior, further forms: [proposed]** a galaxy-wide level that is itself free, with pixels spread around it, so that the
  prior's pull does not grow with the pixel count; dust tied to stellar mass, so that it fades where the stars do.
- **Paused:** warmup readiness check, the funnel comparison, quasar warmup rerun, SBC.
- **Explore, then sample (user, 2026-12-22): [proposed]** after the ladder, spend the rest of the run on many chains at
  β = 1 with the same frozen kernel (on TNG only 1 of 98 temperatures samples the posterior). Gives R-hat within one run,
  not missed solutions. First check: chain mixing without swaps, on a saved TNG run (`run_fixed_beta`).
- **Different starts for the cold end (user): [proposed]** each cold temperature gets its own refined draw of the integrated fit, not a
  copy of one start. Affects warmup only. No gain expected at 18 × 18, where every temperature forgot its start; test on the
  AGN host, whose answer depended on it, and TNG. `dynesty_dispersed` makes such draws: keep it until then.
- **Automatic ruler (user; [ideas](ideas.md)): [proposed]** stretch each parameter's axis so that equal steps change the colours equally,
  instead of declaring "log" by hand. Test locally before log sampling enters the pipeline; drop it if not clearly better than log.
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
