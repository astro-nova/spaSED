# Sampler work order

Updated **2026-12-23**. One page, one active question. Previous version, on the dust prior:
[snapshot 2026-12-23](new_plan_snapshot_2026-12-23.md); before it: [log coordinates](new_plan_snapshot_2026-12-22b.md),
[all earlier findings](new_plan_snapshot_2026-12-22.md).
Labels: **[observed]** measured · **[hypothesis]** untested · **[proposed]** not authorized · **[authorized]** cleared to run.

## Goal

One automatic global sampler for scene fits, under 10 h per source (~80 × 80) on the 12 GB GPU, that works on both the
AGN host and the TNG galaxy. Rules: [CLAUDE.md](../../CLAUDE.md). Evidence standards: [sampler_gates.md](../../sampler_gates.md).

## The problem

**The sampler is reliable on the mock galaxy; speed on real galaxies is what is missing. [observed]** With the SFH times sampled in
log and warmup rounds of at least 32 sweeps, 18 × 18 runs agree to 0.12 posterior sd. Judging whether runs agree takes 300–400
independent draws of the slowest quantity, and TNG in 10 h would give about 100: only 1 of its 98 temperatures samples the posterior.

**The shared metallicity miss is explained. [observed]** On the server a tighter dust prior (half-Student t, continuity width 0.2) moves
`logzsol` from −1.14 to −0.48 (truth −0.30), but flattens the dust map, and it fails on the dustier mock. At high S/N today's flat prior
recovers the galaxy. These mocks are faint, so the prior is bound to matter: not pursued further (user, 2026-12-22).

## Active question

**Does "explore, then sample", as one run from scratch, give enough independent draws in 10 h?** Run the ladder only until it has found the
solutions and tuned its kernel, then run many chains at β = 1 from its spread-out cold states, kernel frozen, no swaps.

- **For. [observed, Mac]** 3 × 3: right against the reference, ~7× more independent draws per hour of sampling than the ladder. 18 × 18:
  reproduces the server's `logzsol` and dust for two priors.
- **Against. [observed]** Only 1.4× for the rare low-metallicity tail: without swaps, chains rarely cross between solutions, so their
  weights rest on the ladder's starts. Such chains did not converge on the mock quasar (2026-12-17) nor on TNG in November, both before
  log sampling.
- **Rule (user, 2026-12-23):** the final run, and the test that decides, use nothing from another implementation or an earlier run. Borrowed
  kernels or states are for quick tests only. There is always an end-to-end test of the actual pipeline.
- **Next, server overnight:** the mock quasar from scratch, two starts: `python scripts/quasar_overnight.py --check`, then `--hours 9`
  ([script](../../scripts/quasar_overnight.py); its pass rule is in the header). It first times the emulator's gradient computed another way
  ([fast_emulator.py](../../spased/dev/fast_emulator.py): same numbers, 3–4× faster for 16 chains on the Mac) and uses the faster one.

| The two starts' chains | Next |
|---|---|
| Agree, with more independent draws per hour than the ladders | Build it into the dev driver, then the same test on a real image |
| Stay apart | Not enough on its own: see which quantities differ, and whether the ladders agree there |

## Test ladder

Today's sampler ("linear") against the change ("log"), same seeds, stop at the first failure. Rungs 1–2 are one script,
[small_mocks.py](../../scripts/small_mocks.py), which prints the verdict; its pass rule is in its header.

| # | Scene | Reference | Pass | Status |
|---|---|---|---|---|
| 1 | One zone (5 parameters): `small_mocks.py one` | Gradient-free population sampler (agrees with dynesty here) | All four runs match the reference to ±0.1 in probability at 3σ | **Log passes with the old and the new ladder; linear unresolved (too slow). [observed 2026-12-22]** ~7× the effective draws in the same time |
| 2 | 3 × 3 at 0.6″ (29 parameters): `small_mocks.py 3x3` | The same, 102,400 steps (`--reference-steps`) | As rung 1, and the share beyond the metallicity valley's neck (2.9%) | **Log passes: 48 of 48, no shared lean; linear unresolved. [observed 2026-12-22]** |
| 3 | Mock galaxy, 18 × 18: `repeat_runs.py run --arm log` | None: two starts × two seeds | Runs agree: centres within 0.5 sd, widths within 30% ([rule](../../sampler_gates.md)) | **Largest gap 0.12 sd, R-hat ≤ 1.002. [observed 2026-12-22]** Verdict under the new rule: rerun `reproducibility.py` on the server |
| 3b | The same galaxy, 20× the mass (bright): **[proposed]** | None: independent starts | As rung 3 | A Mac run without a ladder recovers it. The faint mocks mostly test the prior |
| 4 | Mock quasar, then TNG and the corrected AGN host | None: independent starts | As rung 3, within 10 h | Quasar: script ready (active question). TNG: its set-up is too far behind the library and needs porting first (user, 2026-12-23) |

**Ladder collapse, fixed in dev.** Warmup rounds of 2–4 sweeps could shrink the ladder until it lost its link to the prior; they
now have at least 32 (user). It held in all 12 log runs (one zone, 3 × 3, 18 × 18) and is now in `spased/inference` too (default 32). Log sampling is not.

**M3 gives no gain at 18 × 18. [observed 2026-12-22]** The slow quantities are `tau` and the mean age, which M1 already covers. It is still
decided on TNG, where there may be more gradients (user). Step rules reopen if failed cold moves return.

## Later (not now)

- **Dust prior, further forms: [proposed]** a free galaxy-wide level with pixels spread around it; dust tied to stellar mass. Low priority:
  matters at low S/N (user).
- **Paused:** warmup readiness check, the funnel comparison, quasar warmup rerun, SBC.
- **Softened log for age: [proposed]** sample ln(tage + 1 Gyr), 1 Gyr being its continuity width. Log age ties `tau` to every pixel; this mixes
  `tau` and the mean age 1.4–4× faster on the faint mock, the same as log on the bright one. Now a test-only patch.
- **Shared parameters once per step: [proposed]** the emulator repeats the lookup in every pixel although shared values are the same
  everywhere. Same fluxes; most to gain on the mock quasar, where only the mass is a map. Not tested ([ideas](../../ideas.md)).
- **Different starts for the cold end (user): [proposed]** each cold temperature gets its own refined draw of the integrated fit, not a
  copy of one start. Affects warmup only. No gain expected at 18 × 18, where every temperature forgot its start; test on the
  AGN host, whose answer depended on it, and TNG. `dynesty_dispersed` makes such draws: keep it until then.
- **Once the sampler works (user, 2026-12-22; [ideas](../../ideas.md)): [proposed]** (1) maps of which pixels and bands drive a result;
  (2) `ContinuityFromImage`, a continuity width that follows one image. On the faint mock only 10–15% of pixel pairs show a gradient:
  try it on a bright one. Not a true prior, must warn the user.
- **One fit per galaxy (user, 2026-12-22):** repeated fits validate the method on mocks, never part of the product.
- **Slice moves:** off since 2026-11-19 to isolate the HMC kernel, untested with it. Test alone against M1 if large-scale
  values stay slow, along directions the metric has learned, not hand-chosen patterns (user, 2026-12-22).
- **Real images:** the AGN host needs corrected native-band offsets before any new run. TNG's β = 1 agreed from two starts,
  with a front at intermediate β. The AGN host's β = 1 depended on the start.
- **To do (user, 2026-11-25):** WCS geometry per band; emulator validation at the prior boundaries; metric grouping of
  adjacent rungs. **Proposed:** per-pixel ESS maps.
- **Parked, with the condition that reopens each:** SMC for scenes, multicanonical / biased moves, computed weights between
  configurations, per-band tempering, variational reference, collective moves. See the
  [snapshot's table](new_plan_snapshot_2026-12-22.md#parked--revisit-only-under-the-stated-condition) and its
  [lessons](new_plan_snapshot_2026-12-22.md#lessons-recorded-2026-11-19--12-17-details-in-history).

## Records

[History](../../history.md) · [design notes](../../README.md) · [active scripts](../../scripts/cells/README.md) ·
[coordinate check](../../scripts/archive/coordinate_proxy/README.md) · earlier plans in [archive/](.)
