# Sampler work order

Updated **2026-12-25**. One page, one active question. Earlier versions: [before the quasar night](archive/new_plan_snapshot_2026-12-23b.md),
[dust prior](archive/new_plan_snapshot_2026-12-23.md), [log coordinates](archive/new_plan_snapshot_2026-12-22b.md), [all earlier findings](archive/new_plan_snapshot_2026-12-22.md).
Labels: **[observed]** measured · **[hypothesis]** untested · **[proposed]** not authorized · **[authorized]** cleared to run.

## Goal

One automatic global sampler for scene fits, under 10 h per source (~80 × 80) on the 12 GB GPU, that works on both the
AGN host and the TNG galaxy. Rules: [CLAUDE.md](../CLAUDE.md). Evidence standards: [sampler_gates.md](sampler_gates.md).

## The problem

**The dev sampler works on the mock galaxy; speed on real galaxies is what is missing. [observed]** With the SFH times sampled in log and
warmup rounds of at least 32 sweeps, it matches the references on the small scenes and 18 × 18 runs agree to 0.12 posterior sd. Judging whether
runs agree takes 300–400 independent draws of the slowest quantity; TNG in 10 h would give about 100: only 1 of its 98 temperatures samples the posterior.

**The shared metallicity miss is explained. [observed]** On the server a tighter dust prior (half-Student t, continuity width 0.2) moves
`logzsol` from −1.14 to −0.48 (truth −0.30), but flattens the dust map, and it fails on the dustier mock. At high S/N today's flat prior
recovers the galaxy. These mocks are faint, so the prior is bound to matter: not pursued further (user, 2026-12-22).

## Active question

**Can "explore, then sample" also sample the narrow parts of a posterior?** Run the ladder until it has found the solutions and tuned its
kernel, then run many chains at β = 1 from its cold states, kernel frozen, no swaps.

- **For. [observed]** Mock quasar from scratch, two starts: every quantity agrees within 0.03 sd, 5.6–21× more independent draws per hour
  of sampling than the ladders, about 2.7 h per start.
- **Against, now in doubt.** On the server three samplers agree on 11.4 ± 0.1% of the posterior below 2.2 Gyr **[observed 2026-12-25]**. The "expected 16%"
  was computed on the Mac, whose chains give 16%, from a different noise realisation of the mock: same model, different data **[observed 2026-12-25]**.
  **[proposed]** Compute the expected share for the server's data. Also why the two ladders differ from all three samplers (up to 4.5 errors).
- **A real weakness of log mass, [observed on a small copy with a known answer]:** One direction is far tighter there than the single learned metric allows. A few
  metrics, one picked at random for each move, help; adaptive steps (GIST, AutoStep) do not. The metrics must be relearned from the chains' own
  first sweeps: 3 of 18 fits then miss the narrow part, against 9 of 12 with today's kernel.
- **Rule (user, 2026-12-23):** the final run, and the test that decides, use nothing from another implementation or an earlier run. Borrowed
  kernels or states are for quick tests only. There is always an end-to-end test of the actual pipeline.
- **Next [authorized], server:** the AGN host 800993163492677125 (point source, free map of scattered light, delayed-tau SFH), two ladders:
  log age, and log age with three metrics ([script](../scripts/agn_host_arms.py); `--check` first). Gaussian dust prior; scattered light behind
  `dust2`; shared-parameter emulator. `figures/gains.png` separates what each change added. The 3-bin SFH is `--sfh saved`.

- **New, a cause and a cure, Mac only [observed]:** the tight direction is constant light, curved in log mass. Sampling the summed light of 3 × 3 patches
  gives 15.5 ± 0.5 and 16.2 ± 0.7% below 2.2 Gyr on the full quasar from two starts, with one metric and no ladder ([summary](23_12_play.md)).
  No clear gain on a TNG-sized scene with five maps.
  **[proposed]** The same AGN host ladder with it: [agn_host_light.py](../scripts/agn_host_light.py).

| AGN host | Next |
|---|---|
| Three metrics give more round trips per hour | Repeat from a second start; then three metrics in both phases |
| No difference, both with round trips | Keep one metric; second start |
| No round trips in either | See where the ladder is blocked (`arms.png`) and take that front to the test case |

**Alongside, library fixes:** the errors found by the 2026-12-23 review are fixed. What is left before a release **[proposed]**:
[library_fixes.md](library_fixes.md).

## Test ladder

Today's sampler ("linear") against the change ("log"), same seeds, stop at the first failure. Rungs 1–2 are one script,
[small_mocks.py](../scripts/small_mocks.py), which prints the verdict; its pass rule is in its header.

| # | Scene | Reference | Pass | Status |
|---|---|---|---|---|
| 1 | One zone (5 parameters): `small_mocks.py one` | Gradient-free population sampler (agrees with dynesty here) | All four runs match the reference to ±0.1 in probability at 3σ | **Log passes with the old and the new ladder; linear unresolved (too slow). [observed 2026-12-22]** ~7× the effective draws in the same time |
| 2 | 3 × 3 at 0.6″ (29 parameters): `small_mocks.py 3x3` | The same, 102,400 steps (`--reference-steps`) | As rung 1, and the share beyond the metallicity valley's neck (2.9%) | **Log passes: 48 of 48, no shared lean; linear unresolved. [observed 2026-12-22]** |
| 3 | Mock galaxy, 18 × 18: `repeat_runs.py run --arm log` | None: two starts × two seeds | Runs agree: centres within 0.5 sd, widths within 30% ([rule](sampler_gates.md)) | **Largest gap 0.12 sd, R-hat ≤ 1.002. [observed 2026-12-22]** Verdict under the new rule: rerun `reproducibility.py` on the server |
| 3b | The same galaxy, 20× the mass (bright): **[proposed]** | None: independent starts | As rung 3 | A Mac run without a ladder recovers it. The faint mocks mostly test the prior |
| 4 | Mock quasar, then TNG and the corrected AGN host | None: independent starts | As rung 3, within 10 h | Quasar: two starts agree **[observed 2026-12-23]**, low `tau` in doubt (active question). TNG: its set-up needs porting first, with a separate agent (user, 2026-12-23) |

**Dev against public.** These results are the dev sampler's. Since 2026-12-24 (user) the public one has the same by default: log SFH times, 32-sweep warmup
rounds, 100 reflections, explore then sample, the shared look-up. Three metrics and summed light stay in dev. The public one has not run on the GPU yet.

**M3 gives no gain at 18 × 18. [observed 2026-12-22]** The slow quantities are `tau` and the mean age, which M1 already covers. It is still
decided on TNG, where there may be more gradients (user). Step rules reopen if failed cold moves return.

## Later (not now)

- **Dust prior, further forms: [proposed]** a free galaxy-wide level with pixels spread around it; dust tied to stellar mass. Low priority:
  matters at low S/N (user).
- **Paused:** warmup readiness check, the funnel comparison, quasar warmup rerun, SBC (a release milestone: [proposed]).
- **Softened log for age: [proposed]** sample ln(tage + 1 Gyr), 1 Gyr being its continuity width. Log age ties `tau` to every pixel; this mixes
  `tau` and the mean age 1.4–4× faster on the faint mock, the same as log on the bright one. Now a test-only patch.
- **Shared parameters once per step:** in dev, same numbers. Mac, on top of the faster gradient: ~10× on the mock quasar, no gain on TNG's five maps
  **[observed 2026-12-23]**. GPU: 5× on the quasar, but 1.4× slower than the standard one on
  TNG's five maps, so the pipeline (2026-12-24) uses it only where it saves table reads. GPU check: `bench_fast_emulator.py`, arm "pipeline".
- **Different starts for the cold end (user): [proposed]** each cold temperature gets its own refined draw of the integrated fit, not a
  copy of one start. Affects warmup only. No gain expected at 18 × 18, where every temperature forgot its start; test on the
  AGN host, whose answer depended on it, and TNG. `dynesty_dispersed` makes such draws: keep it until then.
- **Once the sampler works (user, 2026-12-22; [ideas](ideas.md)): [proposed]** (1) maps of which pixels and bands drive a result;
  (2) `ContinuityFromImage`, a continuity width that follows one image. On the faint mock only 10–15% of pixel pairs show a gradient:
  try it on a bright one. Not a true prior, must warn the user.
- **One fit per galaxy (user, 2026-12-22):** repeated fits validate the method on mocks, never part of the product.
- **Slice moves:** off since 2026-11-19 to isolate the HMC kernel, untested with it. Test alone against M1 if large-scale
  values stay slow, along directions the metric has learned, not hand-chosen patterns (user, 2026-12-22).
- **Real images, earlier runs:** TNG's β = 1 agreed from two starts, with a front at intermediate β; the AGN host's depended on the start.
- **Fronts between two states. [observed, test case like the AGN host's]** Log age gives 3.5× more round trips than linear, log age with three metrics 5×;
  so three metrics per temperature in warmup too **[proposed]**, after the active question. Placing temperatures by traffic (Katzgraber et al. 2006)
  gains nothing when learned from one run. Test cases with exact answers, minutes: `tests/misc/metric_spacing/front2.py` (front, funnel).
- **Round trips do not show a missed narrow neck [observed, funnel]:** 100 round trips, neck never visited. A check for this is open.
- **Where a step's time goes (GPU, 2026-12-24) [observed]:** at TNG's size the metric is 72% of a step, the emulator 23%. Leaner kernel and JAX 0.12.2 together: chains at β = 1 48.7 → 10.3 ms with the same moves, ladders 48.7 → 18.6 ms with
  metric patch 3, which mixes like patch 2. **[proposed]** The leaner kernel in the pipeline (`lean_kernel.in_pipeline()` until then) and the new environment (`scripts/make_new_env.sh`). Four age bins **[observed 2026-12-25]**: 39.6 → 8.6 ms with patch 3 and a metric per temperature; the metric was 82%.
- **At β = 1, GPU night run [observed 2026-12-25]:** draws per hour of the slowest quantity, today's HMC → with slides → averaged metric and slides: mock galaxy 1,957 → 8,437 → 26,112, mock quasar 1,674 → 182,579 → 565,043,
  AGN host 145,000–296,000 → 216,000–506,000 → 62,000–226,000. More than enough at β = 1 on these scenes. Still open: finding and weighting separate solutions (the ladder), and TNG.
- **New sampler (dev), Mac [observed]:** every pixel's mass sampled as its flux (`flux_coordinate.py`), a metric averaged over the posterior (`light_metric.py`) and slides. 5–6× fewer gradients per draw than today's HMC at 18 × 18, binned SFH and delayed tau; 1.5–3× at hotter temperatures.
  At TNG's size, where summed light gave nothing, 1.4–2× more movement per gradient with a three-stage integrator, chosen by the pilot. **[proposed]** GPU: `python scripts/light_test.py galaxy --coordinate flux --stages auto`; the AGN host and quasar have draws to spare.
  Next: every temperature of a ladder, which first needs a faster metric build (22 s each at TNG's size on the Mac).
- **Slope check (`slope_check.py`) [observed]:** says within one run that chains do *not* follow the posterior; a pass proves nothing (it misses the quasar's low-`tau` neck). Today's kernel: a hint of a problem with the binned SFH, not confirmed by two new runs.
- **Other ideas of 2026-12-24 [proposed]:** an emulator per pixel to steer the chains (under-samples low `tau` so far); a cruder likelihood for the hot temperatures. Numbers: history.
- **Chains on their own clock: [proposed]** without swaps, chains need not wait for each other: wasted GPU work 60% → 10% (counted, not timed).
- **To do (user, 2026-11-25):** WCS geometry per band; emulator validation at the prior boundaries. **Proposed:** per-pixel ESS maps.
- **Parked, with the condition that reopens each:** SMC for scenes, multicanonical / biased moves, computed weights between
  configurations, per-band tempering, variational reference, collective moves. See the
  [snapshot's table](archive/new_plan_snapshot_2026-12-22.md#parked--revisit-only-under-the-stated-condition) and its
  [lessons](archive/new_plan_snapshot_2026-12-22.md#lessons-recorded-2026-11-19--12-17-details-in-history).

## Records

[History](history.md) · [design notes](README.md) · [active scripts](../scripts/cells/README.md) ·
[coordinate check](../scripts/archive/coordinate_proxy/README.md) · earlier plans in [archive/](archive/)
