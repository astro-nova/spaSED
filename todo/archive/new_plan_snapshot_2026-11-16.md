# Global sampler: current work order

Updated **2026-11-16** (SB: fixed P = 40 through the β 0.015–0.025 transition passed both pre-stated readings;
independent repeat proposed). Detailed results and reasoning are in [history.md](history.md); the pipeline spec and
cleanup record in [cleanup_review.md](cleanup_review.md) and [pipeline_rework.md](pipeline_rework.md); the weight
method in [hierarchical_weights_design.md](hierarchical_weights_design.md); cells and how to run them in the
[cell index](../scripts/cells/README.md); the previous plan (AGN geometry findings, G/K/CB workstreams, milestone
steps 0–5) in [archive/new_plan_snapshot_2026-10-16.md](archive/new_plan_snapshot_2026-10-16.md).
Labels: **[observed]** measured result · **[reported]** user report, output not yet recorded ·
**[hypothesis]** untested explanation · **[proposed]** test not yet authorized · **[authorized]** cleared to run.

## Goal

One general, adaptive global sampler for scene fits, under 10 h per source, across images,
models, filters and supported priors, with no manual regional fits merged with unknown weights.
Computed configuration weights are acceptable when the configurations are discovered by the
procedure itself, not by multistart. Adoption needs evidence on both the AGN host and the TNG
galaxy. No tested sampler meets it yet.

## Essential rules

- Keep the baseline: exact prior draws, emulator, amplitude map, fixed-length HMC with
  per-temperature adapted metrics, collective slices; NRPT as the global framework. One explicit
  production configuration (`PRODUCTION_SETTINGS`); experiments live in `spased.dev`.
- Preserve the scientific priors and target; resolve unsupported components explicitly.
- One automatic procedure on every image; learned directions allowed (2026-10-14 rule), no
  hand-named modes or per-image code.
- Freeze adapted settings in production; exact density/reverse/Jacobian accounting.
- One GPU job at a time, bounded screens first; ask before anything that could ~double cost.
- Scope every verdict to what was tested; labels, likelihood and trip counts are not weights.
- **Benchmark rule (user, 2026-10-15):** the configurations (L/M/H, TNG's origin populations)
  are benchmarks; methods take no inputs computed from them; diagnostics only evaluate on them.
- Proof of concept first (user, 2026-10-15): a working pipeline, then precision and cost.

## Where things stand

- **[observed] The weight method works on the scene (SR1 + SR1c, 10.8 GPU h):** ln(m_L/m_M)
  = +11.46 ± 0.46 (late window; anchors, repetitions and quarters consistent); provisional
  w_M ≤ 2.7e-5 within {L, M}. H unweighted. L held 5.7% of L + M at the hot anchor and ~99.999%
  at β = 1: weights change strongly with temperature, so occupancies are never weights.
- **[observed] Integrated light cannot tell the AGN configurations apart** (NS1b); lifting
  integrated draws as seeds is untested.
- **[observed] The cold end mixes slowly within regions:** two ~100-sweep non-quadratic slow
  axes at β = 1; restricted ladders slow but not blocked (round trips ~40× below NRPT). The
  within-region kernel is the precision lever, parked until the pipeline runs.
- **[observed] Old pipeline (`run_scene_pipeline`, P2, 2026-10-18/21, ~8.3 GPU h, stopped):** heating connected the
  three β = 1 candidates, but the single-region shortcut skipped its gates, and the segment ladders A/B disagreed by
  130 / 335 nats with frozen replicas (hot states started at cold slots). Fixes: summaries-only labels, heating,
  confirmation lanes, class-stratified folds, colder-or-equal starts, futility stop (history).
- **Library and six-stage pipeline:** cleanup C1–C3 done 2026-10-16 (production/dev split, one production
  configuration with a manifest, hooks in `spased.dev.jax_pt_dev`, 1D code archived). The six stage calls of
  `spased.fitting` replaced `run_scene_pipeline` on 2026-10-22. **[reported 2026-11-16]** The rework has run on the
  server with the code before `704fd08` (outcome not yet recorded). `704fd08` fixes: final dynesty live points
  missing from the saved run, fingerprints missing prior changes (reused ids), restricted runs (incl. segment
  A/B) sharing random streams, an exploration revision moving the engine's stored warmup. Its tests have run on the
  server; no pipeline run with it yet.

## Hypotheses and open uncertainties

- **[hypothesis]** Insufficient relaxation through the β 0.015–0.025 transition explains the waste-free deficit:
  supported by SB (one population, a screen), not established.
- **[open]** A deficit before the window: log Z at β 0.012 is −32.93 (SB base, P = 20) / −33.10 (SC) vs S1
  −32.29 / −32.47, 0.4–0.8 nat (the gap opened from β 0.006 in [7b]). Whether a longer P earlier closes it is untested.
- **[open]** Cost: P = 40 took 2.44 h for β 0.012–0.03 alone; no projection to β = 1 within 10 h yet.
- **[open]** Whether the pipeline's discovery finds L/M/H by itself (evaluated afterwards
  against the benchmark labels, never as input), and H's weight relative to {L, M}.
- **[open]** TNG's limit is the prior path length (Λ ≈ 51, zero tours), not the local kernel;
  the pipeline may report one region there.
- **[flag, science]** tage sits at its 0.05 Gyr floor in every AGN configuration; common g/VIS
  shortfall.

## Active decision

**Active (2026-11-16): the SMC line; SB passed, its independent repeat is next.** Background (history): S1 A / B to
β = 1 passed as a proof of concept (log Z 2685.33 / 2685.76; region 2's β = 1 weight unresolved). W1 (128 × 20,
multinomial) lost low dust1 at the front. SC (256 × 20 systematic, to β 0.06) kept it, but its population fell behind
over β 0.015–0.025 (window increment 8.67 vs ladder TI 12.75 ± 0.26; S1 A / B 11.68 / 12.29), with offsets in dust4 /
tage / log_hbeta_to_l5500 / logzsol[mid].

**[observed 2026-11-16, SMCW [9]–[10], 4.74 GPU h wall, cap 6.0 h] SB: M = 256 systematic, P = 20 to β 0.012
(2.30 h), then a P = 40 branch to 0.03 (2.44 h).** Both pre-stated readings improve (threshold 0.6 × SC):
- window discrepancy d vs the ladder 4.08 → **1.26** (≤ 2.45); window increment 11.49, within S1's range;
- offsets O 0.75 → **0.20** (≤ 0.45); grid 0.17 / 0.13 / 0.36 / 0.23 / 0.13 (SC 0.19 / 0.53 / 1.60 / 1.14 / 0.28);
  mean V vs the ladder within 0.37 sd (SC down to −2.46); 8 window stages (SC 9); 10 roots at β 0.03.
- Pre-stated reading: evidence that longer chains help (consistent with insufficient relaxation).
- **Scope:** one population against historical SC (run-to-run variability unmeasured: the two P = 20 populations
  differ by 0.17 nat at β 0.012); a larger P also changes N and the adaptive temperatures; ladder and S1 are
  references with unresolved biases (S1 A 1.07 nat below the ladder in the window). Not shown: reproducibility,
  P = 40 being enough outside the window, cost to β = 1, coverage of the low-dust1 population.

Engine rules from P2 to check in the six-stage engine: frozen-split anchor rungs, frozen-lane detection by movement,
unsettled-lane status, nearby quench sources, ladder cross-checks of restricted runs (A/B agreement can pass by
cancellation), budget-driven stopping (colder-or-equal starts and the futility stop are in `engine.py` with tests);
never an unweighted region (escalate to a weight or a credible negligible-mass bound).

## Next tests

### 1. SB-R: independent bounded repeat [deferred 2026-11-16 (user): AGN model concerns first: PSF misalignment, delayed-τ SFH]
- Fresh seed, SB's design unchanged (M = 256 systematic, P = 20 to β 0.012, branch, P = 40 to 0.03), cap 6.0 h.
  Needs a cell block [11] (seed + new file names; reuses [9]–[10]); not written.
- Reading, same thresholds against SC: both improve again -> P = 40 through the transition reproduces; go to 2.
  Either fails -> SB not reproducible: inconclusive (P = 80 / a paired P = 20 continuation are the options).
- Report alongside: the spread of log Z at β 0.012 and 0.03 between SB and SB-R (first run-to-run estimate).

### 2. Schedule and cost to β = 1 [proposed; CPU projection first, after 1]
- Project P = 40 (and P = 40 from β 0.006) to β = 1 from SB's per-stage seconds; a full SMC run is a separate go,
  then compared with S1 on the AGN host.

### 3. The TNG galaxy with the chosen SMC configuration [after an AGN full-run comparison; both images before adoption]

Tempered transitions stay [proposed] only if crossings, not relaxation, turn out to limit (toy first).

## Adoption gates (unchanged)

E1 fixed-temperature relaxation from dispersed starts · E2 cold ESS/h with Monte Carlo error ·
E3 configuration communication with residual summaries · E4 ladder passages, lineage flux and
cost · E5 two independent 10 h runs per image. All at matched wall time on both images; a
screen never waives them. Keep exploration "unresolved" when evidence is inadequate.

## Parked — revisit only under the stated condition

| Item | Revisit when |
|---|---|
| Six-stage pipeline run with `704fd08` (P3 / `nbs/09`) | The user's go; record the earlier run's outcome first. |
| `run_pipeline_stage(..., rerun=True)` (re-run CPU stages with changed rules) | User asks (deferred 2026-10-16). |
| Joint MBAR over all ensembles | Edge-wise BAR proves insufficient in the pilot. |
| GMRF perturbation of lifted fields; re-exploration loop for unresolved nodes | The pilot shows seeds too uniform or nodes unresolved for lack of discovery. |
| Within-region kernel work (K1b run 3, G1, G3, collective moves, NCMC, feature charts) | The pilot's settling/production cost is dominated by within-region τ; each needs a changed mechanism and a bounded screen. |
| TNG slow directions at β 0.01–0.1 | After the AGN pilot; a negative quench diagnostic never authorizes cold-only production. |
| V2a structured reference → V2b bridge | Secondary CPU line; V2b only if V2a removes most dependence excess on both images. |
| Reflective HMC / bound handling (R1b invalid) | A converged physical-density basin test, or a local-kernel need. |
| [C2] tilt; SC's logmass[core] low tail at 0.06 (evaluation only) | A new SMC failure points at them. |
| Scientific prior changes | Separate from sampler tests; nothing establishes prior-volume dominance. |

## Records

- [History](history.md): every result, number, correction and failed attempt.
- [Cleanup review and pipeline spec](cleanup_review.md); [pipeline rework](pipeline_rework.md);
  [weight method](hierarchical_weights_design.md); [QSOGen AGN model (proposed)](qsogen_integration.md).
- [Cell index](../scripts/cells/README.md): cells, inputs, outputs, run status.
- Archived plans: [2026-10-16](archive/new_plan_snapshot_2026-10-16.md) (AGN geometry findings,
  milestone steps), [2026-10-15b](archive/new_plan_snapshot_2026-10-15b.md),
  [2026-10-15](archive/new_plan_snapshot_2026-10-15.md),
  [maps/exactness log](archive/new_plan_log_2026-10-07.md); background:
  [NRST design](n3_nrst_design.md), [variational reference](v0_variational_reference.md),
  [ideas](ideas.md).
