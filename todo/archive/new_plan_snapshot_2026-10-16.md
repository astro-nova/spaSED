# Global sampler: work order (snapshot 2026-10-16, superseded by the pipeline pilot plan)

Updated **2026-10-16** (orchestration chosen; cleanup under way). Detailed results and
reasoning are in [history.md](history.md); cells and how to run them in the
[cell index](../scripts/cells/README.md); superseded plan text in
[archive/new_plan_snapshot_2026-10-15b.md](archive/new_plan_snapshot_2026-10-15b.md).
Labels: **[observed]** measured result · **[hypothesis]** untested explanation ·
**[proposed]** test not yet authorized · **[authorized]** cleared to run.

## Goal

One general, adaptive global sampler for scene fits, under 10 h per source, across images,
models, filters and supported priors, with no manual regional fits merged with unknown weights.
Computed configuration weights are acceptable when the configurations are discovered by the
procedure itself (hot ladder states quenched to β = 1, then the automatic rule), not by multistart.
Adoption needs evidence on both the AGN host and the TNG galaxy. No tested sampler meets it yet.

## Essential rules

- Keep the baseline: exact prior draws, emulator, amplitude map, fixed-length HMC with
  per-temperature adapted metrics, collective slices; NRPT as the global framework.
- Preserve the scientific priors and target; resolve unsupported components explicitly.
- One automatic procedure on every image; learned directions allowed (2026-10-14 rule), no
  hand-named modes or per-image code.
- Freeze adapted settings in production; exact density/reverse/Jacobian accounting.
- One GPU job at a time, bounded screens first; ask before anything that could ~double cost.
- Scope every verdict to what was tested; labels, likelihood and trip counts are not weights.
- **Benchmark rule (user, 2026-10-15):** the branches/configurations are benchmarks; methods
  take no inputs computed from them; diagnostics only evaluate methods on them.

## Current findings — AGN host, β = 1

- **[observed] Configurations.** L/M/H are diagnostic labels in two summaries, not a basin
  catalogue. Forced heating/cooling trips (C2) change labels; arrivals in M ("M′") keep a
  persistent difference over 600 sweeps (C2c). The pilot's reference is the exact joint prior,
  so V = ln L and M′'s ~15-nat deficit is a likelihood deficit. Its posterior weight is unknown.
- **[observed] The slow direction s** (K1a, provisional: dust4, core AGN, tage, dust_bump,
  dust1, logzsol) is slow in **every** population, L included. Its MSD grows sublinearly up to
  lag 200 (most per-sweep motion is reversible), and lanes keep individual offsets along s for
  ≥ 500 sweeps (G0b).
- **[observed] No population-specific kernel defect** (G0): equal acceptance, zero divergences,
  equal HMC cost; absolute lag-1 movement along s M′/L 0.87, H/L 0.8.
- **[observed] Two non-quadratic ~100-sweep slow axes at β = 1** (G1′b → G2a″, held out by
  chain): core AGN + logzsol/logmass levels, and logzsol/logmass levels + dust1/dust4/dust_bump.
  - Measured τ 81–113 against the diffusive 4λ/T² = 89–122.
  - Cross-fitted (noise-free) extent λ ≈ 50–100, while the mean local curvature along them is
    the bulk's: κ_e 31–76, 90% lower bounds 16–40 (G2a″, Stein-validated).
  - G2a's pooled draw+gradient metric (rank 68) left them at R 42/51. Large κ_e argues
    against quadratic axes, but rests on eigenaxis and equilibrium assumptions (the A3b
    Stein cross along v3 is 0.01): not proof that no linear metric can help.
  - [observed, G1a v1] The emulator does not supply this: κ_e emulator/exact = 1.00, and
    within-chain sd(Δ ln p) = 0.02 nat at these states.
  - The frozen metric is also ~√1.8 narrow in bulk. That is partly by construction of the
    diagonal estimator, not a demonstrated sampling defect.
- **[observed] L/M/H differ mainly by the galaxy-wide logzsol level** (H +95, L −20, M ≈ 0
  in metric units). That is between-chain structure (variance ~1100–1900 against ~40 within);
  offsets on such axes persist over 600 sweeps, while the within-chain modes decorrelate.
- **[observed] Acceptance 0.92 in production** against 0.8 in warmup: ≤ ~15% cost, not a bias;
  a separate small driver fix (history).
- **[observed] Screened out for this problem:** K1b learned straight-line slices (θ and u),
  C1 translation NCMC, compensated maps A/B, shared-parameter slices, fixed coupling K ≠ 0,
  stand-alone scale move, fixed/affine transport, tempered SMC (details in history).

## Hypotheses and open uncertainties

- **[observed, G1a v2] Not the emulator, and only small kinks:** f = 0.000 on both axes;
  Δ ln L ≤ 0.02 nat by population. The shared metallicity-node kinks are ≤ 0.9% of the
  derivative range. Along a pure galaxy-wide logzsol level the conditional is smooth, with
  sd ≈ 0.04–0.05 dex: the level moves only with coordinated motion of other coordinates.
- **[hypothesis P] Smooth non-quadratic geometry** (curved ridge, prior coupling) or
  **incomplete exploration** biasing κ_e; consistent with K1b's failed straight-line slices.
- **[hypothesis]** s's persistence and the L/M/H offsets are between-configuration structure
  that a metric would not remove.
- **[open]** TNG's limit is the prior path length (Λ ≈ 51, zero tours), not this kernel.
- **[flag, science]** tage sits at its 0.05 Gyr prior floor in every configuration; common g/VIS shortfall.
- **[open, science]** The relative weight of the L/M/H configurations is unknown.
  Mode-based evidences can't settle it (coordinates alone swing the mode heights by
  41–59 nats); it needs a mixing sampler or equilibrated restrained windows (MBAR).

## Active decision

**[observed] Step-4 milestone met (proof of concept; user rule 2026-10-15: POC first, precision later):** SR1
(10.8 GPU h) + SR1c: ln(m_L/m_M) = +11.46 ± 0.46 (late window), consistent across anchors, repetitions and
quarters; provisional w_M ≤ 2.7e-5 within P. Restricted ladders are slow, not blocked (round trips ~40×
below NRPT: the within-basin kernel). **Decision (user, 2026-10-16): the automatic orchestration.** Cleanup
C1–C3 done; pipeline v1 (`run_scene_pipeline`, C4–C6) implemented, untested: [cleanup_review.md](cleanup_review.md).
**Next:** server tests incl. the smoke test → P1 feasibility (AGN host; cost to the user) → the pilot.

## Next tests

### 1. Collective block (CB) [stopped; [design file](collective_block_design.md)]: two residual basins at one b (43 nats).

### 2. Branch-traversal benchmark and general candidates [user decision 2026-10-15]

- **Benchmarks:** AGN chains started in the L-branch and the H-branch (and from L/M′/H states);
  TNG's β 0.01–0.1 origin-memory populations. Pass = chains from either branch reach both,
  and start dependence decays, at matched cost.
- **Evaluation:** fixed-b basin labels; crossings per chain-hour, both ways; start dependence.
- **Closed on this benchmark (history):** γ-ladder; DE1 fixed-residual jumps; the resolution
  ladder (R1). No new ladder dimensions. CB3b context: the L mode leads only via the log-Jacobian
  and AGN prior. R1b invalid; reflective HMC parked.
- **Weights:** [hierarchical_weights_design.md](hierarchical_weights_design.md): kinetic discovery,
  frozen nested regions, a tree of anchors, restricted integration, joint MBAR. MS1 recovered
  L, M (+M′) and H unsupervised; integrated NS can't distinguish them; seeding untested (NS1/NS1b).
- **Milestone steps** (design file, details and pre-stated criteria):
  0. **[done] The isolated H lane:** same basin. Ordinary H lanes' fixed-b modes are 20–40-nat
     dips apart, so the fold's 43-nat barrier is not special.
  1. **[v5 PASS; v6 FAIL by rule (budget-bound unresolved), no bias; stopped] Known-answer test** ([hw1](../scripts/cells/hw1_known_answer_cell.py)):
     settle until |Δ_groups| + 2 SE < δ, then a fresh production window. Pass: coverage ≥ 0.9 at
     each anchor, paired agreement ≥ 0.9, ≤ 10% unresolved.
  2. **[done] Merge-screen stage 1** ([ms2](../scripts/cells/ms2_merge_screen_cell.py)): provisional tree root → H | {L, M}
     (0.015–0.025, gap 4.2: open) → L | M (0.025–0.039, gap 12). L|M anchor: re-cost (0.025's rate was flicker-inclusive).
  3. **[root frozen; node provisional; β = 1 check in SC1] Freeze the regions** ([fr1b](../scripts/cells/fr1b_region_errors_cell.py)): weights of these frozen regions.
  4. **[done as POC: +11.5 ± 0.5, late window, no drift] One sibling ratio** (GPU; cost first): P-restricted anchors, restricted ladders under gate 2'.
     Dominance only via the calibrated bound w_B ≤ 1/(1 + e^{Δ_low}) < 1%.
  5. **Then** the full screen and the other pairs.

## Adoption gates (unchanged)

E1 fixed-temperature relaxation from dispersed starts · E2 cold ESS/h with Monte Carlo error ·
E3 configuration communication with residual summaries · E4 ladder passages, lineage flux and
cost · E5 two independent 10 h runs per image. All at matched wall time on both images; a
screen never waives them. Keep exploration "unresolved" when evidence is inadequate.

## Parked — revisit only under the stated condition

| Item | Revisit when |
|---|---|
| K1b run 3, metric-mapped direction ([history](history.md)) | s stayed slow under the G2a metric (R_lin 8.9); revisit only with a direction that is not a straight line (G2a″: A holds). |
| G1 geometry along s (stiff/soft overlap) | G1a's audit first; line profiles / full G1 if neither the emulator nor target kinks account for the slow axes. |
| G3 state-dependent kernel selection | Only after a G2 gain, with a specified reversible or extended-state construction. |
| Band re-estimation (`reestimate_preconditioners`, old arm 3) | A population-specific signal appears. |
| [FC1–FC4: certified feature coordinates](feature_chart_tests.md) **[FC1a: rejected for the bottleneck drivers at every damping tested (configuration axis, dust1; tage modest +0.34); guaranteed-inverse cost prohibitive]** | Scoped to per-pixel feature charts with these followers on this model. It helps data-informed drivers (0.85–0.99). Revisit only with a changed construction. |
| New collective moves, steered NCMC, optimized paths, mode-aware jumps | G1a leaves smooth non-quadratic geometry as the explanation; each needs a concrete changed mechanism and a bounded screen. |
| TNG slow directions at β 0.01–0.1; TNG ladder vs cold ensemble | AGN local-kernel question settled; a negative quench diagnostic never authorizes cold-only production. |
| V2a structured reference → V2b bridge | Secondary CPU line; V2b only if V2a removes most dependence excess on both images. |
| Reflective HMC / bound handling (R1b invalid) | A converged physical-density basin test, or a local-kernel need. |
| Scientific prior changes | Separate from sampler tests; nothing establishes prior-volume dominance. |

## Records

- [History](history.md): every result, number, correction and failed attempt.
- [Cell index](../scripts/cells/README.md): cells, inputs, outputs, run status.
- Archived plans: [2026-10-15b](archive/new_plan_snapshot_2026-10-15b.md) (G0/G2/K1 designs,
  status table), [2026-10-15](archive/new_plan_snapshot_2026-10-15.md) (older phases),
  [maps/exactness log](archive/new_plan_log_2026-10-07.md); background:
  [NRST design](n3_nrst_design.md), [variational reference](v0_variational_reference.md),
  [ideas](ideas.md).
