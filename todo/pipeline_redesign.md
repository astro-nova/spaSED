# Pipeline redesign: Prepare → Initialise → Warmup → Fit → Analyse

17 December 2026 · **Implemented 2026-12-17 (agent); syntax- and lint-checked, numpy parts tested locally; every
JAX test still to run on the server** · Source: [17_12_review.md](17_12_review.md) §2–8 (§1, the mock quasar, is
in [12_17_plan.md](12_17_plan.md)). The scientific queue stays in [new_plan.md](new_plan.md); this file covers only
the library and workflow. Earlier pipeline specs: [pipeline_rework.md](pipeline_rework.md) (six stages, now frozen),
[cleanup_review.md](cleanup_review.md).

## Decisions (user, 2026-12-17)

| # | Decision |
|---|---|
| D1 | Physical-coordinate NRPT is the main sampler; `fit` works with any sampler (a backend interface). CLAUDE.md updated (the "SMC-only" line replaced). |
| D2 | The old stages 4–6 (engine, msm, hierarchy, production, jax_pt) are frozen in `spased/dev/regional/` with frozen copies of the old stages / results / config. |
| D3 | Do everything now (the user is not working on the mock at the moment). **Amended:** the dev modules stay in `spased/dev` unchanged (old tests, cells, the 12_17 experiment) and are **copied** into `spased/inference` for the workflow. |
| D4 | Add `spased/inference/` (no `analysis/` package for now); restructure `spased/plotting` (no "reports" module). |
| D5 | Reports give numbers plus "unresolved" only (no quality labels). |
| — | **Warmup stays its own stage** (user): `warmup(initial)` adapts and freezes; `fit(adapted)` runs production. |

## What was built (2026-12-17)

**Workflow** (`spased.fitting`): `prepare_model` → `fit_integrated` → `initialize_model` → `warmup` → `fit`.
- Configuration in three layers: `ScienceConfig`, `InferenceConfig` (`spased/config/inference.default.yaml`, every
  value with its source; "unconfirmed" marks the NRPT values the user has not confirmed), `ExecutionConfig` (never
  fingerprinted). `FitConfig.from_legacy` converts saved `PipelineConfig`s; the emulator / integrated /
  initialization sections are value-identical, so **saved stage 1–3 results keep their fingerprints and are reused**.
- Stage 1 preflight: the sampler's reference (exact prior draws) checked before any GPU time; `model_summary()` (what
  is fitted, representation, free values) at the top of the report.
- Stage 3: `refine="amplitudes" | "joint" | False` (joint = also the free shared parameters; `fit_amplitudes(shared=)`);
  every start kept (`starts`, `best_start`, `start(which)`), no PT ordering assumption.
- Stage 4 `warmup(initial, start=, run=)`: per-run directory `runs/<run>/`; NRPT to the freeze (`stop_at_freeze`);
  `frozen.pkl` kept; report: rounds table, traces of the named quantities at β = 1 through every round (round
  boundaries marked), the ladder, the β = 1 state at the freeze (maps, images, SED), measured cost per sweep.
- Stage 5 `fit(adapted, n_production=, rerun=)`: production; a larger length continues the same chain; `rerun`
  restores the freeze (earlier production to `revisions/`). Method settings must equal the warmup's.
  `FitResult`: `samples()` (a `SampleSet` from the run's records), `quantity_table()` (median, 16–84%, ESS, tau in
  sweeps, resolved / UNRESOLVED with the reason, where the values come from), `export()`, `plot_traces()`, report
  (status line + table first, then corner, maps, images, SED, traces, sampler diagnostics, emulator check).
  `compare_runs(fits)` never pools.
- Resolution rule (`spased.inference.autocorr.RESOLUTION_RULE`): resolved iff the three tau estimates are finite and
  2 tau_max < floor(sqrt(P)) (the windowed estimators' window); Geyer's unwindowed sequence is included in tau_max so
  a correlation longer than the window is caught. Found while testing: the windowed estimators alone saturate near
  window / 2 (AR(0.999), 4000 steps: true tau 1000, TH / BM ~30), so a rule on them alone called it resolved.
  A condition of the estimators, not a statistical threshold; **for the user to confirm**.

**Inference** (`spased.inference`, copies of the dev modules, numerics unchanged):
- `target.py`: `Target` (dict with documented keys), `make_target`, `scene_target(model, obs, reference_theta,
  tempered_continuity=, quantities=)` with no `slice` dependency (models without spatial parameters work) and the
  dev target's fingerprint parts (dev runs' identities match).
- `nrpt.py`: the dev driver's chain (VERSION 2026-11-25a); records in `<run>.records.h5` (`records.py`: streams +
  blobs, truncated to the checkpoint's counts on resume; fsync before the atomic rename); `stop_at_freeze`; named
  quantities per rung and sweep (`Q`); `resident`, `checkpoint_every`, `record_warmup`, `keep_every`,
  `snapshot_every` may change on resume; fixed-β identity by content (parent `run_digest`, target parts, sha of the
  starts, seed, kernel digest; version checked); dev checkpoints readable (`load_checkpoint`), not continued.
- `backends.py` (`SamplerBackend`, `NRPTBackend`, `register_backend`), `samples.py` (`SampleSet`), `ladder.py`,
  `tuning.py` (`PilotRule`), `autocorr.py` (`assess_trace`), `errors.py` (`SamplerStop`).

**Frozen** (`spased.dev.regional`): jax_pt, engine, msm, hierarchy, production + frozen stages / results / config /
`sampling.default.yaml`; its `load_result` maps old module paths. Tests moved: `tests/dev/test_regional_pipeline.py`,
`tests/dev/test_replica_exchange.py`; the toy scene is `tests/toy_scene.py`.

**Plotting**: `observations` (`plot_observations`, `plot_psfs`), `images` (`plot_maps`, `plot_model_images`), `sed`,
`samples` (`plot_corner`, `plot_traces`, `plot_pairs`, `plot_stability`), `diagnostics` (`plot_emulator_histograms`,
`plot_ladder`, `plot_rounds`), `tables` (`parameter_table`, `model_summary`), `_common`; `reports.py` and the
Prospector-era `pretty` dict removed.

**Mock benchmark** (Phase 0): `description.md`'s numbers generated from the generator (`--describe`), stale comments
fixed, `load_observations(bands=)` refuses missing bands, `data/MANIFEST.json` + `--verify` (sha256 of filters and
PSFs; build commands of the QSOGen and FSPS tables), `tests/mock_quasar/test_description.py`.

**Docs**: README, EXAMPLES.md, CLAUDE.md, docs/guide/fitting (index, nrpt, saving), api (fitting, index, analysis),
results pages; `scripts/cells/workflow_cell.py` (new), p3 cell pointed at the frozen stages; example notebook
`nbs/09 Pipeline example.ipynb` (the mock quasar; `*.ipynb` is git-ignored: `git add -f` to track it).

## Server tests to run

```
python -m pytest tests/inference tests/test_pipeline.py tests/mock_quasar/test_description.py -x
python -m pytest tests/dev/test_nrpt_physical.py tests/dev/test_physical_kernel.py tests/dev/test_scalable_metric.py \
    tests/dev/test_regional_pipeline.py tests/dev/test_replica_exchange.py tests/dev/test_smc2.py -x
python -m pytest tests/                                   # then everything
```

## Open (not done; each needs a decision or the GPU)

- **Warmup readiness assessment** (review §1B): sampler science, in [12_17_plan.md](12_17_plan.md) §2; the warmup
  report shows the traces it would read, without a verdict.
- **Phase 7 GPU screens** (each needs a go-ahead): batch partitioning (the padded last batch and rung 0's padded V
  call; with `fill` the batch composition changes the chain, so measure ESS per hour); the shared-spectrum exact
  forward path (check first which path the mock's fits use; it changes a forward-model code path).
- **Benchmark ladder** (review §6): the analytic Gaussian field and the transition target exist (CPU); the shared-
  population galaxy, mock quasar, TNG and AGN host runs are GPU runs; calibration across objects is future work.
- **Presets** (review §7): not added (a preset fixes science choices: the user's call).
- The Euclid PSF stamps' origin is not recorded; tracking them in git (40 KB) is the user's call.
- Confirm the "unconfirmed" values in `inference.default.yaml` and the resolution rule above.

---

# The proposal as written before implementation

## What exists (mapped 2026-12-17, code reading only)

- **Stages 1–3 do not depend on the sampler**, except stage 3's ordering of starts "highest last
  (coldest replicas)" ([stages.py:839](../spased/fitting/stages.py#L839)).
- **Stages 4–6 are the old engine.** Each builds `engine.Engine` → `run_production_ladder` →
  `jax_pt.run_replica_exchange`. Stage 5 and stage 6 have their own key-diff reuse logic.
- **`Result` is a good base.** It has status vs `checks` vs `assessment`, and its plots run from
  `_states()` returning (thetas, weights, kind, label). `FitResult` samples are references into the
  HDF5 sweep store (`read_refs`), not arrays. `STAGE_FILES` and "N/6" are hard-coded.
- **Quantities** are NumPy host functions: mass formed, mass-weighted means, SFR_100, mw_age and
  log luminosity sums. They cannot be evaluated on device during a sweep. Derived (parametric) fields
  are generated in a Python loop.
- **Config.** `SamplingConfig._validate_consistency` requires PT keys. Execution settings
  (`batch_size`, `checkpoint_every`, `flush_every`, `min_free_gb`) sit in sections that are
  fingerprinted, so changing the I/O cadence starts a new revision.
- **`SampleStore`** stores "N temperature slots per sweep" (theta, V, summaries, identity,
  acceptance), which NRPT fits directly.
- **The NRPT driver** ([nrpt_physical.py](../spased/dev/nrpt_physical.py)):
  - It is a single function, `run_nrpt(target, settings, init_theta, ...)`, with resume and extension.
  - Its state `st` is a dict with per-sweep lists in `st["prod"]`. Cold states are kept every
    `keep_every` sweeps.
  - It imports private helpers from `smc_mutation` (`_space`, `pretune_update`, `pilot_step_limit`,
    `limit_step_distribution`, `_summaries`, `_collective_matrix`, τ estimators) and from `jax_pt`
    (`_first_ladder`, `_respace_ladder`, `_nearest_slots`).
- **The target is a dict** from `smc_mutation.make_target`. The physical box and log q come from
  `target["slice"]`, which `_space` requires. As a result, a model with no spatial parameters cannot
  run NRPT, and every target build also builds slice tables that NRPT never uses.
- **Checkpoint.** The whole `st` is pickled (atomic rename) and grows with the run. The fixed-β
  signature is `(rungs, seed, sum(theta0))` with no parent-run or target fingerprint, and its
  `version` is stored but never checked ([nrpt_physical.py:1525](../spased/dev/nrpt_physical.py#L1525)).
- **How a run starts today.** `scene_target_cell.py` and `nrpt_physical_cell.py` assemble the run
  by hand: `theta_ref = initial.starts[-1]`, `model.set_parameters`, `scene_target(...)` and
  `run_nrpt`. `nrpt_result_plots_cell.py` wraps cold states in a 10-line `Result` subclass.
- **Batching.** The last batch is padded by repeating its last (largest-L) rung, so the cap is not
  inflated. Padded chains still cost compute, and rung 0's V is evaluated through a full padded
  batch. This corrects the review's §5B, which assumed the padding inflates the cap.
- **Mock benchmark.** `description.md` disagrees with `generate_mock.py` on all six values in the
  review. The loader skips missing bands silently ([generate_mock.py:440](../tests/mock_quasar/generate_mock.py#L440)).
  The Euclid PSF FITS are git-ignored and the QSOGen table is absent. README links
  `nbs/09 Pipeline example.ipynb`, which does not exist.
- **Model summaries.** There is no one-table model summary; `layout.describe()` and `model_table`
  are separate.
- **Test gap.** Extending a *finished* main NRPT run (raising `n_production`) has no test.

## Phase 0 — Benchmark reproducibility (CPU; independent of everything else)

1. Generate `tests/mock_quasar/description.md` from the generator's resolved configuration: grid,
   sources, SFH, AGN and derived numbers computed rather than hand-written. Fix the stale comments
   (`generate_mock.py:56-58, 75-77, 85`).
2. **Explicit bands.** `load_observations(bands=...)` takes a required band list; a missing band is
   an error. No silent skip.
3. **Data manifest.** Register the mock's PSFs and the QSOGen table in the existing `spased.spectral.data`
   registry: sha256, source, and the build or acquisition command. Add a `verify` entry that lists
   what is missing. Do not commit the FITS unless you want them tracked (decision: size and licence).
4. Save the full fitting configuration next to `truth.fits` (resolved YAML plus model fingerprint).
5. Remove or fix the dead notebook references in README and docs.

*Tests:* a CPU test that the generated description matches the generator's constants, and a CPU
test that the loader refuses a missing band.

## Phase 1 — The fit result and named quantities (no driver changes)

**Goal.** Every sampler returns one scientific object. Its report starts with an overall status and a
per-quantity table, as in review §3. Ladder statistics stay available underneath.

1. **`FitResult` holds arrays as well as references.**
   - Add an in-memory `SampleSet` with these fields: physical `thetas (n, ndim)`, `weights` (None
     means uniform), `chain`/`run` ids, `sweep` index, named-quantity traces, and provenance (method,
     version, settings, target fingerprint, start).
   - `_states()`, `samples()`, the stability figure and the emulator check read from it. HDF5
     references become one way of filling it.
2. **Quantities on device.**
   - Port `quantities.py` to `jnp`, keeping one definition shared with the plots (review §3).
   - Make derived fields vectorised (`ParameterLayout.unpack` under `vmap`), replacing the Python loop.
   - Add `log_agn_luminosity_total`, `host_to_agn_flux_ratio(band)` (from the band images of
     `predict_scene`; post hoc only) and `mean_pixel_logmass`.
   - Keep `mean_pixel_logmass` separate from `log_mass_formed` (log10 of the summed linear mass).
     The mock analysis conflated the two.
3. **Per-quantity assessment.**
   - τ by batch means and Tukey–Hanning (lesson 8: no Geyer for NRPT), compared across several
     batch lengths and across the first and second halves of the run.
   - A quantity whose τ estimates do not agree, or that is still drifting, reports **unresolved**
     whatever its nominal ESS. This answers the review's ESS-bandwidth caveat with a rule taken from
     the run itself.
   - Labels beyond "unresolved" depend on D5.
4. **`NRPTResult(FitResult)`** built from a checkpoint (`from_nrpt(st, target, model_result)`).
   - It promotes the cell's `NRPTStates`.
   - Its state choice is the cold rung by default, or a named rung's snapshots for diagnostics,
     labelled "exploratory".
   - `report()` gives: the overall status line, the per-quantity table, warmup and freeze facts
     (round of the freeze, Λ, N), the origin line and front flags from `ladder_split`, and then the
     full `nrpt_report`.
5. **Model summary table.** One table with these columns: component, spatial representation
   (map / shared / parametric source), free parameters, active priors, ties and band coverage. It is
   built from `ParameterLayout` and `ModelComponents.describe()`, and shown by `ModelResult.report()`
   and the fit report.

*Tests (server):* quantity values against the current NumPy versions on stored states;
`NRPTResult` from a toy-run checkpoint (report, plots, save and load); the assessment flags a
deliberately short or drifting chain as unresolved. Run with
`python -m pytest tests/test_results.py tests/dev/test_nrpt_physical.py`.

## Phase 2 — A public NRPT entry point (wrapper; driver unchanged)

**Goal.** Replace the hand-assembled cells (`scene_target_cell`, `nrpt_physical_cell` and the result cell).

1. **`fit(init_result, *, method="nrpt", settings=None, budget=..., start="best"|int|"all", workdir=)`.**
   - It builds the target from the stage outputs, taking the `ObservationSet` from `model_result`
     (never a list of `ImageObservation`s).
   - It runs the dev driver unchanged and writes `workdir/fit/<run_id>/` with the checkpoint, the
     resolved settings and provenance.
   - It returns an `NRPTResult` and is labelled experimental in its docstring and report.
2. **Lifecycle methods on the result or a handle:**
   - `resume()`
   - `extend(n_production)`: a longer production never changes the checkpoint identity (memory rule)
   - `stop_after_warmup=True`, so you can inspect the adaptation before production
   - `run_fixed_beta(...)` for diagnostics
3. **Multiple starts mean independent runs.**
   - `start="all"` runs one NRPT per stage-3 start, sequentially (one GPU job at a time), each with
     its own run id and provenance.
   - `compare_runs(results)` compares the named quantities and does **not** pool them (CLAUDE.md:
     agreement across starts is not completeness). Combining runs is left to the user.
4. **Fix the fixed-β identity.**
   - The signature becomes: parent-run fingerprint, target fingerprint parts, sha256 of
     `theta0.tobytes()`, rungs, seed and kernel digest. Check `version`.
   - Old signatures are refused with a message ("rerun or convert"), never reinterpreted silently.
     If any old fixed-β checkpoint must stay resumable for the §1 X1/X2 arms, add a one-off converter
     that verifies V at the stored states.
5. Add the missing test: extend a finished main run.

*Tests (server):* `fit()` on the toy scene end to end with stop, resume and extend; the start
selection; the fixed-β identity refusals. Run with `python -m pytest tests/test_fit_nrpt.py tests/dev/test_nrpt_physical.py`.

## Phase 3 — Preflight in Prepare, and the Initialise collection

1. **Prepare report additions:**
   - the model summary table (Phase 1.5);
   - the sampler's requirements (for NRPT: a physical box and log q for every free parameter);
   - a resident-memory estimate from the driver's own check, run on a dry build;
   - a cost projection from measured per-gradient timing on *this* image's first pilot round,
     never copied from another image (ground rule).

   Before Phase 4, the "spatial parameters required" limitation is reported as a refusal.
2. **Initialise:**
   - `InitializationResult.starts` keeps every start, with provenance, and drops the PT ordering
     assumption ("highest last").
   - `fit()` chooses from the starts explicitly.
   - **Option (proposed, the review's suggestion):** a joint refinement of the shared parameters and
     the amplitude fields, for when amplitude-only refinement leaves a large relaxation. It is opt-in
     and reported as a separate start, not a default.
3. Stage 3's `model.set_parameters(best)` side effect becomes explicit: the target takes its reference θ.

## Phase 4 — Extract the shared inference pieces (after D3; numerics unchanged)

**Goal.** A new metric, coordinate map or move can be tested without rebuilding a driver (review §4).

1. **`spased/inference/target.py`.** A `Target` dataclass with these fields: `V_theta`,
   `log_reference` (log q), `box (lo, hi)`, `sample_reference`, `ndim`, `names`, `summaries`,
   `fingerprint`/`parts`, and `metric_parts`.
   - Built by one `scene_target(...)`, with no `slice` dependency and no slice tables unless asked.
     Models with no spatial parameters then work.
   - Compiled caches move off the dict.
2. Move the low-level pieces to `spased/inference/`, unchanged:
   - `ladder.py`: `first_ladder`, `respace_ladder`, `nearest_slots`, `round_trips`, `ladder_split`,
     `lineage_sides`
   - `tuning.py`: `space`, `pretune_update`, `pilot_step_limit`, `limit_step_distribution`, DA
   - `autocorr.py`: τ estimators
   - `kernels/physical.py` (from `physical_kernel.py`)
   - `metrics/scalable.py` (from `scalable_metric.py`)

   NRPT and SMC import from there and no longer from each other or from `jax_pt` (ground rule: shared
   low-level pieces only).
3. **Gate.** For each toy test, a fixed seed gives identical traces before and after the extraction.
   Existing checkpoints resume with VERSION unchanged. Old cells keep working through the moved names
   only where the cell is in active use (list from the cell index). No aliases otherwise.

*Tests (server):* the full `tests/dev/` suite plus a new bit-identity regression test against
traces recorded before the move.

## Phase 5 — Storage, then configuration

1. **Storage.**
   - The checkpoint holds the state needed to continue: θ, V, rep, ladder, slots, sources, dist,
     RNG position and counters.
   - Per-sweep records and cold states are appended to HDF5 through `SampleStore`, which already
     handles N slots per sweep, duplicate-free resume and disk checks. Add `fsync` before the rename.
   - `NRPTResult` reads lazily from the store.
   - A converter turns existing pickle checkpoints into the new layout, verified by equal reports.
   - Changes the checkpoint format, so it needs a driver VERSION bump and your agreement on timing
     against running experiments.
2. **Config in three layers.**
   - *scientific*: observations, model, priors, error floors, requested quantities; fingerprinted
   - *inference*: per backend (`nrpt.yaml`; `smc.yaml` later), plus a small shared core; fingerprinted
   - *execution*: batch size, memory, checkpoint and flush cadence, storage, precision, wall budget;
     **not fingerprinted**, so changing them never starts a new revision
3. **Audit every number.** Each value in the new backend YAML gets a source: derived by the
   procedure, user-confirmed, or "unconfirmed: needs your call" (ground rule).
   `NRPTSettings` defaults are not confirmed just because they exist.

## Phase 6 — The four-step workflow and documentation

1. **Public calls:**
   - `prepare_model`
   - `fit_integrated` (an optional initialisation strategy)
   - `initialize_model`
   - `fit`
   - `Result` analysis methods

   `warmup`/`explore`/`sample` leave the public API (D2). `STAGE_FILES` and the "N/6" prints are
   generalised.
2. **README, quickstart and `docs/guide/fitting/`** follow the supported path. `introduction.rst`
   still lists the old local-fitting imports.
3. **Worked examples organised around scientific questions** (review §7): the mass map, the quasar
   and host separation, convergence, a region's SED. One runnable example notebook on the toy scene.
4. **Presets (proposed):**
   - galaxy + point-source AGN
   - shared population with a spatial mass map
   - resolved populations ± dust emission

   Each returns ordinary objects that you can edit. The mock's configuration is the first preset.

## Phase 7 — Benchmarks and performance (GPU; each a bounded screen, your go-ahead per run)

1. **The benchmark ladder** (review §6): analytic Gaussian field and the transition target (exist,
   CPU), small shared-population galaxy, mock quasar, TNG and the AGN host (GPU, run by you), and a
   misspecified scene.
   - Recovery is reported separately for one realisation, for repeated noise realisations, and for
     calibration across objects.
   - Morphology and absolute mass are reported separately.
   - Benchmark labels evaluate methods only (benchmark rule).
2. **Batch partitioning** (§5B as corrected above): compare the padded last batch and rung 0's padded
   V call with smaller compiled final batches and balanced grouping. Measure ESS per hour, not sweeps
   per second, because `fill=True` couples transitions to the batch.
3. **Shared-spectrum forward path** (§5A): first check which path the mock's fits use. The conditional
   emulator already tabulates at the current shared values. Only the exact path is a candidate.
   - Needs flux and gradient equivalence tests.
   - It changes the forward model's code path, so it needs your call on timing.
4. The conditional collective update (review §1D) belongs to the scientific plan, not here.

## Order and dependencies

```text
P0 ──────────────────────────────────────────────▶ (any time)
P1 results/quantities ─▶ P2 fit() wrapper ─▶ P3 preflight/initialise
                                      └─(after D3: §1 decision)─▶ P4 extraction ─▶ P5 storage/config ─▶ P6 workflow/docs
P7 screens: after P2 (they use fit()), each authorised separately
```

Phases 0–3 can start now without touching the numerics the §1 experiment depends on. P4 onwards
moves the files that experiment edits, so it waits for D3.

## Not adopted, or deferred

- **Warmup readiness and the collective pilot objective** (review §1B, §1 "tuning objective") are
  sampler science, already in [12_17_plan.md](12_17_plan.md) §2. The pipeline exposes their outcome
  (a resumable "warmup unresolved" status) once they exist.
- **A full package rewrite** (review §4 tree) waits until the API has settled (D4).
- **Pooling independent runs** is never automatic (CLAUDE.md: multistart provides starts, not weights).
