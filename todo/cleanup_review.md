# Library cleanup before the first pipeline pilot

Recorded **2026-10-16**. Two external reviews the user gave (verbatim below) and the
cleanup work order derived from them. Goal (user): a *streamlined, functional, easy-to-use
library*; code developed as tests and not adopted moves to `spased.dev`.
The global-sampler work order stays in [new_plan.md](new_plan.md); this file holds the
cleanup and the pipeline build that follows it.

## Work order

Status labels: **[done]**, **[in progress]**, **[next]**, **[later]**. Nothing here
runs locally (syntax checks only); each step lists the server tests that cover it.

### C1. Split production from development code [done 2026-10-16; server tests passed]

- `spased/dev/` (new package) holds the experimental modules, unchanged except for import
  paths: `jax_chees` (ChEES), `jax_smc` (tempered SMC, prior-only NUTS draws, region
  classifier), `jax_batched` (lockstep batched NUTS), `jax_transport` (ridge transport),
  `jax_pt_transport` (transport swaps), `jax_compensated` (compensated maps),
  `jax_st` (NRST), `jax_umbrella` (umbrella windows / MBAR diagnostics).
- Production code that the driver used from `jax_smc.py` moved to the core:
  `spased/fitting/prior_draws.py` (exact joint prior draws: `draw_exact_prior`,
  `exact_prior_plan`, `as_prior_set`, box-GMRF and radial samplers) and
  `summary_matrix` → `spased/fitting/diagnostics.py`. The old private names
  (`_exact_prior_plan`, `_as_prior_set`, `_is_a`, `_gmrf_smoothing`) stay as aliases there.
- `spased.fitting` exports only the production API; `spased.dev` exports the rest.
- The driver keeps its development hooks (`transport=`, `bias=`, `extra_move=`, MAMS,
  `hmc_length="adapt"`, `reestimate=`, Gaussian reference, `shared_slices`); they import
  their helpers from `spased.dev` lazily. Removing them from the driver is C3.
- Tests: `tests/test_simulated_tempering.py` and `tests/test_umbrella.py` test dev code
  and moved to `tests/dev/`. Cells' imports were rewritten (`spased.fitting.jax_smc` →
  `spased.fitting.prior_draws` / `diagnostics`; other moved modules → `spased.dev.*`).
- **Server check:** `python -m pytest tests/` (all four files) plus `import spased.dev`.

### C2. One explicit production configuration [done 2026-10-16; server tests passed]

- `spased/fitting/production.py`: `PRODUCTION_SETTINGS` (the measured baseline: HMC with
  NUTS-calibrated length × 0.25, per-slot low-rank metric (rank 16), independence
  proposals, collective slices, adaptive ladder) and `run_production_ladder`, a thin
  wrapper over `run_replica_exchange` that applies them, refuses the experimental keyword
  arguments, and attaches a manifest.
- `sampler_manifest(result)`: the compact report the review asks for (target, coordinate
  stack, warmup, frozen kernel, ladder, cost, unresolved flags). Partition and weight
  uncertainty join it in C5.
- The generic `replica_exchange` defaults stay as they are (the toy tests and old cells
  rely on them); the production entry point no longer inherits anything implicitly.
- **Server check:** `pytest tests/test_replica_exchange.py -k production`.

### C3. Retire development hooks and the 1D code [done 2026-10-16; server tests passed after fixes]

User decisions (2026-10-16): the 1D code and the driver's development hooks are retired;
test functionality moves into the dev library.
- **Driver:** `spased/dev/jax_pt_dev.py` is a frozen copy of the full driver (revision
  2026-10-16a: transport, bias/umbrella, extra moves, MAMS, `hmc_length="adapt"`, pooled
  metrics, re-estimation, Gaussian reference, shared slices, photometric coupling, per-lane
  HMC lengths, tempered transitions). NRST, umbrella, transport, compensated moves, their
  tests and **every experiment cell** use it. The production `jax_pt.py` (revision
  2026-10-16b) keeps NUTS (calibration) + HMC, the per-slot diag/low-rank metric, slices,
  `exchange=False`, `region=`, `keep_warmup_states`; it refuses to continue a result that
  used transport or bias. `build_tempered_preconditioners` builds the K = 0 shared block
  only (stored key still `shared_coupling`).
- **Production config:** `production_feasibility` (cost screen in the production
  settings); `PRODUCTION_SETTINGS` no longer carries `hmc_length`.
- **Local fitting:** `run_jax_nuts(transport_moves=...)` removed; global GMRF whitening
  (`whiten_gmrf`) removed from `build_log_posterior_fn`, the estimators, `run_jax_nuts`
  and the dev callers (a warmup that used it now raises on resume).
- **1D code:** moved (not deleted; the classifier refused deletion) to
  `archive/legacy_1d/`: emcee/dynesty/minimizer/`fit_model`, `ProspectorParams`,
  `SpecModel`, templates, hyperparameters, 1D observations, FSPS 1D sources, results I/O,
  1D plotting, `prospect_args`/stats, `scripts/prospector*.py`, upstream `demo/` and
  `doc/`. Kept: `noise_model.py` (pickled observations), `fsps_components.py` +
  `galaxy_basis.py` + `models/transforms.py` (`component_sed` age splits), `jax_speculator_basis.py`, the
  `spased.models.priors` shims. `legacy` extra removed. Delete the archive with
  `git rm -r archive/legacy_1d` when wanted.
- **Tests:** hook tests moved to `tests/dev/test_pt_dev.py`; `test_replica_exchange.py`
  covers the production driver.
- **Server check:** `python -m pytest tests/ --maxfail=0`; `python -c "import spased, spased.dev"`.
- **Open:** the local-fitting workflow (`run_multistart_optimize`, `prepare_sampling`)
  stays until C6 provides the pilot's initialization; Sphinx docs only partly updated
  (user: not now).

### C4–C6. The pipeline (v1, proof of concept) [implemented 2026-10-16; tests 13/14, last fixed; pilot next: P2]

One resumable driver, `spased.fitting.pipeline.run_scene_pipeline(observations, model, sps,
spatial_priors, workdir, ...)`, built from library pieces with no notebook globals,
benchmark files or named populations. Every rule below is fixed before any run; the
defaults are POC values (user rule: working pipeline first, precision and cost later).
State lives in one checkpoint (`<workdir>/pipeline_state.pkl`); each call resumes where the
last stopped, within `time_budget`. Modules:
- `spased/fitting/msm.py` (numpy/scipy): TICA, k-means microstates, strongly connected
  sets, reversible MLE, implied timescales, PCCA (inner simplex), `kinetic_sets`.
- `spased/fitting/hierarchy.py` (numpy/scipy): shrinkage LDA/QDA (binary and multiclass),
  held-out-by-lane validation, committed crossings, the tree, BAR and ladder sums, block
  bootstrap, the gates, the weight combination.
- `spased/fitting/integrated.py`: integrated photometry over the model footprint, the
  one-zone model, nested sampling (dynesty, optional), seed selection, lifting.
- `spased/fitting/pipeline.py`: the stages, the checkpoint, the manifest.

**Stage 1. Initialization (C6).** Integrated photometry per band over the model footprint
(area-overlap weights, error floor 2%), a 1×1 model with the same spectral model and 1-D
priors (no spatial priors), dynesty (if installed; `integrated=False` skips it). Seeds:
k-means (K = `n_seeds`, default 8) on the standardized equal-weight draws, the draw nearest
each centre: spread across the integrated modes by construction, never weights, never the
number of resolved regions. Lift: shared parameters and non-amplitude fields from the draw
(uniform fields); spatial amplitude fields (the spectral model's `amplitude_parameters`)
start at total/n_pix and are fitted alone (`run_jax_optimize(freeze=everything else)`)
through the resolved likelihood. Without dynesty: one seed, the model's configured
`theta`, lifted the same way. Reference point (`model.theta`): the lifted seed with the
highest resolved log posterior. Lifted seeds are the cold-replica starts (sorted by log
posterior, highest last); hot replicas start from exact prior draws (the driver's rule).

**Stage 2. Exploration.** `run_production_ladder` (warmup + `n_explore` production sweeps,
ladder states every `keep_ladder_every`). Then fixed-β discovery lanes
(`exchange=False`, frozen settings): rungs at the slots closest to cumulative-Λ fractions
0.25 / 0.5 / 0.75 of the production ladder plus β = 1; `n_disc_lanes` (16) per rung, half
started from the ladder's own kept states at that slot, half from the next hotter
discovery rung's kept states (quenches), plus the lifted seeds at β = 1; `n_disc` (400)
sweeps, per-sweep summaries and V, states every 10 sweeps; burn-in 150.

**Stage 3 revision (2026-10-18, after the first pilot ended incomplete; history).** (1) Candidate labels
across rungs and the frozen region constraints use the **summaries only** (V gets zero weight): V shifts by
thousands of nats between rungs, and a β = 1-trained classifier sent every hot frame to one class. (2) A
**heating stage** ("heat", GPU) after discovery: `n_heat_lanes` (8) lanes per β = 1 candidate at every hotter
discovery rung, started from that candidate's kept β = 1 states (MS2's design); the tree is built from the crossings
of discovery + heating lanes. (3) Single-lane candidates are no longer special-cased: heating merges them at a cold
rung, or their split collapses at freezing. `run_scene_pipeline(restart_from="discover" | "heat" | "freeze" |
"estimate", settings=...)` reruns from there on the stored data.

**Stage 3. Discovery and freezing (C4).** Features: summaries + V, standardized.
- Per rung, `kinetic_sets` (TICA lag 10, 60 microstates, MSM lag 10): microstate components
  outside the largest holding ≥ 5% of frames are separate sets; components below 5% are
  kept as *weak candidates* (reported, never dropped silently); inside the largest
  component a split needs a spectral gap (ratio of consecutive implied timescales) ≥ 10
  among the leading 6, else one set. **One set at β = 1 → one region, no weighting.**
- Leaves: the kinetic sets at β = 1. A multiclass shrinkage QDA trained on them labels
  every discovery frame; committed crossings (held ≥ 5 sweeps) between leaf groups per rung.
- Tree: agglomerate the two groups whose coldest rung with ≥ `n_cross` (20) committed
  crossings each way is coldest (ties: more crossings); that rung is the node's anchor.
  Groups that never communicate stay separate roots: the result is incomplete.
- Freeze each split: shrinkage LDA, else QDA, on the β = 1 frames of its two children;
  frozen if held-out-by-lane accuracy ≥ 0.98 in both folds. A split that does not freeze
  collapses to one coarse leaf (flagged); its stage-4 gate decides whether it mixes.
  (2026-10-21) Folds are stratified by class; candidates with < 4 β = 1 lanes get confirmation
  lanes first; a split failing only by NaN folds is unvalidated → incomplete; a collapsed root
  gets the stage-4 part `mix` (ladder β = 1 stream between its candidates), never a shortcut.
  Regions = intersections of the split constraints along the path (`region_constraint`),
  disjoint and covering their parent by construction.

**Stage 4. Weights and samples (C4; one concurrent loop, revised 2026-10-16 after two reviewer
answers).** After freezing, the exploration ladder simply continues (frozen regions and
settings); restricted runs start alongside only where it falls short. Each round: one chunk
(100 sweeps) of the ladder and of every active restricted run, then every part re-evaluated
(each split's anchor log-odds, each node's ladder sum from its parent's anchor to its own end),
then the dominance check.
- *Ladder source:* a part's estimate from the ladder's records (summaries every sweep). Anchor:
  the in-parent states at the anchor slot; gate ≥ `ladder_min_frames` 100 states (≥ 50 per time
  half), ≥ `n_cross` committed crossings each way along the slot, time-halves agreement
  |d| + 2 se < 2 nats. Segment: the in-region states at every slot, BAR on unequal samples; gate
  ≥ 100 per slot (≥ 50 per half), halves agreement < 2 nats, minimum neighbour overlap ≥
  `overlap_min` 0.03 (the two-state MBAR overlap).
- *Restricted runs alongside* when the ladder lacks coverage after one chunk, or its gate still
  fails after `ladder_patience` 1000 sweeps, or the ladder reaches its settling cap: anchor lanes
  (32, two start groups; agreement < 2 nats, ≥ `n_cross` crossings) or two independently started
  ladders (agreement < 2 nats, overlap ≥ 0.03). Whichever source settles first is the part's
  source; the other stops. Unresolved when neither settles within the caps (ladder: max_settle
  + n_prod sweeps after freezing; runs: max_settle).
- *Round trips and tours are warnings*, recorded per part, never vetoes (reviewer: neither
  necessary nor sufficient; the gates test the estimated quantity: independent starts or time
  halves agree, overlap, crossings at anchors).
- *Fresh windows:* a settled part collects `n_prod` 600 new sweeps (ladder rows after its
  settling row; runs after their settling end) for the final estimate; settled restricted runs
  wait for the first dominance check so that a negligible region spends no production sweeps.
- *Dominance (every round once every needed part has settled):* D_i = ln(Σ_{j≠i} Z_j / Z_i)
  with its bootstrap SE, w_up_i = 1/(1 + exp(D_i − z SE_i)); leaves dropped in increasing w_up
  while their combined bound stays ≤ `dominance_tol` 0.003 (user: 3σ ≈ 0.3%), at least one
  kept; a dropped leaf stays dropped and every part only it needs stops (restricted runs
  included). Repeated checks: z = Φ⁻¹(1 − α/K) with α = `dominance_alpha` 0.00135 (3σ) and K the
  planned maximum number of checks (≈ (max_settle + n_prod)/chunk + 1): the stated 3σ holds over
  the whole loop. Never on intermediate-β ratios (L held 5.7% of L + M at the hot anchor and
  ~99.999% at β = 1).
- ln Z(leaf, β = 1) = Σ along the path [ln p(child | parent, β_a) + ladder sum]; joint
  uncertainty by bootstrapping the whole calculation (lanes at run anchors, moving blocks of 50
  sweeps in run ladders, one shared moving-block resample of the exploration ladder's rows for
  every ladder part); repetitions = run ladders A vs B.
- Cold samples: a leaf's restricted final window, or the ladder's β = 1 stream in the final
  window classified into the leaf (segment from the ladder, or an empty segment under a ladder
  anchor), or the β = 1 anchor lanes classified into it.

**Stage 5. Combination (C5).** Over the kept leaves (negligible ones reported with their bounds
and the combined omitted weight): w_i = Z_i / Σ Z_j; sample weights w_i / n_i over each leaf's
retained cold samples (the primary output; resampling only for plots); bootstrap
quantiles of the w_i. Any unresolved leaf or disconnected group → `complete=False` and no
normalized weights (the per-leaf ln Z found so far are reported). One region → its
exploration β = 1 samples, weight 1.

**Implementation notes (2026-10-16).** As specified, plus: `run_scene_pipeline(init_draws=)` (stage 1 from
an earlier one-zone nested fit, e.g. NS1's draws, instead of rerunning dynesty); `run_replica_exchange(init_theta=)`
(the lifted seeds start the cold replicas); a split whose anchor is at β = 1 has empty
child segments, and those leaves' cold samples are the anchor lanes' β = 1 states classified
into the child (the parent-restricted ensemble conditioned on the child); restricted runs
start from discovery states inside the region (a state on the boundary can trip the driver's
start check: rare, a POC limitation). Not yet: the GMRF perturbation of lifted fields, a
re-exploration loop for unresolved nodes (they end the run as unresolved), joint MBAR.

**Progress and storage (2026-10-16, after the first P2 attempt hung silently in stage 1).** Stage 1's
amplitude fits compile the resolved objective once for all seeds (`integrated.fit_amplitudes`; `run_jax_optimize`
recompiled per seed and per recentering stage: 16 compilations for 8 seeds); one bar over seeds x iterations.
Stage 4 shows one bar over the projected sweeps of all its samplers (minimum settling; the total updates as parts
settle or start runs); its chunked sampler calls run with `progress=False` (new driver option: no per-chunk bars
or reports). Ladder snapshots hold every replica's full state (AGN ~5 MB each), so `keep_ladder_every` 50 in
exploration (discovery starts only), 25 in discovery, none while the ladder continues in stage 4; results are
written once (the driver's checkpoint).

**Running stage by stage.** Every stage reads and writes only `workdir`, so
`run_scene_pipeline(..., stop_after=stage)` runs one stage per call, and the next call
continues from the stored state. This lets you inspect the state and checkpoints between
stages, and a stage stopped by `time_budget` resumes where it stopped. The final call, with
no `stop_after`, does the combination.

| `stop_after=` | Work | Cost |
|---|---|---|
| `"init"` | integrated nested fit, seeds, lifting | CPU/GPU, minutes to ~1 h |
| `"explore"` | exploration ladder and fixed-β discovery lanes | GPU, hours |
| `"discover"` | kinetic sets per rung, tree from crossings | CPU, minutes |
| `"freeze"` | frozen region classifiers | CPU, seconds |
| `"estimate"` | anchors and restricted ladders | GPU, hours |
| (none) | combination into weights and samples | CPU, seconds |

Limits:
- The stage pointer only moves forward, so a finished stage cannot be re-run.
- Settings are fixed at the first call; changing them needs a new `workdir`, which
  repeats the GPU stages.

**Deferred (user, 2026-10-16: "not for now"):** `run_pipeline_stage(stage, ...,
settings=..., rerun=True)`. It would run one named stage, allow changes to that stage's
settings only, and mark every later stage stale so it is recomputed, not reused. The use
case is re-running the cheap CPU stages (`discover`, `freeze`) on stored exploration data
with different rules (e.g. `gap_min`, `n_cross`, `acc_min`) without redoing the GPU work.
It is a small change to `pipeline.py` plus one test.

**AGN run cells:** `scripts/cells/p2_pipeline_agn_stages_cell.py`, one notebook cell per stage with
diagnostics after each (stage 1 from NS1's draws; a cost screen before the GPU stages).

**Readiness gate (before the first pilot):** the benchmark-free smoke test
`tests/test_pipeline.py` (toy scene: every stage, checkpoint/resume across a stop, sample
storage, weight normalization, partition coverage; the two-region path uses stand-in kinetic
sets, a median split, because the toy has one basin) plus unit tests of the numpy pieces on
synthetic data with known answers. **Next (server):** `python -m pytest tests/ --maxfail=0`.
Then a feasibility call on the AGN host (a short `time_budget` per stage; cost projection
to the user; ask before anything long), then the TNG galaxy, then the pilot.

---

## Review 1 (verbatim): pipeline test

**SR1c supports moving on to the first end-to-end pilot.** We now have an internally consistent scene weight ratio. The remaining work is to make discovery automatic, extend weighting to every discovered region, and actually retain and combine posterior samples.

I would finish the CPU Q3/Q4 drift check while building that pipeline. No further long SR1 run is needed to begin this work.

The minimum pipeline needs five pieces:

| Stage | What remains |
|---|---|
| **1. Image → integrated fit → resolved starts** | Generalize NS1 and implement lifting without an existing resolved reference state |
| **2. Resolved exploration → candidate regions** | Discover regions from the run’s own trajectories, without benchmark labels or stored starts |
| **3. Candidate regions → frozen hierarchy and anchors** | Replace the manually chosen splits, classifiers, and temperatures with explicit rules |
| **4. Weight and sample every leaf** | Generalize SR1 beyond the hard-coded L/M pair and save full cold posterior states |
| **5. Assemble the posterior** | Normalize leaf weights, combine their samples, and propagate weight uncertainty |

**1. Make initialization self-contained.**

The inputs should be the images, uncertainties, masks, PSFs, filters, grid, spectral model, and scientific priors.

Dynesty supplies integrated posterior draws. Lift them using shared parameters, spatial-field perturbations, and an amplitude-only initialization through the resolved forward model. Then settle and adapt using the resolved target.

Keep exact-prior starts at the hot end and obtain additional starts through descent. **Dynesty modes must not determine the number of resolved regions.** For the first pilot, supporting the current model/prior configuration is sufficient; supporting every possible model can follow.

**2. Remove benchmark information from discovery.**

This is the biggest remaining algorithmic gap. The current cells still load old configurations, use named L/M/H populations, and select temperatures manually. FR1b also maps kinetic sets back onto those labels before constructing its tasks.

The pilot should instead:

- collect trajectories from its own ladder and independently seeded descents;
- identify kinetic sets using model-derived features;
- assign anonymous region IDs;
- preserve disconnected or weakly sampled candidates for further exploration;
- allow a one-region outcome when there is no supported split.

The known configurations can evaluate the result afterward. They must not supply starts, labels, classifier targets, or the expected region count.

**3. Automate freezing and anchor selection.**

For each proposed split, select candidate anchors from measured communication, validate the classifier on held-out trajectories, and freeze disjoint children covering their parent.

Predefine what happens when evidence is inadequate: extend exploration within budget, retain a coarser node if it mixes, or mark the node unresolved. Avoid forcing a binary split merely because the clustering code can produce one.

This does not require perfect identification of “physical basins.” It requires explicit fixed regions whose restricted distributions can be sampled.

**4. Generalize weighting—and save the posterior states.**

SR1c determines L/M **conditional on their parent**. It says nothing about H’s mass. The pilot must estimate every normalization needed to connect all leaves to the root. H’s analogue can be handled during that pilot; it need not become another separate prerequisite experiment.

The existing BAR construction is sufficient for a first implementation. **Joint MBAR need not delay the pilot.**

A concrete missing piece: [SR1 largely disables full-state recording](../scripts/cells/sr1_sibling_ratio_cell.py#L124). Energies and summaries suffice for the ratio calculation, but not for producing arbitrary posterior maps and derived quantities. Save adequately sampled β = 1 physical parameter states for each leaf, with checkpointed storage.

**5. Combine samples with estimated masses.**

For leaf \(i\), let \(Z_i\) be its estimated restricted normalization and \(n_i\) its retained equally weighted samples. Then
\[
w_i=\frac{Z_i}{\sum_j Z_j},
\qquad
w_{ij}=\frac{w_i}{n_i}.
\]

Keep this weighted sample set as the primary output; optionally resample it for plotting. Sampling effort must not determine region weight. Carry joint uncertainty in the \(Z_i\), including shared anchors, into combined posterior summaries.

If a discovered region’s weight remains unresolved, report an incomplete result rather than silently dropping it and normalizing the rest.

**Before launching, I would require one short end-to-end smoke test** of these interfaces, partition coverage, weight normalization, sample storage, and checkpoint/resume. It should run without any benchmark-state files.

That is the readiness threshold for the **first exploratory pipeline pilot**. Full validation, reliable completeness assessment, and the under-10-hour target come afterward. The next deliverable should be one resumable driver implementing these stages, with fixed budgets and explicit unresolved outcomes.

---

## Review 2 (verbatim): simplification

**Yes—there is room to simplify substantially, but I would simplify the production workflow and exposed choices before removing the main preconditioning machinery.** Several complicated components produced large measured gains. Others are experiments that should never become routine pipeline stages.

I reviewed the current sampler, coordinate transforms, hierarchical design, experiment cells, and recorded comparisons. One qualification matters throughout: many kernel comparisons measured **movement per minute over short runs**, not long-run effective sample size or reliable global exploration.

**What the current coordinate stack actually does**

The production sampling path can be understood as:

```text
HMC coordinates
  → temperature-specific adapted metric
  → coarse spatial correction
  → pixel/shared parameter blocks
  → reference shift
  → amplitude/bound transforms
  → physical parameters
```

These are mostly different factors of **one composite coordinate transformation**, not successive fits or competing posterior definitions. HMC runs with identity mass in the final transformed coordinates. The scientific priors remain defined on physical parameters.

The implementation is in [`_metric_maps`](../spased/fitting/jax_pt.py#L460) and [`_sampler_point_p`](../spased/models/jax_scene_model.py#L1835).

Crucially, **global GMRF whitening is not part of the current scene-driver path**. Its continued presence in the library makes the pipeline look more layered than it actually is.

**Components that have earned their place**

| Component | Evidence in the recorded experiments | My recommendation |
|---|---|---|
| **Exact prior draws** | 128 draws in 0.4 seconds; prior-only NUTS took 52 minutes and remained poorly mixed. | Keep. This already replaces a much more complicated initialization procedure. |
| **Photometry emulator** | AGN gradient cost fell from 8.55 to 3.81 ms. Later checks found very small likelihood differences on the tested states. | Keep, with validation for the actual scene/model. Unlike coordinate changes, this is an approximation. |
| **Amplitude coordinates** | AGN step size increased from 0.0023 to 0.0172; tree saturation disappeared; selected summaries moved 4–50× more per minute. | Strongly justified for the AGN problem. Not universally beneficial: the earlier TNG comparison showed overhead without a corresponding gain. |
| **Pixel blocks plus coarse spatial correction** | On TNG, pixel blocks alone left condition number ≳4,850; adding the coarse correction reduced it to about 120 and eliminated tree saturation. | Keep the composite preconditioner. Evidence for the coarse correction is strong on TNG; its incremental benefit in the current AGN stack has not been isolated. |
| **Warmup metric adaptation** | AGN trajectories shortened from 319 to 89 leapfrog steps and sweeps became about 2.5× cheaper. | Keep adaptation. Whether the correction needs low rank is image-dependent. |
| **Fixed-length HMC in production** | About 2.5× cheaper per sweep than batched NUTS, with similar movement per sweep. | Keep as the single production gradient kernel. |
| **Collective spatial slices** | Historical within-region comparisons gave approximately 2.1–2.7× ESS/hour. Later ladder comparisons were mixed, but removing slices hurt the slow age summary. | Keep the modest existing configuration; do not automatically add more patterns. |
| **Reference centering and stable floating-point evaluation** | Address loss of precision in large transformed coordinates and likelihood totals. | Keep as internal numerical implementation, not a user-visible stage. |

The principal comparisons are recorded in [history, geometry and local kernels](history.md#L75). **These gains cannot be multiplied together:** they were measured under different configurations and often address overlapping bottlenecks.

**NUTS followed by HMC is less redundant than it sounds**

NUTS is currently a **warmup calibration tool**: it measures useful trajectory lengths, including after a metric change. Production uses HMC.

The code already has a NUTS-free alternative, `hmc_length="adapt"`. However, its tested integration times oscillated, and its movement-per-step objective did not reflect actual wall-clock cost. It was not a successful simplification.

My recommendation is:

- Keep NUTS calibration inside warmup for the first pipeline.
- Expose only “warmup → frozen HMC production” to the user.
- Treat reducing repeated calibration as a later optimization, not an established improvement.
- Do not add a separate cold NUTS sampling stage before the ladder.

The calibration logic is explicit in [the driver](../spased/fitting/jax_pt.py#L2231).

**The different mass matrices are partly justified, partly negotiable**

They operate at different scales:

| Layer | Job | Assessment |
|---|---|---|
| Pixel blocks and shared block | Scale local parameter correlations and shared parameters. | Useful structural starting geometry. |
| Coarse correction | Capture spatial correlations missed by independent pixel blocks. | Demonstrated substantial benefit. |
| Adapted diagonal/low-rank correction | Correct the remaining mismatch using visited states at each temperature. | Demonstrated benefit, but low rank is not always the useful part. |

For AGN, **the diagonal correction accounted for most of the measured gain**; low rank did not clearly beat it. For TNG, low rank improved movement where diagonal alone did not. Therefore, dropping low rank everywhere would be premature, although it is a credible simplification candidate.

The newer pooled, higher-rank G2a metric **did not solve the slow directions**. It should not become another mandatory metric-fitting stage. Nor should dynesty covariance be added as a fourth layer without evidence that it improves the resolved sampler.

Also, `shared_coupling` is misleadingly named: the normal configuration uses it to hold a shared block with **K = 0**. The experimental compensating transformation with **K ≠ 0** was neutral. Keeping shared-parameter scaling does not require keeping that experimental compensation. See [preconditioner construction](../spased/fitting/jax_pt.py#L2635).

**What should be outside the normal production workflow**

These are alternatives or diagnostic experiments, not stages that need to run for each image:

- **Global GMRF whitening:** failed in the tested likelihood-dominated geometry. This is distinct from using DCTs to generate exact GMRF prior draws, which should remain.
- **Full multistart MAP and Jacobian-mode optimization:** historical initialization machinery, not a mathematical prerequisite for the hierarchy. A usable reference point is needed; an optimized mode is not inherently required. The proposed dynesty lift still needs its bounded validation before replacing the existing initialization.
- **Compensating K ≠ 0, maps A/B, learned straight-line slices, shared-parameter slices, affine transports and stand-alone scale moves:** no established gain on the relevant bottleneck.
- **MAMS, ChEES, SMC, simulated tempering and umbrella routes:** alternative research paths, not additional steps around HMC and hierarchical weighting.
- **Repeated band-preconditioner reconstruction:** experimental and off by default; no demonstrated reason to make it routine.
- **Pooled high-rank metric training, collective-block solvers, feature charts and structured references:** keep parked unless a specific comparison justifies adoption.
- **The historical diagnostic sequence—G0, G1, CB, HW, SC, etc.:** development evidence, not a per-image checklist.

“Outside production” does not mean deleting their modules indiscriminately. For example, the active driver imports useful prior-drawing utilities from `jax_smc.py` even though it is not running SMC.

**The hierarchical workflow can also be smaller**

The necessary responsibilities are **discovery, fixed membership, relative masses, and conditional sampling**. The exact machinery implementing each responsibility is negotiable.

I would make the first workflow:

1. **Initialize:** optional dynesty fit → lift several draws → bounded settling; exact prior draws at the hot end.
2. **Explore and adapt:** one ladder using the retained local kernel and preconditioner; collect its own states and descents.
3. **Discover and freeze:** identify supported separations and construct fixed, exhaustive region memberships.
4. **Estimate:** settle restricted ensembles, then collect fresh production data for anchor probabilities, region-mass ratios and cold samples.
5. **Combine:** give each region its estimated posterior mass, then distribute that mass across its conditional samples.

Several proposed additions are unnecessary for this first version:

- **Dynesty-derived metrics and extra degeneracy features:** optional. Features that are already linear combinations of existing summaries add no information.
- **Joint MBAR:** not required before a pilot. The existing edge-wise BAR estimator can support the first implementation; there is no need to run both estimators as obligatory stages.
- **An elaborate tree on every image:** split only where the evidence supports it. A single adequately explored region should bypass weighting.
- **Every diagnostic feature in every classifier evaluation:** expensive energy/residual features can be used for validation and added when needed. They have not all demonstrated incremental classifier value.

One concrete issue: the experimental discovery cells select the largest timescale gap in a way that generally produces **at least two sets**, rather than implementing a genuine “no supported split” decision. That needs fixing before automation, or the pipeline will manufacture unnecessary branches. See [FR1b](../scripts/cells/fr1b_region_errors_cell.py#L49).

**The first simplification I would actually make is architectural**

Create **one explicit production configuration and one orchestrator**. Currently:

- The generic driver defaults to `local_kernel="nuts"`, `metric="fixed"` and trajectory scale 1, whereas the selected baseline uses HMC, an adapted metric and scale 0.25.
- SR1 inherits crucial settings from an old checkpoint rather than declaring a self-contained production configuration.
- The region cells depend on notebook globals, benchmark-specific tasks and stored historical states.

Those are substantial sources of opacity. They are visible in [driver defaults](../spased/fitting/jax_pt.py#L1003) and [SR1 configuration](../scripts/cells/sr1_sibling_ratio_cell.py#L119).

I would retain the measured baseline for the first automatic pilot, remove the experimental branches from its normal interface, and report a compact manifest: **target, coordinate stack, warmup settings, frozen kernel, discovered partition, weight uncertainty and sampling diagnostics**. That would make the pipeline much more understandable without first requiring another large round of sampler research.
