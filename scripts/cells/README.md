# Notebook cells and scripts: status and navigation

Updated **2026-12-20**. The [plan](../../todo/new_plan.md) decides what to run;
[history](../../todo/history.md) holds the results. The cells are notebook cells, not
standalone programs: they use the notebook's `TAG` (`agn` or `tng`), `obs_list`, `model`,
`spatial_priors` and saved artifacts in its working directory. A cell's existence or runtime
estimate is not a request to rerun it.

**Finished development work lives in [scripts/archive/](../archive/README.md)** (moved 2026-12-20): the cells of
workstreams G and K1, the AGN screens, umbrella scans, NRST, the six-stage pipeline, SMC and the finished
November checks, with this index's full entries for them as of that date in
[scripts/archive/cells/README.md](../archive/cells/README.md). Open it only to look up how an old result was produced.

**Import order:** import scipy (`scipy.optimize`, `scipy.sparse.csgraph`, `scipy.cluster.vq`, `scipy.special`) before jax/spased in the notebook's import cell; importing it later kills the kernel in this environment.

**Notebook setup (reference):** [notebook_setup_cell.py](notebook_setup_cell.py) is the user's setup cell (TAG, obs_list, sm, params, spatial_priors, grid, model + emulator) that every cell assumes. Updated 2026-10-21 for the rework: `Model(sm, params, grid, spatial_priors=..., emulator=...)`, `ModelComponents`, `ContinuityPrior(pixel_sigma=...)` with physical widths converted from the former λ (σ = s/√λ, same smoothness), `RadialDecayPrior`. Older cells still name `sm`, `model`, `spatial_priors` and work with these objects; cells that construct `GMRFPrior`/`RadialAGNPrior`/`JaxSceneModel` themselves were renamed in place. Its note flags that `np.argmin` over a generator always selects the first filter; check `grid.pixel_scale == obs.model_pixel_scale` once. 2026-11-18: `AGN_MODEL = 'modular'` (default, unchanged set-up) or `'qsogen'` (`QSOGenAGN` + `temple21_qso` AGN screen, QSOGen shapes fixed at T21, emulator `emu_agn_qsogen.pkl` if present, else none; [qsogen_integration.md](../../todo/qsogen_integration.md)).

**Notebook setup for the pipeline:** [notebook_setup_pipeline_cell.py](notebook_setup_pipeline_cell.py) (**written 2026-10-22; not run**) is the same scene for the six stages: an `ObservationSet` `obs` (AGN: re-entered from the pickled model-grid observations, model-scale PSFs, pre-floor uncertainties, grid scale checked against them; TNG: built from the data file with `flux_unit="counts"` + zeropoint), `obs_list = obs.prepare(grid)` for the older cells, `EMULATOR_PATH` for `prepare_model`; `np.argmin` now takes a list. 2026-11-18: reads the notebook's `AGN_MODEL` (default `'modular'`; `'qsogen'` as in the reference cell, `EMULATOR_PATH = "emu_agn_qsogen.pkl"`); a missing emulator file leaves `emulator = None` instead of failing.

**QSOGen table (to do, user 2026-11-18):** commit the built table `spased/sources/agn_data/agn_qsogen_t21.npz`
(built on the server with `python scripts/build_spased_data.py qsogen --dir <QSOGen checkout>`); the user decides
later which data tables ship with the package. Until then, other machines need the build command. Validation
(V1–V3, QR1) is complete (history 2026-11-18).

## Workflow (active from 2026-12-17; [redesign](../../todo/pipeline_redesign.md))

| Cell | Status and purpose | Inputs → outputs |
|---|---|---|
| [workflow_cell.py](workflow_cell.py) — W | **Written 2026-12-17, not run.** The five stages of `spased.fitting` (prepare_model, fit_integrated, initialize_model, warmup, fit) with NRPT (`spased.inference.nrpt`: the dev driver's chain, records outside the checkpoint) on the notebook scene; [5b] a second run and `compare_runs`; [R] read back. Stage 1-3 results of a six-stage WORKDIR are reused. | notebook setup → `stages_{TAG}/` (`01_model.h5` … `03_initialization.h5`, `runs/main/`) |

## Small mocks: does log sampling of the SFH times fix the sampler? (active, 2026-12-22)

| Script | Status and purpose | Inputs → outputs |
|---|---|---|
| [small_mocks.py](../small_mocks.py) | **Run on the Mac 2026-12-22: log-ladder passes both scenes.** `python scripts/small_mocks.py one`, then `3x3`. `--seeds` runs seeds side by side on a CPU (commands in its header). Makes the scene, a gradient-free reference, and four NRPT runs per arm (linear / log); prints one report with a verdict. Resumable; `--sweeps` extends finished runs, `--report` only prints, `--reference-steps N` judges the finished runs against a longer reference. Rule tested in `tests/dev/test_small_mocks.py`. | mock inputs, FSPS table → `tests/mock_galaxy/small_mocks/` |

## Mock quasar, explore then sample (to run on the GPU server, 2026-12-23)

| Script | Status and purpose | Inputs → outputs |
|---|---|---|
| [quasar_overnight.py](../quasar_overnight.py) | **Run on the server 2026-12-23: the two starts agree.** From scratch for two starts: stages 1-3, a short log-time ladder, 16 chains at β = 1 with that ladder's kernel; then longer chains and ladders while time is left. Resumable (same command). `--report` only prints. | the mock's `data/`, FSPS → `tests/mock_quasar/overnight/` (`report.txt`, `chains.png`) |
| [quasar_corner.py](../quasar_corner.py) | **Run on the server 2026-12-23; both versions.** From the saved files, seconds, no GPU: do the chains stick at low tau, which moves are refused there, and which lineage the chains started from. | the overnight files → `corner.png` |
| [quasar_short_steps.py](../quasar_short_steps.py) | **Run on the server 2026-12-23: no cure; its verdict line is misleading (history).** Last night's 16 chains again with steps half as long and twice as many: is low tau under-sampled? Reading rule in the header. | the overnight files → `short_steps.png`, `short_steps_start<i>.pkl` |
| [quasar_metric_set.py](../quasar_metric_set.py) | **Run on the server 2026-12-23: right direction, no clear gain (history).** 16 chains, three metrics picked at random, relearned from the chains twice, then frozen: is low tau sampled? `--metrics 1`: control. `--report`: CPU. | the overnight files → `metric_set<K>.png`, `metric_set<K>_start<i>.pkl` |

## AGN host, log age and three metrics (to run on the GPU server, 2026-12-23)

| Script | Status and purpose | Inputs → outputs |
|---|---|---|
| [agn_host_arms.py](../agn_host_arms.py) | **Rehearsed on the Mac on a stand-in for the set-up; `--check` on the server is next.** Two ladders from scratch, same start and seed, SFH times in log: one and three metrics per slot (`--arms lin1` adds linear times). Changes to the saved model: delayed-tau SFH, Gaussian dust prior, scattered quasar light behind `dust2`. Uses the shared-parameter emulator and times it against the standard one. Resumable; `--hours` per ladder; `--report`: CPU. | `--setup`: an AGN fit's working directory (read only), now `data/manda-agn/obj800993163492677125/pipeline_2agn` → `tests/agn_host_arms/<object>_<set-up>_sfh-delayed_dust-gauss_scat-dust2/` (`figures/`, `stages/`, `ladder_<arm>.pkl`) |
| [agn_host_light.py](../agn_host_light.py) | **Proposed 2026-12-23, not authorized; `--check` ran on the Mac's stand-in.** `agn_host_arms.py` with one more ladder, `light1`: summed light of 3 × 3 patches instead of log mass (`spased/dev/patch_light.py`), leaner kernel. Same options and output folder. Reading rule in the header. | as `agn_host_arms.py` → `ladder_light1.pkl`, the same figures |

## Time per sweep, slides and summed light (GPU server, 2026-12-24)

| Script | Status and purpose | Inputs → outputs |
|---|---|---|
| [profile_sweep.py](../profile_sweep.py) | **Run on the GPU 2026-12-24 for the quasar and TNG's size, 2026-12-25 for `--scenes bins`** (needs FSPS, `SPS_HOME`, once, to build its table). Which part of a leapfrog step takes the time, by knocking out one at a time; the leaner kernel and coarser metrics beside it. No sampling, a few minutes. `--fit WORKDIR`: other fits. | stage 1 of the mocks, or of the fits given → `tests/misc/profile_sweep_<device>.png`, `.json` |
| [slides_test.py](../slides_test.py) | **Run on the GPU 2026-12-24 and 25 for the galaxy, the quasar and the three AGN host fits (history).** About 35 min: 16 chains at β = 1 from a finished ladder, HMC alone and with slides, for equal times. Reading rule in the header; `--report` scores the saved run again with safer errors and against the ladders. | a finished dev ladder (read only) → `tests/misc/slides_test_<scene>.png`, `.npz`, table |
| [light_test.py](../light_test.py) | **Summed light: run on the GPU 2026-12-25 for the galaxy, the quasar and the AGN host's map and point fits. Proposed: `galaxy --coordinate flux --stages auto`**, about 20 min, rehearsed on the Mac. The averaged metric with slides, against that script's two arms and the ladders; every pixel in flux instead of summed light, and the pilot picks the integrator. Also prints the slope check of the new chains and of the ladder. | the same ladder, `slides_test_<scene>.npz` → `tests/misc/light_test_<scene>.npz`, table |
| [agn_host_science.py](../agn_host_science.py) | **Map, point and none run on the server by 2026-12-25; `--run 2` not yet. `--sfh map` (its own SFR ratios in every pixel, no scattered light) proposed, rehearsed on the Mac's stand-in 2026-12-25.** The AGN host's science fits with a binned SFH, one ladder each, resumable; same data and error floor in all, so `compare_chi2.py` can compare them. | the earlier fit's folder (`--setup`, read only) → `tests/agn_host_science/<fit>/`: ladder, `figures/`, `results.txt` |
| [compare_chi2.py](../compare_chi2.py) | **Run on the server's CPU 2026-12-25 for the three AGN host fits (history).** Absolute chi^2 of several fits to the same images, per band and per pixel: does the map of scattered light fit the AGN host better than the point or no scattered light, and where? No sampling; reading rule in the header. | finished folders in `tests/agn_host_science/` (read only) → `tests/misc/compare_chi2.png`, `.npz`, table |
| [overnight_tests.sh](../overnight_tests.sh) | **Run 2026-12-24/25, 9.4 h; steps 5b none, 6a and 6b did not fit.** All waiting GPU tests one after the other: the report on the galaxy, the new sampler on the galaxy and the quasar, slides on the quasar, the binned profile, then both on the finished AGN host fits (their own sampler is the baseline, their ladder the reference). A failed step does not stop the rest. | finished ladders (read only) → `tests/misc/overnight/summary.txt` and one log per step |
| [make_new_env.sh](../make_new_env.sh) | **Used on the server 2026-12-24.** A separate environment with the newest JAX (mamba or conda; CUDA 12 and cuDNN 9.10.2 for the GTX 1080 Ti), checked at the end. | → environment `spased-new` |

## Emulator gradient (to run on the GPU server, 2026-12-22)

| Script | Status and purpose | Inputs → outputs |
|---|---|---|
| [bench_fast_emulator.py](../bench_fast_emulator.py) | **Run on the GPU 2026-12-23; run it again for the new arm "pipeline" (2026-12-24), what the library now does.** `python scripts/bench_fast_emulator.py [WORKDIR ...]`, about a minute, no sampling. Likelihood gradient of 16 chains with every axis per pixel ("now"), with slopes carried forward, and with shared parameters looked up once (with and without a loop): both mocks and a TNG-like scene. | stage 1 of both mocks, or of the fits given → `tests/misc/bench_emulator_<device>.png`, `.json` |

## Starting points (finished 2026-12-22)

| Script | Status and purpose | Inputs → outputs |
|---|---|---|
| [compare_init.py](../compare_init.py) | **Run locally 2026-12-22.** `python scripts/compare_init.py galaxy` or `quasar` (3–5 min). Stage 3 with and without the full optimisation, a flat start and the emulator look-up (parked). No sampling. | the mock's `data/` → `tests/mock_<name>/init_comparison/` (`maps.png`, `residuals.png`, `summary.png`); `before_fix/`: before the stage 3 fixes |

## Mock galaxy scripts (`tests/mock_galaxy/`, standalone; run on the server from that directory)

Stages 1–3 and arms A / B come from `nbs/02 Fitting.ipynb` (workdir `fitting/`). Each script prints one pasteable report.

| Script | Status and purpose | Inputs → outputs |
|---|---|---|
| [compare_arms.py](../../tests/mock_galaxy/compare_arms.py) | **Run 2026-12-18 (A vs B; `--kernel` run).** Per arm: rounds, readiness looks, cost, τ profiles; posterior per summary (16), arm differences in MC errors, recovery. `--kernel`: per-rung frozen kernel, pilot vs production acceptance by quarter. | `fitting/nrpt_arm{A,B}_seed0.pkl` → printout |
| [truth_check.py](../../tests/mock_galaxy/truth_check.py) | **Run 2026-12-18.** Emulator vs exact vs generator at the truth; χ² per band and continuity for truth / reference / draws; stored vs recomputed V; KS prior → posterior. | `fitting/` stages 1–3, arms → printout |
| [repeat_runs.py](../../tests/mock_galaxy/repeat_runs.py) | **Run 2026-12-18 (reliability test 1).** **`--arm log` run 2026-12-22; `--arm log-half-t` (another dust prior) next, commands in its header.** `prepare`: copy stages 1–2 to `fitting_repeat/`, stage 3 `dynesty_dispersed` with 2 starts; `run`: four NRPT runs (starts × seeds 1–4, arm A's settings), resumable, campaign progress bar. **`run --arm log --sweeps 8192 --cap-hours 4`: given for the server 2026-12-22** (same starts and seeds, SFH times in log, no `prepare`). | `fitting/` → `fitting_repeat/nrpt_start{s}_seed{k}.pkl`, `repeat_runs.json` |
| [cascade_replay.py](../../tests/mock_galaxy/cascade_replay.py) | **Run 2026-12-18: runaway instability, not trapping.** Replay of cold-rung trajectories with each run's exact frozen metric (from stored moments): per-step energy error, momentum norm, collisions; wall sequence of the worst drift; eps/2, eps/4 at fixed eps L; forward-reverse error; `--x64`. GPU, minutes. | `fitting/`, `fitting_repeat/` (stages 1, 3; checkpoints) → printout |
| [reproducibility.py](../../tests/mock_galaxy/reproducibility.py) | **New verdict 2026-12-22 (`agreement.py`: centres within 0.5 sd, widths within 30%); reruns read finished runs only.** Under the old rule, 2026-12-18: G4 fails. Per-run means, draws per run, pairwise gaps, kernel health by quarter, χ² on a common scale; recovery pooled. `--arm`, `--seed-offset` (2026-12-18) for the remedy runs. | `fitting_repeat/` → printout |
| [calibration_screen.py](../../tests/mock_galaxy/calibration_screen.py) | **GPU screen completed 2026-12-20 with 16 passes and 2 unresolved. Saved results before exit 1.** Stage (b) of the [stiffness design](../../todo/stiffness_remedy_design.md): the shared rule (`spased.dev.step_calibration`, statuses, paired objective) on one block of each run's recorded cold states; held-out capped fallback on later blocks (exact rate bounds vs `--max-runaway` + finite positive movement; Fisher p diagnostic; typical / stiff tables; stable per-run streams), coverage from exactly the eigenpairs behind the bound, unresolved counts, cross-tabs by coverage and curvature; separate cross-run stress check; `calibration_screen.pkl`; exit 1 unless every run-block passes. GPU, minutes per run. | six checkpoints → printout, pkl |
| [retry_strata.py](../../tests/mock_galaxy/retry_strata.py) | **Run 2026-12-20: like-for-like retry count = capped verdicts; uncapped and adaptive stall in stiff states.** CPU follow-up to `--replay-retry` (five-way replay done 2026-12-20): (1) the retry arm's first-stage runaways by outcome (rescued, no retry, retry failed, rejected with / without the ghost running away) and two runaway counts with the screen's rate verdict: current (unrescued) and like-for-like (final trajectory failed); (2) per arm, runaway %, accepted % and movement per leap relative to capped (per summary; the replay saved no variances) by the screen's λ terciles, stiff and beyond-coverage strata; `--detail` per block. Descriptive; locates only. `python tests/mock_galaxy/retry_strata.py` on the server (forced to CPU). | `calibration_screen.pkl`, `calibration_retry.pkl` → printout |

`compare_arms.py` and `cascade_replay.py` stay because `reproducibility.py` and `calibration_screen.py` import them,
`truth_check.py` because `repeat_runs.py` does. The other 2026-12-18 diagnostics (ladder profile, kernel attribution,
stiffness, tau, dust floor) are in `scripts/archive/tests/mock_galaxy/`.

## Stiffness remedies (`scripts/stiffness/`, [design](../../todo/stiffness_remedy_design.md))

For the adaptive replay change, run the five adaptive cases and the paired replay/resume test on the GPU server.
Skip cases already passed on the same code.

```bash
bash scripts/stiffness/run_tests.sh -k 'test_adaptive_replay or test_paired_retry_replay_and_resume'
```

Without a filter, `run_tests.sh` selects the full stiffness suite. Use `--sw-reset` to clear the stepwise resume point.
`bash scripts/stiffness/overnight.sh [stages]` defaults to `MAX_RUNAWAY=0.05` (user, 2026-12-20); `TOY_CAP_HOURS` (default 3) caps `toy_run`.
Any non-zero exit stops the sequence. The default sequence runs health →
screen → toy_preflight → toy_timing → toy_control → toy_run → toy_score. Both scripts run with
`--xla_gpu_deterministic_ops=true` (user 2026-12-20: the server GPU varies between identical runs without it). For the toy, inspect the validation verdicts with
`grep -E '\[toy\]|NOT PASSED' scripts/stiffness/out/logs/toy_run.log`. The per-statistic results are in
`scripts/stiffness/out/toy/scores.pkl`. The retry production failure counts in the score cover the first stage.
Generate with `GRID_N=3 PIXEL_SCALE=0.6 bash scripts/stiffness/overnight.sh reduced_generate`. Review the
scene, then use `GRID_N=3 PIXEL_SCALE=0.6 bash scripts/stiffness/overnight.sh reduced_fit dynesty_funnel dynesty_reduced`.
The separate `reduced` stage compares baseline and capped. The full-mock four-run test for one arm only when named: `mock:capped` or `mock:retry`. Logs in
`scripts/stiffness/out/logs/`. Driver: `nrpt_physical` VERSION 2026-12-20c (retry validation counts final-trajectory failures) `step_ceiling`, `production_fill`, `validation_max_runaway`; kernels
`physical_kernel.make_retry_kernel`, `make_involution`, `make_affine_kernel(return_proposal=True)`; tests
`tests/dev/test_step_ceiling.py`, `tests/dev/test_stiffness_review.py`, `tests/dev/test_stiffness_followup.py` (the reviews' probes and regressions).

| Script | Purpose | Inputs → outputs |
|---|---|---|
| [calibration_screen.py](../../tests/mock_galaxy/calibration_screen.py) with [adaptive_replay.py](../../tests/mock_galaxy/adaptive_replay.py) | **GPU replay complete 2026-12-20.** Run `bash scripts/stiffness/overnight.sh screen_retry` separately after the screen saves its results, even on exit 1. Compare uncapped, capped, retry, fixed and adaptive steps. Resumes by block and replaces older three-way replay results. The screen verdict stands. | Original checkpoints and `tests/mock_galaxy/calibration_screen.pkl` → `tests/mock_galaxy/calibration_retry.pkl` |
| [toy_arms.py](../stiffness/toy_arms.py) | **Stage (d) scored 2026-12-21, ranking withheld.** `preflight` (reference occupancy, λ spread), `timing` (matched total-time lengths), `control` (filling on / off from one frozen state), `run` (none / capped / retry × seeds 1–4 at the precommitted lengths), `score` (statistic-specific errors vs the exact reference, efficiency across seeds, mechanism by entering curvature; exercised only if baseline failures concentrate in stiff states; eligible runs only, ranking withheld if incomplete; checkpoints checked against version + settings) | funnel (`tests/dev/nrpt_targets.funnel_target`, reference `tests/dev/funnel_reference.py`) → `scripts/stiffness/out/toy/` |
| [toy_transport.py](../stiffness/toy_transport.py) | **CPU analysis complete 2026-12-21.** Run `python scripts/stiffness/toy_transport.py` for local movement of s, excursions, round trips and cold renewals. Uses the NRPT and scoring modules. | `scripts/stiffness/out/toy/<arm>_seed<k>.pkl` → `transport.pkl` in the same directory |
| [reduced_mock.py](../stiffness/reduced_mock.py) | Stage (e) setup. `--generate --grid-n 3 --pixel-scale 0.6` bins all ten bands with matching PSFs and noise. `--fit` runs stages 1–3. CPU tests passed, server generation pending. | → `tests/mock_galaxy/data_reduced_n{n}/`, `fitting_reduced/` |
| [dynesty_reference.py](../stiffness/dynesty_reference.py) | `--target funnel` (validation vs exact draws → `out/dynesty_funnel3_status.json`; exit 1 on failure), `--target reduced` (NRPT log q + V vs the nested target at common states, box check, seeds, between-run scatter → `fitting_reduced/dynesty_status.json`; refuses without a passing funnel status with the same settings; truncated runs / duplicate seeds rejected; status bound to settings, file sha1, script version, model fingerprint; exit 1 unless usable) | → npz + status files |
| [reduced_arms.py](../stiffness/reduced_arms.py) | Stage (e) runs baseline and capped only (preflight / timing / control / run / score) on the reduced mock. Scoring refuses without a passing dynesty status (exactly its seeds, sha1 and fingerprint); broad contrasts in the summaries | `fitting_reduced/` → `fitting_reduced/arms/` |
| [common.py](../stiffness/common.py), [scoring.py](../stiffness/scoring.py) | Shared settings (`MAX_RUNAWAY` from the environment), mechanism and stiff-failure checks, timing / lengths (infeasible flagged), checkpoint provenance, filling control; statistic-specific scoring (quantiles: indicator variance × Hall–Sheather sparsity), eligibility, across-seed efficiency | — |
| `tests/mock_galaxy/repeat_runs.py --arm capped\|retry --seed-offset 4` | Stage (f): the four-run test with one remedy (fresh seeds 5–8); provenance check of existing checkpoints; `reproducibility.py --arm … --seed-offset 4` gives a verdict only with all four prescribed runs matching version + settings, eligible, full length, every summary; never an automatic PASS ("PENDING REVIEW" until the pairwise criterion is agreed) | `fitting_repeat/` |

## NRPT development cells (`spased.dev.nrpt_physical`)

| Cell | Status / how to run | Inputs → output |
|---|---|---|
| [scene_target_cell.py](scene_target_cell.py) — S0 | **Active (2026-11-23).** 2026-11-25: `BUILD_BANDS = False` (default) skips the tempered preconditioner bands (identity band): NRPT and the physical-coordinate cells do not use them; True only for SMC in its default `coordinates="sampler"`. The scene target for the development samplers and after-run cells (`target`, `theta_ref`), split out of the parked SMC cell's [S0] (identical build, no slices). GPU, a few minutes. | notebook setup + stages 1-3 → `target`, `theta_ref` |
| [nrpt_physical_cell.py](nrpt_physical_cell.py) — N | **Toy passed 2026-11-19 (history); TNG run with patch 2 stopped in round 8 at ~25 s per sweep (2026-11-20); clean TNG run with resident L-sorted slots finished 2026-11-23: 6.74 h, N 98, Λ 48.1, cold ESS ~70–205 per summary (history).** NRPT with the shared physical kernel (`spased.dev.nrpt_physical`, design todo/nrpt_shared_kernel.md): [N0] settings (Pigeons-default rounds / initial N, cap 7, M1, memory settings), [N1] resumable run with a wall cap (round lines: N, Λ, local acceptance, build and transfer time), [N2] report (round trips, pair rejection, cold-rung τ and ESS per total hour), [N2b] the last warmup round per rung (where Λ sits in β, acceptance, eps, L), [N0s] a second start from a finished run's hot-lineage state (TNG run 2026-11-23/24 → `nrpt_physical_start2.pkl`, finished: 5.60 h, N 93, Λ 48.4), [N2s] its reading against the first run (β = 1 of both, per-rung origin / young fraction / acceptance by production half, warmup conversions), (2026-11-25a: [N0] has `step_limit="none"` and `fill=True`, lockstep filling) [N2s-any] the same question without a benchmark label (any image, e.g. the AGN host: β = 1 summaries of both runs with ESS and the shift's Monte Carlo sd, per-rung origins / tage / V against run 1's nearest β), [N2d] production vs last-round acceptance per rung (runs before VERSION 2026-11-23a only; from 2026-11-23b production starts after the last pilot half with ladder, metrics and steps frozen, and [N2] prints τ by three estimators and the cost per sweep by component for every round's pilot / tuned half and production). Toy first, then TNG. | notebook setup + stages 1–3 + toy cell [S0] (`target`) → `WORKDIR/nrpt_physical.pkl` |
| [nrpt_front_cell.py](nrpt_front_cell.py) — F | **Written 2026-11-23, not run.** Options 1 and 2 after the TNG origin-memory finding. [F0] fronts without labels (`nr.ladder_split`: bands no replica traverses vs the independent-swap null; p0 read by the user), [F1] lineages at the front (`nr.lineage_sides`), agreement with [O3]'s label if present, V separation of the lineages (multicanonical feasibility), [F2] design + cost of the fixed-β chains (hot lineage at the first cold-only rung / log-midpoint / β 1, cold lineage at the last hot-only rung; production length), [F3] run (GPU, resumable, `nr.run_fixed_beta`: the frozen production kernel per rung, no swaps), [F4] decay vs persistence per chain (RMS z over all summaries vs the rung's production envelope). Pre-stated reading in the header. CPU tests first: `pytest tests/dev/test_nrpt_physical.py -k "ladder_split or fixed_beta"`. | `N_PATH` + [S0] `target` (+ [O3] `young`, optional) → `WORKDIR/nrpt_front_fixed.pkl`, printout |
| [nrpt_result_plots_cell.py](nrpt_result_plots_cell.py) — R | **Written 2026-11-24.** The pipeline's result plots for a finished NRPT dev run: [R0] one rung's states as a `Result` labelled exploratory (`RUNG=None`: the cold rung's production record, ~100 states; `RUNG=k`: rung k's production snapshots + final state, e.g. either side of a front), [R1] `plot_maps`, `plot_sed`, `plot_thumbnails`, `plot_corner` (cold record only). GPU briefly: not during an [N1] call. | `N_PATH` + stage 1 `prepared`, `config`, WORKDIR → figures |
| [qso_mock_readiness_replay_cell.py](qso_mock_readiness_replay_cell.py) — R | **Written 2026-12-17, not run.** The readiness statistics (`spased.dev.readiness`, todo/nrpt_readiness.md) replayed on the quasar's saved warmup: [R1] round 10's final pilot at the cold band's rungs with the frozen cold slot's source (fully reconstructed: drift, variance / correlation change, information, centre displacement g and spread change h); [R2] rounds 8-9 within-rung per half at the top rung (sources not stored). Diagnostic only; evidence for the first operating point. CPU, seconds. | `st_n` (record_warmup), `todo/qso_mock_cold_checks.py`'s `coll`, `lab_a` → printout |
| [psf_bspline_check_cell.py](psf_bspline_check_cell.py) — P | **Written 2026-11-24, not run.** Parametric AGN (todo/parametric_agn.md): does the point source's quadratic B-spline deposition (extra variance 1/4 model px²) matter at this quasar's brightness? [P0] per band: PSF FWHM in model pixels, 0.25 / σ², peak drop on the observed grid, χ² of B-spline vs exact point at the flux matching the data's peak (host included: an upper bound). CPU, ~1 min. | pipeline notebook `prepared` (stage 1; model with params["parametric"]), optional `initial` (stage 3: its centre) → printout |

Cells these entries mention that are no longer here (`smc_standalone_toy_cell.py`, `tng_origin_memory_cell.py`,
`scalable_metric_tng_probe_cell.py`, ...) are in `scripts/archive/cells/`.
