# Pipeline rework proposal: six stages, notebook setup, and a sampling config

Proposal revised **2026-10-21**; **implemented 2026-10-21/22** (agent). Items are
marked **[done]**, **[partial]** (with what is missing) or **[not done]**. "Done"
means written and syntax/static-checked: nothing was executed locally (JAX, h5py,
dynesty and FSPS run on the server only), so every item still needs the server test
suite and a first run of `nbs/09 Pipeline example.ipynb`. This document does not change
the sampler, authorize runs, or supersede the scientific work order in
[new_plan.md](new_plan.md).

## Reference notebook and organization

[example_pipeline.ipynb](example_pipeline.ipynb) is the reference for the intended
Jupyter workflow. It preserves the user's order: `ObservationSet`, model components,
parameters, spatial priors, emulator, integrated fit, initialization, warmup,
exploration, and sampling. Observation and model setup are subsections of **stage
1**, keeping six inference checkpoints. The notebook is a design proposal with
illustrative code and an execution guard, not an implemented tutorial.

**[done]** Use its public names consistently: `ObservationSet`, `Model`, `ModelComponents`,
`ContinuityPrior`, `RadialDecayPrior`, and final `FitResult`. Rename definitions and
all uses across library code, imports/exports, tests, scripts, documentation and
notebooks in one rework. Remove obsolete definitions and import paths; do not add
compatibility aliases, deprecation wrappers or shim modules. Update the user's old
notebooks as part of that work. Saved objects tied to removed class names must be
regenerated or re-saved under the new definitions, rather than retaining obsolete
classes solely for unpickling. Numerical implementations remain single-source.

### Reference design decisions

| Topic | Specification |
|---|---|
| **[done]** Observation calibration | Require a flux-unit convention and 1σ uncertainty in the same units; require an AB zeropoint only for instrumental units. Background subtraction, masks, alignment and footprint are explicit. |
| **[done]** Observation/model separation | `ObservationSet` stores native images and PSFs without requiring the model pixel scale. Prepare model-grid quantities once the model grid exists. |
| **[done]** Thumbnail annotations | Magnitudes describe the unmasked aperture/footprint. Nonpositive flux is shown as flux/error; PSF ellipses have an explicit measured or circularized FWHM convention. |
| **[done]** Public names | Replace `JaxSceneModel` → `Model`, `SpectralModel` → `ModelComponents`, `GMRFPrior` → `ContinuityPrior`, and `RadialAGNPrior` → `RadialDecayPrior` everywhere. No old-name compatibility layer. |
| **[done]** Continuity scale | `ContinuityPrior(pixel_sigma={...})` takes absolute widths in the physical units of each parameter: e.g. 0.1 dex for `logmass`, 0.2 for a fitted linear ratio. No implicit prior-width or fractional-value interpretation. |
| **[done]** Spatial-prior coverage | At most one spatial prior per parameter for the standard pipeline, in addition to its scalar prior/bounds. Validate unsupported overlaps before fitting. |
| **[done]** Radial prior | Pull amplitudes toward an explicit off value with increasing distance. This is not an exponential surface-brightness law; radius/centre use model pixels. |
| **[done]** Model initialization values | Fixed `init` values are actual science inputs. Free `init` values remain valid provisional values until stage 3 replaces them, or become explicit starts with `method="configured"`. |
| **[done]** Emulator dependency | Construct `Model(..., spatial_priors=...)` first; build/load/validate the photometry emulator in `prepare_model`. |
| **[done]** Default spatial initialization | One actual maximum-likelihood dynesty sample, lifted to the grid, then fitted spatial amplitude maps with other parameters fixed. `InitializationResult` shows the adjusted state. Dispersed starts remain an explicit alternative. |
| **[done]** Result hierarchy | Every stage-result type and `OptimizationResult` inherits from the `Result` parent class. Shared methods check that the necessary predictions or samples exist. |
| **[done]** Numerical reporting | Step size is optional numerical detail. ESS is reported for named physical quantities with its estimator, never used for automatic thinning. |

**[done]** For continuity, use the physical penalty directly:

```text
log p_continuity = -0.5 * sum_over_neighbours(((x_i - x_j) / pixel_sigma)**2)
```

`pixel_sigma` is finite and positive; scalar-prior bounds do not rescale it. It is
the width of each neighbour-difference penalty, not the guaranteed RMS difference
in a coupled/fitted map. Scalar priors still determine support independently. The
notebook needs no `lambda` conversion or prior-quantile choice. Update the prior
sampling and numerical curvature calculations to consume the same physical
precision `1 / pixel_sigma**2`.

**[done]** When converting existing numerical examples, explicitly preserve their intended
physical smoothness: the old convention corresponds to `sigma = s / sqrt(lambda)`.
Do not carry an old dimensionless lambda over as a new physical sigma. This is a
one-time update of callers and saved settings, not a second public parameterization.
The reference notebook explicitly adopts the stated physical-unit widths.

## Recommended workflow

**Model → Integrated SED → Initialization → Warmup → Exploration → Sampling & results**

Each stage is one public function call and an opportunity to inspect a concise
report in Jupyter before continuing. The report should answer an astronomical
question with a few readable figures. Numerical details remain available for
investigation, but are not part of the default report.

**[done]** Use two places for user configuration:

- **A basic setup cell in the notebook:** observations, spectral model, fitted and
  fixed parameters, spatial priors, initialization, important run limits, and the
  physical quantities to show in reports. Initial maps can be ordinary arrays
  created in this or a later notebook cell.
- **A separate `sampling.yaml`:** detailed numerical choices, including rules for
  distinguishing or merging candidate solutions, adaptation, and stopping. Ship a
  fully documented default file; most users should not need to edit it.

**[done]** The notebook is the first configuration document; it does not require an additional
basic YAML file. Save the evaluated setup and the effective sampling settings with
results automatically, so a result can be reproduced without relying on which
notebook cells happen to be in memory.

Keep the existing global inference method behind this interface. Independent local
fits cannot replace the calculation of the relative probabilities of different
solutions. A simpler interface also does not establish that the current method has
passed the validation requirements in the active plan.

## What needs to change in the current pipeline

| Current behavior | Proposed change |
|---|---|
| **[done]** [`pipeline.py`](../spased/fitting/pipeline.py) describes five stages but exposes internal `init/explore/discover/heat/freeze/estimate/combine` transitions; [P2](../scripts/cells/p2_pipeline_agn_stages_cell.py) needs many cells and private helpers. | Six public calls with saved results and built-in notebook reports. Heating, split validation and probability calculations remain automatic. |
| **[done]** Model setup and emulator attachment live outside the pipeline in [notebook setup](../scripts/cells/notebook_setup_cell.py). | Keep the familiar Python model setup, but have stage 1 validate and save everything needed by later stages. |
| **[done]** Defaults are spread across `PIPELINE_SETTINGS`, [`PRODUCTION_SETTINGS`](../spased/fitting/production.py), [`jax_pt.py`](../spased/fitting/jax_pt.py), and notebook dictionaries. | Clearly separate notebook scientific choices from one documented sampling config; record every effective numerical choice. |
| **[done]** Integrated fitting, seed selection, lifting and amplitude fitting are combined. | Separate the fitted integrated SED from explicit, inspectable spatial initialization and subsequent warmup. |
| **[done]** [`integrated.py`](../spased/fitting/integrated.py) requires a square footprint, pixel-independent priors and Uniform/TopHat free-parameter priors for dynesty. Unsupported cases can fall back to a configured-state start. Dynesty is not declared in [`pyproject.toml`](../pyproject.toml). | Check support before running; never silently skip the requested fit or replace its priors. Package dynesty for the standard workflow. |
| **[done]** Storage defaults include `keep_every=5`, `sample_every=5`, and sparse full-state snapshots for discovery. | Save every completed sampling step by default, including full parameter states, with the phase and sampling distribution identified. (`SampleStore`, `replica_exchange(sweep_store=...)`.) |
| **[done]** Progress totals mix different kinds of sweeps, assume minimum settling, or count unused optimization iterations. | Show measured progress for a known current task; show elapsed time and remaining allowance for work whose duration is not yet known. |
| **[done]** The fitting guide still leads with local MAP/NUTS; P2 implements its own plotting, weighted quantiles, reference restoration and state loading. | One beginner notebook for this workflow, with science plots and saved-sample access supplied by the library. |

The tables below specify the **default report and required saved contents**, not a
catalogue of every available numerical diagnostic.

## Report conventions for all stages

Use observed wavelength in microns, flux density in a labelled astronomical unit,
positions in arcsec or sky coordinates, and physical parameter labels with units.
Use the same orientation, masks and parameter scales when comparing stages. Map
uncertainty is not the scatter between starting guesses.

In the basic cell, select **three to five physical quantities** for trace and corner
plots, and up to four spatial quantities for the default map page. Examples are
formed stellar mass, recent SFR, stellar age, dust attenuation and AGN luminosity,
where the model supports them. Define these explicitly: mass formed versus surviving
mass, the averaging timescale of SFR, the weighting of a mean age/attenuation, and
the wavelength and luminosity convention for an AGN. Do not invent an SFR from an
unrelated amplitude or label a fitted SFH timescale as a mass-weighted age. If the
user makes no selection, choose supported quantities and print their definitions
once. Keep all fitted parameters in the saved output regardless of this selection.

Images use the observation's native pixel grid and PSF. Data/model panels share a
colour scale within each band; residuals show `(data − model) / adopted uncertainty`
on a common, symmetric scale, initially −5 to +5 with out-of-range pixels marked.
For correlated noise, label these as per-pixel residuals; do not claim they are
independent standard-normal values. Masked pixels are clearly marked, not plotted
as zero flux. All reported photometry must use the stated footprint and mask.

**[done]** Each stage has a short closing line: **ready to continue**, **more work needed**, or
**cannot continue**, followed by the actual reason and next action. No routine dump
of temperatures, tuning parameters, classification scores, or directory contents.
A corner plot is limited to the selected physical quantities; a corner plot of all
pixel parameters is never a useful default.

## Stage 1 — Model and data (`prepare_model`)

**Question:** Are the data, spatial model and spectral approximation suitable for
this fit? No parameter fit has occurred yet.

| Deliverable | Explicit notebook report | Store in `01_model.h5` |
|---|---|---|
| **[done]** Images, masks and signal-to-noise | One paginated band mosaic: image above, per-pixel S/N below for each band. Overplot excluded pixels and the model footprint; label the band, pixel scale, PSF FWHM, integrated S/N and masked footprint fraction. | Flux and adopted uncertainty arrays, masks, PSFs, filter transmission curves, registration/coordinate information, pixel scales, units and error-floor treatment. Save the model grid as well. |
| **[done]** Observed integrated SED | Flux-density points with error bars over the model footprint, with a separate aligned strip of normalized bandpasses. No fitted curve. Show low-S/N or negative measurements on a scale that supports them; do not turn them into upper limits unless that is the data convention. | Integrated fluxes, propagated uncertainties, aperture/overlap weights, mask coverage and filter definitions. These are the exact inputs to stage 2, not independently remeasured photometry. |
| **[done]** Emulator accuracy by band | Small-multiple histograms of `100 × (emulated − reference) / reference` on independent validation models, with zero marked and median/95th-percentile absolute error annotated. For near-zero reference flux use an explicitly labelled absolute-error or observational-noise scale rather than unstable percentages. Show the configured accuracy requirement. | Validation parameter states, reference and emulated fluxes, error definitions and per-band results; emulator/table version, settings and reproducible reference to the actual tables. |
| **[done]** Model choices | A compact expandable table: parameter, units, fixed value or prior, shared or spatial, and spatial smoothing/prior. Above it print redshift treatment, grid size/pixel scale, and numbers of fitted shared/spatial fields. | Complete spectral components, ties, fixed values/maps, priors, spatial priors, parameter ordering and the evaluated notebook setup. Include numerical validity/support checks. |

The emulator comparison is against the full spectral calculation used by this
package; it does not measure uncertainty in the stellar-population physics. State
which range of models was checked. If no emulator is used, show one line saying so
and omit the histogram. If validation fails, show the failing bands and stop before
the fit rather than burying the result in a technical report.

**[done]** The current validator returns summary statistics; extend its saved output with the
individual validation errors or reproducible histogram data for the proposed plots.

**[done]** Compute integrated photometry once in this stage. Show image and integrated error
floors separately and prevent double application to already prepared uncertainties.
A non-uniform prior must not become uniform merely to permit the integrated fit.

## Stage 2 — Integrated SED (`fit_integrated`)

**[done]** This stage accepts `source="fit"`, a compatible saved-result path, or `None` for an
explicit skip. Save skipped status without claiming samples or a fit exist. The
report/storage table below applies when fitted or loaded. A loaded fit must match
data, aperture, model/prior specification and parameter order. Skipping requires a
complete custom or explicitly configured initialization at stage 3; never silently
substitute a configured state after a dynesty error.

**Question:** Can this spectral model explain the integrated photometry, and which
physical parameters are constrained?

| Deliverable | Explicit notebook report | Store in `02_integrated.h5` |
|---|---|---|
| **[done]** Fitted SED | Observed photometry, posterior median spectrum and 16–84% band, model photometry and bandpasses; a lower panel shows photometric residuals in uncertainty units. Use the same aperture and flux convention as stage 1. | All original nested-sampling parameter points, likelihoods, prior information and posterior weights; final live points and stopping information. Store equal-weight resampled draws as a convenience, never instead of the original weighted result. |
| **[done]** Physical constraints | One weighted corner plot of the selected three to five quantities, with prior limits or prior marginal curves. Annotate medians and 16–84% intervals; flag accumulation at a prior boundary. | Names, units, definitions and derived values for the saved samples; effective one-zone priors, including priors on total amplitudes. |
| **[partial]** Fit completion (nested-sampler restart: not checkpointed; an interrupted run restarts with the same seed, recorded) | One line: stopping requirement met or stopped at a limit, number of likelihood evaluations and elapsed time. Mention any conspicuous photometric mismatch or prior-boundary result alongside the relevant plot. | Evidence and uncertainty, stopping requirement and achieved value, stop reason, random state and nested-sampler restart information. Save spectra/photometry for the identified draws used in the report. |

A median spectrum is a pointwise summary, not necessarily the spectrum of a single
parameter vector. Compute model photometry from each draw, not by integrating the
median spectrum. Distinguish posterior uncertainty from observational error.

For image fitting this is an **integrated-light model check and source of initial
values**. Its evidence and apparent solutions do not give the relative probabilities
of spatial solutions. A one-zone prior on total mass is not automatically the prior
induced by per-pixel masses: record the chosen approximation explicitly. An
integrated-only analysis can finish here with its own valid one-zone posterior.

## Stage 3 — Spatial initialization (`initialize_model`)

**Question:** Do the amplitude-adjusted starting maps describe the images well
enough to begin warmup?

**[done]** The default is **`dynesty_best_fit` with `refine_amplitudes=True`**:

1. Select one actual saved integrated parameter sample with the highest finite
   likelihood. Do not select the largest posterior-weight sample or combine
   marginal medians. Record the sample identifier and selection criterion.
2. Use its shared values and initially uniform non-amplitude spatial fields.
   Divide total linear amplitudes by the number of model pixels; subtract
   `log10(n_pixels)` for logarithmic amplitudes. For example, total `logmass=10`
   on 100 model pixels initially gives `logmass=8` per pixel.
3. Fit the free spatial amplitude maps against the resolved image likelihood with
   all configured priors, keeping shared parameters and non-amplitude fields
   fixed. Select amplitude fields from the spectral components' declarations.
   This is amplitude-only refinement, not a full-model MAP fit or pure least squares.
4. Return an `InitializationResult` with both original and adjusted states. Its
   default report and predictions use the adjusted state, which warmup consumes.

| Deliverable | Explicit notebook report | Store in `03_initialization.h5` |
|---|---|---|
| **[done]** Amplitude-adjusted starting maps | Map page of adjusted amplitude fields and selected unchanged fields, labelled **amplitude-adjusted initialization**, with physical units. Default start count is one. | Selected integrated sample identifier/likelihood, complete original lifted and adjusted states, parameter ordering, units and refinement settings. |
| **[done]** Starting model versus data | Data, adjusted model and residual mosaics; integrated SED and residuals evaluated at the adjusted state. | Predictions and likelihood/prior values before and after refinement, with masks and state identifiers. |
| **[done]** Refinement outcome | Selected shared/total quantities, elapsed time and stop reason. Flag failed/capped refinement without calling it converged. | Objective, adjusted amplitude fields, held-fixed parameters, optimizer outcome and requested/actual start counts. |

**[done]** The unadjusted state remains available through
`initial.plot_maps(state="before_refinement")`; it is not the default stage-3 map.
Neither before/after differences nor the optimized state define posterior
uncertainties. Numerical failure or a refinement cap must be visible before
proceeding; preserve all usable output and record what has not converged.

**[done]** Validate shape, component dimensions, finite values, parameter units, model-grid
convention and prior support before refinement. Reject invalid inputs rather than
silently clipping, normalizing or resampling them. If a divided total falls outside
its per-pixel prior, explain the conflict.

### Alternative starts and refinement control

- **[partial]** (selected draws are marked on the integrated corner plot in the session that selected them; the ids are saved, the marks are not redrawn after a restart) `dynesty_dispersed` explicitly selects multiple representative joint dynesty
  draws; `n_seeds=8` is the count for this option only. Mark selected draws on the
  integrated corner plot, refine each separately when enabled, and retain them.
  Representatives are not necessarily distinct physical solutions or their weights.
- **[done]** `custom` takes a complete dictionary of free shared values and spatial arrays,
  or a list of complete dictionaries, directly from Jupyter. No upload is needed.
  Missing free values are errors and fixed/tied values cannot be overridden.
- **[done]** `configured` uses the model's `init` values but still validates and reports them.

Both dynesty choices require a fitted or compatible loaded integrated result.
`custom` and `configured` permit an explicitly skipped integrated fit. The visible
`refine_amplitudes` setting applies to the chosen method; it defaults to `True`.
Users who want supplied maps preserved exactly explicitly set it to `False`.
Always save custom input values before any adjustment. A full-model MAP is not a
mandatory part of initialization.

### Starting models and the temperature ladder

**[done]** The default single adjusted state seeds one interacting temperature ladder, not
one temperature or a replacement for the full global sampler. Hotter states use
suitable prior-derived draws, and colder states reuse the supplied start. When
multiple starts are explicitly requested they are used cyclically. The number of
temperatures is adapted independently of the number of starting models.

| Quantity | What it controls |
|---|---|
| Initialization method | One best-fit start by default; optional dispersed/custom starts. |
| `n_seeds` | Number of representative starts for `dynesty_dispersed` only; does not multiply default best-fit starts. |
| Number of temperatures | Simultaneous sampling states in one ladder, exchanging configurations. |
| Independent repeated fits | Separate ladders for reproducibility checks; not determined by the initialization count. |

Stages 5 and 6 may launch discovery or restricted calculations as required to
identify solutions and estimate their probabilities. Those remain real additional
work and belong in the cost projection, not one automatic full fit per seed.
Independent repeat-run validation requirements remain unchanged. The single-start
choice is the requested interface default; its exploration performance still needs
assessment under the existing scientific gates.

## Stage 4 — Warmup (`warmup`)

**Question:** Has the sampler adjusted to this model well enough to start exploring,
and what is the likely computational cost?

| Deliverable | Explicit notebook report | Store in `04_warmup.h5` |
|---|---|---|
| **[done]** Movement of physical parameters | One trace figure: selected physical quantities against completed step or elapsed time at the ordinary, untempered likelihood. One ladder gives one such trajectory, not one per initial model; distinguish separate full-run repetitions by colour only if they actually exist. Add a panel for total image-fit χ² divided by the number of used pixels, explicitly labelled **χ²/pixel**, not reduced χ². Mark adaptation changes. | Full parameter states at every completed step for every active run/temperature; step/time/run/temperature identifiers, likelihood/prior values and selected physical quantities. Mark all these samples as warmup. |
| **[done]** Numerical readiness | Print whether warmup finished and whether unreliable numerical steps remain. If present, mark those steps on the trace plot and state how many occurred out of how many attempted steps in the final adaptation interval. Explain that these are numerical failures, not rejected astrophysical models. | Numerical failure flags/counts and the adaptation completion checks, with the actual interval used. Keep final states and the complete frozen sampler/restart information. |
| **[done]** Cost | A small table: elapsed preparation/compilation time, elapsed warmup time, measured minutes per 100 steps, and estimated next-stage time range with its assumptions. No claimed time to convergence. | Measured timings, workload sizes, hardware/precision information and the assumptions behind the projection. |

Only plot trajectories at the ordinary likelihood on the main physical trace
figure; do not mix deliberately heated distributions into it. Warmup traces are
not posterior constraints and apparent flatness does not establish convergence.
Do not print all temperatures, step sizes, matrix properties, acceptance fractions
or trajectory lengths by default. Their settings/state must still be saved so the
run can continue correctly.

**[done]** The requested adapted step size can be an expandable item: the ordinary-likelihood
value and range across temperatures. It is in sampler coordinates and has no direct
astrophysical scale; it is not a standalone quality threshold.

The cost screen belongs here and should reuse the same compatible warmup state.
Saving preconditioners alone is not equivalent to saving completed adaptation.
Finish before exploratory production begins. Later restricted calculations may
need their own settling once stage 5 has identified the relevant solutions.

## Stage 5 — Exploration (`explore`)

**Question:** Has the fit found substantially different spatial solutions, and is
there enough evidence to proceed to their probability calculation?

| Deliverable | Explicit notebook report | Store in `05_exploration.h5` |
|---|---|---|
| **[done]** Different solutions found | A compact pair plot of the selected physical quantities, coloured by candidate solution, and traces of these quantities for ordinary-likelihood runs. Label **exploration: relative probabilities not yet determined**. Plot occupancy is not a probability estimate. | Full parameter states at every completed step for all exploration, heating and confirmation runs; likelihood/prior, physical summaries, run/temperature/step identifiers and candidate assignment. |
| **[partial]** Astronomical differences (one page of maps, SED and residual mosaic per candidate; no interactive candidate selector) | For multiple candidates, a comparison page with representative spatial maps in the same units/scales, integrated SEDs, and band-by-band photometric residuals. Include a representative image-residual mosaic with a candidate selector. For one candidate, show its maps and residuals without a redundant comparison page. | The actual representative sample identifier for each candidate and its predicted images/SED. Store candidate definitions, validation results, and the information needed to assign later samples consistently. |
| **[done]** Readiness for probability estimates | One line giving the number of candidates, which could not be reliably distinguished, and whether any candidate still lacks adequate independent checking. If unresolved, name the affected candidate and the missing evidence. | Passed/failed/unassessed checks and reasons; any merged candidates, frozen region definitions and remaining work, plus complete restart state. |

Representatives are actual sampled states selected by a documented rule, not maps
made by averaging incompatible solutions. Their SEDs/residuals illustrate why the
solutions matter astronomically. They are not final parameter estimates.

Keep the current discovery, heating, confirmation and held-out split checks
internally. Use neutral labels such as A/B/C; benchmark labels must not inform the
algorithm. If a split cannot be tested, mark it unresolved; do not call it a valid
merge. If candidates are merged, the subsequent calculation must still establish
that their combined region is sampled adequately. Finding one candidate does not
prove that all possible solutions have been found.

## Stage 6 — Sampling and results (`sample`)

**Question:** What physical constraints can be reported, do the images and SED fit,
and are the remaining sampling errors small enough for the intended science?

| Deliverable | Explicit notebook report | Store in `06_sampling.h5` |
|---|---|---|
| **[done]** Physical posterior | One weighted corner plot of the selected quantities. A short table gives median, 16–84% interval and estimated error in the median due to finite sampling for those quantities. Label the latter separately from the astrophysical credible interval. | Full consecutive parameter states for all runs/temperatures, including settling, and all likelihood/prior values. Store a flag identifying which ordinary-likelihood states are eligible for the reported posterior; preserve ordering and repeated states. Store final sample weights, conditional-region labels, and derived quantities with definitions/units. |
| **[done]** Spatial constraints | For the selected fields: posterior median map and a separate uncertainty map showing half the 16–84% interval width. Use physical units; allow the user to select other fields/pixels without rerunning the fit. | Quantile maps and enough full parameter samples to reconstruct any fitted field or make pixel/aperture corner plots later. Keep reported map masks and definitions. |
| **[done]** Agreement with the observations | Data/model/residual mosaics in every band and an aperture SED with posterior bands and photometric residuals. Use posterior-predicted images, not the forward model evaluated at a vector of marginal parameter medians. | Predicted images, photometry and spectra for the identified posterior draws used in these plots; the draw-selection weights and all displayed summary arrays. Predictions for every stored state are not required if they can be recomputed. |
| **[partial]** Stability of the inference (windows recompute the complete combination; window error bars are rough, bootstrap weight realizations are summarized as quantiles, not stored) | For the selected physical quantities, compare estimates from independent repetitions where available and consecutive eligible sampling windows, with error bars. For multiple solutions, add a probability-versus-sampling-time plot with uncertainty bands and final probabilities. Recompute the complete combination for each displayed window; do not reuse final weights to make an earlier estimate appear stable. | Window boundaries, repeat identifiers, probability estimates and uncertainty realizations, per-sample weights and their components, finite-sampling error estimates and methods. Store any unresolved or omitted probability contribution and its bound. |
| **[partial]** Final assessment (posterior emulator check reports per-band worst Δ/σ and ΔlnL, not histograms) | Print saved posterior-step count, effective sample sizes for named selected quantities (or “not yet measurable”), whether physical estimates and relative probabilities meet the declared precision/checks, and any remaining limitation. When using an emulator, repeat the band-error histograms on representative posterior states; show failure or inadequate checking plainly. | Overall and individual check results, posterior emulator-validation states/results and any justified correction weights, runtime totals and restart state. Record whether results describe the reference model or its emulator approximation. |

**[done]** Use final sample weights for every posterior plot, map, corner plot and export.
The existing [`plot_scene_sed`](../spased/plotting/sed.py) does not take weights
explicitly; update its implementation to use sample weights, or perform documented
weighted resampling in the shared result plotting method.
The probability of a candidate is not its fraction of exploration samples.

A large raw sample count is not a claim of many independent measurements. Estimate
sampling error using the time ordering and correlations, separately from uncertainty
in the candidate probabilities. For example, use time-block resampling of eligible
steps with the probability calculation repeated to estimate error in a median;
record the method and test it on known examples before exposing it as a precision
claim. Where a diagnostic cannot be estimated reliably,
report **not yet measurable**, not zero. Do not compute a standard multi-chain
convergence statistic by treating different temperatures or different restricted
solutions as interchangeable chains. Short stable-looking traces are insufficient
on their own. Effective sample size can be inspected for specific quantities, but
is neither the main scientific result nor a storage rule.

**[done]** If relative probabilities or coverage remain unresolved, save all samples and show
clearly labelled conditional results. Do not present a normalized global corner
plot or global uncertainty map as final. Even a single-candidate case must pass
applicable sampling checks; removing the current single-set shortcut is a proposed
behavior change requiring validation. Final posterior emulator checks supplement,
not replace, stage 1's wider validation; per-band agreement alone does not prove
that an approximate high-dimensional likelihood is adequate.

## Common result utilities, with appropriate statistical limits

**[done]** Implement `Result` as the parent class of **all** result subtypes:

```text
Result
├── ModelResult
├── IntegratedResult
├── InitializationResult
├── OptimizationResult
├── WarmupResult
├── ExplorationResult
└── FitResult
```

The parent owns shared model/observation references, configuration, status,
read-only plotting/report helpers and saving/loading. Subclasses provide their
stage-specific data and reports while inheriting these common behaviors.
`InitializationResult` stores the pre-refinement and adjusted states and defaults
to displaying the latter. Optional standalone optimization returns
`OptimizationResult` with its explicit objective and termination reason.
Inherited plotting methods validate the available content: sharing a parent does
not give a point estimate posterior samples or credible intervals.

**[done]** The notebook's `plot_thumbnails(fine_grid=True)` adds an optional fourth-row layout:
data, band-specific PSF-convolved model on the fine grid, model integrated onto
observed pixels, and `(data − model_observed) / uncertainty`. Fine-grid and native
images have different pixel areas: display them in common surface-brightness units
or clearly distinguish per-pixel units/scales. Do not subtract a fine-grid image
from observed pixels. The native data/model/residual layout remains the concise
default; the four-row view is available when inspecting projection or PSF effects.

**[done]** `plot_corner(parameters=..., pixel=...)` compares parameters in one model pixel;
`plot_spatial_corner(parameter=..., pixel=..., neighbors=...)` compares one parameter
across nearby pixels using the **same sample indices**, retaining their correlations.
Both require eligible posterior samples and their weights. A one-zone result has
no spatial-pixel uncertainty, and a single initial/MAP state has no posterior corner
plot at all. Optimizer iterations and multistart scatter are not posterior draws.
Report unsupported requests with the result stage needed. Exploration comparisons
are labelled exploratory/conditional, not final credible intervals.

**[done]** Shared `plot_sed`, `plot_maps` and image utilities display a point estimate when
only one state exists and weighted uncertainty only for eligible posterior samples.
The source of the displayed state/representative is always explicit. This shares
useful plotting without attaching spurious uncertainty to intermediate results.

## Saved samples: no automatic thinning

**[done]** **Retain every completed sampling step by default.** This applies to warmup,
exploration, settling and final sampling, with their phases kept distinct. It
includes all active temperatures and restricted runs, not just a few precomputed
summaries. A sampling step here means the state after a complete sampler sweep,
not every internal leapfrog evaluation. Rejected moves leave repeated states;
keep those repetitions because they are part of the time series and its weights.

The current storage intervals have several purposes, including limiting the size
of full-temperature snapshots; this proposal does not assume they were all chosen
from ESS. Nevertheless, there should be no galaxy-dependent, hidden or ESS-based
thinning of the primary saved output. Correlation varies by galaxy and parameter;
discarding correlated draws does not create information. Plotting can display a
subset for speed, and users may export a smaller derived sample, while the full
stored run remains intact.

**[done]** For stages 4–6, save full physical parameter vectors, step/time, run and temperature,
phase, likelihood and prior, plus region membership where applicable. Stage 6 adds
posterior eligibility and weights. An export for a corner plot selects eligible
ordinary-likelihood samples and carries their weights; it never silently includes
heated or warmup states. A derived equally weighted export records how it was drawn.
Nested-sampling points in stage 2 retain their original unequal weights and are not
treated as consecutive MCMC draws.

**[partial]** (every sweep goes to appendable HDF5; the small per-sweep driver records (V, summaries, acceptance) are still also kept in the restart pickles) Use one logical HDF5 output per stage, with compressed, appendable arrays and
readers that can select parameters/pixels without loading the whole run. This is a
proposed storage format, not a requirement to serialize live sampler objects into
HDF5; implementation-specific restart files can sit alongside it. Save the arrays
needed to rebuild every report, rather than saving figures alone. Plots may also
be exported for papers. Required restart state is not an extra diagnostic report.

**[done]** Estimate disk usage before long runs. For example, 80 simultaneous states × 16,000
parameters × 1,000 steps × 4 bytes is about 5.1 GB for parameter arrays alone,
before compression and other arrays. Write in chunks and support moving the output
directory. If space runs out, checkpoint and pause; never silently discard steps,
reduce precision or increase a storage interval. Flush/checkpoint cadence controls
I/O and recoverable progress, not which completed steps are retained. Stages that
continue the same run reference existing step ranges so that output views do not
double-count or needlessly duplicate earlier samples.

**[done]** Every stage output also records the effective basic/sampling configuration, model
and input identities, parameter names/order/units, software versions, timing, stop
reason and references to prerequisite results. Large immutable tables may be
referenced with version/checksum and path; mutable notebook arrays are copied to
the run output. This is automatic saving, not a user map-upload requirement.

## Two configuration layers and the public API

### Basic configuration in Jupyter

**[done]** Scientific choices remain ordinary Python model/observation setup. A small
`BasicConfig` holds the additional user-facing choices. Examples below illustrate
the proposed interface, not executable APIs in the current package.

```python
# Basic setup cell: observations, spectral_model, params, grid and spatial_priors
# are constructed here using the package's ordinary Python objects.
model = Model(model_components, params, grid, spatial_priors=spatial_priors)
basic = BasicConfig(
    workdir="my_galaxy_fit",
    analysis="image",              # or "integrated_only"
    integrated_error_floor=0.02,
    integrated_prior_mapping=one_zone_priors,
    refine_amplitudes=True,        # default: adjust amplitude maps before warmup
    max_call_minutes=180,
    max_total_hours=10,
    seed=0,
    report_quantities=quantities,   # supported quantities with units/definitions
    report_fields=["logmass", "dust2", "logzsol"],
)
sampling = SamplingConfig.load_default()  # optionally load("sampling.yaml")
config = PipelineConfig(basic=basic, sampling=sampling)
```

The scientific model, observation error treatment, integrated-prior mapping and
report quantities are defined in the notebook, with no duplicate YAML versions.
Integrated source, emulator source and initialization method are explicit stage-call
choices saved into the evaluated basic configuration; they need not be repeated
in a second selector in `BasicConfig`.
A default basic setup cell/template should explain each choice without silently
choosing the user's astrophysical priors. Provide a separate runnable toy example.
The ten-hour example is a resource allowance, not a guarantee of convergence.

### Detailed sampling configuration

**[done]** Ship a commented `spased/config/sampling.default.yaml`. Users who need to alter
numerical decisions copy it to `sampling.yaml`; everyone else loads the packaged
default. Each field explains its meaning, unit, default and affected stage. The
complete file covers all effective numerical choices, including inherited driver
defaults. No separate `ladder_kwargs` dictionary is needed in the notebook.

An illustrative excerpt; the start count below applies only to optional dispersed
initialization. The default best-fit route always selects one integrated sample:

```yaml
schema_version: 1
integrated:
  nlive: 500
  dlogz: 0.1
  maxcall: null
initialization:
  n_seeds: 8                     # only for method="dynesty_dispersed"; default best fit uses 1
  seed_selection: posterior_representatives
  lift_maxiter: 300
warmup:
  rounds: [16, 32, 64, 128]
  step_adapt_sweeps: 64
exploration:
  n_explore: 1000
  n_disc_lanes: 16
  n_disc: 400
  min_candidate_lanes: 4
  splitting:
    msm_lag: 10
    tica_lag: 10
    n_micro: 60
    gap_min: 10.0
    min_component_share: 0.05
    acc_min: 0.98                 # held-out accuracy required to keep a split
sampling:
  chunk: 100
  min_settle: 300
  max_settle: 3000
  n_prod: 600
  overlap_min: 0.03
  anchor_tol: 2.0
  ladder_tol: 2.0
  dominance_tol: 0.003
  dominance_alpha: 0.00135
uncertainty:
  block: 50
  n_boot: 200
storage:
  save_every_step: true
  compression: lossless
```

This is an excerpt: the full default file must also contain heating/confirmation
rules, crossing/dwell rules, restricted-run scheduling, all kernel/adaptation and
emulator-validation settings, and restart/output options. The comments explain
which decisions affect whether candidates are kept separate or combined. The
current algorithm does not merge solutions by a simple distance in physical
parameter space; do not invent such a threshold as a cosmetic simplification.
An untestable split stays unresolved. These numerical defaults remain experimental
until the current science validation gates pass.

**[done]** Changing storage for a small plotting/export copy is allowed; the main run always
retains all steps under this design. Do not expose an automatic ESS-thinning mode.
Avoid duplicate controls across layers: an image error floor belongs to the basic
scientific setup; the held-out accuracy for keeping a split belongs to sampling.
Unknown keys or conflicting settings produce a clear error before computation.

### Six calls, following the reference notebook

```python
prepare_model(observations, *, model, workdir, emulator, config=None) -> ModelResult
fit_integrated(model_result, *, source="fit", config=None) -> IntegratedResult
initialize_model(model_result, integrated_result=None, *, method="dynesty_best_fit",
                 init_values=None, config=None) -> InitializationResult
warmup(initialization_result, *, config=None) -> WarmupResult
explore(warmup_result, *, config=None) -> ExplorationResult
sample(exploration_result, *, config=None) -> FitResult
```

**[done]** `ObservationSet` owns the native input bands and simple observation plots. `Model`
owns the spectral components, parameter layout, grid and spatial priors. Build it
before the emulator. `prepare_model` wraps the existing emulator builder/validator
and returns the prepared model plus its stage report. `emulator` explicitly selects
`"build"`, a compatible saved path, or `"none"`; this is an approximation choice,
not a silent performance override. The model's optional emulator constructor input
is for an already-built object, not a requirement to construct tables first.

Scientific inputs and run location are explicit required arguments. Initialization
defaults to `dynesty_best_fit`, with `refine_amplitudes=True` from basic settings;
alternative methods are explicit choices. Numerical settings come through config;
later `config=None`
inherits the saved configuration. Stage calls save their explicit choices without
requiring a duplicate matching selector in another config object. They reject
incompatible fitted/loaded prerequisites and never silently ignore changed inputs.

```python
prepared = prepare_model(obs, model=model, workdir=basic.workdir,
                         emulator="build", config=config)
prepared.report()

integrated = fit_integrated(prepared, source="fit")  # path to load, None to skip
integrated.report()

initial = initialize_model(prepared, integrated)  # single best fit + amplitude refinement
initial.report()  # adjusted maps, images and SED

adapted = warmup(initial)
adapted.report()

discovery = explore(adapted)
discovery.report()

fit = sample(discovery)
fit.report()
```

Alternative initialization replaces only that cell:

```python
# my_initial_values is a complete dictionary of shared values/spatial arrays,
# or a list of complete starting dictionaries, prepared directly in Jupyter.
initial = initialize_model(prepared, method="custom", init_values=my_initial_values)
initial.report()
# Other explicit choices: method="dynesty_dispersed" (requires integrated),
# or method="configured" (uses model init values; still validates/reports them).
```

To preserve custom maps exactly, first set `basic.refine_amplitudes=False` in the
configuration passed to initialization. Otherwise the default amplitude refinement
also applies to custom starts, with originals saved. The user can explicitly build
a complete custom dictionary from an integrated sample and replace selected maps,
but the initializer does not fill missing values
without that instruction. A complete configured/custom start makes the integrated
fit optional. No statistical fit is implied by a skipped stage. Initialization is
always validated even when replacement or refinement is skipped.

Reports are read-only and can be regenerated. Image, SED and eligible posterior
corner utilities select other parameters/pixels/apertures without rerunning the
sampler. Additional technical inspection remains available, not automatically
printed. A convenience runner should eventually call these same functions, not
implement a second workflow.

## Progress, continuation and revisions

**[done]** One updating display belongs to the active stage. During compilation show the
activity and elapsed time without a percent complete. For optimization count
completed starting guesses, not unused iterations. For a known sampling chunk show
actual steps completed and recent measured time remaining for that chunk. For
adaptation/settling show elapsed time, remaining compute allowance and what is
still being checked, without a moving global percentage.

Keep compilation separate from steady timings and account for changes in the
number of simultaneous runs. A chunk ETA is not an estimate of time to convergence.
For example:

```text
6/6 Sampling & results
Current block: 64/100 steps · about 2–3 minutes left in this block
Relative probabilities: one solution still needs more sampling
Elapsed this call: 42 minutes · total allowance remaining: 3 hours 10 minutes
```

**[done]** Save evaluated basic settings and resolved sampling settings separately, e.g.
`basic.resolved.yaml` and `sampling.resolved.yaml`, automatically alongside the six
stage outputs and restart files. Python arrays and component definitions are saved
with the model/initialization outputs rather than forced into YAML. These generated
records are not additional user-editable configuration files. Record the actual
choices made by automatic adaptation and use them when continuing.

**[done]** Calling an unfinished stage continues it; calling a completed stage reads its
saved result. Extending completed sampling is explicit. A changed model, prior,
likelihood or input invalidates the affected earlier results. A changed initial
map reuses the integrated fit but starts a new stage-3-and-later revision. Changed
warmup settings start from stage 4; changed discovery rules start from stage 5.
Changed plotting selections rerender figures only. Preserve earlier revisions
instead of deleting their results, and never silently ignore changed settings.

**[done]** Each result distinguishes **execution finished** from **scientific checks passed**.
If a budget, numerical error or unresolved candidate stops progress, save the work,
show the specific issue and name the next callable action. Budget exhaustion never
relaxes the scientific acceptance criteria. Apply budgets to initialization,
nested sampling, warmup and reporting as well as final sampling; checkpoint at safe
boundaries and state any unavoidable overrun. Do not add confirmation dialogs at
every routine stage boundary: the next notebook call is the user's decision.

## Implementation and acceptance criteria

This remains a proposal. A future implementation should first introduce the two
configuration layers and stage-result files, then separate integrated fitting,
initialization and warmup, then add the specified notebook reports and unthinned
storage. Keep the existing numerical method and validation checks unless a change
is explicitly identified and independently validated.

**[done]** The implementation must rename classes and related imports/exports/callers across
code, tests, docs, scripts and notebooks together, removing superseded definitions
rather than adding compatibility routes. Update serialized formats/version checks
accordingly. This document changes the intended design only; the actual repository
renames are part of that future implementation.

### Library review: redundancies, optimizations and simplification

Reviewed **2026-10-21**, against the current library as well as the earlier
[cleanup review](cleanup_review.md). This is a source-code review, not a performance
benchmark or an implementation. The observations below identify concrete places to
change; performance gains remain unmeasured. The existing scientific validation
requirements in [new_plan.md](new_plan.md) still apply.

#### First priority: complete and reliable stage results

| Current code and finding | Proposed change | Benefit and required check |
|---|---|---|
| **[done]** [`integrated.nested_draws`](../spased/fitting/integrated.py) returns equal-weight resampled draws and a few summary values, discarding the original dynesty samples, their likelihoods and weights. | Construct `IntegratedResult` from the original weighted samples, log likelihoods, log weights, evidence history and termination information. Equal-weight draws become an optional derived view. Select the default initialization from the saved sample with the highest log likelihood. | Makes the agreed best-fit start reproducible: resampling can omit that sample. Verify selection against the original dynesty result and reproduce weighted SED intervals after reload. |
| **[done]** [`integrated.fit_amplitudes`](../spased/fitting/integrated.py) returns fitted vectors and posterior values but drops the optimizer's success flag, message and iteration counts. It clips starts inside bounds and advances its progress bar through unused iterations. | Return the original start, amplitude-adjusted state, parameter changes and optimizer outcome through `InitializationResult`. Validate user starts before fitting; report any numerical adjustment at a bound. Count completed fits and actual iterations without treating an iteration limit as expected work. | Stage 3 can distinguish a usable initialization from an interrupted or failed adjustment. Check amplitude-only changes, preserved custom maps when refinement is disabled, and unsuccessful termination. Keep the existing single compilation shared across starts. |
| **[partial]** (full states are written once per sweep to HDF5 and read on demand; the checkpoint pickle still carries the small per-sweep records and the engine reloads it per chunk) [`jax_pt.make_result` / `save`](../spased/fitting/jax_pt.py), nested inside `replica_exchange`, stack accumulated sample lists and pickle the whole result at each checkpoint. [`_Pipeline._estimate_loop`](../spased/fitting/pipeline.py) reloads the growing exploration file on successive chunks. | Implement the appendable stage storage specified above. Write each completed sweep once, retain all states, and keep a small restart record referring to the last committed sweep. Read the summaries or sample ranges needed by each calculation. Make `Result` access stored arrays without loading the entire run. | Avoid repeatedly copying, serializing and loading the full history; this becomes especially important with unthinned output. At fixed checkpoint intervals, rewriting an ever-growing history produces cumulative write volume that grows quadratically with run length. Verify interrupted writes, duplicate-free resume, repeated rejected states, peak memory and bytes written. Bootstrap calculations must still have access to the full ordered summaries they require. |
| **[done]** [`_target_key` / `clear_kernel_cache`](../spased/fitting/jax_pt.py) use object identities for observations, priors and preconditioners; the documented workaround after in-place changes is a manual cache clear. [`prepare_obs`](../spased/models/jax_scene_model.py) separately fingerprints geometry contents. | Give the prepared model/data/configuration an immutable revision or content fingerprint and use it consistently for compilation reuse and stage compatibility. Rebuild the affected stage when the user changes fluxes, uncertainties, masks, filters, PSFs, priors or model choices. Do not hash large arrays on every sampler step. | Prevents a notebook from appearing to use a changed setup while reusing an old compiled target. Check both in-place edits and replacement objects against a freshly prepared calculation; unchanged inputs should reuse kernels. This is a correctness improvement as well as a possible reduction in unnecessary recompilation. |
| **[not done]** (found 2026-10-22) [`fingerprint._update`](../spased/utils/fingerprint.py) drops attributes that hold callables (`not callable(v)`: `Screen.tau`/`shape`, `Derived.func`) and hashes a plain function inside a dict (`ties`, `param_ties`) only as `builtins.function` with its empty `__dict__`, so every function hashes alike. | Hash plain Python functions by content: module, qualname, `__code__` (bytecode, constants recursively, names), defaults and closure-cell values; keep compiled/cached callables under `_` names excluded. | Editing or swapping a tie/screen/derived function currently keeps the model fingerprint, so stage results and the compiled target are silently reused for a different model. Check: a changed function body or a different function gives a new fingerprint; an unchanged setup keeps it across sessions; models without user functions keep their current values. |
| **[done]** [`nested_draws`](../spased/fitting/integrated.py) catches any exception during likelihood setup and retries without the emulator. [`pyproject.toml`](../pyproject.toml) does not declare dynesty in the dependencies or extras, although it is needed by the default integrated-fit route. | Check stage dependencies and supported priors before starting expensive work. Declare the dependencies for the advertised default notebook, including the chosen storage backend. Replace the broad emulator fallback with a specific, documented compatibility decision recorded in `IntegratedResult`; propagate unrelated failures. | A first-time user gets an actionable setup error and can see which forward model was actually fitted. Test a clean installation, a deliberately unsupported model, and an unrelated numerical error; the last must not silently switch models. |

The storage change should not duplicate every cold sample in a second large array:
the cold stream can be a selection from the all-temperature records, with explicit
run, phase, sweep and temperature labels. Likewise, `FitResult` can reference stage
records and add final selection/weights instead of copying all underlying samples.
Define how a saved result remains portable when its linked stage files are moved.
Store adaptive warmup rounds separately where the number of temperatures changes.
Preserve the sampler's configured numerical precision; compression must be lossless.

#### Consolidate shared behavior and remove obsolete interfaces

| Current code and finding | Proposed change | Benefit and required check |
|---|---|---|
| **[done]** Defaults are spread across [`PIPELINE_SETTINGS`](../spased/fitting/pipeline.py), [`PRODUCTION_SETTINGS`](../spased/fitting/production.py) and the [`replica_exchange`](../spased/fitting/jax_pt.py) signature. Pipeline resume retains stored settings even when new ones differ, while separate ladder keyword arguments are accepted. | Resolve the notebook setup and detailed sampling configuration once, validate unknown/conflicting values, and save the complete resolved settings. Pass explicit stage-specific settings to the numerical routines. Resume should identify which changes are compatible and which require rerunning a stage. | Removes hidden defaults and several routes to the same decision. Check that fresh and resumed runs use the same resolved settings and that a misspelled threshold fails before sampling. Preserve the distinct settings needed by independent toy-kernel tests without maintaining a second user pipeline. |
| **[done]** [`models/priors.py`](../spased/models/priors.py), [`priors_beta.py`](../spased/models/priors_beta.py), [`jax_priors.py`](../spased/models/jax_priors.py) and [`spatial_priors.py`](../spased/models/spatial_priors.py) are compatibility re-exports whose docstrings explicitly cite old imports/pickles. | Update all active imports and serialized formats to the canonical prior package and remove these shims with the agreed global renames. Remove obsolete compatibility branches once their callers have been updated. | Fewer definitions and import paths to understand. Search code, tests, scripts and notebook cells for old names; reject unsupported old result versions clearly. Do not retain a second API solely to unpickle historical objects. |
| **[done]** [`integrated._overlap_1d`](../spased/fitting/integrated.py) reimplements the same physical edge-overlap calculation available in [`image_geometry.overlap_matrix_1d`](../spased/models/image_geometry.py). The integrated routine additionally rejects rectangular model grids. | Use one geometry implementation for the integrated footprint, resolved images and report overlays. Represent rectangular integrated apertures explicitly rather than forcing their dimensions into a single square one-pixel observation. | Reduces the risk that integrated and resolved fits refer to different sky areas. Check offsets, masks, unequal pixel scales, rectangular grids, flux conservation and propagated uncertainty. This is primarily a consistency improvement, not a claimed speedup. |
| **[not done]** (module split deferred: a pure move without numerical change, best done with the server tests at hand) [`jax_sampling.py`](../spased/fitting/jax_sampling.py) contains optimization, preconditioner estimation, spatial slice moves, local NUTS, reports and preparation in one large module. [`jax_pt.py`](../spased/fitting/jax_pt.py) similarly combines scene preparation, kernels, scheduling, persistence and reporting. | Split by responsibility: optimization, prepared scene/coordinate transforms, sampling kernels, run control, and result reporting/storage. Have the six stage functions assemble these components. Share optimizer setup and outcome handling where appropriate, while keeping amplitude-only initialization distinct from optional full-model optimization. | Makes numerical routines testable without printing or writing files and lets `Result` own common I/O/plotting. Moving functions must preserve numerical behavior; do not add wrappers under the old names. The module split alone is not a numerical optimization. |
| **[done]** [`plotting.sed._quantiles`](../spased/plotting/sed.py) computes unweighted percentiles, while the pipeline's combined samples can have unequal weights. Plotting/report logic is also distributed across fitting functions. | Put selection, weights and derived physical quantities behind the `Result` interface, with one weighted-summary implementation used by maps, SED bands and corners. Keep plot rendering separate from numerical summaries; result subclasses specify only their stage's report and available quantities. | Avoids inconsistent uncertainty bands and duplicated plotting conventions. Test a deliberately unequal-weight example and a point result that must not offer posterior intervals. Preserve matched draw indices across quantities and pixels. |

**[done]** `Result` should be a small shared parent with reusable helpers, not a new class that
contains the whole pipeline. A stage-specific result adds its own arrays and report;
the sampler does not need to know how its plots are drawn. Similarly, physical-unit
continuity scales should enter the existing shared precision calculation once.
[`GMRFPrior.precision`](../spased/priors/gmrf_prior.py) is already used by
[`prior_draws`](../spased/fitting/prior_draws.py): preserve that shared source of truth
when changing to `ContinuityPrior`, rather than adding separate conversions in
initialization, prior draws and numerical preconditioning.

#### Performance opportunities to benchmark

| Candidate and source evidence | Proposed experiment | Adoption criterion |
|---|---|---|
| **[not done]** (benchmark item; reports reuse one compiled image predictor per session) Repeated posterior plots call public SED methods. [`aperture_sed`](../spased/models/jax_scene_model.py) prepares/checks observation geometry and recomputes aperture/PSF weights on each call, even when only the parameter draw changes. | Prepare each requested aperture once for a fixed data/model revision, then evaluate draws in bounded batches with pure prediction functions. Share predictions across SED, image and residual reports. Keep full spectra separate from cheaper photometry-only requests. | Compare one-draw, many-draw and repeated-report time and peak memory. Match current fluxes, uncertainties and PSF treatment. Batch size must respect device memory; requested plots must not change stored sampling data. |
| **[not done]** (benchmark item) [`replica_exchange.run_sweep`](../spased/fitting/jax_pt.py) runs a Python loop, converts kernel outputs to host arrays, and performs exchange bookkeeping in NumPy. | Profile compilation, device work, host transfers, bookkeeping and disk writes separately. If host overhead matters, trial short compiled blocks of frozen production sweeps with bounded output buffers; retain all states and flush every completed block. | Require measured wall-time improvement at representative scene sizes, correct exchange parity/random state, exact target preservation, reliable restart and prompt budget interruption. Keep adaptive decisions at explicit boundaries. Do not assume a single enormous compiled run is faster or usable. |
| **[partial]** (per-point validation data saved with the stage-1 result and reused when stage 1 is read back; no separate cache keyed by an emulator fingerprint) [`validate_photometry_emulator`](../spased/models/photometry_emulator.py) performs a substantial random validation and optional exact-versus-emulated image checks. Its returned random diagnostics are summaries, whereas Stage 1 now needs readable per-band error distributions. | Save the validation sample definition and per-band histogram bins/counts with the emulator and its full compatibility fingerprint. Reuse a compatible validation report when reopening the notebook. Run posterior-location checks as a distinct later diagnostic. | Identical inputs reproduce the report without recomputation. Changed components, parameter ranges/fixed values, bandpasses, redshift assumptions or relevant noise scales invalidate the appropriate validation. Builder checks, broad parameter-space validation and posterior-location checks answer different questions; none should be removed merely because all three evaluate emulator error. |

Already implemented optimizations should be preserved, not presented as new gains:
[`jax_scene_model.py`](../spased/models/jax_scene_model.py) precomputes PSF Fourier
transforms, batches compatible convolutions, uses efficient FFT sizes and an integer
pixel-integration fast path, and trims fitting wavelengths where appropriate.
The photometry emulator, reusable compiled targets, parameterized preconditioners,
and the single compiled amplitude-fit objective also already exist. Do not trade
away flux conservation, required wavelength coverage, likelihood precision or the
exact prior/coordinate Jacobians to obtain a faster timing.

There is also intentional duplication between the production driver and
[`dev/jax_pt_dev.py`](../spased/dev/jax_pt_dev.py), which the cleanup record identifies
as a frozen experimental driver. Shared helpers include ladder spacing, metric
fitting and cost reporting, but the drivers support different experiments. Keep
experimental code outside the public pipeline. Extract a shared helper only where
its behavior is meant to evolve together and both callers can be checked; otherwise
retain a clearly identified historical implementation or archive the retired
experiment. Combining the drivers would reintroduce the experimental switches the
cleanup removed. FSPS component/age-split support is also still used and should not
be deleted solely because its module originated in the earlier library.

Recommended order: implement complete result contracts, safe reuse and incremental
storage first; consolidate configuration, reporting and obsolete interfaces as part
of the global rename; then benchmark plotting and sampler execution changes. Measure
end-to-end elapsed time, compilation time, memory and disk cost as well as sampling
quality. A faster sweep is useful only if the scientific result remains reliable.

### Acceptance criteria

**[implemented, not yet verified]** (the criteria below need the server tests and runs) Before adopting the redesign, require:

- `Result` is the actual parent of every result type; common plotting and I/O are
  implemented once, with stage-appropriate checks and subclass reports.
- No obsolete class definitions, aliases, re-exports or shim import paths remain
  in the working library after a rename; included notebooks and tests use the new
  names. Historical descriptions may refer to old names as history, not APIs.
- Continuity scales are physical-unit widths by default and changing scalar-prior
  width cannot silently change the continuity penalty. Density, prior sampling
  and numerical preconditioning agree on `1 / pixel_sigma**2`.

- Six stage cells with the reports in these tables, a basic setup cell and optional
  detailed sampling file. No private pickle access, manual reference restoration,
  or custom plotting code is needed for the ordinary workflow.
- Each stage output contains the documented arrays and metadata; reports can be
  reproduced after restarting Jupyter. Initial maps can be passed as NumPy arrays
  with no intermediate files.
- Default initialization selects exactly one maximum-likelihood dynesty sample,
  lifts it while initially preserving total amplitudes, and adjusts only the free
  spatial amplitude fields with priors included. `InitializationResult` displays
  the adjusted state and saves both states and the optimizer outcome. Disabled
  refinement preserves inputs. Invalid units/shapes/priors and missing custom
  values fail clearly. All initialization methods and fit/load/skip routes have
  valid prerequisites; changing starts reuses compatible integrated results.
- Dispersed dynesty initialization saves the actual selected draws and requested/
  actual start counts. Reports distinguish starting models, temperatures and
  independent repeated fits; they never imply that eight starts are eight
  independent posterior chains.
- Consecutive sampling steps, repeated states and all fitted parameters are retained
  across chunk boundaries and resume, with no duplicates or missing completed
  steps. Disk estimates and low-space pause behavior are verified. Plot subsampling
  never changes stored data; corner exports carry the right selection and weights.
- A point/MAP result cannot produce posterior corners or credible intervals;
  nearby-pixel plots preserve matched sample indices; fine-grid image comparisons
  use correct pixel-area units and residuals are evaluated on the observation grid.
- Weighted corner plots, maps and SED bands agree with known weighted examples;
  uncertainties, finite-sampling errors, exploratory ranges and initialization
  differences are labelled correctly. Per-band residuals use the actual mask,
  uncertainty and PSF treatment.
- Single-solution, multiple-solution, merged, untestable and budget-limited cases
  have correct sample eligibility and scientific assessments. No completed program
  silently becomes a validated global posterior.
- Uninterrupted/resumed runs satisfy the documented reproducibility contract, and
  existing known-answer numerical tests pass. Numerical adoption on AGN/TNG remains
  governed by [new_plan.md](new_plan.md).
