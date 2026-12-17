My overall impression is that **spaSED's scientific modelling framework is considerably more mature than its inference and user-facing architecture**. The spectral component system, parameter layout, native-resolution observations, spatial priors and prediction machinery provide a genuinely strong foundation. The biggest opportunity is to make the inference framework as modular as the spectral framework has become.

I would make three things the priorities over the next development cycle.

1. Resolve the slow collective direction in the quasar mock.
2. Promote physical-coordinate NRPT into a first-class fitting backend, with independent scientific validation.
3. Redesign the public pipeline around what an astronomer wants to accomplish, leaving sampler internals accessible for advanced use.

I reviewed the `modules_rework` branch, including the recent NRPT changes, mock generator, investigation records, fitting pipeline and tests. This was a static review only. I wrote no code and ran no project code or tests. The actual GPU checkpoints and latest fixed-temperature results aren't in this checkout, so my diagnosis relies on the recorded measurements.

# 1. The mock quasar sampling problem

## What I think is happening

I agree with the broad interpretation in [the cold-mode investigation](todo/qso_mock_cold_slow_mode.md), with a few qualifications.

There are probably **two overlapping problems** here.

- The sampler froze a poor representation of the posterior geometry.
- Even with a good representation, the current HMC kernel may be inefficient at exploring the particular degeneracy in this model.

The first is established reasonably well. The second remains an open question.

| Observation | My interpretation |
|---|---|
| Frozen metric centre 8.2 production standard deviations away | Warmup was still materially evolving when adaptation stopped. |
| PC1 variance 2.81 times the frozen variance | The metric underestimates the accessible scale, although this alone may be insufficient to explain the slowdown. |
| 445 of 447 large age jumps associated with swaps | The cold HMC kernel contributes very little large-scale movement in age. |
| Top swap acceptance around 59% when attempted | Improving ladder spacing is unlikely to be the first thing worth pursuing. |
| 96% of cold states descend from the initialisation | Global exploration remains a concern, even if independent starts appear to agree. |
| Approximately ten effective samples in age and mass | The posterior uncertainties in the most interesting physical quantities remain unreliable. |

The distinction I would make is that **a stale metric is evidence of inadequate adaptation, but it isn't yet an explanation for the entire mixing problem**.

An affine HMC metric can remain effective even when its centre is displaced, provided the local curvature and covariance are similar. Here the centre also determines the photometric derivatives used by M1, which makes the displacement particularly relevant. The 8.2σ figure alone doesn't quantify the resulting inefficiency.

I'm also reluctant to conclude that the posterior is globally unimodal. A slowly explored continuum is consistent with the observations. The available evidence says relatively little about unvisited regions.

## The particularly interesting thing about this mock

You have 2,312 free parameters, but the problematic astrophysics is concentrated in a very small subspace.

| Parameter group | Dimensions |
|---|---:|
| Stellar population and dust | 5 |
| AGN luminosity and position | 3 |
| Stellar mass map | 2,304 |

The stellar populations are shared across the scene. This creates a physical simplification that I think is worth exploiting much more aggressively.

For the model used by this mock, the predicted image in band \(b\) can approximately be understood as

\[
I_b =
s_b(\phi)\,\mathcal{P}_b[M]
+
q_b(\phi,\psi)\,L_{\rm AGN}\,\mathcal{P}_b[P]
\]

where

- \(M\) is the stellar mass map in linear units.
- \(P\) is the normalised point-source profile.
- \(s_b\) is the stellar flux per unit mass.
- \(q_b\) is the attenuated quasar flux per unit luminosity.
- \(\mathcal{P}_b\) represents the band's PSF and resampling.

Under the amplitude-linearity assumptions of the current model, this decomposition can be exact.

The problem is that the sampler needs to discover, repeatedly, that changes in stellar age must be accompanied by coordinated changes in thousands of mass parameters, diffuse attenuation, AGN attenuation and intrinsic AGN luminosity.

M1 already captures a linear approximation to some of this. The actual degeneracy may be sufficiently nonlinear that local linear geometry runs out of usefulness quite quickly.

## What I would try next, in order

### A. Finish the frozen-versus-rebuilt comparison

The experiment in [qso_mock_fixed_beta_cell.py](scripts/cells/qso_mock_fixed_beta_cell.py) is absolutely the right next experiment. I would prioritise it over extending the existing production run.

There are four details I would address when interpreting it.

**First, distinguish metric rebuilding from retuning.** Arm 2 changes the metric centre, covariance and step distribution. A significant improvement demonstrates that the combined adaptation procedure can do better. A subsequent comparison using the original metric with a fresh pilot would help attribute the improvement.

**Second, count meaningful crossings.** The current analysis counts every sign change across each quartile. A chain hovering around the median can accumulate many crossings without traversing the posterior.

I would measure:

- Lower quartile → upper quartile → lower quartile journeys.
- First-passage times from the extreme starts.
- Sustained changes of side with a minimum residence time.
- Agreement of the distributions reached from opposite ends.

You already have a useful implementation of this idea in [hierarchy.py](spased/fitting/hierarchy.py#L144), through `committed_crossings`.

**Third, there is a subtle issue with `fill=True`.**

In [physical_kernel.py](spased/dev/physical_kernel.py#L613), the number of HMC transitions a chain performs depends on the longest trajectory in its batch.

Production batches contain different temperatures sorted by trajectory length. The fixed-temperature experiment batches multiple cold chains together.

Consequently, the frozen arm reproduces the metric and trajectory distribution, but its effective number of transitions per sweep can differ from production. This does not invalidate the experiment. It does mean I would compare movement per transition, per gradient evaluation and per wall hour, alongside movement per sweep.

**Fourth, be cautious with the ESS estimates.** The current Tukey–Hanning bandwidth is proportional to the square root of the chain length. Your observed autocorrelation already extends beyond that window. An apparently encouraging ESS improvement could therefore be misleading if the longest-timescale motion remains unresolved.

I would treat repeated traversals as the primary outcome initially.

### B. Make warmup convergence-aware

The current freeze behaviour in [nrpt_physical.py](spased/dev/nrpt_physical.py#L1027) is a weakness exposed particularly clearly by this mock.

The sampler adapts for a predetermined sequence of doubling rounds, then freezes after the last pilot. The metric effectively comes from the previous tuned half.

That works when equilibration happens comfortably within the allocated warmup. It is vulnerable when the posterior is still being approached.

I would add a **warmup readiness assessment** before freezing.

| Diagnostic | What it should detect |
|---|---|
| Collective-coordinate drift | Continued movement in shared parameters and field normalisations |
| Metric-centre displacement | Geometry evaluated far from current states |
| Covariance stability | Changing scales and correlations between adaptation windows |
| Cold-rung movement | Whether the learned trajectories actually explore important directions |
| Numerical reliability | Divergences, reflections and rejection behaviour |

If the assessment fails, another adaptation window should be possible without necessarily doubling the entire computational budget. A final metric rebuild followed by fresh calibration would make sense once the geometry has stabilised.

If the budget runs out, the result should explicitly report unresolved warmup.

I would keep all subsequent production adaptation-free.

### C. Try the luminosity shear

Yes, I think the shear is worth testing on this particular target.

The previous poor result on TNG has a plausible explanation specific to spatial stellar-population parameters. Spatial changes in the shear can make the mass map rougher and incur a substantial continuity-prior penalty.

This mock is much closer to the successful shared-parameter toy.

However, the current shear in [physical_kernel.py](spased/dev/physical_kernel.py#L159) only acts on eligible spatial amplitudes. It leaves the shared AGN total luminosity untouched.

That matters because you have two very stiff combinations.

- Stellar age versus stellar mass.
- Diffuse attenuation, AGN attenuation and AGN luminosity.

I would eventually investigate a **joint stellar and AGN luminosity parameterisation**, where the sampler works with something closer to observed stellar and quasar brightness while the physical model retains intrinsic mass and luminosity.

All physical priors, bounds and any transformation Jacobians must remain correct.

### D. My preferred more ambitious experiment

This is where I would get creative.

**Separate the normalisation of the stellar mass map from its morphology.**

Conceptually, write

\[
m_i = a + r_i,\qquad \sum_i r_i=0
\]

where \(m_i\) is pixel logmass, \(a\) is its galaxy-wide level and \(r_i\) describes spatial variations.

The continuity prior already has precisely this structure. Uniform shifts cost nothing under the neighbour-difference penalty, subject to the individual pixel bounds. Your exact prior sampler already exploits that fact in [prior_draws.py](spased/fitting/prior_draws.py).

I would experiment with alternating between:

1. The existing full spatial HMC update.
2. A dedicated low-dimensional update of the galaxy-wide parameters, mass normalisation and AGN luminosity, conditional on the current morphology.

The second update could potentially be very cheap. While morphology and point-source position remain fixed, the spatial templates can be projected through the PSFs once. With the current independent Gaussian image likelihood, their weighted inner products can be precomputed, allowing many proposals in the shared parameters without repeatedly evaluating the entire image pipeline.

This would allow substantial movement along the troublesome degeneracy for a fraction of the cost of repeatedly updating 2,304 pixels.

M1 already includes the mean mass coordinate. The additional benefit here would come from repeated, inexpensive, potentially nonlinear exploration of that conditional distribution.

There are limitations. Pixel bounds may severely constrain uniform shifts, the preferred morphology may change with stellar population, and the simplification does not apply generally to spatially varying SEDs. I would measure the available mass-shift interval throughout the existing cold samples before investing heavily in this.

Nevertheless, I think this is one of the most promising research directions for this class of scene.

## One other concern about the current tuning objective

The Buchholz pilot in [smc_mutation.py](spased/dev/smc_mutation.py#L355) scores trajectories using acceptance-weighted squared movement in the transformed space, divided by trajectory length.

For this mock, a trajectory can score very well by moving thousands of spatial degrees of freedom while barely moving the nine collective coordinates.

I would investigate whether the pilot is systematically selecting trajectories that are efficient for the spatial map and inefficient for the physical quantities of interest.

A useful comparison would be the existing objective against one that also measures standardised movement in collective coordinates. This could be learned entirely during warmup and frozen for production.

That would be a relatively general improvement if it transfers to other scenes.

---

# 2. How I would restructure the pipeline

The current pipeline exposes six stages.

| Current stage | My recommendation |
|---|---|
| 1. Prepare model | Keep |
| 2. Integrated fit | Keep as an optional initialisation strategy |
| 3. Initialise model | Keep and expand |
| 4. Warmup | Move inside the sampler |
| 5. Exploration | Make sampler-dependent |
| 6. Sampling and results | Separate sampling from scientific assessment and analysis |

The underlying issue is that the six-stage interface has become a description of one particular inference algorithm.

The development NRPT sampler already demonstrates why that is restrictive. It owns its own warmup, ladder adaptation, geometry, trajectory selection and production. Forcing it through the old exploration and regional probability machinery would create a substantial amount of artificial complexity.

## The public workflow I would aim for

I would give users four conceptual operations.

```text
         Observations + physical model
                      │
                      ▼
                 1. Prepare
                      │
                      ▼
                2. Initialise
                      │
                      ▼
                    3. Fit
                      │
                      ▼
                 4. Analyse
```

Internally, each can remain sophisticated.

### 1. Prepare

The user supplies observations, model components, parameter configuration and priors.

The preparation result should answer the following questions.

- Are my images and PSFs compatible?
- Are the units, masks, offsets and footprints sensible?
- Are all the parameters physically and numerically valid?
- Is an emulator available and sufficiently accurate?
- Can the requested sampler handle this particular model?
- Approximately how expensive will this fit be?

I would put considerable effort into a good preflight report. An astronomer should be able to discover that a fit is infeasible before spending several GPU hours on it.

### 2. Initialise

Initialisation deserves to be an independently configurable operation.

| Strategy | Use case |
|---|---|
| Integrated SED fit | General default |
| Dispersed integrated draws | Degenerate or multimodal solutions |
| Image-based amplitude refinement | Spatially complex galaxies |
| Full MAP optimisation | Poor initial fits |
| Parametric morphology | Compact galaxies, mergers and quasar hosts |
| User-supplied state | Specialist or continuation workflows |
| Previous fit | Changed model resolution or additional bands |

The framework already implements much of this.

One immediate improvement would be to make the initialisation produce a **collection of plausible starting states**, with their provenance and diagnostics.

The current NRPT setup takes `initial.starts[-1]`. That discards much of the potential scientific value of dispersed integrated initialisations.

For the quasar mock specifically, I would test whether a modest amount of joint optimisation of the shared parameters and amplitudes removes the enormous initial likelihood relaxation. The default amplitude refinement holds the stellar-population parameters fixed, which could be expensive downstream if the integrated solution is a poor match to the spatial fit.

### 3. Fit

The user chooses an inference method and a computational budget.

The sampler owns its internal lifecycle.

```text
                       Fit
                        │
          ┌─────────────┼─────────────┐
          ▼             ▼             ▼
    Physical NRPT    Local HMC    Other methods
          │             │             │
          └─────────────┼─────────────┘
                        ▼
                  Sampling result
```

For physical NRPT, that lifecycle would include:

- Reference distribution construction.
- Initial ladder placement.
- Metric adaptation.
- Trajectory calibration.
- Warmup readiness assessment.
- Frozen production.
- Checkpointing and extension.

Users should be able to pause after adaptation, inspect it, resume production, extend production and compare independent runs without needing to understand the internal state dictionary.

I would keep the old regional inference method available as a separate experimental backend while its validation remains useful.

### 4. Analyse

Analysis should work identically across samplers wherever their outputs have the same scientific meaning.

This includes:

- Parameter maps and uncertainty maps.
- Aperture and integrated SEDs.
- Component decompositions.
- Posterior-predicted images and residuals.
- Derived physical quantities.
- Convergence diagnostics.
- Export to astronomy and posterior-analysis formats.

The existing [results.py](spased/fitting/results.py) and [quantities.py](spased/fitting/quantities.py) are a good foundation for this.

The fact that [nrpt_result_plots_cell.py](scripts/cells/nrpt_result_plots_cell.py) can already wrap NRPT samples in a small `Result` subclass demonstrates that much of the necessary abstraction exists.

I would promote that arrangement into the library.

---

# 3. The most important usability improvement is the result object

I think this deserves disproportionate attention.

At present, researchers working with the leading sampler have to know about things such as:

- `st["prod"]["S"]`
- `st["prod"]["rep"]`
- `st["slot_of"]`
- `st["sources"]`
- `st["prod"]["cold_sweep"]`

Those are entirely reasonable internal structures. They are a difficult public interface.

The standard output should be a scientific object that understands the model, samples, diagnostics and provenance.

I would want a fit report to begin with something like this, using the current mock as an illustration.

> **Sampling finished — further sampling assessment required**
>
> 4,096 production sweeps across 67 temperatures.
>
> | Quantity | Estimated ESS | Assessment |
> |---|---:|---|
> | Stellar age | 10 | Unresolved |
> | Total stellar mass formed | ~10 | Unresolved |
> | Diffuse dust attenuation | 12 | Unresolved |
> | AGN luminosity | 21 | Low precision |
> | AGN y position | 1,115 | Higher within-run precision |
> | AGN x position | 844 | Higher within-run precision |
>
> The principal unresolved direction combines stellar age, mass, dust and AGN luminosity. The frozen metric was estimated before these quantities stabilised.
>
> Recommended next action — inspect adaptation and compare independent initialisations.

That is enormously more valuable to a scientist than several hundred lines of ladder statistics, although those should remain available.

The existing distinction between execution completion and scientific checks in `Result` is excellent. I would extend it to individual quantities.

**A fit can be sufficiently informative for some scientific questions while remaining unresolved for others.**

That is a particularly important distinction for spaSED, where morphology, source position, stellar mass and star formation history can have radically different mixing times.

### Store the actual scientific quantities

One specific issue highlighted by the mock investigation is that total mass was matched to an existing summary by maximum correlation.

That should never be necessary in a production workflow.

I would record inexpensive, named physical summaries directly during every sweep:

- Total stellar mass formed.
- Mass-weighted age.
- Recent SFR.
- Stellar metallicity.
- Total AGN luminosity.
- Host-to-AGN flux ratios.
- User-defined aperture quantities where practical.

The current `Quantity` system already provides much of the necessary vocabulary. The sampler's monitoring system should consume the same definitions that the plotting and reporting system uses.

This also avoids conflating mean pixel logmass with the logarithm of summed stellar mass.

---

# 4. How I would reorganise the codebase

The biggest architectural improvement would be to extract the common inference machinery currently distributed between `fitting` and `dev`.

For example, the physical NRPT driver imports or depends on functionality from the experimental SMC implementation, the older replica-exchange implementation and the physical kernel implementation.

That is understandable during research. It will become painful during maintenance.

I would work towards a structure along these lines.

```text
spased/
├── observation/
├── spectral/
├── models/
├── priors/
├── likelihood/
│
├── inference/
│   ├── target
│   ├── reference
│   ├── coordinates
│   ├── metrics/
│   ├── kernels/
│   ├── adaptation/
│   ├── samplers/
│   │   ├── nrpt
│   │   └── local
│   └── diagnostics/
│
├── fitting/
│   ├── configuration
│   ├── preparation
│   ├── initialization
│   ├── workflow
│   └── storage
│
├── analysis/
│   ├── results
│   ├── quantities
│   ├── predictions
│   └── validation
│
├── plotting/
└── experimental/
```

I would preserve most of the current scientific modelling packages.

The key separations would be:

| Responsibility | Owner |
|---|---|
| What physical system is being fitted? | Model |
| What determines its posterior density? | Inference target |
| How are independent reference states generated? | Reference distribution |
| How is posterior geometry approximated? | Metric |
| How does a chain move? | Transition kernel |
| How are temperatures and chains orchestrated? | Sampler |
| How is computation saved and resumed? | Fitting workflow |
| What scientific conclusions are supported? | Analysis |

This separation would make it much easier to test a new metric, coordinate transformation or transition rule without rebuilding the driver around it.

Currently, for example, the physical target obtains its box and reference density through a structure called `slice`, even when slice moves are disabled. That is a fairly clear sign that the common target abstraction should be extracted.

## Configuration

I would also separate three kinds of configuration.

**Scientific configuration** would contain the observations, model, priors, parameter scopes, error floors and requested quantities.

**Inference configuration** would contain the sampler, warmup policy, metric, reference distribution and production settings.

**Execution configuration** would contain memory limits, batching, checkpoint frequency, storage policy, precision and wall-time budgets.

The current `BasicConfig` and `SamplingConfig` are a reasonable starting point, but `sampling.default.yaml` is heavily coupled to the older sampler.

I would make the configurations sampler-specific, with a small shared core. Most users should never need to edit the detailed numerical settings.

---

# 5. Performance improvements beyond the sampling algorithm

There are several opportunities here that could matter even if NRPT itself stays unchanged.

## A. Exploit shared spectral parameters

This would be my first forward-model performance investigation.

The generic exact forward path in [jax_scene_model.py](spased/models/jax_scene_model.py#L434) evaluates the spectral model over the pixel grid and projects it through the filters.

For a scene where all stellar-population parameters are shared and only amplitudes vary, the natural computation is to evaluate each independent spectral shape once and distribute its band fluxes across the image using its amplitude field.

Your emulator already understands amplitude separability and conditional dependence. I would investigate making this an explicit optimisation of the exact forward model as well.

For this particular mock, that could remove a great deal of redundant spectral work, depending on which emulator path the actual fit uses and what JAX already optimises away.

It would need exact flux and gradient equivalence tests.

## B. Improve GPU batch utilisation

NRPT already sorts trajectories by length and fills unused trajectory time, which is sensible.

There is another potential inefficiency. With 67 rungs, 66 require HMC updates. If the batch size is 16, the final batch contains only two useful trajectories and fourteen padded entries. Because the sorting is ascending, that happens to be the batch containing the longest trajectories.

That could be expensive.

I would benchmark alternative batch partitioning, including smaller compiled final batches and more balanced grouping of long trajectories.

Because filling also affects the number of transitions, the benchmark should include statistical efficiency per second.

## C. Separate checkpoint state from sample storage

The NRPT driver currently serialises its accumulated state and records through [a pickle checkpoint](spased/dev/nrpt_physical.py#L316).

That will become increasingly expensive as runs get longer.

The existing production pipeline already has a much better foundation in [storage.py](spased/fitting/storage.py), with appendable HDF5 storage, crash recovery and disk-space checks.

I would adapt that machinery to NRPT.

Keep an atomic restart checkpoint containing only the state required to continue, and append sampling records separately. This would also make it easier to analyse long runs without loading every historical record into memory.

## D. Strengthen checkpoint identity

The main NRPT driver has fairly sophisticated target fingerprinting. The fixed-beta diagnostic uses a considerably weaker signature in [nrpt_physical.py](spased/dev/nrpt_physical.py#L1525), including a sum of the starting coordinates.

Different starting arrays can have the same sum. The signature also omits some important information about the parent run and target.

I would use content fingerprints consistently across production, diagnostics and rebuilt kernels. The current numerical check against \(V\) is useful, but agreement in the data term alone cannot establish that the prior and complete target are identical.

This matters particularly when repeatedly rebuilding models in notebooks.

---

# 6. Scientific validation and reproducibility

I would make the mock quasar a flagship benchmark for the project.

At the moment, the benchmark itself is already experiencing configuration drift.

| Property | [description.md](tests/mock_quasar/description.md) | [generate_mock.py](tests/mock_quasar/generate_mock.py#L59) |
|---|---:|---:|
| Grid | 30 × 30 | 48 × 48 |
| Source mass, each | 10.0 | 10.5 |
| Effective radii | 2.5, 3 kpc | 5, 6 kpc |
| Stellar age | 1 Gyr | 0.5 Gyr |
| SFH timescale | 0.5 Gyr | 1 Gyr |
| AGN luminosity | 13 | 12.5 |

Several comments within the generator still describe the earlier configuration.

The generator's current SFH is also substantially different in physical interpretation. With age 0.5 Gyr and a delayed-τ timescale of 1 Gyr, star formation is still rising at the observation time.

I would generate the benchmark description directly from its resolved configuration and preserve a complete fitting configuration alongside the truth.

There are a couple of other reproducibility issues.

- The Euclid PSFs exist locally, but the FITS files are ignored by Git.
- The default QSOGen table is absent from this checkout and requires a separate build.
- The mock observation loader silently skips missing bands.

A fresh checkout therefore cannot reproduce this benchmark from the tracked assets alone. I would provide a versioned data manifest, acquisition or build procedure, integrity checks and an explicit list of required bands.

## A benchmark ladder

I would maintain a small permanent suite of scientifically distinct inference problems.

| Benchmark | What it establishes |
|---|---|
| Analytic Gaussian field | Statistical correctness and metric behaviour |
| Known multimodal target | Global exploration and mode proportions |
| Small shared-population galaxy | Age–mass–dust degeneracy |
| Spatially varying galaxy | High-dimensional spatial geometry |
| Mock quasar host | Joint AGN–host recovery |
| Realistic TNG scene | Scalability and transfer to complex morphology |
| Deliberately misspecified scene | Robustness of scientific conclusions |

The existing NRPT tests already cover a reassuring amount of sampler mechanics, including swaps, known answers, freezing, resume and extension. I would build on those with end-to-end physical-scene tests and automated regression benchmarks.

For recovery, I would distinguish between:

- Recovering one particular mock.
- Repeated noise realisations of the same object.
- Calibration across objects drawn from the assumed generative model.

The third is what would eventually give me confidence in the reported credible intervals.

For the current mock, I would also separate the recovery of morphology from the recovery of absolute mass. A normalised mass map and relative component properties may be much better constrained than absolute stellar masses along the slow direction. The two-Sérsic work could be particularly useful for establishing this.

---

# 7. Other improvements for an astronomer using spaSED

A few features I would particularly like to see.

### A scene builder with sensible presets

The existing modular spectral system is powerful, but getting started requires substantial knowledge of its internals.

I would provide documented starting configurations for:

- Resolved stellar populations.
- Resolved stellar populations with dust emission.
- Galaxy plus point-source AGN.
- Galaxy plus extended AGN.
- Shared stellar population with spatial mass distribution.
- Multiple stellar components with distinct populations.

Users should be able to inspect and modify every assumption in a preset.

### A model summary before fitting

Something resembling:

| Component | Spatial representation | Free parameters |
|---|---|---:|
| Stellar mass | 48 × 48 map | 2,304 |
| Stellar population | Shared | 3 |
| Dust | Shared | 2 |
| Quasar | Point source | 3 |
| **Total** | | **2,312** |

Followed by the active priors, parameter ties, amplitude conventions, observational coverage and estimated memory requirements.

You already have most of the information needed to produce this.

### Better support for multiple independent runs

Multiple starts should be part of the normal workflow for difficult scenes.

The user should be able to request several independent fits, compare their scientific summaries, inspect their agreement and retain their individual provenance. Combining them should be a deliberate operation supported by the diagnostics.

### Documentation organised around scientific questions

I would lead the documentation with worked examples such as:

- How do I recover a stellar mass map?
- How do I separate a quasar from its host?
- Which stellar parameters can my data constrain?
- How do I know whether the sampler has converged?
- How do I compare two physical models?
- How do I extract the posterior SED of a particular region?

The existing technical documentation can remain extensive. The README and quickstart should eventually follow the same supported inference path as the flagship examples.

---

# 8. What I would actually do first

I would avoid a large package-wide rewrite while the inference research is still active.

| Priority | Work | Expected benefit |
|---|---|---|
| **1** | Complete the rebuilt-metric experiment | Establish whether the current bottleneck is primarily adaptation or kernel geometry |
| **2** | Add collective warmup diagnostics | Prevent premature freezing on future targets |
| **3** | Test luminosity shear and collective trajectory tuning | Improve effective samples per GPU hour |
| **4** | Give NRPT a public fitting wrapper and result object | Immediately remove notebook-specific boilerplate |
| **5** | Extract the shared inference target, reference, kernel and metric machinery | Make NRPT independently maintainable |
| **6** | Integrate storage, configuration and scientific assessments | Establish a reliable public workflow |
| **7** | Investigate conditional spectral and collective updates | Potentially substantial performance improvements |
| **8** | Establish reproducible physical benchmarks and update the documentation | Make the package usable and scientifically defensible outside the development team |

My strongest recommendation is to **develop the public NRPT interface in parallel with resolving its outstanding scientific issues**. It can remain explicitly experimental until the validation is convincing. There is already enough functionality to justify removing the dependence on manually assembled notebook cells.

The most interesting opportunity scientifically, in my opinion, is to exploit the distinction between **spatial morphology and spectral normalisation**. The current quasar mock is almost an ideal test case for that distinction. A successful solution could improve both the mixing problem and the computational cost of fitting an important class of astronomical scenes.