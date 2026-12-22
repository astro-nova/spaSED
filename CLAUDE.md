# spaSED

Spatially-resolved SED fitting in JAX: fit all pixels of multi-wavelength galaxy images at once and recover maps of
stellar population properties. The model evaluates an SED at every pixel of a fine grid, projects it through each
filter, convolves with that band's PSF and resamples to the observed pixels.

**Where things are**

| Need | Read |
|---|---|
| What we are doing now | [todo/new_plan.md](todo/new_plan.md) (one page) |
| What counts as evidence, when to stop | [todo/sampler_gates.md](todo/sampler_gates.md) (before interpreting a run or proposing a test) |
| Architecture, module map, parameters, precision, test suite | [spased/README.md](spased/README.md) |
| What was tried before | `python scripts/history.py` (the `history` skill); never read `todo/history.md` whole |
| Design notes and their status | [todo/README.md](todo/README.md) |
| How to run the active scripts | [scripts/cells/README.md](scripts/cells/README.md) |

`scripts/archive/` and `todo/archive/` are finished work: leave them out of searches and suggestions. If a task needs an
archived file, copy it back to its former location and say so.

## Current objective

A **general global sampler** for scene fits: one automatic procedure for every image, model, filter set and supported
prior, under 10 h per source on the fixed GPU. The workflow (`spased.fitting`) runs physical-coordinate NRPT
(`spased.inference.nrpt`). SMC is parked. The sampler stays open until one works well (user, 2026-11-17).

## How we work on the sampler

1. **One question at a time.** The plan holds one active question. New ideas and side findings go to its "Later" list.
2. **Fix, then test end to end.** Judge a change by the test ladder in the plan (known posterior first, then larger
   scenes). Extra diagnostics need a decision that depends on their outcome. If a test cannot tell the claimed outcomes
   apart, say so and leave the cause unresolved.
3. **One change per comparison,** on the same data, priors, starts and seeds. No mixing of complex algorithms, and no
   method running on another's driver or adapted state (user, 2026-11-17). Shared low-level pieces are fine (target,
   emulator, preconditioners, HMC step, metric, slice moves).
4. **A mock's truth is not its posterior.** Report recovery of the truth separately from sampler reliability.
5. **Clean restart** rather than continuing a run under a changed method, unless the user says otherwise.
6. One GPU job at a time, short runs before long ones. Ask before anything that could roughly double the cost.
7. **New ideas: history, explain, test, report (2026-12-22).** First search the history for the same idea. Then explain it
   to the user in simple terms: what it is, why it might help, what was tried before and what is different now. Once they
   have replied, test it locally in the dev copies and show the result. Adoption still needs their server runs on the mock
   quasar and galaxy. Public API, target and prior changes need their agreement first.
   **This covers every test and calculation, however small (2026-12-22):** before running one, say what it tests, why it
   matters for the big picture (which decision it changes), and wait for the user's reply.
8. **Agents are colleagues (2026-12-22).** "The reviewer" in the history is GPT Astra. No agent's view supersedes another's:
   weigh feedback on its merits, point out flaws, and leave real disagreements to the user. Challenge the user's dated
   decisions too when the evidence is against them.
9. **Plots first (2026-12-22).** Diagnostic and comparison scripts save a figure as their main output, with a short printed
   verdict and only the exact numbers a decision needs.
10. **Prefer elegant solutions, in the sampler and elsewhere (2026-12-22).** Look for one idea that removes the cause of
    several problems, follows from the model, prior or data, and leaves fewer settings and special cases. Before adding
    a patch, say what the root cause is and whether a cleaner formulation would make the patch unnecessary. A larger rework or
    a creative leap is welcome: explain it and get the user's agreement first. Elegance chooses what to try; tests decide
    what to keep.

## Sampler design rules (user decisions)

- **Keep the science fixed.** Preserve the priors and the target. Handle unsupported components explicitly rather than
  changing the prior to suit a sampler. A change of sampling coordinates needs its exact Jacobian.
- **No arbitrary numbers (2026-11-17).** Each numerical choice is derived by the procedure from the run, or is a general
  default the user confirmed. Say where a proposed number comes from. A value already in `inference.default.yaml` or a
  cell is not confirmed by being there. User-facing choices are config entries with a sourced default, recorded per run.
- **No tuning carried between images (2026-11-17).** If a value is reused for comparability, label it image-specific and
  get the user's agreement.
- **Automatic and identical on every image (2026-10-14).** Learned modes and directions are allowed. Hand-named modes,
  per-image code and an assumed complete list of basins are not.
- **Weights (2026-10-15).** No manual regional fits merged with unknown weights. Computed weights are fine when the
  procedure finds the configurations itself (its own population or ladder, not multistart optimization). Likelihood,
  projected labels and trip counts are not weights.
- **Benchmarks stay benchmarks (2026-10-15).** The AGN host's L/H and L/M/M′/H configurations and TNG's origin memory may
  evaluate a method, never feed it.
- **Exactness.** Freeze adapted settings for production, recompute state-dependent terms at the current state, and
  account for every reverse move, density and Jacobian.
- Agreement across starts does not prove completeness, and disagreement does not establish distinct modes. Multistart
  gives starts and geometry, not weights. Poor cold-chain convergence is not a prerequisite for global exploration.
- Adoption needs both real images (AGN host and TNG), with samplers compared at matched wall time.
- **Dev first.** Change the copies in `spased/dev/` (`nrpt_physical.py`, `physical_kernel.py`, `scalable_metric.py`),
  then copy to `spased/inference/` once adopted.

- **Inherited thresholds and designs are not settled facts (user, 2026-12-22).** Older code, notes and gates may be outdated
  or too conservative. Check what a rule or setting actually does before building on it, and say when it looks wrong.

## Code rules

- **Extensible by users.** A researcher should be able to write a module in a separate file, import the public API and
  pass it to the workflow without editing internals. Built-ins use the same interface. Keep inputs, outputs, units and
  dependencies declared beside the implementation. A new or changed extension point needs a minimal working example,
  tested as an outside user would. Errors name the module, the offending declaration and the fix. For spectral
  components see the [guide](docs/guide/spectral/new_modules.rst).
- **Prefer existing code (2026-12-20).** Look in spaSED and the common libraries (numpy, scipy, astropy, photutils,
  statmorph, scikit-image, reproject) before writing a helper. In-house code needs a real gain (GPU / JAX, speed,
  memory, fit); say which.
- **No Prospector compatibility (2026-12-09).** Deviate where it is more correct or readable; no shims. Changes to the
  forward model's numbers need the user's call on timing relative to running experiments.
- The forward model and fitting are JAX-only and must stay `jit` / `grad` compatible.

## Conventions that cause silent bugs

- **Mask:** `True` = excluded, everywhere. `ImageObservation.good` is the pixels used.
- **Flux:** maggies. Convert once in `ObservationSet.add_band(flux_unit=...)`; the error floor is applied once.
- **Spectral units:** continuum is ln L_nu [Lsun/Hz], absolute; lines are L [Lsun].
- **`theta` order is a storage contract:** free parameters in declaration order, shared first, each in C order. Use
  `layout.pack` / `unpack`, never `ravel_pytree` on a dict of fields (it sorts the keys).
- **`ContinuityPrior(pixel_sigma=...)`** is in the parameter's physical units (0.1 for `logmass` is 0.1 dex).
- **Units checks:** PSFs are given on the observed pixel scale; model and observed footprints must match unless
  `allow_partial_overlap=True`.

### Precision

Runs use float32. It works because small matmuls ask for `Precision.HIGHEST`, sampling is centred on a reference
(`u_ref`), and the likelihood is a delta-chi2. Keep all three, and take array dtypes from `_float_dtype()`.
`spased.spectral` instead follows JAX's default float. S/N above ~100 per pixel should carry an `error_floor`.
Details: [spased/README.md](spased/README.md).

## Running and testing

- **On the Mac** use the `sed` environment (`/Users/saifa/Software/miniforge3/envs/sed/bin/python`), never the system
  `python3`. It has the server's libraries, with JAX on the CPU, and FSPS (`SPS_HOME=/Users/saifa/Software/fsps`).
  Tests and scripts may run here, JAX included, if each takes **at most 5 minutes** (user, 2026-12-22). Set a timeout.
- **On the GPU server** the user runs anything longer, and anything whose point is GPU behaviour (speed, memory,
  float32 on the GPU, full fits). Give them the exact command. A local pass says nothing about those.
- `python -m pytest tests/` runs the suite. `--run-slow` adds the long tests, only when the code they cover changed.
- **Few, necessary tests (2026-12-22).** Add a unit test only for something that could really break, and prefer extending
  an existing one. Run the tests for what changed once, then the suite once at the end if it fits the time limit. Check
  more deeply only for silent-bug risks: Jacobians, priors, units, masks, `theta` order.
- `sedpy` on PyPI is a different package: install `astro-sedpy`.

## Keeping the documents short

The plan is one page (at most ~100 lines): replace, don't append. Results and reasoning go to the history. Use the
`plan-maintenance` skill when editing the plan or the cell index, and the `history` skill to add an entry. Rules belong
in this file only when they apply to most sessions.
