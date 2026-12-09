# Sphinx model builder work plan

## Goal

Create a browser-only model builder in the Sphinx user guide. Users select
components in sequence, expand finer constructor options, configure parameters
by component, and copy or download the resulting spaSED Python constructor.

## Requirements

- Stellar backend and SFH are required; all other component steps offer None.
- Include dust attenuation (with young-star and AGN screen choices), dust
  emission, AGN, nebular emission, and IGM absorption.
- Show constructor options separately from fitted physical parameters.
- Group parameters by owner; provide fixed/free, shared/spatial, prior, and
  initial-value controls using the documentation's recommendations.
- Explain how to supply spatial initial maps and spatial priors in Python.
- Add experimental Prospector, CIGALE, Bagpipes, and densebasis preset buttons.
  Their restrictions are deliberately illustrative UI test fixtures, not claims
  of scientific equivalence or implementations of those packages.
- Generate SpectralModel, scene_configs, and code obtaining the scene's theta.

## Implementation

1. [x] Inspect component APIs, documentation defaults, and the current theme.
2. [ ] Add a dependency-free JS catalog, dependency rules, parameter metadata,
   validation, and Python generation. Keep scientific defaults traceable to docs.
3. [ ] Build accessible sequential selectors, finer-option disclosures, grouped
   parameter editors, preset off states, and copy/download actions.
4. [ ] Add scoped responsive styles and register assets only on the builder page.
5. [ ] Add the page to the Sphinx navigation and spectral guide.
6. [ ] Check generated Python against real component declarations, exercise
   browser interactions and preset transitions, and build the Sphinx docs.
7. [ ] Record validation results and any deliberate limitations below.

## Design decisions

- Use bundled static JavaScript and CSS: no runtime server, CDN, or Python
  execution in the browser is needed.
- The Python API remains authoritative for parameter-vector order and grid
  broadcasting. Export a build_model(grid) function that returns the spectral
  model, scene model, and initial theta.
- Disable incompatible options with an explanation and reconcile selections
  when upstream choices change; never export hidden stale parameters.
- Preserve unrelated in-progress documentation/theme changes.

## Validation and limitations

Pending implementation.
