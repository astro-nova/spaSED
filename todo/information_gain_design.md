# Prior–posterior distance for spaSED

**2026-12-17 · Implemented as optional post-processing.** Use one measure, the two-sided
Kolmogorov–Smirnov (KS) distance. This replaces the KL estimator experiments. It does not
change the fit, the scientific prior, warmup, stopping rules or the Arm B work order.

## What the number means

For each scalar q, compute the largest absolute difference between two empirical cumulative
distributions over all thresholds t.

    D(q) = max_t | P_posterior(q ≤ t) − P_prior(q ≤ t) |

D ranges from 0 to 1. A distance of 0.3 means the largest change in probability below a
threshold was 30 percentage points. Identical empirical distributions give 0. Completely
separated samples give 1. The score has no units. It cannot be read as a fraction of prior
influence, used to certify recovery or summed over correlated pixels. It can saturate, so
keep the posterior intervals alongside it.

## Using the report

For a saved workflow fit, use the model and scientific priors recorded with that fit.

```python
from spased.fitting import load_result, prior_posterior_distance

fit_result = load_result(workdir, 5)
report = prior_posterior_distance(fit_result)
report.table()
report.plot_maps()
```

For a direct NRPT run, the mock results notebook already has the kept cold states
(`samples`), the corresponding prepared model and the run seed. Use the correct model
for each mock version. The continuity widths differ.

```python
from spased.inference import SampleSet
from spased.fitting import prior_posterior_distance

report = prior_posterior_distance(
    SampleSet(theta=samples, quantity_names=REPORT), model=model, seed=SEED
)
report.maps["tage"]["relative"]
report.maps["tage"]["relative_resolved"]
```

- Default rows cover the fit's named quantities, free shared parameters and the unweighted
  spatial mean of each requested map component. Pass `quantities=[...]` for a selection,
  including custom `Quantity` contrasts. Pass `maps=[]` to skip maps and their means.
- **Absolute** compares each pixel value. **Relative** compares that pixel minus its own
  map mean, recomputed for each draw and component. An update to the mean alone can give
  large absolute distances while leaving the relative maps unchanged. For a specific
  spatial claim, also measure the contrast directly. Marginals can miss joint changes.
- Both maps use the same 0–1 colour scale. Grey means unresolved sampling. The arrays
  retain the raw distances and separate sampling flags.
- For a scalar only, `ks_distance(posterior, prior_draws, weights=None)` returns D directly.

## Computation and reliability

- Use independent [full joint prior draws](../spased/fitting/prior_draws.py) with physical
  bounds and spatial coupling. Compute the same quantities on both sets of physical states.
  The sampler's hot reference can omit prior terms. Never silently substitute it.
- By default draw one prior state per kept posterior state in chunks, using a child random
  stream of the fit seed. Override with `n_prior` and `seed`, or pass `prior_draws` in the same
  physical layout. The report records sample counts and seed. Unsupported exact priors
  require externally supplied joint draws. No likelihood evaluations are needed.
- Keep repeated production states with their full multiplicity. Evaluate both CDFs after
  ties. For weighted posterior draws use cumulative normalised weights and ignore zero mass.
  No binning, density estimation, tuning or arbitrary information thresholds.
- Use D descriptively for MCMC. The usual independent-sample KS p-value does not apply.
  The [implementation](../spased/fitting/information.py) uses the existing
  [trace assessment](../spased/inference/autocorr.py) on each kept scalar or pixel trace,
  retaining unresolved fit flags. This assesses sampling of the quantity and cannot certify
  the precision of D or exploration of unseen modes. Unequal weights leave the trace flag
  unassessed (`None`). Check independent fits before interpreting small differences.
- Follow the [sampler gates](sampler_gates.md#testing-philosophy) for recovery and convergence.

## Validation and stopping point

[Unit tests](../tests/test_information_gain.py) cover ties, weights, monotone transforms,
shared parameters, derived contrasts, map components, repeatability and unresolved flags.
Run `python scripts/information_gain_validation.py` for a CPU check against
[SciPy's two-sample KS statistic](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ks_2samp.html).

In 50 simulations per case with 4,096 posterior states and 10,000 prior draws, both marginals
were uniform. Mean empirical D was 0.0166, 0.0231 and 0.0407 at hold probabilities of 0, 0.5
and 0.8. These examples illustrate finite sampling noise. They are not reporting thresholds.

The next application is to the saved mock fits. Check the age and dust contrasts alongside
their posterior intervals and reliability flags. Keep this independent of sampler selection.
