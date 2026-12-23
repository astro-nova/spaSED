# Library fixes: work list from the 2026-12-23 review

What is wrong in the library outside the sampler. Source: GPT Astra's review of `global-fields` at `062c13e` ([history](history.md),
2026-12-23). The sampler work stays in [new_plan.md](new_plan.md). Remove a row when it is done and record it in the history.

**Done 2026-12-23:** parameter order and start values in saved stages, missing sampler records, fit results after an extension, reading back a
saved `InferenceConfig`, the AGN host script's data check. **Dropped (user, 2026-12-23):** settings for samplers written by users. We do not
encourage users to write their own sampler.

## Next: reported quantities [proposed]

| # | Problem | When it bites |
|---|---|---|
| B1 | **Wrong ages and SFRs for an exponential SFH.** Any model with `tage` and `tau` gets the delayed-tau formulas ([quantities.py](../spased/fitting/quantities.py)); reviewer's example: 1.56 Gyr instead of 2.16. Binned SFHs get no age or SFR at all | `ExponentialSFH`, or a user's SFH with these names. Delayed-tau is right |
| B2 | **Invalid values are dropped before the convergence check**, so a half-NaN trace can be "resolved" ([autocorr.py](../spased/inference/autocorr.py)) | A reported quantity that is sometimes not finite |
| B3 | **Built-in quantities passed as objects** may not save (their function is a closure; failure not rerun); names work | `report_quantities=[delayed_tau_sfr(100)]` |

**B1, one method set on `SSPStars` for every SFH (user's idea, 2026-12-23).** `SSPStars.basis_amplitudes` already returns, for any SFH, the mass
formed at each SSP age (`basis="ssp"`) or in each age bin (`basis="bins"`), the same numbers the spectrum is made from. From it:

| Quantity | `basis="ssp"` | `basis="bins"` |
|---|---|---|
| SFH: mean SFR in given time windows | Any SFH, at the resolution of the SSP ages | Exact: constant SFR in each bin |
| Mass-weighted age | Mass × SSP age | Mass × bin centre |
| Light-weighted age | Mass × light per mass at the pixel's metallicity × SSP age | The table has each bin's light but not its light-weighted age: needs one more column in the table, or the SSP grid |

- `mw_age`, `log_sfr_100myr` and a new `lw_age` in `report_quantities` would call these methods, for every SFH, a user's included.
- **To decide with the user:** the light (rest-frame wavelength or filter; before or after dust) and the bins' light-weighted age.
- Delayed-tau keeps its exact formulas as the check, and for the recent SFR long after the peak, where sums round to zero (history 2026-11-23).
- The spectrum caps `tage` at the age of the universe, the present formulas do not. The new methods would follow the spectrum.
- B2: any invalid value makes the quantity unresolved, with the count. B3: small picklable objects instead of closures.
- Tests: each SFH against direct integration.

## Before a release [proposed]

- **Validate the public workflow, with its own defaults,** once the sampler design settles. The good mock results used the dev sampler: log SFH times,
  100 reflections per drift (public: 7), one metric per three temperatures, sampling chains without swaps.
- **Simulation-based calibration** (truths drawn from the prior) as a release milestone. Paused for now.
- **One implementation:** merge `spased/dev/` and `spased/inference/` copies (sampler, kernel, metric, target, ladder, autocorrelation).
- **Small permanent test set:** SFH calculations (with B1), flux conservation, units. Fix or drop
  `test_scene_structure_on_the_toy_scene`, whose expectation is outdated. Shorten the end-to-end workflow test: it exceeds 5 minutes on the Mac.
- **Documentation:** a weak per-pixel prior plus continuity is a strong prior on the galaxy-wide value (the dust experiments); show it as a diagnostic.
- **Packaging:** `Production/Stable` in `pyproject.toml` is premature (one line, any time); examples and installation check.
