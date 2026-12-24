# Before a release: work list from the 2026-12-23 review

Source: GPT Astra's review of `global-fields` at `062c13e` ([history](history.md), 2026-12-23). The sampler work stays in
[new_plan.md](new_plan.md). Remove an item when it is done and record it in the history.

**The errors it found are fixed (2026-12-23):** parameter order and start values in saved stages, missing sampler records, fit results after an
extension, reading back a saved `InferenceConfig`, the AGN host script's data check, ages and SFRs for any SFH, invalid values in the convergence
check, saving built-in quantities. **Dropped (user, 2026-12-23):** settings for samplers written by users; we do not encourage them.

## Open, all [proposed]

- **Validate the public workflow, with its own defaults,** once the sampler design settles. The good mock results used the dev sampler: log SFH times,
  100 reflections per drift (public: 7), one metric per three temperatures, sampling chains without swaps.
- **Simulation-based calibration** (truths drawn from the prior) as a release milestone. Paused for now.
- **One implementation:** merge `spased/dev/` and `spased/inference/` copies (sampler, kernel, metric, target, ladder, autocorrelation).
- **Still to copy from dev, each after its test** (copied 2026-12-23: log SFH times, off by default, and the guarded metric solver):

  | What | Waits for |
  |---|---|
  | Log SFH times as the default | AGN host and TNG; the user's word, since it starts new warmups |
  | Several metrics per temperature (`n_metrics`) | AGN host, log age against log age with three metrics; a second start |
  | Faster emulator (`fast_emulator.py`) | One version that is not slower on TNG's five maps (GPU) |
  | "Explore, then sample" (now in scripts only) | The active question: low `tau` on the mock quasar, then real images |
  | 100 reflections per drift (public: 7) | The user's choice; the good mock results used 100 |
- **Small permanent test set:** flux conservation and units (SFHs: [test_stellar_ages.py](../tests/test_stellar_ages.py)). Fix or drop
  `test_scene_structure_on_the_toy_scene`, whose expectation is outdated.
- **The start of an exponential SFH in the spectrum:** its jump falls between two points of the time grid, which puts the recent SFR off by up to 3%
  (tau 0.5 Gyr, started 8 Gyr ago). Delayed tau is not affected. A change to the forward model's numbers: the user's call.
- **Documentation:** a weak per-pixel prior plus continuity is a strong prior on the galaxy-wide value (the dust experiments); show it as a diagnostic.
- **Packaging:** `Production/Stable` in `pyproject.toml` is premature (one line, any time); examples and installation check.
