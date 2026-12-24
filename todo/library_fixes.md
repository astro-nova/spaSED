# Before a release: work list from the 2026-12-23 review

Source: GPT Astra's review of `global-fields` at `062c13e` ([history](history.md), 2026-12-23). The sampler work stays in
[new_plan.md](new_plan.md). Remove an item when it is done and record it in the history.

**The errors it found are fixed (2026-12-23):** parameter order and start values in saved stages, missing sampler records, fit results after an
extension, reading back a saved `InferenceConfig`, the AGN host script's data check, ages and SFRs for any SFH, invalid values in the convergence
check, saving built-in quantities. **Dropped (user, 2026-12-23):** settings for samplers written by users; we do not encourage them.

## Open, all [proposed]

- **Validate the public workflow, with its own defaults,** on the GPU. Since 2026-12-24 they are those of the good mock runs (log SFH times, 100
  reflections per drift, explore then sample, shared look-up in the emulator) except one metric per three temperatures (`rungs_per_band: 3`), a memory setting.
- **Simulation-based calibration** (truths drawn from the prior) as a release milestone. Paused for now.
- **One implementation:** merge `spased/dev/` and `spased/inference/` copies (sampler, kernel, metric, target, ladder, autocorrelation).
- **Still to copy from dev, each after its test** (moved 2026-12-23 and 24, user: log SFH times, the guarded metric solver, the faster emulator,
  explore then sample, 100 reflections):

  | What | Waits for |
  |---|---|
  | Several metrics per temperature (`n_metrics`) | Stays in dev (user, 2026-12-24): AGN host, log age against log age with three metrics; a second start |
  | Leaner kernel (`lean_kernel.py`) | Timed on the GPU 2026-12-24: 3.2× at TNG's size for chains at β = 1, same transitions. The user's go-ahead **[proposed]** |
  | Summed light per patch (`patch_light.py`) | A server test **[proposed]**: [23_12_play.md](23_12_play.md) |
- **Small permanent test set:** flux conservation and units (SFHs: [test_stellar_ages.py](../tests/test_stellar_ages.py)). Fix or drop
  `test_scene_structure_on_the_toy_scene`, whose expectation is outdated.
- **The start of an exponential SFH in the spectrum:** its jump falls between two points of the time grid, which puts the recent SFR off by up to 3%
  (tau 0.5 Gyr, started 8 Gyr ago). Delayed tau is not affected. A change to the forward model's numbers: the user's call.
- **Documentation:** a weak per-pixel prior plus continuity is a strong prior on the galaxy-wide value (the dust experiments); show it as a diagnostic.
- **Packaging:** `Production/Stable` in `pyproject.toml` is premature (one line, any time); examples and installation check.
