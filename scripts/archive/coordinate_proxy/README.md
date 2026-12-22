# Linear against log SFH times (2026-12-22)

Two checks: the **real 3 x 3 scene** (use this one) and an earlier approximate stand-in (below).

## Real 3 x 3 scene: `coord_scene.py`

The reduced mock (3 x 3 at 0.6", 10 binned bands, 29 parameters) with FSPS spectra, PSFs and the fit's priors, sampled by
spaSED's own reflective HMC kernel (cap 100). float64 on the CPU, exact photometry, **no tempering**, one noise draw,
dense metric = covariance of the reference draws, chains started from those draws.

| Coordinates | Step | Acceptance | Divergent | Hit the reflection cap | Chains stuck > 90% of the time |
|---|---|---|---|---|---|
| linear | 0.025 | 0.58 | 11.6% | 13.4% | 19% |
| linear | 0.05 | 0.31 | 20.0% | 29.2% | 42% |
| log tau | 0.025 | 0.95 | 0% | 0% | 0% |
| log tau | 0.05 | 0.80 | 0.8% | 3.7% | 4% |
| log tau | 0.10 | 0.43 | 7.5% | 16.6% | 8% |
| log tage + log tau | 0.05 | 0.89 | 0% | 0% | 0% |
| log tage + log tau | 0.10 | 0.61 | 7.1% | 0.1% | 2% |

Curvature spread (99th / 1st percentile), best fixed metric: linear 173, log tau 13, log tage 102, both 14.

**Reference.** Differential evolution alone was still drifting after ~7000 steps. Restarted from the log chains it stayed
put, and all samplers then agreed on the medians (tau 2.1-2.5 Gyr, mean tage 4.0-4.3 Gyr). The upper tail of tau (84% at 3.4-4.3)
is not settled, so no efficiency is quoted: 48 chains of 60-150 transitions are too short. A dynesty reference is still
needed for an accuracy claim.

Reproduce (repository root, `sed` environment, SPS_HOME set, each call 1-4 min; REF, START, TAG, NC, NT are environment
variables, results in OUT):

    python tests/mock_galaxy/generate_mock.py --grid-n 3 --pixel-scale 0.6 --bin-observations --outdir DATA
    python scripts/archive/coordinate_proxy/coord_scene.py draws DATA OUT 210
    python scripts/archive/coordinate_proxy/coord_scene.py draws DATA OUT 230 11          # and 12: continued
    REF=draws_more11.npz,draws_more12.npz TAG=_w1 NC=96 NT=80 python .../coord_scene.py hmc DATA OUT log .12
    REF=hmc_log_.12_w1.npz TAG=_w2 NC=96 NT=240 python .../coord_scene.py hmc DATA OUT log .12
    START=hmc_log_.12_w1.npz python .../coord_scene.py draws DATA OUT 130 21
    REF=hmc_log_.12_w2.npz,draws_more21.npz python .../coord_scene.py curv DATA OUT
    REF=hmc_log_.12_w2.npz,draws_more21.npz NC=48 NT=100 python .../coord_scene.py hmc DATA OUT lin .05

## Approximate stand-in

Question: does sampling ln tage and ln tau reduce how much the posterior's curvature varies between states?

A 3 x 3 pixel, 29-parameter delayed-tau fit with the mock galaxy's priors, continuity widths and 2% error floor. The SSPs
are an **analytic approximation** (two blackbodies, L/M ~ t^-0.8), not FSPS. No PSF, no tempering. It tests the mechanism;
it does not predict the size of the gain on the real mock.

Run in this order from this directory (numpy only, about a minute each except the first, ~4 min):

    python coord_proxy.py 6000        # seed 0: reference draws (draws.npz) and the curvature spread
    python coord_seed.py 2600 1       # other noise seeds (1, 2, 3)
    python hmc_test.py linear 0.08    # HMC from the reference draws; also 0.04, 0.14
    python hmc_test.py log 0.2        # also 0.1, 0.35

Curvature spread = 99th / 1st percentile over posterior states of the largest Gauss-Newton eigenvalue in one fixed metric.

| Metric | Linear (seeds 0-3) | log tage + log tau |
|---|---|---|
| Posterior covariance (the best fixed metric) | 43, 19, 34, 19 | 8.9, 7.8, 9.2, 9.1 |
| Curvature at the mean | 66, 54, 103, 51 | 18, 14, 17, 14 |

HMC, seed 0, 48 chains x 120 transitions, exact reflections (correlation times this short a run gives are rough):

| Coordinates | Step | Acceptance | Divergent | Gradients per independent draw: tau / logzsol / mean tage / mean dust2 |
|---|---|---|---|---|
| linear | 0.04 | 0.95 | 0.1% | 2838 / 178 / 1578 / 171 |
| linear | 0.08 | 0.78 | 3.9% | 2088 / 622 / 1329 / 384 |
| linear | 0.14 | 0.52 | 11.4% | 1289 / 384 / 739 / 137 |
| log | 0.10 | 0.95 | 0% | 2111 / 159 / 360 / 153 |
| log | 0.20 | 0.85 | 0.1% | 1610 / 86 / 250 / 64 |
| log | 0.35 | 0.62 | 0.4% | 388 / 83 / 128 / 71 |

The proxy's posterior medians sat low in logzsol. The real 3 x 3 scene below sits high instead, so the proxy says nothing
about the mock galaxy's miss.
