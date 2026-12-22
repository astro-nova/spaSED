# Sampler development: what counts as done, and as evidence

Read before interpreting a run or proposing a test. The [plan](new_plan.md) says what to do next. Shortened 2026-12-22
([previous version](archive/sampler_gates_snapshot_2026-12-22.md)). Labels: **[confirmed]** user decision (dated) ·
**[proposed]** awaiting confirmation.

**Treat these gates as working rules, not facts (user, 2026-12-22).** Many were written by agents and some are too
conservative or untested. Before relying on a rule for a verdict, check how it scores chains that are right by construction.
The R-hat < 1.01 / settled-τ rule first used for G4 failed that check and was replaced (below).

## 1. Done: the stopping rule

Development stops when one automatic procedure passes all of these. Anything further is optional.

| # | Criterion | Status |
|---|---|---|
| G1 | Under 10 h per source at ~80 × 80 on this GPU, all setup and adaptation included, reaching the precision of G5 | [confirmed 2026-11-18]; precision clause [proposed] |
| G2 | One procedure and one set of settings for every image. Automatic adaptation within a fit is allowed | [confirmed 2026-11-17, 2026-10-14] |
| G3 | Evidence on both real images (AGN host, TNG) and both mocks (galaxy, quasar) | [confirmed 2026-11-23] for the real images; mocks [proposed] |
| G4 | Independent fits from substantially different starts agree on the main scientific quantities, judged against their Monte Carlo error and their scientific significance | [proposed] |
| G5 | Adequate precision for a predefined set of global and spatial summaries; per-pixel reliability reported separately | [proposed] |
| G6 | Quantities a run cannot resolve are flagged, never reported as reliable | [proposed] |
| G7 | Known-answer targets: per-run configuration weights within ±0.1, failures preferably none; calibrated recovery across repeated experiments | [confirmed 2026-11-23]; second part [proposed] |

Each gate is PASS, FAIL or UNRESOLVED (not enough evidence). Not required: full temperature round trips on every image,
fast standalone HMC chains, or every diagnostic being perfect.

## 2. What counts as evidence

- **End to end.** Judge a method by full fits at matched wall time, adaptation included. Fixed-β screens, replays and
  single chains locate a problem; they never justify a default.
- **Convergence needs agreement across independent runs** as well as R-hat and correlation times. A τ still rising with
  batch length means unresolved, and its ESS is too optimistic (`nr.tau_profile`).
- **Truth only scores.** Keep it out of initialisation, adaptation, stopping and sampler choice.
- **Scope.** Say which image and run a verdict covers. Agreement across starts does not prove completeness, and
  disagreement does not by itself establish separate solutions.

### Testing philosophy

Name the claim before choosing the test. These are separate questions:

| Question | Test |
|---|---|
| Did we implement the intended target? | Compare predictions, noise and prior terms with an independent calculation at common states |
| Is the sampler accurate? | Compare with a reference posterior (dynesty, exact draws) on a small scene |
| Is it reproducible at full size? | Independent starts and seeds on the same data (G4), judged by the agreement rule below |
| Did we recover this galaxy? | Posterior intervals against the injected values; report misses even when the photometry fits |
| Are the intervals calibrated? | Simulation-based calibration: truths drawn from the prior |

**The agreement rule (user, 2026-12-22; [agreement.py](../tests/mock_galaxy/agreement.py)).** [confirmed] For every quantity, each pair of runs must have
centres within 0.5 posterior sd and widths within 30%, beyond Monte Carlo error. Verdicts: agree, DISAGREE, unresolved (too few draws, or
still drifting). On simulated chains correct runs were never failed from 50 independent draws per run on, and bad runs never passed.
Correct runs need 300–400 draws of the slowest quantity to agree reliably. The ±0.1 in probability of G7 stays for known answers.

A single fit to one mock settles neither accuracy nor reproducibility, however close to the truth it lands. When a mock
misses its truth, check the target once, then go to these tests rather than explaining that one galaxy. If independent
runs agree and share a miss, treat it as a scientific warning about degeneracy or priors.

## 3. Before starting a new investigation

Write these in the plan first **[proposed 2026-12-22, condensed from eight]**:

1. **The decision it changes.** If every outcome leads to the same next step, skip it.
2. **The end-to-end failure it addresses,** and why the change is general rather than fitted to one mock.
3. **What the history says** about the same idea, and what is different now.
4. **The result that stops it, and the budget** (GPU hours). One change against the baseline, cheapest decisive test first.

A credible correctness bug (likelihood, prior, acceptance, reversibility, Jacobian, convergence reporting) is
investigated at once.

## 4. When to stop an investigation

Stop when the question is answered (inconclusive counts), the budget is spent, the gate does not move, or it needs
image-specific tuning. Record it in the history and return to the plan.

**[proposed 2026-12-22]** Two remedies tried for the same symptom without moving the end-to-end result means the
diagnosis is in doubt: go back to the smallest scene that fails instead of trying a third.

## 5. Phase order

The [plan's test ladder](new_plan.md#test-ladder): one zone, 3 × 3, mock galaxy, then the quasar and the real images. Move
up only after a pass. This replaces the earlier order that began with M1 against M3 **[proposed 2026-12-22]**.
