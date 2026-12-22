# Sampler development: when it is done, what counts, and when to start something new

Standing guidance for the global sampler work (2026-12-17). Read before interpreting results, reviewing a
proposal or suggesting another test or method. This page defines success and what justifies more research.
[new_plan.md](../new_plan.md) sets the work order. [history.md](../history.md) records what was tried and learned.
Detailed statistical procedures live in their own design notes. This page changes only when a rule changes.
Labels: **[confirmed]** user decision (dated) · **[proposed]** awaiting the user's confirmation.

## 1. Done: the stopping rule

Sampler development stops when one automatic procedure passes all of these. Further optimisation is then optional
research, not a blocker.

| # | Criterion | Status |
|---|---|---|
| G1 | Under 10 h per source at ~80 × 80 on this 11.00 GB GPU, all setup and adaptation included, **including reaching the precision of G5** | [confirmed 2026-11-18]; precision clause [proposed] |
| G2 | One procedure and one set of settings for every image: no per-galaxy configuration, no tuning transferred between images. Automatic, data-driven adaptation within each fit is allowed | [confirmed 2026-11-17, 2026-10-14] |
| G3 | Evidence on both real images (AGN host, TNG) and both mocks (galaxy, quasar) | [confirmed 2026-11-23] for the real images; mocks [proposed] |
| G4 | Independent fits from substantially different starts recover consistent posterior distributions for the principal scientific quantities, judged against their Monte Carlo uncertainty as well as scientific significance (overlapping intervals are not enough when the medians differ by many Monte Carlo errors) | [proposed] |
| G5 | Adequate precision for a predefined set of global and spatial scientific summaries; per-pixel reliability reported separately, not required pixel by pixel | [proposed] |
| G6 | Quantities a run cannot resolve are flagged as such, never reported as reliable | [proposed] |
| G7 | Known-answer targets: per-run configuration weights within ±0.1, failures preferably none [confirmed 2026-11-23]; statistically calibrated recovery across repeated experiments, with no systematic bias and a failure rate fixed in advance | [proposed] for the second part |

**Every gate has three outcomes:** PASS (enough evidence that it holds), FAIL (evidence that it is violated),
UNRESOLVED (not enough evidence). Use the cheapest decisive check for an unresolved gate, preferably within
the planned comparisons. If none is available within budget, record the gap and the evidence that would reopen
it. Only a failed gate can motivate new algorithmic development. See § 3 for correctness concerns.

Not required: complete temperature round trips on every image, fast-converging standalone HMC chains, or every
intermediate diagnostic being perfect.

## 2. What counts as evidence

- **End to end.** A method is judged by full NRPT fits at matched total wall time, adaptation included, from
  independent starts. Fixed-β screens and standalone chains locate a problem; they never justify a default.
- **Convergence needs several kinds of evidence together:** the correlation-time profile, multi-chain diagnostics
  where chains are independent (start memory, within / pooled variance, rank-normalised split R-hat), and agreement
  across independent runs. No single diagnostic certifies it; losing memory of the start is not convergence.
- **Correlation times with their profile.** Report τ / ESS with the batch-length profile (`nr.tau_profile`). A τ
  still rising with the batch length is evidence of unresolved sampling, and the ESS then overstates the precision
  (not a guaranteed bound either way). Single estimators with a √n bandwidth saturate near √n / 2 (2026-12-17: the
  quasar's ESS was overstated several times). A profile judged resolved does not by itself certify convergence.
- **Truth for evaluation only.** Keep it out of initialisation, adaptation, stopping and sampler selection.
  A posterior may sit away from a mock's truth because of noise, priors or the volume of competing solutions.
- **Scope and labels.** Say which image and run each verdict covers; label observed / hypothesis / proposed /
  authorized. Agreement across starts does not prove completeness; disagreement does not by itself establish
  separate solutions.

### Testing philosophy

**Name the claim before choosing the test.** A mock gives us the generating parameters. We still have to
estimate their posterior given the noisy images. Report the following questions separately.

| Question | Evidence that bears on it |
|---|---|
| Did we implement the intended target? | Check parameter packing, support, predictions, noise weights and prior terms at common states against an independent calculation. Agreement at the truth checks that point only. |
| Are estimates reproducible and accurate? | For G4, repeat the same procedure on the same data with substantially different starts and independent sampler seeds. For accuracy on known targets (G7), compare with reference probabilities or moments. |
| Did we recover this galaxy? | Compare posterior intervals with the injected values for global quantities, radial contrasts and compact features. Report misses even when the photometry fits. Correlated pixels count as one scene. |
| Are intervals calibrated across experiments? | For simulation-based calibration, draw new truths from the fitted joint prior and new data from its likelihood. Account for correlated draws when checking ranks. Varying only the noise measures recovery for that fixed scene. |

Use **posterior intervals** to describe uncertainty about the galaxy and **Monte Carlo errors** to describe
uncertainty in the estimated summaries. Warmup diagnostics assess adaptation. Production traces and round
trips describe the states visited. A single fit to a hand-designed galaxy leaves G4 and G7 unresolved,
however close to or far from the truth it lands.

**When a mock misses badly**, record the affected quantities and check existing evidence for a concrete
target or reporting error (§ 3). Otherwise use the planned independent repeats on predefined summaries.

- **Disagreement beyond Monte Carlo error** calls for assessing G4 before ranking methods by speed.
- **Insufficient precision** leaves the comparison unresolved.
- **Agreement with a shared miss** warrants a scientific warning. Continue the planned comparison, keeping
  any prior changes separate. Agreement alone cannot rule out a shared blind spot.

**Defer tests whose outcomes all leave the decision unchanged.** For example, a single cold chain started at
the truth could stay there because movement is slow, or leave without ever returning. Neither outcome measures
the region's posterior mass. A high point density at the truth, weak correlations in the draws and successful
round trips also leave that mass unknown. If a plan treats such a check as decisive, flag the unsupported
inference, record what remains unresolved and return to the planned validation.

## 3. Before starting a new investigation

For a new investigation, record all of these in the plan before any code or GPU time.
Planned validation can resolve an open gate without first declaring a failure.

1. **It can change a decision.** State what development decision follows from each plausible outcome. If every
   outcome leads to the same next step, defer it. (Example: a further standalone metric rebuild, X9, led to "test
   improved NRPT warmup" whatever its result; the M1-versus-M3 comparison decides which metric we adopt.)
2. **A failed gate in an end-to-end run.** Which criterion of § 1 fails, on which image, with the evidence. A slow
   standalone kernel alone does not qualify (TNG cold chains, November; quasar X1 / X2, December).
3. **History checked.** Search history.md for the mechanism and the symptom; state what is different this time.
4. **General by construction.** It addresses a problem seen on more than one scene, or applies to any scene
   unchanged. No transformation or rule tailored to one mock.
5. **One change against a calibrated baseline.** One new mechanism at a time, same data, priors, starts and seed
   schedule; no mixing of complex algorithms (CLAUDE.md design rules).
6. **Pre-stated question and readings,** including the result that stops the line.
7. **Cheapest decisive test first.** Existing records and CPU replays before new GPU runs; bounded screens before
   long runs; ask before anything that could roughly double the cost.
8. **A budget,** in GPU hours and calendar time, agreed with the user; numbers in the method follow the
   no-arbitrary-numbers rule.

**Exception: credible correctness concerns** are investigated at once, even when the sampler looks fast and the
results plausible: likelihood or prior errors, invalid acceptance probabilities, broken reversibility, coordinate
transformation errors, incorrect convergence reporting. They still need items 3, 6 and 7. (Example: the factor's
round-trip check, X7.)

## 4. When to stop an investigation

- The pre-stated question is answered (positive, negative or inconclusive): record it in history and return to the
  phase order. A diagnostic that has answered its question is not extended to polish the answer.
- The budget is spent.
- The gate it was meant to move does not move.
- It starts to need image-specific tuning.

Deferred items wait in the plan's parked table with the condition that reopens them.

## 5. Phase order

1. Calibrated M1 on both mocks: warmup readiness, full NRPT, τ profiles.
2. The planned M1 versus M3 comparison.
3. The leading candidate on TNG and the corrected AGN host, from independent starts.
4. Gate outcomes (§ 1) across the whole benchmark suite: which fail, which are unresolved.
5. The highest-priority failure, entered through § 3; then repeat the affected validation.

An obvious correctness failure or a prohibitive cost found in any phase is investigated immediately. Otherwise,
how a problem shows across the suite is understood before another solution is designed.
