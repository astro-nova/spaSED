# Sampler development: when it is done, what counts, and when to start something new

Standing guidance for the global sampler work (created 2026-12-17, revised after review the same day). Read it
before proposing any new sampler experiment, method or review. Three documents, three purposes: this one says what
success is and what justifies more research; [new_plan.md](new_plan.md) says what we are doing now and in which
order; [history.md](history.md) says what was tried and learned. Detailed statistical procedures live in their own
design notes. This page changes only when a rule changes.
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
UNRESOLVED (not enough evidence). An unresolved gate calls for the cheapest experiment that can decide it; only a
failed gate can motivate new algorithmic development.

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
- **Truth for evaluation only.** A posterior may legitimately sit away from a mock's truth (noise, priors, volume).
  Being closer to the truth does not make a sampler right.
- **Scope and labels.** Say which image and run each verdict covers; label observed / hypothesis / proposed /
  authorized. Agreement across starts does not prove completeness; disagreement does not by itself establish
  separate solutions.

## 3. Before starting a new investigation

All of these must hold, written in the plan before any code or GPU time:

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
