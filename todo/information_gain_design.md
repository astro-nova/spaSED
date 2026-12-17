# Prior-to-posterior information gain: design and Phase 1 results (revision 3)

**Status 2026-12-17.** The design was approved for Phase 1 after two reviews. Phase 1 code exists and has been
run on CPU: [information.py](../spased/fitting/information.py),
[tests](../tests/test_information_gain.py) (pending pytest on the server) and the
[validation suite](../scripts/information_gain_validation.py). **A decision is open (§6) before Phase 2.** None of
this changes the sampler, the scientific priors or the benchmark configuration. Labels follow
[new_plan.md](new_plan.md).

**Revision 3 changes (second review).**
- Coverage is checked locally across the posterior: equal-posterior-mass intervals, not only the median split.
- Values beyond the extreme prior draws are treated explicitly.
- The bound and the Dirichlet spread are labelled conditional.
- The prior-side spread and the half-split difference are kept separate; neither decides the status.
- Estimators are compared by bias, sd and RMSE, with no pass rule.
- The number of prior draws M, the bin rule and the memory budget are deferred to the results.

## 1. Goal and limits

One number per quantity is reported to users:

    I(q) = D_KL[ p(q | D) || p(q) ]   in bits

Here p(q) is the marginal of q under the **full joint scientific prior**, including spatial priors and bounds.
Precedent: Simmonds et al. 2024 (JADES, MNRAS 535, 2998, App. C). We do not adopt their <1 / 1–2 / >2 bit
categories, because they are conventions. There are no information thresholds.

Limits, stated in every report:
- I is the **size** of the update, not its correctness and not a share of prior influence.
- A strongly informative wrong prior can give a narrow wrong posterior with almost no gain. Data can also move a
  posterior to a wrong place through noise, prior–data tension, misspecification or a sampling failure; I cannot
  tell these apart.
- I is not additive over pixels or quantities.
- I is not attributable to a pixel's own data: prior and likelihood correlations carry information.
- I is not a sampler diagnostic. Recovery and sampler reliability (G4–G7) are reported separately.

## 2. Phases

| Phase | Content | Exit |
|---|---|---|
| **1. One-dimensional estimator** (done, §5) | KL in bits; analytic prior CDF where it exists; empirical prior draws with a local coverage check; KDE vs equal-prior-mass histogram on known answers | One estimator and its validated range, **or** a recorded inadequacy and a question to the user (this is where we are) |
| 2. Application | Global and derived quantities; absolute (x_i) and relative (x_i − x̄, x̄ the unweighted map mean) pixel maps; explicit spatial contrasts; mock galaxy v1 and v2 | Maps and tables; recovery reported separately |
| 3. Only for a demonstrated inadequacy | Bias correction; tighter tail bounds or tail estimation; calibrated Monte Carlo errors; mixed discrete–continuous quantities | Entered through a failure in Phase 1 or 2 |

## 3. Phase 1 method (as implemented)

### 3.1 The prior-CDF coordinate

Each value is mapped to u = F_prior(q). KL is invariant under this map, and the prior becomes Uniform(0, 1).

- **Analytic CDF.** Used only for a parameter with an independent 1D prior and no spatial prior.
- **Empirical CDF, from exact joint draws.** Everything else, including a map's level (not uniform marginally).
  - The k-th sorted draw sits at k/(M+1), and values in between are interpolated linearly. With mid-ranks alone,
    posterior states inside one gap tie, and a KDE then resolves the ties as spikes.
  - **Values beyond the extreme draws** sit at the centre of the open tail gap (expected mass 1/(M+1)). They are
    never extrapolated towards the bounds. Under identity this is routine: with M = 10⁴ and n = 4096, a posterior
    state falls outside the drawn range with probability ~50% (reviewer).
- **Interpolation and ranks.** Interpolating inside a gap uses q's own coordinate. With gap-aligned histogram
  bins the estimate depends on ranks only, so it is exactly invariant to monotone transforms (tested).

### 3.2 Local prior coverage (before any estimate)

**The check.** Split the posterior into B equal-posterior-mass intervals (its quantiles; the outer intervals close
at the extreme states) and count the prior draws inside each. Because the intervals come from the posterior alone,
each count is Binomial(M, prior mass). An interval with no prior draw means **unresolved (coverage)**, and no
estimate is made. This catches:
- narrow concentrations well inside the prior (reviewer: 12 bits inside U(0, 1), which the median split missed);
- individual narrow modes;
- far tails.

**The conditional lower bound.** For an empty interval A, with confidence c (a user choice), Bonferroni over B
gives π_U = 1 − ((1 − c)/B)^{1/M}. By data processing:

    I ≥ KL(Bernoulli(1/B) || Bernoulli(π_U)).

It is reported as **conditional on the posterior mass of A being 1/B**: the posterior quantiles' own Monte Carlo
error is not yet included.

**Prior-side spread (diagnostic, conditional).** Sorted prior draws are uniform order statistics, so their
spacings are exactly Dirichlet(1, …, 1). Replicates of the spacings, keeping each value's position inside its
gap, are propagated through the estimate. This is conditional on the observed gaps and posterior occupancy, and
§5 D checks it against the actual spread. It is reported separately and does not decide the status.

### 3.3 Posterior side (diagnostic)

The half-split difference is the estimate on the first versus the second half of the states. It is a stability
check, not a standard error, and it does not decide the status. The quantity's existing correlation-time flag
(`assess_trace`) carries through in Phase 2.

### 3.4 Estimators compared

- **KDE.** Gaussian KDE of z = Φ⁻¹(u) against N(0, 1). The bandwidth is ISJ (Botev et al. 2010, reference
  implementation).
- **Histogram.** Equal-prior-mass bins, aligned to whole gaps with empirical priors, using either the
  Freedman–Diaconis width on u or 16 fixed bins.
- **Gaussian bound (internal only).** The bound I_G from the mean and variance of z.

## 4. Validation design (as run)

The script is [scripts/information_gain_validation.py](../scripts/information_gain_validation.py): 200
replicates, n ∈ {512, 4096}, prior analytic or M ∈ {10³, 10⁴}. The prior shape does not matter for empirical
priors (ranks), so every case uses U(0, 1). It took 47 s on 18 cores.

- **A. Known answers.** Identity: independent; AR(1) with ρ 0.9; and the reviewer's process (values uncorrelated,
  magnitudes persistent). Posteriors: Beta(2, 5) and Beta(20, 40), the latter also AR-correlated; a half-normal
  piled at a bound; normals with sd 0.05, 0.01 and 0.001 (2.3–7.9 bits); a bimodal mixture (reference by
  quadrature).
- **B. Coverage rates.** Unresolved rate per B ∈ {2, …, 64} and M ∈ {10³, 10⁴, 10⁵}. False alarms on identity and
  Beta(20, 40). Detection on 10- and 12-bit interior concentrations and on a narrow 10% mode.
- **C. The bound** on a far-tail posterior: arm A's mass contrast in prior-sd units, true 34.1 bits.
- **D. Spreads.** The Dirichlet spread against the actual spread over 100 independent prior-draw sets.

## 5. Phase 1 results [observed 2026-12-17, CPU]

**A. Bias / sd in bits** (n = 4096 unless stated; full tables come from the script):

| Case (true bits) | KDE, analytic | Hist-FD, analytic | KDE, M = 10⁴ | Hist-FD, M = 10⁴ |
|---|---|---|---|---|
| identity (0) | +0.003 / 0.001 | +0.003 / 0.001 | +0.003 / 0.001 | +0.004 / 0.001 |
| Beta(20, 40) (2.01) | −0.028 / 0.016 | +0.005 / 0.015 | **+0.28** / 0.10 | +0.008 / 0.035 |
| half-normal at a bound (3.28) | −0.023 / 0.017 | +0.005 / 0.017 | **+0.47** / 0.07 | +0.015 / 0.051 |
| normal sd 0.01 (4.60) | −0.028 / 0.016 | +0.007 / 0.016 | **+0.51** / 0.11 | +0.054 / 0.096 |
| normal sd 0.001 (7.92) | −0.029 / 0.016 | +0.005 / 0.016 | +0.56 / 0.31 | +0.41 / 0.39 |
| bimodal (3.32) | −0.023 / 0.018 | **−0.94** / 0.013 | +0.44 / 0.06 | **−0.76** / 0.16 |

**Analytic CDF.**
- The KDE is accurate everywhere, including the bimodal case and the bound: |bias| ≤ 0.03 bits at n = 4096 and
  ≤ 0.07 at n = 512.
- The FD histogram fails on the bimodal case. A global IQR gives bins too coarse for the narrow mode, so it loses
  0.9–1.8 bits.
- Sixteen fixed bins saturate at log2 16 = 4 bits (−1.6 at 4.6 bits, −4.9 at 7.9). Excluded.

**Empirical CDF: the KDE has a structural upward bias of 0.3–0.55 bits.**
- *When:* many posterior states share a gap between prior draws (n = 4096 at M = 10⁴; every case at M = 10³,
  including identity at +0.49).
- *Cause:* a true spacing is an Exp(1) multiple of 1/(M+1), but the empirical CDF maps each gap to the same width.
  In u, the posterior therefore carries gap-scale texture that the uniform reference lacks.
- *Mechanism:* ISJ adapts to fine structure and resolves the texture as information. The bandwidth collapses
  ~100× (0.033 → 0.0003 in z for Beta(20, 40)). At n = 512 and M = 10⁴ it is fine (−0.06 to +0.08), except at 7.9 bits.
- *The histogram* averages many gaps per bin and is unaffected, except on bimodal posteriors (FD as above). Where
  the prior is sparse (7.9 bits at M = 10⁴), both estimators are biased upward and noisy, as expected; the
  coverage check flags 92% of those cases at B = 16.

**The null floor depends on the dependence structure, not only on n** (mean estimate under identity; FD histogram,
analytic; KDE similar). This confirms the review, so no ESS-based null is used:

| | n = 512 | n = 4096 |
|---|---|---|
| independent | 0.011 | 0.003 |
| AR(1), ρ 0.9 | 0.047 | 0.009 |
| persistent magnitudes | 0.14 | 0.024 |

**Half-split.** Its RMS tracks the actual posterior-side sd over replicates (Beta(20, 40): 0.016 vs 0.015; AR
0.048 vs 0.043; persistent magnitudes 0.028 vs 0.021). By construction it does not include the prior side.

**Gaussian bound.** Its estimate exceeds the true KL in ~50% of replicates when the posterior is Gaussian in z,
and it is positive under the null. It stays internal, as the review recommended.

**B. Coverage.** Unresolved rate:

| B | false alarms: identity, Beta(20, 40) (all M) | 12-bit interior, M = 10⁴ | narrow 10% mode, M = 10³ / 10⁴ / 10⁵ |
|---|---|---|---|
| 2 | 0 | 0.55–0.59 | 0 / 0 / 0 |
| 8 | 0 | 1.0 | 0–0.04 / 0–0.03 / 0 |
| 16 | 0 | 1.0 | 0.95 / 0.66–0.68 / 0.02–0.04 |
| 32 | up to 0.21 (Beta(20, 40), M = 10³) | 1.0 | 1.0 / 0.98–0.99 / 0.31–0.36 |

**C. The bound** held in 100% of replicates, but it is loose: 3.0 bits (M = 10³) and 4.7 bits (M = 10⁴) against a
true value of 34.1 bits.

**D. The Dirichlet spread vs the actual spread across prior-draw sets.** For the FD histogram they agree within
a factor of ~1.4 (0.028 vs 0.028; 0.090 vs 0.079; 0.26 vs 0.36; 0.54 vs 0.58). For the KDE they do not agree
(texture).

## 6. Open decision [proposed, needs the user]

**Phase 2 needs empirical priors for almost everything** (pixels, levels, derived quantities, contrasts).
Analytic CDFs exist only for shared TopHat parameters. Neither estimator is adequate there as tested: the KDE has
the texture bias, and the FD histogram fails on multimodal posteriors. Options, each a single change tested on
the same suite:

1. **Histogram with a data-driven, multimodality-robust bin width**, e.g. leave-one-out cross-validated width
   (Rudemo 1982) on gap-aligned bins, with a **floor on prior draws per bin** derived by balancing the two plug-in
   biases. The prior-side texture bias is ≈ 1/(2j) nats for j gaps per bin; the posterior-side bias is
   ≈ (K_occ − 1)/(2n). Balancing them gives j ≈ n/K_occ: a bin holds at least as many prior draws as posterior
   states. *My suggestion to test first:* it keeps the histogram's exact prior-side law (D), and the floor has a
   derivation.
2. **KDE on a smoothed prior CDF.** Smooth the empirical CDF with the prior draws' own ISJ KDE (reflection at
   known bounds), which removes the texture. Against: the smoothing depends on q's coordinate, derived quantities
   have no known bounds, and the Dirichlet spread no longer applies.
3. **KDE in u with a bandwidth floor of j gaps.** This needs the same j as option 1, but lacks the histogram's
   exact prior-side law.

**Also needed from the user:**
- **B for the coverage check.** B = 16 had no false alarms and the best detection in this suite; that is evidence,
  not a derivation.
- **The confidence level** for the conditional bound.
- **M and a memory budget.** In this suite M = 10⁴ was adequate up to 4.6 bits but not at 7.9 bits, which the coverage check flags. At
  80 × 80 this costs ~0.5 GB per map in float64, plus temporaries (§7).

## 7. Phase 2 notes (unchanged in substance)

**Quantities.** Shared parameters (analytic CDF); derived scalars through `Quantity.func` on joint draws; the map
level x̄ = unweighted mean; absolute and relative pixels; contrasts as `Quantity`.

**Atoms.** Quantities with a point mass by construction (e.g. a per-pixel sSFR exactly 1/T when tage ≤ T)
declare it. Phase 1 supports continuous quantities only. Ties are never read as atoms.

**Reading the pixel maps.** High absolute and near-zero relative information is *consistent with* prior-shaped
structure. It does not establish it, and contrasts are the direct check.

**Cost.**
- *Memory:* `draw_exact_prior` is float64. Its box-continuity rejection builds batches of 2 × (remaining)
  proposals: three ~1 GB temporaries at 80 × 80 with 10⁴ draws, so draw in chunks.
- *Compute:* ~38k estimates at ~1–10 ms each.
- *Result:* CPU only; measure the peak.

**API (Phase 2, after §6).**
- `information_gain(fit, quantities=None, maps="free", contrasts=None, n_prior=None, seed=None)`, with `.table()`,
  `.maps` and `.plot_maps()`.
- The Phase 1 core is `kl_to_prior_1d`.
- No report integration and no stored file until Phase 2 has been looked at.
