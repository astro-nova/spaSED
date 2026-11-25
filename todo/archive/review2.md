# Global sampler: ranked suggestions and a critique of what was tried

*9 October 2026. Based on `history.md` and `new_plan.md` as of today. Numbers
come from those files unless marked as my own checks (Appendix A). "CV" means
a collective variable: one number computed from the whole state, such as the
mean dust2 over the outer ring, or a shared parameter.*

## Summary

The local machinery works, and the diagnostics you built (the ideal-swap null,
lineage memory, origin groups) describe the failures well. Read together with
known results on tempering, they point to one conclusion: the hardest part of
the problem sits on the temperature path, at intermediate β, while the β = 1
posterior you actually want is comparatively benign.

- On the AGN host, replicas carry their origin through β ≈ 0.004–0.03. There a
  galaxy-wide dust2 level switches between a broad state that holds prior
  volume and a data-favoured state.
- The TNG galaxy shows the same kind of coexistence in its fixed-β runs
  (β = 0.01 and 0.1: old/clear and young/dusty, R-hat ≈ 2). Its prior path is
  also long (Λ ≈ 51).
- At β = 1, local mixing is fine on the TNG galaxy and acceptable on the AGN
  host.

A narrow basin favoured at β = 1 next to a broad basin favoured when heated is
the textbook case of slow tempering. When the two carry comparable mass at the
target, parallel and simulated tempering mix slowly, and adding or moving
temperatures doesn't fix it (Woodard, Schmidler & Huber 2009). When they don't
carry comparable mass, the minority basin doesn't matter and nothing needs to
cross. In both cases, further tuning of the ladder at the front is unlikely to
pay off.

What a global sampler has to deliver is the β = 1 posterior, including the
weights of any competing basins. Both can be had without crossing the front,
using the model's own galaxy-wide CVs (field levels by region, shared
parameters), the same set for every image. My ranking:

1. **Measure free-energy profiles along those CVs at β = 1 with umbrella
   sampling and MBAR** (about 1–2 GPU hours per image). This tells you whether
   β = 1 has competing basins at all and gives their weights with error bars.
   Run at the AGN front, it also settles A3d's question (two states or one slow
   state) directly.
2. **If competing basins have comparable weight, replace the temperature ladder
   with a bias ladder at β = 1.** All replicas stay at β = 1 and differ only in
   how much they flatten the free energy along the slow CVs. Swap acceptance
   then depends only on the CV values, so the path length grows with the number
   of biased CVs rather than with the 10⁴ coordinates. My check gives Λ ≈ 2–8
   for 5–30 CVs, against 23–51 for temperature.
3. **If the basins are well separated, or if you are willing to drop "no
   merged runs", use an explore-then-weight pipeline**: multistart discovery,
   β = 1 sampling per basin, MBAR weights. It is simpler and fits in 10 h.

Items 4–6 follow: an AGN mock that separates sampler problems from the accepted
core misfit; reflective HMC in θ, which removes the bound pile-up geometry that
D0b–D0d found on both images; and NCMC reusing maps A, B and +G, if hidden slow
directions appear. I'd let N3 finish as a screen, but not invest further in the
temperature path for these two images.

## 1. What the results say

### 1.1 The temperature path is long because the data inform many directions

Along a path from the prior, the local barrier λ(β) is set by the spread of V
at that β (λ ≈ sd(V)/√π when V is Gaussian). The total Λ grows like the square
root of the number of data-informed directions, times the log of how strongly
the data compress them (Atchadé, Roberts & Rosenthal 2011; Syed et al. 2022).
NRPT's wall-clock latency then grows like Λ³; you measured ~157 h per tagged
round trip on the TNG galaxy. NRST pays for M chains per step instead of N
replicas, which is why N1 and S3a favour it there. Neither changes Λ.

A rough reading of the AGN numbers (Appendix A4): the prior path's λ(1) ≈ 6
corresponds, in a Gaussian picture, to a few hundred well-constrained
directions at β = 1. So most of the 16k coordinates are prior-dominated, and
the data pin a few hundred collective combinations. This fits your finding that
the slow modes are few and galaxy-wide.

### 1.2 The fronts are a known hard case for tempering

The old AGN dust1 structure had a narrow low basin at the bound and a broad high
basin with ~0.6–0.7 dex more mass, switching freely only below β ≈ 0.1 and
never above 0.3. The new dust2 front at β* ≈ 0.015–0.02 has the same structure
as far as the pilots show: one state favoured by the data, the other holding
prior volume and winning when the likelihood is weakened.

Woodard, Schmidler & Huber (2009) call this "persistence". As β decreases, the
narrow basin's share collapses, typically exponentially in the number of
parameters that differ between the basins. Hot replicas then almost never carry
it, and the cold chain has to enter and leave it by local moves. They show that
parallel and simulated tempering mix slowly when a narrow and a broad basin
carry comparable mass at the target, with the slowdown growing with dimension.
For the mean-field Potts model the slowness holds whatever the number and
placement of temperatures (Bhatnagar & Randall 2004; Woodard et al. 2009).
Machta (2009) gives the physicist's version for first-order-like transitions.

Their theorems are stated for tempering the whole density. The same argument
applies to likelihood tempering when the broad basin is the one with more prior
volume, as here, though I don't know of a theorem that covers that case
directly. NRST changes how replicas walk the ladder and leaves this untouched. A3d's two-component reading is provisional, as Astra noted;
suggestion 1 tests it.

### 1.3 β = 1 is not where the main trouble is

- **TNG galaxy:** chains from 4 optima reached one region at β = 1 (R-hat
  1.05). Region crossings went A → B only. Summaries at β = 1 decorrelate
  within ≤ 5 sweeps.
- **AGN host (new pilot):** β = 1 acceptance is 0.92; the slowest summary
  (dust4) runs at ~10–50 ESS per hour depending on the estimator, the median
  at ~100.
- **Slow directions at β = 1 exist:** the TNG outskirts take > 750 iterations
  to settle from the reference, and the old AGN high-dust1 basin was
  metastable at β = 1 for ≥ 80 min. These are relaxation and metastability
  problems inside a posterior that mixes locally; none of them involves a
  51-unit path.

The open global question at β = 1 is therefore the weight of any competing
basin, and that is a free-energy question.

### 1.4 Free energy along a CV, briefly

Take a CV s(x), for example the mean dust2 in the outer ring. Its posterior
marginal p(s) is a one-dimensional density. Its free energy is F(s) = −ln p(s),
in nats.

F counts two things: how well states with that value of s fit, and how many
such states there are (prior volume). That second part is why a broad basin can
beat a narrower one that fits better.

- A basin is a well in F.
- Its posterior weight is the integral of e^(−F) over the well.
- A basin whose minimum is 7 nats above the best one holds roughly e^(−7) ≈ 0.1%
  of the mass, if the wells have similar widths.

## 2. Ranked suggestions

Ranked by expected value per unit of effort, given what is already built. Items
1–3 share the same CVs and should be read together.

| # | suggestion | kind | rough cost | what it gives |
|---|---|---|---|---|
| 1 | Free-energy profiles along model CVs at β = 1 and at the AGN front (umbrella sampling + MBAR) | experiment; also the weight estimator for 3 | 1 day code; 1–2 GPU h per image | whether β = 1 has competing basins, their weights, the nature of the front |
| 2 | Bias ladder at β = 1 (replica exchange in CV-bias strength) | global sampler | 3–5 days | mixing between basins without a temperature path; Λ ≈ 2–8 |
| 3 | Explore-then-weight pipeline | production design | 2–3 days on top of 1 | posterior with basin weights and a discovery flag, in < 10 h |
| 4 | AGN mock without misspecification, front test only | experiment | ½ day; 1–2 GPU h | whether the AGN front is a sampler problem or a symptom of the core misfit |
| 5 | Reflective HMC in θ for bounded fields | local kernel | ~2 days | removes the u-space pile-up geometry; faster level relaxation, better references |
| 6 | NCMC along the CVs, with maps A/B/+G as the driving steps | basin-switching move | ~1 week | exact jumps if 1 shows hysteresis or 2 stalls |
| 7 | Reduced-size testbed (binned model grid) | process | ~1 day | cheap screens, long ground-truth runs, scaling with size |
| 8 | Exact conditional draws of the amplitude field | model-level | needs a prior decision | removes the commonest follower from every collective move |
| 9 | Multigrid slice patterns (all patch scales) | local kernel | ~1 day | within-basin ESS of field summaries |
| 10 | SNAPER or ChEES for trajectory length | local kernel | ~1 day | replaces the failed jitter rule; mainly saves cost |

### 1. Free-energy profiles along model CVs (umbrella sampling + MBAR)

**What it is.** Run K chains in one batch, each with an extra quadratic penalty
(a "restraint") that holds the CV near its own value s_k. Chain k samples
π_β(x)·exp[−κ(s(x) − s_k)²/2]. Each window only has to explore a narrow slice
of s, so it equilibrates quickly even when moving between basins would take
forever. MBAR, the multi-state version of the BAR you already use in N2,
removes the restraints exactly and stitches the windows into one curve F(s)
with error bars (Torrie & Valleau 1977; Shirts & Chodera 2008).

**Why it works where the region weights failed.** The translation and
fitted-map estimates of ln(Z_B/Z_A) compared two 24k-dimensional distributions
in one step. A few draws dominated, and the spreads were thousands of nats.
Umbrella sampling splits the comparison into steps between overlapping windows,
each worth a few nats; a temperature ladder needs many rungs for the same
reason.

Your restrained integration along tage[outer] was a version of this. It passed
its feasibility test and was shelved only because the coordinate was picked by
hand. A selection rule removes that objection.

**A first run.**
- **CVs:** the model's galaxy-wide coordinates, the same list on every image:
  - for each spatial field, its mean in u over the grid and over each radial
    ring you already use for slice patterns;
  - each shared parameter.

  Pick 2–3 per image by one rule: the largest standardized difference between
  independently started chains (or between origin groups), with ties broken by
  the integrated autocorrelation time at β = 1. On the pilots' evidence the
  candidates are tage[outer], tau[outer] and dust2[outer] on the TNG galaxy,
  and the dust2 level, logmass[mid] and dust_index on the AGN host.
- **Windows:** 16 per CV and per starting side. They span the CV values seen
  across multistart optima and pilot states, plus a margin. Set the spacing Δs
  to about one within-window sd and κ ≈ 1/Δs². Raise κ where F is steep, so
  that κΔs exceeds the mean force.
- **Starts:** two complete sets, one pulled from each end; each window is
  seeded from its neighbour's last state as the centre is stepped across.
  - The two sets agree within errors: the windows are equilibrated.
  - They disagree (hysteresis): some slow direction is orthogonal to s. Add the
    field's spread as a second CV, or go to suggestion 6.
- **Length:** ~100 settling sweeps plus 300–500 kept per window, with the
  current kernel (HMC + slices + metric) and the restraint included in the
  target. That is 32 chains per CV (two batches of 16 on the TNG galaxy):
  1–2 GPU h per image for 2–3 CVs.
- **Analysis:** MBAR on the per-window samples (`pymbar`), block bootstrap for
  the errors, and its overlap matrix to check the window spacing.
- **At the AGN front:** the same, with chains at fixed β ≈ 0.017 along the
  dust2 level.
  - Two wells with a barrier, and no hysteresis, support the first-order
    reading. Such a barrier can be flattened by a bias along the CV at those
    temperatures (as in PT-metadynamics), or avoided altogether by staying at
    β = 1 (suggestion 2).
  - One broad well means the front is kinetic: F is flat but motion along it is
    slow. A bias then helps little, and faster moves along the CV are the
    remedy (suggestions 5 and 6).

**How to read it at β = 1.**
- **One well along every scanned CV on both images:** no competing basin along
  the slow directions. Stop working on the global ladder for these images.
  Production becomes multistart + β = 1 sampling, with this scan kept as the
  global evidence.
- **Several wells, but the others carry < 0.1% of the mass** (about 7 nats
  above the best, for wells of similar width): the conclusion is the same;
  report ΔF with its error. On the TNG galaxy I'd expect region A to land far
  above region B, given B's better fit and the one-way crossings, but that is
  what the scan is for.
- **Wells within a few nats of each other:** the weights matter. Go to 3
  (weights from this scan) or 2 (a sampler that mixes).

**Risks.**
- A basin that differs from the dominant one only in directions none of the
  CVs sees would be missed. The multistart discovery in 3 is the guard, and
  otherwise the honest output is the "exploration unresolved" flag you already
  plan.
- If F is steep between basins (TNG regions A and B may be thousands of nats
  apart), the scan needs more windows. The result may then simply be a large
  ΔF, which is itself the answer.

### 2. Bias ladder at β = 1

**What it is.** Replace the temperature ladder with K replicas that all sit at
β = 1 and differ only in a bias on the slow CVs.
- Replica k targets π(x)·exp[(1 − b_k)F(s(x))], with b going from 1 (no bias:
  the exact posterior) down to 1/γ_max.
- Under replica k the CV marginal is exp[−b_k F(s)]: F is heated by a factor
  1/b_k, while every other coordinate stays at β = 1.

This is replica exchange with collective-variable tempering (RECT; Gil-Ley &
Bussi 2015) in its converged form, and a close relative of PT-metadynamics
(Bussi et al. 2006).

**Why the path is short.** Swapping two replicas changes only the bias term.
The log-acceptance is (b_{k+1} − b_k)[F(s_y) − F(s_x)], which depends on the
two states' CV values and nothing else. The ladder is therefore tempering of an
m-dimensional "energy" F(s). Its barrier is about √(m/2π)·ln γ_max for roughly
Gaussian CV marginals.

With m = 5–30 biased CVs and barriers of 10–40 nats in F, I get Λ ≈ 2–8
(Appendix A1). That means roughly 2Λ–3Λ replicas, about 6–24. All of them sit
at β = 1, where your local kernel already works, and none has to settle from
the prior reference (warmup ≥ 1000 sweeps on the TNG galaxy).

**How.**
- **Biases:** B_k = (1 − b_k)F̂, with F̂ from suggestion 1. Where no scan
  exists, build F̂ during warmup on the top replica with well-tempered
  metadynamics (Barducci, Bussi & Parrinello 2008) or OPES (Invernizzi &
  Parrinello 2020), then freeze it.
- **Driver:** your NRPT code with levels b_k, or NRST from N3 with M chains
  walking the bias levels. With F̂ known, the NRST level weights are integrals
  of exp(−b_k F̂) over s. They can be computed directly for one CV and
  approximately for several, and the online adaptation covers the rest.
- **Unchanged:** the local kernel, metrics, slices and lineage diagnostics.
  The bias gradient is cheap, since the levels are linear in u.
- **Production:** biases frozen. The b = 1 replica is the exact posterior.

**Gate.** Matched wall time against the current setup on both images,
measuring:
- tours between b = 1 and the top level;
- origin memory between replicas started in different basins;
- β = 1 ESS.

Adopt if tours appear and the memory relaxes on both images.

**Risks.**
- CVs strongly correlated with each other add to Λ, though it remains an
  m-dimensional problem.
- A slow direction not covered by the CVs: the bias flattens F, but replicas
  still can't move between basins, and the lineage diagnostics show memory.
  Suggestion 1's hysteresis test predicts this before you build anything.
- Basins not separated along any CV are invisible to it. Keep the multistart
  discovery as a check.

### 3. Explore-then-weight

**What it is.** A production design in which no chain needs to cross between
basins.

1. **Discovery (~1 h).** Exact prior draws → your staged optimizations →
   ~100 β = 1 sweeps from each optimum. Cluster the end states in CV space.
   The Gaussian mixtures from the learned-proposal work found both AGN basins
   without supervision, so they can serve as the classifier.
2. **Sampling (~4–6 h).** β = 1 chains in each basin, batched.
3. **Weights (~1–2 h).** For each pair of neighbouring basins, an umbrella scan
   (suggestion 1) along the CV direction joining their means; that direction
   is chosen by rule from the run's own data. MBAR gives F along it, and each
   basin's weight is the integral of e^(−F) over its well, with bootstrap
   errors.
4. **Coverage.** Suppose n starts gave basins of which f₁ were seen exactly
   once. The chance that the next start finds an unseen basin is then about
   f₁/n (Good 1953). This number describes discovery by your start-and-optimize
   procedure rather than posterior mass, so treat it as a flag.

**Your call.** This is a weighted combination of runs, which the goal statement
excludes. As I read the history, "no merged runs" exists because region weights
could not be estimated (spreads of thousands of nats). Stratified free-energy
estimates are the standard answer to exactly that problem.

Yao, Vehtari & Gelman (2022) also combine non-mixing runs, but their stacking
weights target predictive performance and are not posterior weights. Here the
weights are posterior masses.

**Fit with the standing rules.** The CVs come from the model, the rules are the
same on every image, every move is exact, and the weights are consistent
estimators with error bars.

### 4. AGN mock without misspecification

**What.** Simulate data from one β = 1 state of the new AGN pilot, with the
same PSFs, σ maps and native-scale setup. On the mock, run the front test from
suggestion 1, or an A1-style two-origin fixed-β test at β ≈ 0.017.

**Why.** Your M1–M8b summary says the core misfit is real and drives the
β ≈ 0.02 bottleneck, and the remaining residual was accepted. M1 on
native-scale data found the front trading the VIS inner region against the
NIR/z core: two configurations, each fitting one band group better. A misfit of
this kind produces competing configurations that no sampler removes.

- **The front disappears on the mock:** the AGN bottleneck is mainly a symptom
  of the misfit. It should not drive the design of a general sampler, though it
  still matters for the AGN science.
- **It persists:** energy against prior volume makes fronts on its own, and the
  AGN host is a fair sampler test.

**Cost.** Half a day of setup and 1–2 GPU h. I'd run this before spending more
GPU time on the AGN front.

### 5. Reflective HMC in θ for bounded fields

**What.** Sample each TopHat-bounded field directly in θ, without the sigmoid.
- During the leapfrog position update, a coordinate that crosses a bound is
  mirrored back inside and its momentum component changes sign. The map stays
  volume-preserving and reversible, so the accept/reject step is exact (Neal
  2011, §5.5.1; Pakman & Paninski 2014 for the truncated-Gaussian case).
- No Jacobian term.
- Slice moves along patterns are truncated at the box.
- Keep the amplitude map for amplitudes.

**Why.** D0b–D0d found on both images that each field's spread in u follows its
level and its pile-up at a prior bound (|r| 0.73–0.94). That structure comes
from the bijection.
- In u, a pixel near a bound becomes a one-sided tail whose length is set by
  the transform rather than by the data, and how many pixels are in that state
  depends on the level.
- In θ, the same pixel is a distribution against a wall, which HMC with
  reflection handles well, and the GMRF prior is Gaussian with constant
  precision.

The bounds also got in the way of map B: in the diagnostic pass the level
drivers' roots sat within float32 of other followers' bounds, and the dust1
driver step was compressed near its bound by the bijection. Λ won't change,
because it doesn't depend on coordinates. What may change is how fast the level
directions relax, and how good any reference can be (Appendix A3).

**Screen.** Fixed-β relaxation at the AGN front and β = 1 ESS on both images,
at matched wall time, with an adapted diagonal metric first. Port the coarse
correction T only if the screen is positive; its GMRF part is constant in θ.

**Risk.** Away from bounds, some parameters may be worse conditioned in θ than
in u (a field that spans orders of magnitude, for instance). Then use θ only for
the fields that pile up, and keep u elsewhere.

### 6. NCMC along the CVs, with A/B/+G as driving steps

**What.** Move a CV from s to s′ in T small steps.
- Each step is a deterministic map with a known Jacobian: map A, map B or +G.
- Between steps, the usual sweep relaxes the other coordinates with the CV held
  at its current value (the constrained HMC of your design note).
- The whole trajectory is accepted with probability min(1, e^(−W)), where W
  adds up, over the driving steps, the drop in log-density minus the
  log-Jacobian of each step.

This is exact for any T, and longer protocols give smaller W and higher
acceptance (Nilmeier et al. 2011).

**Why.** A deterministic map moves the driver and puts the followers at their
compensating values, but it leaves the fluctuations of ~10⁴ followers as they
were. That mismatch is the likely reason the best compensated directions still
cost ~10–40 nats per slot sd in F1, and why field-level moves were never
accepted in A1. In F2, map B's remaining cost was mostly GMRF prior, which is
what followers out of line with their neighbours look like. The relaxation
sweeps between NCMC steps remove exactly that mismatch.

**When.** If suggestion 1 shows hysteresis, or the replicas in suggestion 2
carry memory.
- The windows from suggestion 1 also give the fluctuation of the force along s.
  That predicts the dissipated work for a given protocol length (Sivak & Crooks
  2012), so T can be chosen before anything is built.
- Your design note's scale is ~10³ relaxed steps per attempt. With 16 attempts
  per batch and a fair fraction accepted, that is a few switches per hour,
  which is enough for weights and validation but too slow for routine mixing.

### 7. Reduced-size testbed

**What.** The same model on a 3×3-binned model grid (TNG 23×23, about 2.6k
dimensions; AGN about 21×21, about 1.8k), with the same data, PSFs and priors.

**Why.** Every screen so far ran at full size, with 6–10 scored sweeps or
20-minute arms, and differences below ~1.5× were noise.
- At a tenth of the dimension, screens are several times cheaper, and long runs
  become affordable as ground truth.
- Two or three grid sizes show how Λ, the fronts and the memory scale with
  dimension. A front that sharpens with size supports the first-order reading.
- A method that fails at small size will almost certainly fail at full size,
  so the testbed is a cheap filter even where it can't be a final test.

### 8. Exact conditional draws of the amplitude field (model-level)

Every SED model is linear in its amplitudes: a pixel's model fluxes are its
amplitude times a template set by the other parameters, followed by PSF
convolution and rebinning, which are also linear. Many of your slow modes
include an amplitude field following a dust or age change (F0's uniform
+0.65–0.71 dex logmass offset; logmass[mid] in the new pilot's memory).

If the amplitude prior were Gaussian (or truncated Gaussian) in flux, the whole
amplitude field could be redrawn from its exact conditional after any change of
the other fields. That is one large linear-Gaussian draw by perturb-and-solve
with conjugate gradients (Papandreou & Yuille 2010), costing tens to hundreds of
forward and adjoint model applications, comparable to a few HMC trajectories.

With the current log-mass TopHat + GMRF prior the conditional isn't Gaussian,
and an MH-corrected Gaussian proposal would be rejected because of the low-S/N
pixels. This is a modelling decision. I list it because it would remove the
commonest follower from every collective move in any SED model; I don't expect
you to change the prior for the sampler's sake.

### 9. Multigrid slice patterns

Liu & Sabatti (2000), whom you cite for +G, also give the multigrid version
(Goodman & Sokal 1989): slice moves along patch indicators at every scale (2×2,
4×4, … for each field). Your constant and ring patterns are the coarsest levels,
and they gave ~2× ESS per hour; the intermediate scales are untested. This
would help the within-basin ESS of field summaries; it does nothing for
crossings.

### 10. SNAPER or ChEES for trajectory length

If you want automatic trajectory lengths back, SNAPER (Sountsov & Hoffman 2021)
was designed for many chains in lockstep on accelerators. It targets the
largest-variance direction, which in your problem is the slow collective one.
Low priority: your screens found short trajectories best on slow summaries, so
the gain is probably in cost rather than in mixing.

### Checked and not recommended

- **Parallel tempering in the well-tempered ensemble** (Bonomi & Parrinello
  2010). A bias on V broadens its distribution at each β (the sd grows by √γ),
  which is meant to cut the number of replicas. In my Gaussian-energy check,
  the bias's own change between neighbouring temperatures enters the swap and
  caps the gain. The best gain is ≈ 1.9× at 225 data-constrained directions,
  2.6× at 2,000 and 3.8× at 20,000 (Appendix A2). It doesn't touch the front,
  and the β = 1 replica then needs reweighting or an unbiased rung.
- **Nested sampling, and multicanonical sampling in V.** Both cross first-order
  transitions that defeat tempering (Skilling 2006; Berg & Neuhaus 1992). Their
  cost grows with the information gained from prior to posterior: of order
  n_live × H constrained updates for nested sampling, with H here in the
  hundreds to thousands of nats.
- **Weight-preserving tempering** (Tawn, Roberts & Rosenthal 2020). It was
  designed for exactly the narrow-against-broad problem, but its corrections are
  per-basin Laplace log-determinants. Your Jacobian terms differ between regions
  by thousands of nats, and the corrections need to be right to a few nats.
- **Riemannian HMC; flows or transport in the full space; larger SMC
  populations.** Ruled out, in that order, by:
  - cost;
  - the O(1)-nat total accuracy that a non-local proposal needs in 10⁴
    dimensions;
  - the same local-relaxation limit that stopped the first SMC attempts.

## 3. The current queue

- **N3 (NRST).** Finish N3a and N3b as screens; NRST fixes latency, and that
  problem is real.
  - My expectation: N3b's ideal 10–19 tours in 6 h will be cut down by
    relaxation at β = 0.01–0.1, where your fixed-β TNG runs showed old/clear
    and young/dusty states coexisting.
  - Add the origin-memory diagnostics at those β to N3b.
  - N3c will likely be inconclusive, as the plan already expects.
  - I wouldn't extend N3 beyond the planned screens until suggestion 1 is in.
- **A3b.** Suggestion 1 at the front answers its question more directly: an
  equilibrium F with a hysteresis test, instead of the relaxation of
  unequilibrated origin groups. If GPU time is short, run 1 instead.
- **A3e and +G.**
  - A3e is offline and cheap; run it.
  - Build +G as a driving step for NCMC (6) or as a θ-space slice pattern (5)
    rather than as a stand-alone move. On its own it scales one field with all
    others fixed, and the slow direction most likely needs mass and age to
    follow, as the uniform dust2 shift already showed.
- **V2a.** Compute the shape floor first (Appendix A3).
  - Fit each coordinate's held-out marginal; a 1-D KDE is enough.
  - Compute Var[ln p_i − ln q_i] along the path and sum over coordinates.
  - If the floor is near the gate (Λ_var ≤ ~25 on the TNG galaxy), V2b can't
    pass, whatever dependence model V2 uses.
- **E2a, R1.** Both are low priority, since neither addresses the front.

## 4. Critique of what was tried

**Local geometry and kernel (kept).**
- The coarse-grid Galerkin correction was the right tool. A GMRF precision is a
  discrete elliptic operator, the PSF coupling adds smooth image-wide curvature
  of the same kind, and coarse-space preconditioners are what work for those.
- The kernel work (amplitude map, short fixed-length HMC, per-slot metrics,
  slices, execution speedups) was careful and is largely done. Further gains
  here are small next to the global problem.
- Two things to revisit:
  - the bound pile-up geometry (suggestion 5);
  - if T is built once at β = 1, a β-scaled version (the data part × β plus the
    prior part) is free for intermediate temperatures, should you keep a
    temperature ladder.

  The identity-versus-diagonal question can wait.

**Single-start MAP and multistart.** The right lessons were drawn. One caution:
"10 starts → 10 distinct optima over 3,628 nats" on the TNG galaxy describes the
optimizer's landscape. In 10⁴ dimensions, distinct optima can sit inside one
sampling basin. Short β = 1 chains from the optima are the better test, and
your batched run (one region, R-hat 1.05) was that test.

**Region weights on the TNG galaxy (failed), restrained integration (shelved).**
The estimators compared two distributions that barely overlap. The restrained
integration was the right method (suggestion 1).

**Tempered SMC (parked).** Parking it was right. The root cause is the same as
for the ladder: the HMC moves at each temperature didn't move the regional means
(correlations 0.99–1.00), and resampling cannot make up for that. I see no
reason to revisit it.

**Replica exchange on the prior path (NRPT; NRST running).**
- The diagnostics are the best part of the project: the ideal-swap null,
  lineage memory, and the point that swap acceptance overstates communication.
- Two limits were knowable early from theory (§1.1–1.2):
  - Λ grows with the number of data-informed directions, and latency with Λ³;
  - fronts of the A3d kind, and narrow-versus-broad basins, mix slowly for any
    ladder.

  NRST addresses the first and leaves the second.
- Fable's early claim that tempering is the wrong engine for smoothly connected
  degeneracies was withdrawn after review. The later front results and the
  torpid-mixing literature give a separate reason to stop optimising the
  temperature path for these images: a narrow state and a broad state compete
  along it.

**Transport and learned proposals (failed).** These were correctly stopped. A
proposal that doesn't follow the chain has to be accurate to O(1) nats in total
over 10⁴ coordinates, which no family fitted from a few hundred states
achieves. One thing to salvage: the Gaussian mixtures found both basins without
supervision (suggestion 3).

**Fixed linear compensation (neutral).** It is superseded by the
state-dependent maps and, if built, by NCMC.

**Compensated maps A and B (exact; no gain at the bottleneck).**
- The engineering and the exactness review were careful.
- The limit was built in. A deterministic map places the followers at their
  compensating values but leaves their fluctuations as they were, and with ~10⁴
  followers that mismatch costs energy.
- F1's numbers for the best directions (−9 to −41 nats per slot sd) already
  implied accepted steps of a fraction of a slot sd, which A1 then measured.
- Reuse both maps as driving steps inside NCMC (suggestion 6).

**Variational reference (V0c stopped; V2 planned).**
- V0c's result is what one would expect if marginal shape matters. In my check
  (A3), Gaussian conditionals cost:
  - Λ ≈ 6–15 for symmetric heavy tails of the size D0b measured;
  - Λ ≈ 20–40 if a substantial fraction of coordinates have one-sided tails,
    which bound pile-up produces in u.
- A structured q that gets the dependence right still pays this. Measure the
  floor in V2a before building V2b. If suggestion 5 goes ahead, a q with
  truncated-normal marginals in θ would avoid most of it.
- A related limit: with 120–550 β = 1 states for 16–24k coordinates, any q
  fitted coordinate by coordinate carries estimation noise worth several units
  of λ(1). Your D0 predictions (λ(1) ≈ 9 and 23) already include it.

**N1, N2 and S3a budgets.** These were a good use of offline checks before
spending GPU time. The ideal-tour numbers assume ideal local relaxation, and the
AGN pilot (0 tours against 32–49) shows how far that can be from reality.

**A3a and A3d.** Both analyses were careful and honestly qualified. The
questions they couldn't settle are equilibrium questions, and pilot records
near the front are not equilibrium data. Restrained windows (suggestion 1)
produce equilibrium data there.

**+G.** The move is exact and generic. See §3 for why I'd build it as a driving
step rather than on its own.

**AGN data and model work (M1–M8b, R0).** This was necessary: the
resampled-noise finding changed the posterior itself, and fixing the likelihood
before tuning the sampler was the right order. The consequence I'd weigh more
heavily is M1's band trade-off at the front (suggestion 4). Part of the AGN
host's difficulty may be a property of a misspecified posterior rather than a
limit of the sampler.

## 5. Process notes

- **Two questions have been run together.** One is whether the β = 1 posterior
  has competing basins, and with what weights. The other is whether one chain
  can move between them. The project pursued the second as the route to the
  first. The first has direct answers that are cheaper and don't depend on a
  path.
- **Check scaling theory before building.** Three known results predicted most
  of the negative outcomes:
  - path length grows with the square root of the number of data-informed
    directions;
  - tempering is slow at fronts and with narrow-versus-broad basins;
  - a non-local proposal in high dimension needs O(1)-nat total accuracy.

  I'd add them to the lessons in `history.md` §7.
- **Screen small, decide big.** Keep the gates and reviews for adoption (E1–E5)
  and screen new ideas on the testbed (suggestion 7) with lighter process. The
  full-size screens were expensive enough that many conclusions rested on
  short, noisy arms.
- **Hardware helps the budgets but leaves the structure.** A current GPU would
  be roughly 2–7× faster than the 1080 Ti for this workload, depending on how
  memory-bound the kernels are, and would lift the batch-size limits. That
  shortens every budget in L2 and N1, while the Λ³ latency and the front stay
  as they are.

## 6. A two-week sequence

GPU order: N3a (running) → suggestion 1 on both images (~3–4 h in total) →
suggestion 4 → N3b → N3c.

**Week 1**
- **Days 1–2.**
  - Add restraint support to the target (a per-chain centre and κ), `pymbar`,
    the CV definitions and the selection rule.
  - CPU test on a toy with a known F.
  - Run suggestion 1 at β = 1 on both images, and at the AGN front.
  - On the CPU alongside: V2a with the shape floor, and A3e.
- **Day 3.** Suggestion 4 (the AGN mock front test), then N3b.
- **Days 4–5.** Decide from suggestion 1:
  - one dominant basin on both images → a minimal version of suggestion 3, and
    E5-style production tests;
  - comparable basins → a prototype of suggestion 2, first on the testbed
    (suggestion 7).

**Week 2**
- Suggestion 2 or 3 at full size on both images, matched against the pilots.
- The screen for suggestion 5.
- Suggestion 6 only if suggestion 1 showed hysteresis or suggestion 2 stalls.

## Appendix A. Checks behind the numbers

The scripts are small numpy/scipy files; I can send them if you want to rerun
them with your own numbers.

### A1. Path length of a bias ladder

Replica k targets π(x)·exp[(1 − b_k)F(s)].
- The swap log-acceptance is (b_{k+1} − b_k)[F(s_y) − F(s_x)].
- The CV marginal under replica k is exp[−b_k F(s)].
- So the ladder's barrier is that of tempering F from b = 1 down to 1/γ_max:
  Λ = ∫λ(b) db, with λ(b) = ½E|F − F′| (Syed et al. 2022).

For m CVs I assume they are independent under π and use the CLT for the summed
F; a single CV is computed exactly. "Asymmetric" means the two minima differ by
about 5 nats.

| F along each CV | γ_max | m = 1 | m = 5 | m = 10 | m = 30 |
|---|---|---|---|---|---|
| Gaussian marginal | 10 | 0.7 | 2.0 | 2.9 | 5.0 |
| Gaussian marginal | 30 | 1.1 | 3.0 | 4.3 | 7.4 |
| double well, barrier 10, symmetric | 10 | 0.8 | 2.0 | 2.8 | 4.9 |
| double well, barrier 20, asymmetric | 10 | 1.0 | 2.7 | 3.8 | 6.5 |
| double well, barrier 40, asymmetric | 20 | 1.3 | 3.3 | 4.7 | 8.1 |

For comparison, the temperature ladders measured on the pilots have Λ ≈ 23 (AGN
host) and 51 (TNG galaxy). Assumptions: converged biases, roughly independent
CVs, ideal local moves.

### A2. Well-tempered ensemble on a temperature ladder

The model is a data-dominated posterior with d_eff constrained directions:
under π_β, V ~ N(d_eff/2β, d_eff/2β²). The WTE bias keeps the mean of V at each
β and multiplies its variance by γ. The swap log-acceptance then includes the
difference between the biases at neighbouring β, and that term grows with γ.
Λ is summed over a 1,500-rung ladder with β from 10⁻³ to 1.

| d_eff | unbiased Λ | best gain (γ ≤ 20) | at γ | gain at γ = 4 / 9 / 20 |
|---|---|---|---|---|
| 225 | 41 | 1.9× | 4 | 1.9 / 1.2 / 0.6 |
| 2,000 | 123 | 2.6× | 9 | 2.0 / 2.6 / 1.6 |
| 20,000 | 383 | 3.8× | 20 | 2.0 / 3.0 / 3.8 |

The best γ grows roughly like d_eff^(1/3); at d_eff = 20,000 it may lie a
little above the scanned range. Reweighting the β = 1 replica afterwards keeps
a fraction √(2γ − 1)/γ of its samples: 0.66 at γ = 4, 0.46 at γ = 9.

### A3. Shape floor for a Gaussian reference

The setup:
- independent coordinates, each with a Gaussian q matched in mean and variance
  to a non-Gaussian marginal;
- the geometric path from q to π;
- per coordinate, v(b) = Var[ln π_i − ln q_i] under the path's intermediate
  density;
- λ(b) = √(d·v(b)/π) by the CLT over d coordinates, and Λ_q = ∫λ db.

This is a floor: it leaves out dependence and the shared scale, which are what
V2 targets.

| marginal shape (unit variance) | Var(z²)/2 | KL per coordinate | Λ_q, AGN host (40% / all coordinates) | Λ_q, TNG galaxy (40% / all) |
|---|---|---|---|---|
| Student t, ν = 10 | 1.50 | 0.009 | 5.6 / 8.8 | 6.7 / 10.6 |
| Student t, ν = 7.5 | 1.86 | 0.018 | 7.5 / 11.9 | 9.0 / 14.3 |
| Student t, ν = 6 | 2.47 | 0.030 | 9.5 / 15.1 | 11.5 / 18.1 |
| skew-normal, α = 4 | 1.32 | 0.062 | 18.2 / 28.7 | 21.9 / 34.6 |
| Gumbel (one-sided tail, as for pile-up in u) | 2.20 | 0.091 | 22.4 / 35.4 | 27.0 / 42.6 |

- D0b's Var(z²)/2 (median 1.5–1.9, mean ~2.4) fits the t rows, but that
  statistic is blind to skew.
- The skewed rows show that if a sizeable fraction of coordinates have
  one-sided marginals, the floor sits at or above V2b's gate (Λ_var ≤ ~25 on
  the TNG galaxy) for any q with Gaussian conditionals, so skewness is what
  V2a should measure first.

### A4. Rough count of data-constrained directions

1. The AGN host's prior path has λ(1) ≈ 6 (`new_plan.md`, D0).
2. For roughly Gaussian V, λ ≈ sd(V)/√π, so sd(V) ≈ 11 nats at β = 1.
3. In a linear-Gaussian model, V at the posterior is half a χ² with as many
   degrees of freedom as well-constrained directions. So sd(V) = √(d_eff/2),
   which gives d_eff ≈ 2 × 11² ≈ 230.

This is a rough reading under strong assumptions. It says the data pin a few
hundred combinations of the 16k coordinates, the rest being prior-dominated.

## References

- Atchadé, Roberts & Rosenthal (2011). Towards optimal scaling of
  Metropolis-coupled Markov chain Monte Carlo. *Stat. Comput.* 21, 555.
- Barducci, Bussi & Parrinello (2008). Well-tempered metadynamics. *PRL* 100,
  020603.
- Berg & Neuhaus (1992). Multicanonical ensemble: a new approach to simulate
  first-order phase transitions. *PRL* 68, 9.
- Bhatnagar & Randall (2004). Torpid mixing of simulated tempering on the Potts
  model. *Proc. SODA 2004*, 478.
- Bonomi & Parrinello (2010). Enhanced sampling in the well-tempered ensemble.
  *PRL* 104, 190601. [arXiv:0910.4914](https://arxiv.org/abs/0910.4914)
- Bussi, Gervasio, Laio & Parrinello (2006). Free-energy landscape for β hairpin
  folding from combined parallel tempering and metadynamics. *JACS* 128, 13435.
- Gil-Ley & Bussi (2015). Enhanced conformational sampling using replica
  exchange with collective-variable tempering. *JCTC* 11, 1077.
  [arXiv:1502.02115](https://arxiv.org/abs/1502.02115)
- Good (1953). The population frequencies of species and the estimation of
  population parameters. *Biometrika* 40, 237.
- Goodman & Sokal (1989). Multigrid Monte Carlo method: conceptual foundations.
  *PRD* 40, 2035.
- Hoffman, Radul & Sountsov (2021). An adaptive-MCMC scheme for setting
  trajectory lengths in Hamiltonian Monte Carlo (ChEES). *AISTATS*.
- Invernizzi & Parrinello (2020). Rethinking metadynamics: from bias potentials
  to probability distributions (OPES). *J. Phys. Chem. Lett.* 11, 2731.
- Liu & Sabatti (2000). Generalised Gibbs sampler and multigrid Monte Carlo for
  Bayesian computation. *Biometrika* 87, 353.
- Machta (2009). Strengths and weaknesses of parallel tempering. *PRE* 80,
  056706. [arXiv:0908.0012](https://arxiv.org/abs/0908.0012)
- Neal (2011). MCMC using Hamiltonian dynamics, §5.5.1 (handling constraints).
  In *Handbook of MCMC*. [arXiv:1206.1901](https://arxiv.org/abs/1206.1901)
- Nilmeier, Crooks, Minh & Chodera (2011). Nonequilibrium candidate Monte Carlo
  is an efficient tool for equilibrium simulation. *PNAS* 108, E1009.
  [arXiv:1105.2278](https://arxiv.org/abs/1105.2278)
- Pakman & Paninski (2014). Exact Hamiltonian Monte Carlo for truncated
  multivariate Gaussians. *JCGS* 23, 518.
  [arXiv:1208.4118](https://arxiv.org/abs/1208.4118)
- Papandreou & Yuille (2010). Gaussian sampling by local perturbations.
  *NeurIPS*.
- Shirts & Chodera (2008). Statistically optimal analysis of samples from
  multiple equilibrium states (MBAR). *J. Chem. Phys.* 129, 124105.
  [arXiv:0801.1426](https://arxiv.org/abs/0801.1426)
- Sivak & Crooks (2012). Thermodynamic metrics and optimal paths. *PRL* 108,
  190602.
- Skilling (2006). Nested sampling for general Bayesian computation. *Bayesian
  Analysis* 1, 833.
- Sountsov & Hoffman (2021). Focusing on difficult directions for learning HMC
  trajectory lengths (SNAPER).
  [arXiv:2110.11576](https://arxiv.org/abs/2110.11576)
- Syed, Bouchard-Côté, Deligiannidis & Doucet (2022). Non-reversible parallel
  tempering: a scalable highly parallel MCMC scheme. *JRSS B* 84, 321.
  [arXiv:1905.02939](https://arxiv.org/abs/1905.02939)
- Tawn, Roberts & Rosenthal (2020). Weight-preserving simulated tempering.
  *Stat. Comput.* 30, 27. [arXiv:1808.04782](https://arxiv.org/abs/1808.04782)
- Torrie & Valleau (1977). Nonphysical sampling distributions in Monte Carlo
  free-energy estimation: umbrella sampling. *J. Comput. Phys.* 23, 187.
- Woodard, Schmidler & Huber (2009). Conditions for rapid mixing of parallel and
  simulated tempering on multimodal distributions. *Ann. Appl. Probab.* 19, 617.
  [arXiv:0906.2341](https://arxiv.org/abs/0906.2341)
- Woodard, Schmidler & Huber (2009). Sufficient conditions for torpid mixing of
  parallel and simulated tempering. *Electron. J. Probab.* 14, 780.
  [Duke record](https://scholars.duke.edu/publication/797200)
- Yao, Vehtari & Gelman (2022). Stacking for non-mixing Bayesian computations:
  the curse and blessing of multimodal posteriors. *JMLR* 23.
  [arXiv:2006.12335](https://arxiv.org/abs/2006.12335)

## #2 Review of the suggestions

*9 October 2026. Review by Codex. I checked the current plan, history,
diagnostic scripts, the NRPT/NRST implementation, and the primary sources
linked below. Updated after the author's response and execution of all four
supplied Appendix A scripts in `scripts/tmp/`. Their printed toy calculations
reproduce the reported values; I have not rerun the scene experiments. This
section is an assessment and proposed experiments; it does not change the
active work order.*

**My recommendation is to add a bounded umbrella-sampling diagnostic and to
consider a frozen CV-bias ladder as a serious new candidate. I would not adopt
the proposed production pivot yet.** The author has accepted the corrections
to conditional equilibration, CV coverage, the claimed Gaussian-reference
"shape floor", and the independent-reference contract. These are now agreed
requirements, not continuing disagreements. I also accept the author's change
to my experiment ordering: include a current-model TNG beta = 1 scan alongside
the AGN-front screen, without making either depend on the other's success.

The suggestion to investigate a different path is well motivated. The
conclusion that the cold posterior is sufficiently understood to dispense
with global exploration remains unsupported, and the author has withdrawn
the corresponding stopping rule. The original proposal above is retained as
history; this updated section records the response and agreed interpretation.

### 2.0 Resolution after the author's response

"Resolved" below means the reasoning or design correction is accepted. It does
not mean an unbuilt method is implemented or that its performance is validated.

| Point | Status after the response |
|---|---|
| Stop global exploration after single-well 1-D scans | **Resolved: withdrawn.** Scans become evaluation evidence on the selected projections, not a completeness gate. |
| Profile minima and a universal 0.1% mass cutoff | **Resolved in principle.** Use integrated region probabilities and effects on reported quantities; propagate uncertainty and use an explicit scientific precision target. |
| Umbrella windows automatically equilibrate / MBAR repairs trapping | **Resolved: withdrawn.** Dispersed starts and within-window checks of unrestrained variables are accepted. Actual equilibration is still to be tested. |
| Appendix A3 as a lower bound or veto on V2 | **Resolved: veto withdrawn.** The scripts describe independent-product scenarios. Assess the actual fitted V2 reference. |
| CV ladder's exact joint free energy, ideal local exploration, and Lambda estimates | **Resolved as assumptions.** The real path cost and conditional mixing remain unmeasured. |
| Biased endpoint as an NRST/NRPT reference refresh | **Resolved: driver change acknowledged.** Local updates at the biased endpoint do not create independent regenerations. Implementation remains open. |
| Umbrella scan replacing A3b | **Resolved: corrected.** The scan addresses A3d's projected equilibrium question; A3b's dynamical comparison stays. |
| Reflection, NCMC reverse paths, time-integrated friction, same-target SNAPER, amplitude conditionals | **Resolved: technical qualifications accepted.** Any prototype still needs its own correctness and performance checks. |
| Temperature-scaled preconditioner as a missing feature | **Resolved: suggestion withdrawn.** It already exists. |
| Historical versus current posteriors; model misfit as a legitimate workload | **Resolved: distinction accepted.** Current-model experiments remain necessary. |
| Availability of Appendix A scripts | **Resolved: supplied and run.** Reproducibility details are in section 2.6. |
| My requirement that the AGN-front screen pass before cold scans | **Resolved: I withdraw that dependency.** Include one current TNG beta = 1 scan in the same bounded study, with independent verdicts. |

I agree that repeated front/lineage failures make further tuning of the same
temperature path a low priority beyond the queued screens. This is a resource
decision supported by the experiments, not a theorem excluding other paths.
I also agree that free-energy scans belong in evaluation. I would not call
them the only check "from the target rather than the sampler": their estimates
still rely on sampling the restrained targets and on the chosen CV coverage.
Their value is a complementary experiment, not independence from mixing.

### 2.1 Umbrella sampling: promote a diagnostic, narrow the conclusions

Umbrella sampling plus MBAR is the strongest immediately actionable suggestion.
It can resolve whether the *selected projection*, over the explored range, has
substantial free-energy structure. It can also estimate relative mass across
known regions if the restrained simulations connect and equilibrate them.
This is more informative than fitting two Gaussians to trapped pilot records.

However, restraining a coordinate does not make its conditional distribution
mix quickly. A dust2 window can still contain slow dust--mass, age, or spatial
rearrangements at nearly fixed dust2. The claim that windows "produce equilibrium
data" is therefore the assumption under test. MBAR is an asymptotically
consistent equilibrium-data estimator, not an exact finite-sample correction
for trapped windows. Its estimated uncertainty cannot reveal a state that every
window missed. See [Shirts & Chodera](https://arxiv.org/abs/0801.1426).

The overlap matrix and time-series treatment are valuable checks. They test the
sampled ensembles, however, and can look satisfactory when all windows explore
the same incomplete conditional region. Account for correlation in the
uncertainty, including exchange-induced dependence if windows exchange states.
The [PyMBAR documentation](https://pymbar.readthedocs.io/en/master/mbar.html)
describes its equilibrium/uncorrelated-sample assumptions and overlap estimator.

The first experiment, revised after the response, should be:

- Include one automatically selected CV at the AGN front and one beta = 1
  scan on the current TNG model in the same bounded study (sequential GPU jobs,
  independent pass/fail/inconclusive verdicts). Neither waits for the other to
  demonstrate equilibration. The historical TNG A/B direction is a useful
  preregistered diagnostic, provided states and the CV are represented and
  evaluated under the current model. It must not become a basin-specific
  production proposal rule or an assumption that those regions still exist.
- Use independently initialized/origin-dispersed states at each window, rather
  than relying only on two sequential pulls that may inherit the same trap.
- Fix the CV definition, coordinate chart, window-selection rule, and diagnostic
  summaries before the validation segment. Means in transformed coordinates
  and means in physical coordinates are different CVs.
- Monitor field spreads, bound fractions, mass, age, shared dust parameters,
  and band likelihood contributions as well as the restrained CV. Compare
  these between starts *within each window*.
- Estimate the profile separately from the different starts and temporal
  blocks before pooling. Require connected sampled overlap, adequate effective
  samples, and stability as blocks/settling time increase. Agreement is evidence
  of equilibration on the tested coverage, not proof of completeness.
- Measure restraint-induced step-size changes and cost before committing to
  16 windows times two starts times several CVs. The 1--2 hour budget is a
  plausible initial cap, not a prediction of adequate accuracy.
- Extend the same diagnostic procedure to beta = 1 on both images as budget
  permits, with adequate evidence on both before adopting a sampler change.
  A failure at the AGN front does not veto a successful cold scan. In any
  window set that fails through hidden-variable memory, report that failure
  rather than precise region weights from pooled MBAR.

**Do not use "one well in each of two or three marginals" as the gate for
abandoning global exploration.** Distinct joint regions can share the same
individual CV marginals. Separate one-dimensional scans do not reconstruct a
joint free energy. A simple counterexample is a bimodal hidden coordinate
independent of every scanned CV: all scanned profiles can be single-welled
while half the posterior remains unseen. Multistart helps discovery but does
not eliminate this limitation.

Also, well count and barrier height depend on the CV's parameterization:
under a monotone change t = f(s), the density gains a Jacobian. Integrated
probability of a specified region is the quantity to compare. A single broad
profile does not establish that every barrier is kinetic; projection can hide
barriers in other coordinates. Two wells in one finite-system projection do
not by themselves establish a first-order transition.

The proposed 0.1% mass cutoff needs a scientific-error criterion. A small
probability region can matter to tail probabilities or to an expectation of a
quantity that is very different there. Nor does a difference in profile minima
equal a basin free-energy difference without integrating the wells.

**Resolved in principle:** the author's replacement, region probability times
the shift in a reported quantity, is appropriate for a mean. If a region has
probability p and conditional means mu_R and mu_outside, omitting it and
renormalizing the remainder changes that mean by p (mu_R - mu_outside).
Use uncertainty bounds on this effect and a predeclared scientific tolerance,
as well as the final validated Monte Carlo error. An inflated error from a
poorly mixing run must not make omission easier to justify. Quantiles and other
nonlinear summaries need their own error assessment. This is an approximation
assessment for discovered regions, not a bound on undiscovered mass.

### 2.2 The CV-bias ladder is valid in principle, but its coverage and driver need work

For a frozen bias B(s), the family

    pi_b(x) proportional to pi(x) exp[(1 - b) B(s(x))]

has an exactly unbiased endpoint at b = 1. A poor bias need not invalidate that
endpoint; it can make the other levels ineffective. The swap expression in the
review is correct. This is a useful opportunity to avoid tempering thousands
of well-behaved directions. The [RECT paper](https://arxiv.org/abs/1502.02115)
establishes a relevant method, including concurrent biases on multiple CVs.

There are four qualifications before interpreting Appendix A1 as a scene budget.

**First, the identity p_b(s) proportional to exp[-b F(s)] requires the exact
joint free energy of the chosen vector s.** In general the marginal is

    p_b(s) proportional to p(s) exp[(1 - b) B(s)].

Adding separately estimated one-dimensional free energies does not give the
joint F when CVs are dependent. Such an additive bias is still a legitimate
bias, but the stated marginal and the independent-CV barrier calculation no
longer follow. With an estimated B, the level normalizers likewise involve
the unknown p(s); integrating exp[-b B(s)] is not generally correct.

**Second, the hidden conditional is unchanged:** pi_b(x | s) = pi(x | s).
This is my main reservation about declaring the high-dimensional problem
removed. Only the exchange ratio depends solely on s; the cost of conditional
exploration can still be set by all the other coordinates. Even one CV can
have a difficult, asymmetric free energy. Lambda approximately 2--8 is an
illustrative result for the chosen toy families, not a bound on this ladder.
Measure its barrier and physical relaxation on actual biased states.

**Third, the most biased endpoint is not an independently sampleable
reference.** It remains a full posterior simulation with a CV bias. In
`spased/fitting/jax_st.py`, `run_sweep` replaces every level-0 state with
`sample_reference` and uses those refreshes to define regenerations. The NRPT
reference endpoint also has special refresh behavior. Relabelling temperature
as bias strength without changing this logic would sample the wrong joint
target. Replacing that refresh by invariant local updates can produce a valid
tempering method, but visits to the endpoint are then **not regenerations**.
The current tour interpretation and associated diagnostics cannot be inherited.

An initial implementation should therefore be a small, generic
Hamiltonian-replica-exchange arm with local kernels at every level, explicit
level densities, and the exact posterior at one endpoint. Validate it on a toy
with known region probabilities and deliberately hidden slow coordinates.
Count bias-level round trips as travel diagnostics; require actual physical
switching and independently reproduced target estimates for adoption. Retain
an independent exploration route where available instead of treating a
bias-end visit as a fresh discovery event.

**Fourth, define the bias outside the fitted CV range.** An extrapolated free
energy can make a biased target pathological or even non-normalizable on an
unbounded CV domain. A smooth bounded bias with controlled extrapolation is a
reasonable first design. Preserve support, freeze the bias for production,
and re-adapt local step sizes/metrics to the biased targets: using the same
kernel family does not mean its old tuning remains adequate.

This is a candidate I would investigate, not dismiss. A short temperature path
is not required for a good global sampler, but the replacement still needs a
mechanism and evidence for finding previously unseen regions.

### 2.3 Several arguments for stopping current work are too strong

**The tempering theory is a warning, not a diagnosis of these scenes.**
[Woodard, Schmidler & Huber's torpid-mixing result](https://www2.stat.duke.edu/homeweb/scs/Papers/TorpidMixingTemperEJP.pdf)
gives conditions and examples under which persistence defeats tempering.
The pilot observations suggest a related mechanism; they do not verify those
conditions, establish equilibrium masses, or rule out different paths and
better local kernels. Failure of comparable-mass assumptions also does not
prove the other region is scientifically negligible. I would keep the review's
theory discussion but remove "nothing needs to cross" as a general conclusion.

The AGN cold-end ESS is block-sensitive and conditional on visited states.
TNG agreement from several starts is useful local evidence, not evidence that
all significant cold posterior regions have been discovered. Existing work
also mixes different historical models/data sets; the old dust1 results, new
dust2 front, and TNG region studies should not be treated as one settled
posterior geometry.

**Umbrella sampling does not replace A3b's question.** A3b measures which kernel
relaxes displaced states faster per second. A free-energy scan measures a
projected equilibrium distribution if its conditional sampling works. Both
can be useful, and a flat profile would still leave A3b's dynamical question.
Do not make proving cold-chain failure a prerequisite for global-sampler work.

**Appendix A3 is not a lower bound on the barrier of V2.** It computes barriers
for independent synthetic marginals and a moment-matched Gaussian reference.
Those are useful scenarios, with three gaps in the proposed rejection gate:

1. Marginal shapes do not determine the joint geometric bridge. For a dependent
   joint target, its intermediate marginals need not be the separate marginal
   geometric bridges. Variances of log-density errors also contain covariance
   terms; discarding dependence is not automatically conservative.
2. A KL bound for a product reference is not a bound on the integrated
   communication barrier, and V2 is not the same product reference.
3. Gaussian *conditionals* do not imply Gaussian *marginals*. A Gaussian scale
   mixture can have exactly Student-t marginals. V2's level-dependent spreads
   can therefore absorb some of what the independent-Gaussian calculation
   calls an unavoidable marginal-shape cost.

**Resolved:** the author has withdrawn the instruction "if the floor is near
the gate, V2b can't pass". Thousands of separate KDEs from only a few hundred correlated
states would add substantial estimation uncertainty, especially in tails.
Keep pooled, held-out shape diagnostics and assess the actual fitted joint q;
use a bridge screen for its actual path cost. I would not cancel V2 from A3.

I support the proposed replacement diagnostic: fit q on training blocks and
estimate its endpoint lambda(1) on held-out target states. For W = log pi -
log q, the endpoint quantity is one half of E|W - W'| for independent target
draws; sd(W)/sqrt(pi) is only its Gaussian approximation. Use temporal-block
uncertainty for the correlated pilot records. A good or bad endpoint value is
informative, but does not determine the integrated bridge barrier or certify
coverage of regions absent from the pilot.

**The explore-then-weight pipeline changes the requested workflow.** Its weights
can be justified only if the umbrella bridge network has equilibrated and
connected the relevant regions; disconnected trapped runs do not acquire
known relative normalizations merely by passing their samples to MBAR.
Marginal wells need not correspond one-to-one to the full-state clusters being
merged. Good--Turing discovery frequency concerns the chosen start/optimizer
distribution, not missed posterior mass. The review acknowledges some of this,
but its proposed production gate is stronger than the evidence permits.
Keep it as an explicitly separate alternative, not the default interpretation
of the user's general global-sampling objective.

### 2.4 Assessment of the remaining suggestions

| Suggestion | Recommendation and qualification |
|---|---|
| AGN mock | Useful controlled experiment. Simulate from several representative parameter states/noise realizations if the first result motivates a causal claim. Find any front anew; it may move away from beta approximately 0.017. Disappearance in one mock supports sensitivity to the generating configuration/data, not proof that real-data misspecification caused the front. Real model tension remains a legitimate sampler workload. |
| Reflective HMC | Worth a diagonal-metric prototype after cheaper screens. It may remove transform-induced stiffness, but cannot remove real boundary concentration or establish that geometry caused the observed slow mode. Benchmark against the full existing baseline at equal time. |
| NCMC | Retain as a targeted escalation. The proposed follower-fluctuation explanation is plausible, not established by F1 or GMRF cost. Exactness needs the full forward/reverse path construction, not only adding deterministic Jacobians. |
| Reduced-size testbed | Promote as a development tool alongside a known-answer toy. Coarsening changes the likelihood representation, field prior, and posterior geometry unless these are carefully remapped. Success or failure need not transfer monotonically to full resolution; long runs are a reference only after convergence checks. |
| Conditional amplitude draws | Do not change scientific priors for conjugacy. With the current priors there is no general Gaussian conditional. A truncated Gaussian also cannot be sampled exactly by an unconstrained Gaussian perturb-and-solve draw followed by clipping. Approximate linear solves need accuracy control or a valid correction. An MH-corrected proposal is not universally doomed either; that claim would require a test. |
| Multigrid slice patterns | A reasonable modest-cost local screen. Patch boundaries can incur GMRF cost, and all scales at every sweep may be expensive. Use a frozen scale-selection rule and measure slow-summary ESS per second. No guaranteed benefit or categorical impossibility of aiding transitions follows from the pattern family alone. |
| SNAPER/ChEES | Low priority. Their population adaptation needs chains on a common target; pooling temperature/bias levels as though they shared one covariance is invalid. The previous ChEES history and measured preference for short trajectories still matter. See [SNAPER](https://arxiv.org/abs/2110.11576). |

Two implementation details deserve explicit corrections:

- **Reflection:** componentwise momentum reversal is appropriate for a box and
  diagonal mass in those coordinates. With kinetic energy
  K(p) = p^T M^{-1} p / 2 and boundary normal n, the specular reflection is
  p' = p - 2 n (n^T M^{-1} p)/(n^T M^{-1} n). A drift must account for
  boundary-hit times and remaining travel, including multiple hits. Retaining
  nonlinear amplitude coordinates requires their correct transformed density
  and any coupled boundaries; "no Jacobian" applies only to coordinates now
  sampled directly. The exact Gaussian dynamics in
  [Pakman & Paninski](https://arxiv.org/abs/1208.4118) are not an exact integrator
  for this nonlinear SED likelihood.
- **NCMC:** cancellation of intermediate kernel ratios requires the appropriate
  reversible kernels or explicit reverse kernels, protocol-selection ratios,
  and momentum treatment. A forward composition of individually invariant
  updates is not automatically its own reverse. Constrained relaxation must
  preserve the intended conditional measure. Longer protocols need not improve
  every attempt or efficiency per second. The general acceptance construction
  is in [Nilmeier et al.](https://arxiv.org/html/1105.2278v1). Choosing duration
  from force *variance alone* is also insufficient: the linear-response
  friction uses time-integrated force correlations, and its validity must be
  checked near metastability. See
  [Sivak & Crooks](https://arxiv.org/html/1201.4166v2).

The proposed temperature scaling of the preconditioner is largely already
present: `build_tempered_preconditioners` in `spased/fitting/jax_pt.py` builds
per-band blocks and coarse corrections with that band's beta, including a
beta-scaled amplitude map. It is not a free missing improvement. Re-estimation
at representative visited states is the separate, still relevant question.

### 2.5 A concrete sequence I would support

1. Finish the bounded N3 correctness/smoke/comparison work already queued;
   retain origin-memory checks at TNG's intermediate temperatures. Do not
   interpret ideal-tour projections as the expected number of real tours.
2. Continue A3e and V2a offline. Treat Appendix A's numbers as hypotheses,
   with their arithmetic now reproduced (section 2.6). The shape-floor veto is
   withdrawn; assess the actual fitted q, including held-out endpoint behavior.
3. Add a bounded umbrella study with one AGN-front scan and one current TNG
   beta = 1 scan, dispersed starts, and diagnostics for unrestrained variables.
   Give each scan its own verdict. Failure to equilibrate stops weight claims
   from that scan, not the other scan or global-sampler development. These are
   evaluation experiments; single-well results are not production stop rules.
4. Where a screen establishes useful conditional exploration, test a frozen
   CV-bias ladder on known-answer toys, including one where the selected CV
   misses a slow coordinate. Then run a bounded full-scene comparison with
   explicit endpoint handling. Do not require a pre-existing basin catalogue.
5. Keep A3b as the matched dynamical comparison and retain V2's actual-reference
   screen. Let measured coverage, physical relaxation, and scientific Monte
   Carlo error per wall time select the next implementation. Reorder major
   GPU jobs only through the active plan's scope/budget decisions.

**What I would adopt from the review now:** umbrella sampling as a conditional
equilibration/free-energy diagnostic; a CV-bias path as an untested global
candidate; and a small controlled testbed. The author and I now agree that the
Gaussian-reference veto, marginal-scan completeness rule, and unchanged
reference-refresh logic should not be used. I have accepted the cold TNG scan
as a parallel line of inquiry within the study, not gated by the AGN front.
What remains open is empirical performance, coverage, and implementation;
merged basin production remains a separate workflow alternative.

### 2.6 Supplied scripts: reproducibility check

All four scripts were inspected and executed without modification using
`/home/liza/miniconda3/envs/astro/bin/python`. Each exited successfully.
They are numerical scenario calculations, not sampler correctness tests or
new measurements on either scene. No GPU runs were launched.

| Script | Reproduced output and interpretation |
|---|---|
| [`check_cv_ladder.py`](../../scripts/tmp/check_cv_ladder.py) | Gaussian CV: Lambda 0.73 / 1.08 for one CV at gamma 10 / 30; 5.03 / 7.39 for 30 CVs. The selected asymmetric 40-nat double well gives 8.09 for 30 CVs at gamma 20. These reproduce Appendix A1 under its independent-CV/ideal-bias assumptions. |
| [`check_q_floor.py`](../../scripts/tmp/check_q_floor.py) | Reproduces Appendix A3: e.g. Student-t(6) Lambda 9.5 / 15.1 for AGN and 11.5 / 18.1 for TNG at 40% / all coordinates; Gumbel 22.4 / 35.4 and 27.0 / 42.6. Its corrected docstring explicitly disclaims a lower bound for V2. |
| [`check_wte.py`](../../scripts/tmp/check_wte.py) | For d_eff = 2000, unbiased rejection sum 123.18; gains 2.01, 2.55, 1.84, 1.25 at gamma 4, 9, 16, 25. These are finite-ladder Monte Carlo estimates in the Gaussian-energy approximation. |
| [`check_wte_scan.py`](../../scripts/tmp/check_wte_scan.py) | Best gains on the scanned grid: 1.88 at gamma 4 (d_eff 225), 2.60 at gamma 9 (2000), 3.81 at gamma 20 (20000). These reproduce Appendix A2 to its reported precision, not a general bound on WTE. |

One small labeling correction remains in `check_cv_ladder.py`: its printed
"analytic sqrt(m/2pi) ln(gmax)" is the Gaussian-energy/large-m approximation.
For a single unbounded Gaussian CV, the exact coefficient is 1/pi, so
Lambda = ln(gmax)/pi, approximately 0.733 and 1.083 for gamma 10 and 30.
That explains why its single-CV numerical answers differ from the printed
0.92 and 1.36 comparator; the single-CV calculation is not failing. The finite
grid also slightly truncates the widest Gaussian distributions.

I did not perform a quadrature-domain/grid-convergence study or validate the
Gaussian-energy approximation against a full WTE target. The useful resolution
is narrower: the reported arithmetic is reproducible, the missing-scripts
objection is closed, and the corrected scenario interpretation is accepted.
Actual scene costs, conditional relaxation, and bridge performance still need
the planned empirical screens.
