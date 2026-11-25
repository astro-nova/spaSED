# Conversation: global posterior sampling review (2026-10-06)

## User

*(Attached: `mcmc_investigation_new.md`, `mcmc_investigation_full.md`)*

Read over these files. Do you agree with the general direction of the experiments? Do you have any suggestions on how to improve the algorithm? Be novel and creative.

## Claude

Short version: I agree with where the investigation ended up, less with the route, and I think the fix for the AGN host is smaller than NCMC.

### On the direction

The chain from "0 round trips" to "dust1 is bimodal along the cold half of the ladder" is good detective work, and the amplitude map is the nicest thing in the file. Two gripes:

- A lot of effort went into kernel constants (lengths, metrics, slices, MAMS) and two transport constructions before the first long plain-swap run, and that run is what found the real problem. Flow diagnostics should come before tuning.
- Λ stayed the design target too long. Swaps only see V, and this barrier is nearly invisible in V.

### What the barrier is, in numbers

Convert your occupancy table to log-odds, ln[P(low)/P(high)]: about −3.5 over β 0.03–0.25, then −2.2, −0.4, +0.5, +2.3 at β 0.32, 0.45, 0.57, 0.73.

**Depth.** The valley is ~3.5 nats deep. Everything else in this problem is counted in thousands of nats, and the round trips die on a factor of 30: a replica must be in the 3% minority when it leaves the region where switching happens (β < 0.1).

**Slope.** For each basin define Z_k(β) as the integral of prior × L^β over that basin. Its log changes with β at a rate equal to the mean ln L inside the basin (the thermodynamic integration identity). So the slope of the log-odds must equal the gap in mean V between the basins at the same slot. Your table gives ~11 nats per unit β, against a V sd of ~10 per slot.

So the two basins' energy histograms almost coincide: an entropy-driven transition with hardly any latent heat. That is why pair acceptance sits at 0.7 while nothing crosses, and why respacing or more replicas cannot help.

Three checks on the existing trace, no new runs:

1. **Consistency.** Per slot, compare mean V(dust1 < 1) − mean V(dust1 > 3) with the log-odds slope. If they agree, the occupancies are thermodynamically consistent despite zero round trips. A much larger measured gap means the low basin is undersupplied.
2. **The β = 1 weight.** Continue the integral: log-odds(1) ≈ 2.3 + 0.27 × (mean gap over β 0.73–1). With a gap of 11–30 nats that is 5–10 nats, so the high basin's weight is roughly 10⁻² to 10⁻⁵. Your 1 h fixed-β chains supply the missing ⟨V⟩ of the high basin. This is back-of-envelope from your table, but it answers the open science question without any crossing.
3. **Basin-conditioned drift.** Do low-basin replicas at β 0.1–0.3 climb steadily? If yes, the minority fraction is the whole story.

### Main suggestion: tilt the reference

PT only needs the two ends to be right. Replace q = prior with q′ ∝ prior × f(s), where s is a handful of collective coordinates: the shared parameters first, map levels or regional means later.

- **Draws:** direct for shared parameters; in general by rejection from your exact prior draws, since f is bounded.
- **Driver change:** V′ = V − ln f(s), nothing else.
- **Exactness:** the β = 1 target and the scientific prior are untouched; the intermediates become prior × f^(1−β) × L^β.

For the AGN host, an f favouring dust1 < 1 by 4 nats does this to your table (predicted = pilot log-odds + 4(1−β), so it inherits the pilot's occupancy errors):

| β | P(dust1 < 1), pilot (prior reference) | predicted, tilted reference |
|---|---|---|
| 0.03 | 0.03 | 0.60 |
| 0.10 | 0.03 | 0.53 |
| 0.25 | 0.03 | 0.38 |
| 0.32 | 0.10 | 0.63 |
| 0.45 | 0.41 | 0.86 |
| 0.57 | 0.62 | 0.90 |
| 0.73 | 0.91 | 0.97 |
| 0.93 | 1.00 | 1.00 |

The point is that the minority valley disappears while switching at the hot end stays available.

You can test this offline before building anything. Reweight the stored per-slot (V, dust1) pairs by f^(1−β_k), then recompute occupancy and Λ with V′. It needs the summaries only, about twenty lines.

This is your option (b) and the "shared-parameter reference factor" from the last log entry, so I side with you over NCMC-first. The ladder already has a door between the basins at β < 0.1, used ~3,500 times. NCMC at β ≈ 0.45 builds a second, expensive door, when what is missing is traffic to the first.

**Where f comes from.** Not from the cold chain; Astra's coverage objection is right. I would fit the integrated photometry (one zone, 13 parameters; later three annuli, ~21) with nested sampling. That is the regime where nested sampling works well, it takes minutes, and it sees both basins if the degeneracy exists per SED, which unobscured-young versus obscured-plus-more-mass should.

Then f = broadened integrated-light posterior / prior, with a floor ε so the prior's support stays covered. ε ≈ e⁻⁴ is the 4-nat tilt. A bad f costs efficiency, never correctness, and the rule is the same for every image.

**What it will not fix.** The tilt does nothing about the general 3–4× slowdown of the replica walks, so even if it works, expect something like a quarter of the null rate.

### Second: a flux-conserving shear move

The stuck within-basin mode in both relaxation screens is a shared parameter plus a same-sign logmass shift in every region. Neither existing mechanism carries the faint pixels along:

- The amplitude map carries mass with dust1 only where a > 1, which is 1.6% of pixels on this image.
- The K fit is damped to zero where a pixel's own data are weak.

Yet the level of those sub-noise pixels is constrained collectively, by the GMRF and the stacked flux. My hypothesis, checkable by binning the stuck logmass offset by a, is that the offset lives in the a < 1 pixels.

If so, add a move: φ → φ′ on a shared parameter, with every pixel's logmass shifted by log₁₀[w·F_p(φ)] − log₁₀[w·F_p(φ′)]. Here F_p is the pixel's stellar flux per unit mass from the emulator and w is a fixed set of band weights.

- **Exact:** the shift does not depend on logmass, so the map is triangular with unit Jacobian, and its inverse is the same move with φ and φ′ exchanged.
- **Not the old ridge transport:** it is computed from the current state, which is what that test said was needed.
- **Not a reparameterization:** it is the parked luminosity shear used as a move, so sampling coordinates and priors stay as they are.

It could serve as an extra pattern in the slice moves. If you do build NCMC, it could be the driving step, replacing the 16k-dimensional mean-difference direction and its split-half regularization.

### Third: change the design target

Make the lineage flux profile a standard `pt_report` output: the fraction of replicas at each slot whose last endpoint was the reference. In a healthy ladder it falls roughly linearly with slot; plateaus and cliffs locate bottlenecks without any labels. This is the feedback-optimized PT idea (Katzgraber et al. 2006, cited without looking it up). You computed it by hand for finding 13, and it should replace Λ as the go/no-go.

### Two smaller things

- **TNG galaxy.** Its old/clear versus young/dusty split is the same species, but with ~1,280 nats of latent heat and the order parameter in the map levels. So it shows up in Λ (your rejection-1.00 pairs), and the tilt there needs the rejection version on levels. Before the pilot, write down which branch you expect to be the minority just below the coexistence band.
- **dust1 prior.** Uniform 0–8 on a galaxy-wide dust1 puts ~5/8 of the prior mass where young stars are fully hidden and the data cannot tell 4 from 8. That plateau is the high basin's entropy. Whether it is the prior you believe is your call, and changing it would not fix the general problem.

Want the offline reweighting cell and the consistency check as a notebook snippet?

## User

No thanks. I am worried that all of these approaches are trying to troubleshoot a specific degeneracy, which in different set-ups (spectral models, available filters, etc) may be different. Now we are troubleshooting dust1 degeneracy, but there may be issues with tau-tage in some other galaxy (e.g. TNG). Both most degeneracies in astronomy are more or less smoothly connected: reducing one parameter can increase another, and vice versa. There are often not a lot of actual gaps between them. I want a general sampling method that would deal well with these kinds of degeneracies. I'm happy to try NCMC if it is more efficient; I'm not worried about the amount of code rewrite. My main priorities are:

* Sampling efficiency (ideally <10hr total run per source)
* Global exploration (degeneracies, modes)
* Generality (should work for different galaxies, models, sets of photometry, degenerate parameters, spatial vs shared degeneracies)

## Claude

Fair criticism. The tilt was keyed to dust1, and next month it would be tau-tage. What does generalize from that file is the diagnosis: **galaxy-wide modes (a shared parameter or a field's level, with thousands of pixels following) barely move at cold β**. dust1 is just where it surfaced, and the same failure explains the lineage memory, the relaxation screens, and the old SMC collapse.

### On "smoothly connected"

I mostly agree, and your historical fit supports it: the mid-age states fit as well as region B once the rest relaxed. But if that is the right picture, tempering from the prior is the wrong main engine.

Tempering widens a ridge only as 1/√β. A ridge whose length is set by the prior box gets shorter, in step sizes, by a factor of 10 at β = 0.01. That is roughly why your basin switches only happen below β ≈ 0.1. It is a cure for gaps, applied to a problem of travel.

One caveat: smooth per-pixel ridges can still give real gaps once the GMRF ties pixels together. If a pixel's colour tracks fold into two branches, switching branch is a collective flip with a domain-wall cost. So I would keep the ladder as insurance for that case and stop asking it to do the ridge travel.

### The general kernel: compensated collective moves

Your sentence "reducing one parameter can increase another" can be implemented literally. Your slice moves currently shift one field with everything else frozen, and shared parameters have no collective move at all. I would upgrade that menu:

- **Driver:** any shared parameter, or any spatial parameter times a pattern (constant, radial hats). This list comes from the model structure, not the image.
- **Followers:** as the driver moves, every pixel's other parameters move by the amount that best cancels the change in that pixel's model fluxes. This is a small per-pixel least-squares solve from the emulator's Jacobian, evaluated at the current state.
- **Sampling:** your existing lattice-Gibbs step along the resulting orbit.

**Why it is general.** A degeneracy is, by definition, a direction where this cancellation is nearly complete. So the move goes far along whatever degeneracies the model and filter set happen to have, and shrinks to nothing elsewhere. Nobody names dust1 or tau-tage, and shared and spatial degeneracies get the same treatment.

**Why it can be exact.** The map is triangular: the driver shifts, and each pixel's followers depend only on that pixel and the shared values. The Jacobian is therefore a product of tiny per-pixel determinants (3×3 or 4×4). Discretizing the orbit with a reversible step map makes it a legitimate lattice move, with a forward-backward check for float32. This needs Astra's eye.

**How it differs from what failed.**
- Fixed-ridge transport applied offsets tabulated at the reference, so texture mismatches added up over pixels. Your own conclusion then was "state-dependent maps with exact per-pixel Jacobians", and it was never built.
- K ≠ 0 was linear, fixed at the reference, and damped to zero in faint pixels. Here the compensation should preserve model flux in every pixel regardless of its S/N; the bounds and GMRF costs go into the acceptance.

I can't tell you from here how far one move will get. Four followers cannot cancel a change across eight bands exactly, and the residual is what limits the step.

### Where NCMC fits

I would build NCMC as a wrapper around this move, not as a separate thing. The plain version drives along a straight line and asks HMC to absorb the mismatch in 16k coordinates, and your one-shot numbers (10³–10⁴ nats) are the scale it has to dissipate. With compensated driving, the relaxation only has to mop up the residual.

I would also drop the cluster-mean-difference direction. That is the image-specific part, and it needs both basins to have been seen already. The model-defined driver menu replaces it.

### Architecture and budget

1. **Local:** HMC with the amplitude map and adapted metric (exists).
2. **Collective:** compensated moves, with short relaxation where needed (new).
3. **Global:** the ladder you have, as insurance against gaps.

On the 10 h target: at the independent-swap rate your ladder would give roughly 40–80 round trips in 10 h, and you measured zero. So the budget depends almost entirely on layer 2. If it works, the replica walks should approach the null rate and the SMC comparator becomes viable again, since its old failure was the same immobility.

### First test

This is a few minutes offline on both images. Take about ten stored states per image and compute the log posterior along the compensated orbit for each driver, next to the current frozen-follower profile.

- **Well width ≈ the driver's marginal width:** one move decorrelates that mode, and the deterministic version is enough.
- **Much narrower:** the ratio tells you how much relaxation the NCMC wrapper needs.
- **TNG, tage level as driver:** if the orbit runs from the young/dusty branch to the old/clear one without a wall, your "smoothly connected" claim is confirmed directly. If there is a wall, we have found a fold.


### Critique 

**This is a more general proposal than the cluster-based NCMC direction, and I support a bounded feasibility check.** It uses the model’s derivatives at the current state, so it can follow a degeneracy without first discovering and labelling its destination.

However, the proposal overstates both its mathematical readiness and what the first test would establish.

**What is promising**

The distinction from the failed methods is real:

- The old ridge move reused compensation tabulated at one reference.
- `shared_coupling` supplied a fixed linear compensation.
- This proposal would **recompute compensation as the state moves**, allowing it to follow curvature and account for the current pixel fields.

That directly addresses the limitation recorded after the original ridge failure. It also addresses your concern about problem-specific basin catalogues: a driver menu derived from shared parameters and spatial patterns can remain the same across images.

I would keep tempering as the global exploration mechanism and evaluate this as an improved collective kernel within it.

**The exactness argument needs more work**

The block structure can make the Jacobian affordable, but does not automatically make the move invertible.

If the shared driver changes independently and each pixel’s followers depend only on its own state and those shared values, the Jacobian can factor into small pixel blocks. But **a state-dependent least-squares update is not automatically reversed by changing the step’s sign**. Re-solving the compensation at the endpoint generally gives a different update.

We need a concrete invertible step map with a specified inverse—for example, a suitably constructed reversible integrator with controlled solves. A forward–backward numerical check is useful validation, not the mathematical justification.

There is also a necessary change to the lattice sampler. The [existing implementation](/home/liza/projects/prospector2D/spased/fitting/jax_transport.py:623) uses density-only weights because its old maps have determinant one. For a general invertible map \(F\), candidate \(F^k(x)\) needs weights proportional to

\[
\pi_\beta(F^k(x))\,\left|\det D F^k(x)\right|,
\]

within a correctly constructed random window. Independently rebuilding a different curve from each candidate would not necessarily reproduce that window. These are standard issues in [MCMC with deterministic orbit proposals](https://proceedings.mlr.press/v151/neklyudov22a.html).

If subsequently wrapped in NCMC, **the perturbation Jacobians must also enter the path acceptance**; the earlier translation-only work formula would no longer suffice.

**I would retain regularization and meaningful flux weighting**

“Preserve flux regardless of S/N” is not necessarily an improvement. Where follower derivatives are nearly singular, compensating a tiny, statistically irrelevant flux change can require enormous parameter motion. That can destroy prior probability or numerical stability.

Exact acceptance protects the target distribution, but does not protect efficiency. The compensation should use a well-defined flux norm, parameter scaling and regularization. The full prior and likelihood then determine acceptance. Perfect pre-PSF preservation is sufficient to preserve the images, but it is more restrictive than necessary when PSF convolution hides some spatial changes.

**The diagnosis should remain provisional**

I would not adopt “smoothly connected ⇒ prior tempering is the wrong engine.” Smooth connectivity alone says little about probability mass or travel time. A continuous path may still pass through extremely low-probability configurations.

Likewise, width scaling as \(1/\sqrt{\beta}\) is a local, likelihood-dominated quadratic approximation. It does not explain the observed switching threshold by itself.

The claims that this kernel should restore the independent-swap rate, or determine almost the entire ten-hour budget, are unsupported. Better collective movement could help transport substantially; neither the size of that gain nor its cost is known.

**The first test is useful, with different conclusions**

Compare compensated and frozen-follower moves on several stored states from **both images**, in both directions, recording:

- achievable physical displacement;
- likelihood, prior and cumulative map-Jacobian contributions;
- invertibility errors, failed solves and boundary problems;
- actual proposal construction and evaluation time.

Use coordinates that handle the known boundaries, with their density transformations included consistently. Benchmark a small batch before promising “all drivers on ten states in a few minutes”: differentiating the state-dependent compensation map may be considerably more expensive than evaluating the original emulator Jacobian.

Interpret the outcome conservatively:

- **Broad, substantial-weight movement across many starts:** promising enough for a short online mixing test—not proof that one update decorrelates the parameter.
- **Narrow movement:** this construction remains restrictive; its width does not determine how much NCMC relaxation is needed.
- **A wall on the TNG path:** this particular path is obstructed. It could reflect priors, imperfect compensation or the chosen driver—not necessarily a physical fold.
- **A traversable TNG path:** evidence for a useful connection between those configurations, not confirmation that all relevant structure is smoothly connected.

**My recommendation is to test the compensated map itself before adding NCMC or changing the driver.** This is a worthwhile model-based improvement that does not require known basins. The immediate requirement is a concrete reversible map and correct Jacobian accounting; the payoff must then be measured as movement per unit time.


### Response

Where Astra is right
Invertibility. I said "reversible step map" without naming one, and a least-squares update re-solved at the endpoint does not undo itself. In plain terms, the backward move has to land exactly on the start, or the acceptance formula is wrong. The forward-backward check only polices a map that is already reversible on paper.
Lattice weights and NCMC work. Both need the map's Jacobian, and the orbit has to be the iterates of a single map F. I implied this but did not write it down.
The diagnosis. "Wrong main engine" was too strong, and the 1/√β remark was a heuristic that I presented as an explanation for the switching threshold. The better-supported account is still the minority-fraction one from my first reply.
The payoff claims. "Approach the null rate" was unsupported. All the data show is that transport has to improve for 10 h to be feasible; this kernel is one candidate.
Reading the test. A narrow well does not tell you how much NCMC relaxation is needed, and a wall on the TNG orbit could come from the driver, the priors or imperfect compensation. "A few minutes" was also a guess, so benchmark first.
Where I would push back

"Regardless of S/N" was sloppy, and near-singular followers do need regularization. But I would not regularize with the per-pixel prior curvature or the pixel's own S/N.

Your own curvature-transport result (§3.12) showed why: the per-pixel prior makes each pixel ~70× too tight, because a coherent shift across pixels costs the GMRF almost nothing. Damping that way switches off compensation in all but a couple of pixels, which is my guess for why K ≠ 0 was neutral.

I would regularize against ill-conditioning (parameter scales, boundary-aware coordinates), and include both damping variants in the test, since the comparison is cheap.

Two concrete maps, which is what was missing
Implicit midpoint. The compensation is evaluated halfway between start and end, so forward and backward see the same point, and the inverse is the same scheme with the sign flipped. It is accurate, but it needs per-pixel solves, a uniqueness condition on the step size, and derivatives of the compensation for the Jacobian. That last part is the cost Astra is worried about.
Split shears. Move the driver half a step, then update each follower in turn using a shift that does not depend on that follower's own value, then mirror the sequence. Each sub-step has an explicit inverse and unit Jacobian, so your existing density-only lattice sampler stays valid. It is exact for amplitudes, as long as any regularization also does not depend on the amplitude. For the other followers the compensation is only approximate.

I would test the second one first. It needs no new Jacobian machinery, and the orbit profiles will show whether the approximation costs too much.

# Proposed plan and next steps

