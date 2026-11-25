# Shared physical-coordinate kernel with a luminosity shear

Status 2026-11-18: **CPU tests passed; [S7] fixed-β test passed (galaxy-wide τ 75–91 → 17–21, ESS/s 6× at β 0.044); the toy run reached β = 1 in 1.1 h and matches NRPT / SMC-T (history). Scalable metric designed (§ Scalable metric; D1–D3 decided 2026-11-18); M2 / B0 operators written, CPU tests passed (user, 2026-11-18).** Module `spased/dev/physical_kernel.py`; used by
the standalone SMC (`spased/dev/smc_mutation.py`, switch `amplitude_shear`); a replica-exchange driver can call the
same kernel later. Results and reasoning in [history.md](history.md) (2026-11-17 entries); SMC design in
[smc_standalone_design.md](smc_standalone_design.md) §9.

## Why

The evidence, all from the 15 × 15 toy:

| Finding | Numbers |
|---|---|
| Physical θ with an affine metric removes the sampler coordinates' energy limit at low β | stage-1 τ 226 → 0.88; at β ≈ 0.002 τ 3–6 vs 21–79 for NRPT's local kernel |
| Its cost grows through β 0.01–0.04 on one quantity | mean-tau τ 38 → 125 → 377 (P 2560 at β 0.033) |
| The slow mode is the galaxy-wide mass-to-light trade-off | corr(tau, logmass) ≈ 0.2–0.3 uniform over pixels; slope d logmass/d tau +0.067 / +0.021 / −0.005 over tau 1–3 / 3–6 / 6–10 |
| NRPT's speed is mostly swaps; its local kernel alone is comparable | rung sequences τ 1–4 with swaps; 20–100 without |
| A shear u = logmass + g(φ) removes the trade-off at this β | coupling to tau, tage, logzsol and the dust level → |r| ≤ 0.10; compensating mass changes uniform to 0.001–0.005 dex; no pixel pushed out of the logmass box |

So the bottleneck is a coordinate problem in the mass normalization, which a fixed linear metric cannot follow
(its slope varies ~20× along tau). The shear addresses that, and a coordinate is useful to either sampler, so it is
built once, driver-agnostic.

## Design

**Space** (`make_space`): physical θ, the prior box, `log q(θ)` and `V(θ)` (density `log q + β V`), the
continuity structure and weighted predictions (for the metric), the collective directions, and optionally the
shear.

**Luminosity shear** (`scene_shear`, `to_w`, `to_theta`): for each free single-component spatial parameter declared
as a log10 amplitude (the amplitude map's `params="auto"` rule; on the toy: logmass),

  w = θ, except u_p = m_p + g_p(φ),  g_p = log10( √(Σ_f w_pf (∂F_pf/∂x)²) / ln 10 ),

i.e. the log10 noise-weighted flux of that component in pixel p (w_pf the spatial response through PSF and
resampling, the amplitude map's), evaluated with **every mapped amplitude at x_d** (the middle of its box). Hence:
- g does not depend on the amplitude block, so the map is unit triangular: Jacobian determinant exactly 1, explicit
  inverse m = u − g(φ), and the potential in w equals the physical one (no Jacobian term, unlike the amplitude map,
  whose Jacobian contributed to the energy limit);
- it does not depend on β (the same coordinate at every temperature);
- it compensates one noise-weighted flux normalization, not colours: the colour degeneracy among tage, logzsol and
  dust2 remains for the metric and the kernel;
- pixels without response get the floor (no shear there).

**Walls:** non-amplitude coordinates keep axis-aligned walls in w with exact reflections in the metric
(`affine_reflect_drift`). The amplitude bounds become curved surfaces u − g(φ) ∈ [lo, hi]. A proposal is rejected
when any leapfrog position recovers an amplitude outside its box. The reversed trajectory visits the same positions,
so the rule is reversal-invariant and the kernel stays exact. Reflection at curved walls (root finding, normals by
autodiff) is not implemented; rejection is adequate while the walls are rarely met (pre-check: never at β 0.038).

**Metric** (`build_affine_metric`, dense, validation only): from **weighted samples** (an SMC population or, later,
one rung's warmup history), in w:
- c = weighted mean of w;
- curvature Tᵀ (Q + β JᵀJ) T, with Q the continuity curvature (exact in θ), J the Jacobian of the weighted
  predictions at θ(c), and T = ∂θ/∂w at c. This carries the coupling the continuity prior acquires through
  g_i − g_j into w (Gauss–Newton level: the curvature of g is dropped);
- the collective block (shared values, uniform shifts, now of u) replaced by the samples' covariance (the block
  construction, `affine_dense_covariance`);
- no jitter: a failed factorization stops the run.

**Kernel** (`make_affine_kernel`): one HMC transition per chain (fresh momentum, per-chain ε and L, Metropolis
correction). Chains past their L, or already rejected (cap, boundary), drift for zero time. The metric and β are
shared by all chains (an SMC stage) or one per chain (`per_chain_metric`, `per_chain_beta`: replica-exchange
rungs). Outputs: 0 θ′, 1 V(θ′), 2 ΔH, 3 acceptance probability, 4 squared jump, 5 accepted, 6 any numerical
rejection, 7 collisions, 8 zero-time collisions, 9 largest per drift, 10 cap, 11 boundary
(`energy_divergent(out)` = 6 without 10 and 11).

**Tuning stays in each driver.** SMC: Buchholz et al.'s pilot-based (ε, L) distribution, the pilot step limit, the
collision cap. A replica-exchange driver would tune per rung from its own warmup (step size from an acceptance
target, integration times); nothing tuned in one driver is used by the other.

## What changed in the SMC module

- The reflective pieces moved to the shared module; `smc_mutation` re-exports them and wraps the metric and the
  kernel. Default behaviour is unchanged (the existing tests are the regression check).
- New switch `amplitude_shear` (extension, off by default; needs `metric="affine_dense"`). `scene_target` builds the
  shear specification; `make_target(..., shear=)` for test targets.
- Records: `boundary_rejections` (total, chains rejected in ≥ 2 sweeps, worst chain) beside `cap_rejections`. Energy
  divergences now exclude both kinds of rejection, in the step limit as well.

## Tests (`tests/dev/test_physical_kernel.py`)

1. The shear: exact inverse, Jacobian determinant 1, independence from the amplitude (a g that does depend on it is
   masked), and the same offset at θ and w.
2. Per-chain metrics and temperatures equal separate shared calls: the interface a replica-exchange driver needs.
3. The metric in shear coordinates: centre and collective block from the samples in w (tight in u, wide in m).
4. A known answer with a nonlinear coupling (flux m + 2φ²) and an active curved wall (m ≥ 0), through the SMC
   driver: log Z, means and variances against quadrature; boundary rejections recorded; no state outside the box.
5. Refusals: the shear without the affine metric, or on a target without declared amplitudes.

Run: `python -m pytest tests/dev/test_physical_kernel.py tests/dev/test_smc_standalone.py -k "physical or shear or affine or step_limit or max_collisions or reflect or resume"`.

## Next tests and gates (review 2026-11-17)

1. **CPU tests** above, plus the existing standalone-SMC tests.
2. **[S7] fixed-β kernel test** (toy cell `smc_standalone_toy_cell.py`; restart the kernel, [S0] with any affine
   variant, then [S7]). At the stopped `affine_dense_step` run's pending stage (β ≈ 0.04), the kernel without and with
   the shear, each with its own metric from the same weighted population and its own pilot and tuning by the same
   rules. Judged by ESS per second on the galaxy-wide and regional quantities, energy divergences, cap and boundary
   rejections, persistently failing chains, and cost per transition (g adds a photometry evaluation and its
   derivative per gradient).
3. **Low-β check and the clean screen:** `VARIANT = "affine_dense_shear"`, [S0], [S1] (0.3 h). Compare its stages with
   `affine_dense_step`'s, which reached β 0.012 in 17 min, so that the existing low-β advantage is not lost.
4. **Only if the shared kernel earns its place:** a replica-exchange driver calling it (a development copy; the
   production driver has no hooks), with criteria fixed before the run. The sampler choice stays open (user).

## Scalable metric (design 2026-11-18; proposed, not implemented)

**Target size.** An ~80 × 80 image within 10 h (user, 2026-11-18): d ≈ 32,000 for TNG's five spatial parameters
(69 × 69: 23,805), more for the AGN host. The dense Σ (d² floats, d³ Cholesky) is out.

**Constraints.**
- **Exact inverse.** The kernel maps each state in with `solve` and out with `apply`. An approximate inverse would
  move the chain's start, so A must be a composition of factors with explicit inverses. That excludes
  Krylov / Chebyshev square roots of H. Any invertible A is exact; how well it approximates the metric only
  decides efficiency.
- **GPU-friendly operations:** batched small blocks, dense matrices of moderate size, segment sums, low rank. No
  sparse triangular solves (none on the GPU in JAX).
- **Same target as the dense metric.** The precision is H0 = Tᵀ(Q + βG)T at the weighted mean c, with the
  collective block replaced by the population (§ Design). The toy's dense run is the reference.
- **No jitter.** A block or coarse matrix that is not numerically positive definite stops the run.

**Interface.** The metric becomes a pytree `M` plus `ops(M)`, giving `apply` (A z), `apply_T` (Aᵀ y) and
`solve` (A⁻¹ x), each inverse exact to rounding as the dense metric's triangular solve is. `dense_ops` becomes one
implementation. A reflection computes the wall normal n = Aᵀ e_i with `apply_T(e_i)` and uses n·n from that
vector directly, so no Σ diagonal is needed (an efficient diagonal is not a prerequisite; review 2026-11-18). The
velocity is updated as v ← v − 2(v_i / n·n) A n, so it is not recomputed from p. Per-chain metrics
(replica-exchange rungs) vmap over the pytree's leaves.

**Direction (second review, 2026-11-18; adopted, user D1).**
- **Primary candidate:** a corrected M2: per-pixel blocks, an invertible multilevel spatial factor, and the exact
  collective correction, with the luminosity shear and the current HMC kernel kept.
- **Comparisons:** M1 on manageable grids, and a DCT benchmark from the existing continuity machinery.
- **The main reason is cost throughout sampling.** M1's dense coarse factor is quadratic in the coarse cells, and
  every reflection exercises it. M2 is linear for a fixed block size. M2's open question is whether its
  conditioning holds across β, spatially varying S/N and PSF scales. This is an engineering judgement supported by
  the literature, not a demonstrated winner.
- **The metric only has to be a good approximation.** The sampler still targets the exact posterior. What is
  required is consistent invertible factors and correct HMC accounting, not an exact inverse of the physical
  curvature.

**Factor chain** (x = w − c = A z; shared s and spatial entries; D_c (k × d) extracts the k collective coordinates
(shared values, per-parameter grid means, in w); C_a their population covariance; S an orthonormal basis of
span D_cᵀ, C its complement):

0. **Collective completion, before any factorization** (both reviews). H̄ = H0 + D_cᵀ C_a⁻¹ D_c. This modifies
   only the metric's construction; the target density is unchanged.
   - Why it is needed: at β → 0, H0 = TᵀQT has exact null modes (each smoothed parameter's constant mode). Any
     block or Galerkin matrix that contains one is singular. The first review found M2's coarsest constant block
     exactly zero on a 2 × 2 continuity grid, where the dense construction is fine. U_c (3) cannot repair a factor
     that failed to build.
   - Why it is harmless: the term lies in span D_cᵀ, the subspace the block replacement overwrites. With an exact
     base factor, U_c reproduces the dense block replacement. Review check on a singular example: relative
     covariance error ~4 × 10⁻¹⁵.
   - H̄ is positive definite whenever H0 is positive definite on the contrast subspace. The dense construction
     needs the same; otherwise the run stops.
   - Applied at every β, the same rule throughout. It stays explicitly low rank: it enters the per-pixel blocks and
     the probed / Galerkin blocks analytically (D_c of a basis function is its per-parameter sum), never through
     probing, so the locality used by probing survives.

1. **Fine factor for the spatial entries, A_pix**, built from H̄.
   - **Per-pixel blocks (all variants):** x_pix = B_p^{-T} y_p. B_p B_pᵀ is the exact per-pixel diagonal block of
     H̄. Its parts:
     - Q's diagonal and the completion's diagonal block;
     - β G_pp = β Σ_f w_pf g_pf g_pfᵀ, using the factorization of `estimate_gn_block_diag_imm_fast`, here in
       physical θ through the emulator;
     - the shear's per-pixel Jacobian T_p. g_p depends only on pixel p's own φ and the shared parameters, so T is
       unit triangular and sparse.
   - **M2 (primary), multilevel lifting.** y = W K^{-1/2} s. CDF 5/3 is a **candidate**, not a settled choice;
     what matters is conditioning in both limits, not invertibility alone. Specification:
     - 1-D step on a length-n signal (any n ≥ 2), even samples e and odd samples o:
       - predict: o_i ← o_i − ½(e_i + e_{i+1});
       - update: e_i ← e_i + ¼(o_{i−1} + o_i).
     - Boundaries: whole-sample symmetric extension (a missing e_{i+1} is e_i; a missing o_{−1} or o_i is its
       mirror neighbour), as in Sweldens' boundary-adapted lifting. Each step adds a linear function of the other
       subset, so the inverse undoes the steps in reverse order with subtraction. It computes the same term from
       the same inputs, so float32 inverts to rounding.
     - 2-D: separable (rows, then columns), giving four subbands per level. The recursion runs on the low band
       (ceil for odd sizes) until 1 × 1, so the number of levels is ⌈log₂ max(n_y, n_x)⌉, set by the grid.
     - Normalization: none fixed. K rescales every coefficient block, so a per-coefficient normalization is not a
       setting.
     - W is the synthesis, W⁻¹ the analysis. Wᵀ comes from `jax.linear_transpose` of the synthesis, so it is
       consistent by construction (adjoint test).
     - K is block-diagonal (n_b × n_b per coefficient): the Galerkin diagonal blocks of Wᵀ R W, with
       R = B⁻¹ H̄ B^{-T}. The local part comes from coloured probing, the completion analytically, so the coarsest
       constant block is finite at every β.
     - Required tests: the continuity-dominated limit (R from Q alone) and R = I. The second directly measures the
       non-orthogonal transform's penalty where the likelihood dominates.
     - Literature: Jaffard (1992) gives bounded conditioning for elliptic problems under suitable wavelet bases and
       diagonal scaling; Sweldens (1998) gives lifting. Neither establishes this construction for the sheared,
       PSF-coupled operator.
   - **M1 (comparison on manageable grids), two-level, dense coarse.** y = T_c ỹ with T_c = I + V(L_S^{-T} − I)Vᵀ.
     - V is the piecewise-constant cell basis (`coarse_patch_basis` pattern).
     - S_c = Vᵀ R V is the exact Galerkin coarse matrix, positive definite at every β because H̄ is.
     - L_S is its Cholesky factor. Any square root keeps Vᵀ T_cᵀ R T_c V = I.
     - The inverse is explicit: I + V(L_Sᵀ − I)Vᵀ. L_S^{-T} and L_Sᵀ are stored explicitly (a matmul on the GPU).
     - Patch 2 (the finest aggregation) gives n_c ≈ 8,000 at 80 × 80 × 5.
     - It keeps the per-pixel factor as a component, but the covariance blocks generally change (first review: a
       2-pixel example takes the diagonal from [1, 1] to [1.5, 1.5]). They approach B_p⁻¹B_p^{-T} only as R → I.
     - At low β the contrasts left inside a cell are bounded by ~patch².
   - **B0 (benchmark), DCT.** A = T_loc⁻¹ ∘ [DCT ⊗ per-mode n_b × n_b blocks]:
     - per DCT mode j, the block's precision is diag(q) λ_j + β Ḡ, with λ_j the Laplacian eigenvalues
       (`gmrf_dct_eigenvalues`, `spased/priors/continuity_prior.py`) and Ḡ the pixel-averaged GN block;
     - T_loc⁻¹ = ∂w/∂θ is the shear's local Jacobian;
     - then the shared coupling (2) and U_c (3).

     It is exact for the continuity prior and spatially homogeneous otherwise. It does not capture spatially
     varying likelihood curvature, and is a reference for the low-β geometry: it shows whether the wavelet
     construction earns its cost. Ostmeyer & Buividovich (2025, exact Fourier acceleration) motivate it; their
     integrator and harmonic results do not transfer to the reflective, nonlinear target.
   - **Coloured probing (M1, M2).** Two basis functions share a probe only if their supports, dilated by the reach
     of R's local part, are disjoint.
     - That reach is the composed support of the normal operator, never the PSF alone. Its parts:
       - Q's stencil;
       - TᵀQT (T is per-pixel block-diagonal on the spatial entries, so the stencil is unchanged);
       - for G, per band, Kᵀ W K: forward PSF and resampling, then their adjoints. A 3-tap convolution already
         gives a 5-tap normal operator.
     - It is derived from the operators' structure (PSF array extents, resampling overlap matrices). It is checked
       in the CPU tests: with the composed reach, probing equals the dense blocks, and with an understated reach it
       is measurably contaminated. FFT round-off rules out an exact-zero check at run time.
     - Non-local terms (the completion, the pixel–shared couplings) are never probed.
     - M1 needs about ((patch + 2r)/patch)² × n_b probes. M2 needs about ((support_ℓ + 2r)/stride_ℓ)² × n_b per
       level. Both grow with r² at the fine scale (r the reach in model pixels).

2. **Shared coupling** (block triangular). Shared entries enter as x_pix += M_s z_s, where
   M_s = −A_pix A_pixᵀ Eᵀ and Eᵀ is H0's pixel–shared block (n_s matrix-free applies). A_f's implied precision
   then equals H0 on the pixel–shared couplings: the dense metric's conditional mean −D⁻¹Eᵀa, with A_pix A_pixᵀ
   in place of D⁻¹. Inverse: z_s = x_s, then subtract M_s z_s.
3. **Collective correction**, rank k, exact. U_c = I + V_c(G_c − I)V_cᵀ, with V_c from the QR decomposition
   A_fᵀ D_cᵀ = V_c R_kᵀ and G_c = R_k⁻¹ C_a^{1/2}. The collective coordinates then have exactly the population
   covariance C_a. Inverse: I + V_c(G_c⁻¹ − I)V_cᵀ.
   - The modification of the precision lies in span D_cᵀ: the same subspace and the same marginal as the dense
     block replacement (`affine_dense_covariance`). By the Schur complement the two are identical when A_f is
     exact for H̄.
   - Review checks: an exact base factor matched `affine_dense_covariance` to 3.3 × 10⁻¹⁶, and a singular example
     with the completion to ~4 × 10⁻¹⁵.
4. **Further low-rank corrections only if the residual spectrum supports them.** If the contrast check (validation
   3b) shows a few isolated slow modes, add a rank-r correction of the same form as U_c along run-derived
   directions (the learned-directions rule, 2026-10-14). r is set by the spectrum's gap; without a gap, no
   correction. A spatial image need not have a small likelihood-informed rank: Spantini et al. (2015) give the
   optimal form for linear Gaussian problems, a motivation here, not a guarantee. Local and multilevel structure
   should carry most of the work. Hird & Livingstone (2023) show that some geometries cannot be fixed by any linear
   map, which is why the nonlinear shear stays.

A = A_f U_c, with A_f = [[A_pix, M_s], [0, I]].

**Per-stage build** (float64 where small, applies on the GPU; build time, memory and cost reported per stage):
- **Once per target:** the observation projection geometry (PSF spectra, resampling matrices, spatial responses)
  and the probe colouring with its support check.
- **Once per stage:** C_a and the completion; the per-pixel SED Jacobians at θ(c) (n_f reverse passes) and the
  shear's per-pixel Jacobian, stored for all applies of that stage; B_p assembled in batches; the coloured probes;
  n_s applies for M_s; k applies of A_fᵀ for U_c.
- **M1 also:** the dense coarse Cholesky (n_c³/3 ≈ 1.7 × 10¹¹ flops at n_c 8,000) and the explicit triangular
  inverse.

H0 is applied without forming it: Q's stencil, the stored shear Jacobian, and G v = Jᵀ(J v). J v uses the stored
per-pixel Jacobians and the cached linear PSF + resampling. If that operator is not exposed, it falls back to a
jvp / vjp of the weighted predictions: exact, but costlier. Optimize construction and reflections before adding
more adaptation.

**Cost comparison** (filled from measurements at d ≈ 32k with n_b 5, and for the AGN host's n_b):

| | M1 | M2 | B0 |
|---|---|---|---|
| Build applies (coloured) | ~((2 + 2r)/2)² n_b | Σ_ℓ ((support_ℓ + 2r)/stride_ℓ)² n_b | none (Ḡ from the per-pixel blocks) |
| Factorization | dense Cholesky + inverse of n_c | n_b × n_b blocks | n_b × n_b per mode |
| Peak memory per metric | ~2 n_c² floats; × rungs for NRPT | O(d n_b) | O(d n_b) |
| apply / solve | O(n_c²) + O(d n_b) | O(d n_b) over the levels | O(d log d) |
| apply_T(e_i) (normal) | O(n_c n_b + d) | O(d n_b) | O(d log d) |
| Per collision | apply_T + apply: O(n_c²) | O(d n_b) | O(d log d) |

The rows are multiplied by the batch (chains per call) and by the measured collisions per drift.

**Numbers in this design and their origin.**
- Patch 2 (M1) and the levels (M2): set by the grid.
- Probe colouring: set by the composed support of the normal operator (checked in the tests).
- The completion and U_c: the population's C_a (run-derived).
- The rank of any residual correction: the spectrum's gap (run-derived; none without a gap).
- k: the model's structure.
- `_RANK_TOL`: the existing numerical criterion.
- The memory setting for M1: class (i).

The lifting coefficients (½, ¼) define the CDF 5/3 wavelet; they are not tuning. None of these numbers comes from
one image.

**Validation, in order.**
1. **CPU tests.**
   - `solve∘apply` = identity to rounding, and `apply_T` is the adjoint, for every factor and the chain.
   - Lifting: an exact inverse on odd and even sizes and on 1 × n grids.
   - U_c with an exact A_f reproduces `affine_dense_covariance`, with and without the completion (singular case).
   - The factor builds at β = 0 (the first review's 2 × 2 continuity grid).
   - Coloured probing equals the dense Galerkin blocks on a small grid with a PSF wider than one pixel, and is
     contaminated when the reach is understated.
   - The contrast check (3b) gives eigenvalues 1 for an exactly matching metric, including the review's 2-D
     example (eigenvalues [1, 100] under AᵀH0A).
   - M2's two limits: the spectrum under R from Q alone, and under R = I (the transform's penalty).
   - The existing reflection / known-answer tests pass with the scalable ops.
2. **Bounded geometry-and-cost comparison (server snippets, no sampling):** M2 against the dense reference, with
   B0 and M1 alongside.
   - **Toy** (d = 453, exact): generalized eigenvalues of each candidate's Σ against the dense Σ. Three ranges:
     - β = 1: the final population of `affine_dense_shear`;
     - β → 0: exact prior draws;
     - **intermediate β, including the ridge window 0.1–0.35** where the toy spent most of its time. Populations
       come from the replay records once D2 is in, or (diagnostic only, never a method input) NRPT's stored rung
       samples in `05_exploration.h5`.
   - **TNG** (d = 23,805), at the stage-3 reference across β (diagnostic βs, not settings):
     - (a) **Collective:** D_c A Aᵀ D_cᵀ = C_a (by construction; a numerical check).
     - (b) **Contrast geometry:** Lanczos extremes of Fᵀ D F, with F = P_C A (I − Π), Π the projector onto
       span(Aᵀ S), P_C = I − S Sᵀ and D = CᵀH0C (applied matrix-free). F Fᵀ is the metric's covariance of the
       contrasts given the collective coordinates. The block replacement leaves the dense metric's conditional
       precision at D, so the non-zero eigenvalues are 1 for an exact match at every β where D is positive
       definite. The k zero modes from the projection are excluded. AᵀH0A is the wrong reference: an exact match
       looks ill-conditioned there (review).
     - The residual spectrum here decides step 4.
   - **Cost:** the table above, measured at the intended dimension: build time, peak memory, apply / solve /
     apply_T, and **complete reflective transitions** with the collisions per drift.
3. **Deciding measurement: eventual ESS per total second, including metric construction and reflections.**
   Endpoint condition numbers alone will not establish the 10-h target.
   - On the toy: a GPU run with variant `affine_scalable_shear`, compared with the existing dense SMC, SMC-T and
     NRPT runs on posterior (medians / intervals in half-widths), τ at β = 1, stage progression, ESS per total
     second and wall time (no pass criterion: D3).
   - At the intended dimension: the TNG run (plan step 3).

**Per-stage replay records** (tests and development runs only, user 2026-11-18; never stored by the pipeline).
A development switch stores, per stage, everything needed to replay it exactly by one stage's mutation:
- the seeds;
- the metric pytree (or c, C_a and the build inputs);
- the tuning (ε, L distribution, step limit);
- the RNG key.

Any stage's full population can then be regenerated at the cost of one stage. The parked ridge-window test and the
intermediate-β geometry checks would then need minutes. Size at 80 × 80: M × d floats ≈ 33 MB per stage.

**Decisions (user, 2026-11-18).**
- **D1:** as proposed. Corrected M2 is primary, M1 is a comparison on manageable grids, B0 (DCT) is the benchmark,
  and further low-rank corrections are added only on a spectral gap.
- **D2:** replay records behind a development switch, for tests and development runs only, never in the pipeline.
- **D3:** no pass criterion. Compare performance with the existing runs: the dense SMC `affine_dense_shear`, SMC-T
  and NRPT. Compare posterior agreement, τ, ESS per total second and wall time.
- NRPT's stored rung samples are acceptable as diagnostic populations for the intermediate-β geometry comparison
  (never a method input).

**Implementation (2026-11-18; CPU tests passed, user).**
- `spased/dev/scalable_metric.py`: the structure (`make_structure`, the scene adapter `scene_structure`), CDF 5/3
  lifting, the matrix-free H0 / H̄ from the stage's local Jacobians, the completion, the per-pixel blocks, coloured
  probing, M2 and B0, the shared coupling, U_c, `build_structured_metric`, `make_structured_ops`, and the
  diagnostics `collective_check`, `contrast_operator` and `contrast_spectrum_dense`.
- The kernel takes the operations through `make_affine_kernel(..., ops_fn=)`; the default stays `dense_ops`.
- Tests: `tests/dev/test_scalable_metric.py`.
- M1 added the same day (`kind="m1"`, `patch=2`; coarse probes by a cell colouring with no cell coupled to two
  cells of one colour; tests extended, not yet run). Toy geometry cell: `scripts/cells/scalable_metric_geometry_cell.py`.
- SMC wiring (2026-11-18; test written, not yet run):
  - `SMCSettings(metric="affine_scalable", scalable_kind="m1", scalable_patch=2)`, with physical coordinates and
    the optional `amplitude_shear`. Scene targets build the structure.
  - `replay_dir` (tests and development runs only) writes one record per committed stage: the seeds, the build
    moments (c, C_a) or the metric, the step distribution, β and P. `replay_stage()` regenerates that stage's chains
    exactly.
  - Test: a linear-Gaussian grid known answer (log Z, means, sds) plus an exact replay of the last stage.
- The TNG probe (cost and geometry at size, no sampling): `scripts/cells/scalable_metric_tng_probe_cell.py`.
- **Toy SMC run with M1 passed (2026-11-18, history):** posterior equal to the dense run / SMC-T / NRPT, τ 2.3–2.8 at
  β = 1, log Z Δ 0.11, +17% wall.
- M1 build optimized after the TNG probe (2026-11-18; tests to rerun). The probe measured ~45 s per stage: 6125
  probes at the PSF arrays' 72-px reach, plus a host eigendecomposition used only for the positive-definite check.
  The coarse matrix is still assembled exactly, now in three parts:
  - the data part is a Gram matrix Σ_f Y_fᵀY_f, with Y_f = R_f Φ_f from the pixel response R, computed once per run
    (n_pix applications of L; it does not depend on the parameters);
  - the continuity part comes from coloured probes at reach 1;
  - the completion is added analytically.

  The positive-definite check is now a Cholesky factorization plus LAPACK's condition estimate (dpocon), and the
  inverse factor comes from dtrtri. Expected: a few seconds per stage. The probe now prints the per-step times.

## Toy geometry results and proposed collective decoupling (2026-11-18; for review)

**Observed** (history 2026-11-18; cell `scalable_metric_geometry_cell.py` [G1]–[G4]; no sampling). On the toy
(15 × 15, d = 453), every candidate was built from the same weighted populations as the dense metric:
- SMC-S `affine_dense_shear` final (β 1);
- exact prior draws (β 0);
- NRPT production rungs from β 4e-9 to 1, including the ridge window (diagnostic only).

Sanity checks passed: the matrix-free H0 matches the dense curvature at every β, the collective covariance is
exact (≤ 2.4e-7), and locality and response mismatches are at round-off.

| β | κ vs dense: M2 / M1 / B0 | κ with the dense regression: M2 / M1 / B0 |
|---|---|---|
| 0 | 2.6e4 / 1.2e4 / 1 | 9.7 / 7.6 / 1 |
| 1.5e-3 | 560 / 179 / 10 | 20 / 7.2 / 6.8 |
| 0.04–0.3 | 1.7e4–6.7e4 / 27–125 / 4e4–6e6 | 87–411 / 6–31 / 33–124 |
| 1 | 3.5e5 / 920 / 8.7e7 | 1070 / 80 / 338 |

- The dominant error of every candidate is the regression R = Cov(b, a) Cov(a)⁻¹ of the contrasts on the collective
  coordinates. Its mismatch, in conditional sd per collective sd, is M2 4.8–30, M1 1.7–9.2, and B0 ~0 at β ≲ 5e-6
  rising to 200 at β 1. The collective widths amplify it.
- The shear makes it worse: a uniform colour shift in w moves logmass non-uniformly in θ, so the contrasts must
  follow the collective coordinates.
- M2 at R = I on this grid (4 levels): the diagonally scaled WᵀW has condition 42.5.

**Reading.** With the regression exact, M1 is best from β ~1e-3 to 1, B0 at the prior end, and M2 is dominated by
M1 at every β. The toy grid is small: M1's dense coarse cost (2 n_c² floats, O(n_c²) per apply and per collision)
only shows at scale.

**Proposed: collective decoupling** (rank k, exact inverse, after the factor). Let S be the orthonormal basis of
span D_cᵀ and A the candidate (A_f U_c). Then A' = Λ A with Λ = I + ΔU Sᵀ, ΔU = U_d − U_c (d × k, columns in span C),
Λ⁻¹ = I − ΔU Sᵀ (nilpotent, since Sᵀ ΔU = 0), and Λᵀ = I + S ΔUᵀ. A' keeps the candidate's collective marginal and
its conditional contrast covariance, and takes the dense metric's regression.
- **U_c**, the candidate's regression as d-vectors: P_C A Y (YᵀY)⁻¹, with Y = Aᵀ S (k applications of Aᵀ and of A).
- **U_d**, the dense regression −C D⁻¹ Eᵀ (D = CᵀH0C, E = SᵀH0C; the completion lies in span S, so H̄ gives the same):
  k conjugate-gradient solves of P_C H0 P_C u = −P_C H0 s_j on span C, matrix-free. They are preconditioned by the
  candidate's conditional contrast covariance F Fᵀ, F = P_C A (I − Π) (the contrast-check operator), whose spread
  against D is the "κ with the dense regression" column. Inexact solves affect only the metric's quality, never
  exactness.
- Cost per stage: about 2k applications plus k solves (tens of H0 applications each at the spreads above); k = 5 on
  TNG.
- Expected result: κ of A' equals the "κ with the dense regression" column (to the accuracy of the solves).

**Review outcome (2026-11-18; adopted, user deferred to the reviewer).**
- **D1 revised:** M1 is the leading candidate and the current M2 implementation is parked (it has the same
  regression error and worse conditional geometry; its R = I penalty of 42.5 is specific to this transform and
  scaling, so other multilevel constructions are not ruled out). B0 stays the reference near the prior, where it
  still wins (β ≈ 1.5e-3: κ 10 against M1's 179).
- **Add the decoupling to M1.** The rank-k construction is algebraically appropriate: approximate CG solves at build
  time do not affect the frozen factor's explicit inverse. Then check that it reaches the diagnostic improvements.
- **Measure solve accuracy in the review's units:** conditional sd weighted by the collective variability. Residual
  stagnation alone is not a meaningful accuracy target.
- **Caveat:** κ 80 at β = 1 is still appreciable anisotropy (a frequency ratio of about 9 in a Gaussian surrogate,
  not a measured ×9 runtime). The ridge-window 6–31 is more encouraging.
- **Next:** corrected M1 at the intended image size (its dense coarse storage, applications and reflections are the
  scalability risk), then a bounded sampling comparison. Neither adequate sampling efficiency nor the 10-h budget is
  established yet.

**Implemented (2026-11-18; tests passed; [G5]: κ = the counterfactual at every β, regression error ≤ 1.1e-3 after, CG 20–61 iterations, κ_ritz = the remaining κ; history).**
- `collective_decoupling` (lockstep PCG from the candidate's regression, preconditioned by its conditional contrast
  covariance). It reports μ in the review's units, estimated from the residuals, for the candidate before and for
  the result after.
- `build_structured_metric(decouple=True)` is the default, and the default kind is now `"m1"`. The operations
  apply Λ outermost: apply = Λ A_f U_c, solve = U_c⁻¹ A_f⁻¹ Λ⁻¹.
- The stopping rule is the float32 floor (default confirmed by the user, 2026-11-18): the estimate at round-off
  relative to its start, or no new minimum for ⌈√κ_ritz⌉ iterations, with κ_ritz from the CG coefficients. On the
  toy and TNG it left the regression error ≤ ~1e-3 sd. `decouple_max_error` (μ) remains an option.
- Test: the decoupled regression matches the dense one (μ < 0.1 and < 1 % of before), the marginal and the
  conditional covariance are unchanged, and κ equals the counterfactual. Cell [G5] checks it on the toy populations.

**Open, for review** (user, 2026-11-18; items 1–2 answered above, item 3 still open):
1. **D1:** should M1 become the primary candidate (B0 as the low-β reference, M2 kept or parked), or should D1 wait
   for the TNG check at the intended size?
2. **The CG stopping rule** (no arbitrary numbers). Options:
   - (a) to the float32 floor: iterate until the relative residual stops decreasing;
   - (b) a fixed relative tolerance as a confirmed default;
   - (c) stop when the estimated regression error, in the units above, falls below a threshold the user sets.
3. Is the decoupling the right fix, or should the regression be built into the factor itself (e.g. the factor
   built for Λ⁻ᵀ H̄ Λ⁻¹, with the low-rank terms handled analytically in the probes)? Post-composition leaves the
   factor's construction unchanged, which is why it is proposed.

## Stage-adaptive shear strength (design 2026-11-18; reviewed and revised; implemented 2026-11-18, not yet run)

**Observed** (history 2026-11-18, TNG stage 1 = the prior; audit clean): with the shear the galaxy-wide tage /
logzsol / tau / dust2 levels have τ 30–44, without it 0.6–0.8. With g = 0 and the rejection rule kept, τ is 1.4–1.8
at the same 26% boundary-rejection rate. So the coupling through g causes the slowdown, and the rejection rule costs
~2× on its own. The shear costs 2.3× per transition (g's JVP and its gradient at every leapfrog position).

**Why the toy did not show it (the parameterization, not the physics or the pixel count):** the toy has tage, tau
and logzsol **shared**, with only logmass (σ 0.15 dex) and dust2 (σ 0.1) spatial. On TNG all five are **spatial**
(logmass σ 0.44 dex, tage and tau σ 0.25 Gyr on boxes 0.1–13.8 and 0.1–10 Gyr, logzsol σ 0.14 dex, dust2 σ 0.25).
In w the logmass continuity prior acts on m = u − g(φ): each neighbour term ((u_i − u_j) − (g_i − g_j))² / σ_m² ties
the φ fields together through **differences of g between pixels**.
- On the toy, a move of the shared tage shifts g in every pixel by nearly the same amount (dust2 modulates it only
  weakly), so g_i − g_j barely changes and the coupling is mild.
- On TNG, the spatial φ fields vary between pixels within each draw (and broadly across the population). log M/L
  is steep and nonlinear in tage at young ages, so a galaxy-wide tage move changes g by different amounts in young
  and old pixels. That roughens m against its 0.44 dex width, a curved constraint that the metric's linearization at
  the population mean (Tᵀ(Q + βG)T) cannot follow. (Correction, review 2026-11-18: under continuity a field does not
  fill its box within one draw. The relevant quantity is the variation of g's response between neighbouring
  pixels, checked directly by the audit cell's [SA3]. The grid size can still amplify the summed penalty.)
- Where the data fix each pixel's flux, the same g is the right coordinate (m + g ≈ const): the shear helps in the
  likelihood-dominated regime and hurts in the prior-dominated one.

**Proposal (review 2026-11-18: test it with the rejection rule kept).** Per amplitude entry (pixel p, amplitude n) a
strength s_p, fixed for the stage:

  w_p = m_p + s_p g_p(φ),  per pixel: s_p = −Cov_W(m_p, g_p) / Var_W(g_p),

from the stage's weighted pre-selection population (the one the metric is built from), in θ. This is the least-squares
coefficient that minimises the marginal Var_W(w_p).
- **Exact for any fixed, finite s**, including values outside [0, 1]: unit triangular, explicit inverse, no Jacobian
  term. s is a stage-level adaptation chosen before the stage's transitions.
- **What the estimator does and does not guarantee:**
  - s_p = 0 at an independent prior is a population identity, not a finite-sample result. Thousands of estimates
    carry noise. Correlated SMC histories and shared ancestry mean the weight ESS does not describe that noise.
  - Faint pixels need not stay near 0: spatial priors and PSF coupling carry information from neighbours.
  - s_p → 1 assumes that m_p + g_p in particular is tightly constrained.
- **Neighbour differences of s create roughness:** m_i − m_j = (u_i − u_j) − (s_i g_i − s_j g_j). Even a uniform
  δg at fixed u changes a mass contrast by −(s_i − s_j) δg. Per-pixel minimisation of Var(w_p) is not minimisation
  of the joint curvature or the continuity penalty. Hence two estimators for comparison:
  - **per pixel**, as above;
  - **pooled**, one s per amplitude field: s = −Σ_p Cov_W(m_p, g_p) / Σ_p Var_W(g_p), with lower variance and no
    neighbour differences. It forces a common strength on faint and bright pixels.
- **Unresolved variance:** if Var_W(g_p) is zero or not resolved in float32 (≤ (ε₃₂ · max|g_p|)², the same
  float32-floor rule as the decoupling's CG), then s_p = 0 (no shear for that entry). This is derived, not tuned.
- **Diagnostics per stage**, beyond the histogram of s:
  - the neighbour differences of s;
  - stability across two disjoint ancestry groups (s from each half of the root families);
  - held-out continuity-energy changes along the galaxy-wide moves ([SA3]'s measure, on states not used for s).
- **Explicit, persistent kernel input:** s enters the forward map, the inverse, the derivatives, the metric build
  and the transitions as an argument of the compiled kernel (never a value changed inside a compiled closure).
  Checkpoint and replay records store s: the stored centre and collective covariance cannot reconstruct it.
- **Metric:** built in the stage's w (T and the Jacobian with s), unchanged otherwise.
- **Several amplitudes** (the AGN host's log_lagn_5500): one s per (pixel, amplitude), each against its own g.
  **Shared φ** (the AGN host's shared tage / tau): the same formula.

**Walls: keep the rejection rule for this test** (review). The ~2× ESS/s penalty was measured at the prior-stage
control only, not in general. Exact reflection at curved walls is a **separate development task**, to start only if
the measured remaining wall cost justifies it. The endpoint-bracketing sketch drafted here was not sound:
- An exit followed by re-entry within one drift has the same sign at both ends (e.g. h(t) = (t − ½)² − 0.04).
- Opposite signs at the ends do not identify the first crossing.
- It would need reliable event detection, ordering against the other walls, and forward/reverse trajectory checks.
- Float32 bisection is not automatically exact to rounding.
- Afshar & Domke (2015) prove reflection for affine boundaries, not for this curved-event algorithm.

**Cost of g (optimization, not measured).** g's JVP plus its gradient at every leapfrog position is the measured
2.3×. For amplitude m_n, ∂F_total/∂m_n = ln 10 · F_n, the flux of the terms scaling with 10^{m_n}. That equals the
total flux only in the stellar-only TNG model (audit linearity 3.5e-8). In a stellar + AGN scene it does not, so the
component-specific contributions must be kept, with the existing JVP as the reference test. Any saving is to be
measured.

**Implementation (2026-11-18):**
- `SMCSettings.shear_strength`: "full" (default, unchanged), "per_pixel" or "pooled".
- `physical_kernel.shear_strength`: streamed weighted moments; float32-floor rule; root-family-parity split halves;
  neighbour differences.
- `to_w` / `to_theta` / `build_affine_metric` / `build_structured_metric(strength=)`; `make_affine_kernel(strength_arg=True)`:
  s travels in the metric tuple's third slot, previously unused, so it is a kernel argument checkpointed with the
  metric.
- Replay records store s.
- Kernel names `arhmc_shear_s` and `srhmc:<kind>:<patch>:s`.
- [S8] arms "M1 adaptive shear" / "M1 pooled shear".
- Not done: held-out continuity-energy changes per stage (the audit cell's [SA3] measures them in a cell).

**Tests before the TNG comparison:**
- CPU known answers with a spatial nuisance field (which the toy lacks): exactness for fixed s ∉ {0, 1}, s = 0
  against the no-shear kernel, per-pixel and pooled s, and the zero-variance rule.
- Replay reproducing s.
- The estimator-stability diagnostics above.
Then [S8] at TNG stage 1 (arms "M1 adaptive shear" per pixel and pooled: expect s ≈ 0 and τ near the zero-shear
control) and at the stage where the no-shear run slows.

## Open

- β = 1 is unchecked: the coupling and the walls may look different where the likelihood dominates.
- The scalable metric: designed above (two reviews adopted; D1–D3 decided 2026-11-18). At d ~ 32k the collision cap = ndim is not a cost limit.
  Every collision costs an apply_T + an apply, and the cap rule needs revisiting with the measured collision
  counts.
- Several amplitudes per pixel (e.g. logmass and AGN luminosity) are supported by construction (each at x_d), but
  untested on a scene.
- Reflection at the curved amplitude walls: a separate development task, only if the remaining wall cost after the
  adaptive strength justifies it (rejection 26% at TNG's prior, ~2× ESS/s there).
- The corner cascades of the reflective kernel (a provisional cap = ndim) are unchanged by the shear.

## State at the end of 2026-11-18 (to resume)

- **Code:** `spased/dev/physical_kernel.py` and the SMC wiring are in git; the toy cell
  (`scripts/cells/smc_standalone_toy_cell.py`: [S7], variant `affine_dense_shear`, stage-table columns) and the cell
  index have uncommitted edits. CPU tests passed (user, 2026-11-18).
- **Toy cell:** `VARIANT = "affine_dense_shear"`; [S6] is commented out (done). Checkpoints in `WORKDIR`:
  `smc_standalone_toy_affine_dense_shear.pkl` (done, β = 1, the validation reference for the scalable metric),
  `smc_standalone_toy_affine_dense_step.pkl` (stopped inside stage 27, β 0.044 pending; [S7] uses it), earlier
  variants' checkpoints. NRPT reference: `05_exploration.h5` (runs `explore`, 86 slots × 1000 production sweeps;
  `discovery`, 16 lanes per rung at β 0.0021 / 0.0305 / 0.19 / 1, 400 sweeps).
- **Results:** toy passed (history 2026-11-18); [S7] ×4 in τ from the shear; ridge window still the main cost.
- **Next:** the plan's step 2 list (scalable metric first; ridge-window fixed-β test at β ≈ 0.3; NRPT driver with
  this kernel).
