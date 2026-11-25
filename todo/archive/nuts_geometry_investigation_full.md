# NUTS tree-depth saturation in the spaSED 2D scene fit: investigation notes

**Historical investigation.** For the active development objective and next step,
see **Current development decision** in [mcmc_investigation_new.md](mcmc_investigation_new.md).
Older regional-sampling recipes and cold-chain decision gates here do not override
that brief. Measurements below remain part of the investigation record.

Written as a self-contained brief for a second opinion. It covers what was
measured, what was ruled out, and the current hypothesis. All numbers are from
runs on the GPU server (float32).

## Summary of findings (as of 2026-09-30)

Read this first; the numbered sections are the chronological record. Several
early conclusions were later revised. Where they conflict, this summary and the
later sections take precedence.

**1. The original symptom (NUTS never U-turning) came from ill-conditioning
already present at the MAP.**
- The built-in `assess_inverse_mass_matrix` reported cond ≈ 58 ("depth ~4").
  Its λ_min came from unconverged power iteration. Lanczos gives cond ≳ 4850.
- Soft end: smooth GMRF modes in faint regions, where the per-pixel blocks
  over-count the GMRF diagonal (λ ≈ 1/(4·lam)).
- Both ends: PSF/rebin coupling. Smooth patterns are stiffer than the
  per-pixel blocks assume, and sub-PSF core patterns softer.
- Global GMRF whitening, a low-rank Lanczos correction alone, and a sparse
  block+GMRF metric were all tested and rejected (§§3, 6–7).

**2. The coarse-grid Galerkin correction fixes the U-turn problem.**
- The transform is `T = I + V(S^{-1/2} − I)Vᵀ` on top of `mass_chol`, over
  5×5 patches (~980 dofs), with S from exact HVPs in about 1 min.
- cond went from ~4850 to ~117. 100% of trajectories U-turn, with 0
  divergences, at ~127 leapfrog steps and ~22 ms per gradient (§8–9).
- Expected trajectory lengths must use the actually adapted step size
  (≈ 1.4–2·d^(−¼)/√λ_max in practice), not π√cond.

**3. Diagonal mass adaptation:** it worsened the MAP spectrum (cond 117 → 1773),
yet gave a better median ESS in a short branched test. Treat identity vs
diagonal mass as an experimental option (§9d, §9g).

**4. Away from the MAP, mixing of regional summaries was slow** at the old
reference.
- Core summaries converged; mid/outer tau and tage did not (R-hat up to 1.11,
  ESS 16–40 per 1532 draws). E-BFMI was 0.14–0.21.
- PCA of the draws was mostly a high-dimensional sampling artifact. A
  reproducible tau/logzsol-dominated subspace is 3–5× broader in variance than
  typical directions relative to T (§9l–9m).
- **Mechanism, association only, never intervention-tested:** under a θ-space
  GMRF, the sigmoid transform rescales thousands of tau contrast directions
  with tau's collective position. The u-contrast RMS has Spearman −0.94 against
  tau[outer], while the θ-contrasts stay flat. The energy lever is ~560,
  against a per-iteration RMS energy change of ~160 (§9n–9o).
- A frozen rank-12 correction P on top of T gave 1.4–3× ESS/s gains on several
  slow summaries, but none on tau[outer] (screening only, unconfirmed; §9q).

**5. The MAP used for everything above was a local optimum (the most important
finding).**
- A physical-space slice-move chain escaped to another region. An optimizer
  started from an old, dust-free point found an optimum **1750 lnP better**:
  tage 1.5 → 2.6, dust2 2.0 → 0.18, tau 5.4 → 0.20, logzsol −1.8 → −1.0
  (medians).
- Five starts across the age–dust plane all converge to it, within 0.5 lnP.
  This makes it the best physical-density optimum found. **Its posterior mass
  relative to the old region is unresolved**: in ~24k dimensions, peak density
  does not determine mass (review round 8). Pilots must start chains from both
  regions (§9q–9r).
- **The specific numbers in items 1–4 belong to the trap.** The methods
  carry over; the measurements must be redone at the true optimum (§9s).

**6. At the true optimum** (§9s):
- **The fit is much better.** Old MAP: chi²/pix 2.4–4.0 in castor_uv, f087,
  f129. Now: 0.07–1.67 in all bands. A systematic positive residual remains in
  f129–f184 (mean chi +0.56 to +0.90). The CASTOR bands at chi²/pix 0.07–0.11
  look over-fitted or have overestimated noise.
- **At the physical optimum, parameters pile up at bounds.** tau is within 2%
  of its lower bound in 75% of pixels (exactly on it in 6%), and dust2 within 2%
  of zero in 24%. **But the mode in sampler coordinates (§9t) puts them
  mid-range**, at a cost of only ~2400 in physical lnP. The posteriors are
  nearly flat and slightly tilted, so the bound pile-up is a property of the
  MAP, not evidence that the mass sits at the bounds.
- **Spectrum with T:** λ_max is 6.2, but there is one negative eigenvalue
  (−0.016, tau/tage in the core) and several near-zero ones (tau at
  scattered, bound-pinned pixels). In logit coordinates, a pixel pinned at a
  bound sees vanishing data, GMRF and log-Jacobian curvature, i.e. an
  exponential tail. At the finite u-space reference (§9t) these artifacts
  vanish: no negative eigenvalues, cond 120 with T.

**7. Pipeline lessons:**
- Find the right basin deliberately: an integrated-SED global fit, a logmass
  initialization consistent with those stellar populations, staged
  optimization (logmass first), and a cheap multi-start check.
- Validate sampling with ≥4 dispersed chains, rank-normalized R-hat, and
  bulk/tail ESS.
- All parameters must be able to stay spatial. Model simplifications are a
  separate scientific choice.

**8. Two regions in the posterior (§9u–9w).**
- With T built at the finite (Jacobian-adjusted) reference, chains from the
  reference and from the old trap converge within ~100 iterations to region A:
  tage ~2 Gyr, dust2 ~1.5–1.9, tau[outer] ~1.25. NUTS works there: no
  divergences, 127–208 leapfrog steps. The core mixes well, but the outskirts
  still mix slowly.
- A chain started at the physical optimum settles in region B and stays there
  over 660+ iterations: tage ~8 Gyr, dust2[outer] ~0.33, logmass[core] +0.24
  dex.
- **B fits the data better** (chi² 9069 vs ~11,750). In sigmoid coordinates it
  is ~6400 less dense, because of its near-bound pixels.
- Plain NUTS never crossed between A and B. Translation-based importance
  estimates of the mass ratio are inconclusive. A straight θ-path between the
  regions leaves the prior bounds.
- **The relative mass of A and B is the central open question.** The maps differ
  completely between the two.

**Open questions:**
- How NUTS mixes at the true optimum with bound-piled tau/dust2. Next: a
  two-chain pilot with T rebuilt there.
- Whether the tau lower bound is scientifically appropriate, given that the data
  push 75% of pixels against it. That is a modelling question for the user.
- **The probit transform deserves another look.** Its log-Jacobian contributes
  constant unit curvature, which gives Gaussian rather than exponential tails at
  the bounds. This differs from the §9o assessment, which concerned the coupling
  at the old mode. Reflective θ-space sampling remains the structural
  alternative.

## 1. Setup

**Project.** spaSED: spatially resolved SED fitting. An SED is fitted at every
pixel of a model grid at once. The forward model is per-pixel spectral model →
filter projection → PSF convolution on the model grid → flux-conserving rebin to
each observation → Gaussian chi² likelihood. Everything is JAX, `jit`/`grad`
compatible, and runs in **float32** (a hard constraint; float64 is not an
option). The sampler is BlackJAX NUTS.

**Current test configuration.**
- 69×69 model grid (4761 pixels) and 10 filters: CASTOR uv/u/g and Roman
  F087/F106/F129/F146/F158/F184/F213.
- 5 spatial parameters per pixel: `logmass`, `tage`, `tau`, `logzsol`, `dust2`.
  There are no free shared parameters, so **ndim = 23805**.
- Every prior is bounded (TopHat-like). The bijection to unconstrained `u` is a
  sigmoid, `theta = lo + (hi-lo)*sigmoid(u)`, and the log-Jacobian is included.
- **GMRF spatial prior** on every parameter (4-connected neighbours, Neumann
  boundary): `ln p = -0.5 * lam * Σ_{neighbours} ((x_i - x_j)/s)²`, with `s`
  the prior's 68% half-width and `lam` dimensionless. Values:
  `logmass 100, logzsol 100, dust2 100, tage 94.9, tau 45.7`.

**Sampler coordinates (the geometry NUTS sees).**
- Bare unconstrained `u` (the sigmoid bijection).
- `mass_chol`: a per-pixel 5×5 block transform `u - u_ref = L^{-T} z`, where
  `L L^T = H_block`. H_block is the exact Gauss-Newton per-pixel block and
  contains:
  - the data term, with PSF+rebin entering only through the per-pixel
    **diagonal** weight `w_p[f]`;
  - the 1D prior curvature;
  - the **GMRF diagonal** (≈ 4·lam/s² per pixel in θ units, times J² in u);
  - the bijection log-Jacobian curvature.
- Identity inverse mass matrix in `z`; only the step size is adapted.
- Reference centering at the MAP: positions are O(1) offsets, and the data term
  is evaluated in delta-chi² form for float32 resolution.

**Symptom.** After warmup, NUTS trajectories essentially never U-turn: tree depth
saturates at `max_tree_depth`. This held despite a reported cond(A) of about
42–60 from the built-in `assess_inverse_mass_matrix`.

**Why INLA came up.** The motivation was wall-clock time; a talk claimed INLA
explores a 10k×10k covariance in about 10 s. Full INLA doesn't fit this model:
- the priors are bounded and non-Gaussian;
- the likelihood is nonlinear and couples pixels through the PSF, so it is not
  conditionally independent per latent node;
- the posterior is non-Gaussian.

The transferable ingredient is a **sparse Gaussian (Laplace/GN) precision with a
sparse Cholesky**, used as a preconditioner or metric for NUTS. That is where
the investigation has ended up (section 5).

## 2. Diagnostics run

A is the Hessian of −ln p in sampler coordinates `z`, at the MAP.

### 2a. MAP (earlier configuration, which had `dust_index` as a shared parameter)
- The L-BFGS-B run stopped on the relative-reduction test while −lnP was still
  falling by 1–3 per iteration. All the final −lnP differences were multiples of
  1/16, which is the float32 spacing near 5×10⁵. So the first stage of the
  centered objective had hit float32 quantization. The fix is to re-run with more
  re-centering stages (`n_recenter`).
- Only 17 of 4761 pixels had `dust2` on its bound. The old problem of many
  parameters pinned at bounds is gone.
- chi²/pix was about 1 in most bands, but 2.6, 3.3 and 3.9 in F106, F129 and
  F158, with max |chi| of only about 5. So the misfit is spread over the whole
  image (a colour or noise issue), while the wide F146, which covers the same
  wavelengths, fits at 1.07. This is noted but is not the sampler issue.

### 2b. Built-in assessment (current configuration)
Hutchinson diagonal (64 probes) plus power iteration (40 iterations):
- diag(A): mean 1.001, std 0.067, range [0.55, 1.40]. The per-coordinate scale
  is good.
- λ_max = 12.3, λ_min = 0.21, reported "cond = 58, implied tree depth ~4".
- Stiffest direction: `logmass` in the bright core around (34, 34), smooth over
  a PSF-scale patch.
- The expected stable step size is about 1/√λ_max ≈ 0.28.

**Problem:** λ_min from shifted power iteration (`1.05·λ_max·I − A`) converges
at roughly 1 − gap/λ_max per iteration, so after 40 iterations it is badly
unconverged. It is an **upper** bound on λ_min, so cond = 58 is only a lower
bound.

### 2c. Lanczos (full reorthogonalization, float32 HVPs)
```
120 steps:  λ = 0.0032, 0.0056, 0.0097, 0.0158 ... λ_max = 12.3
            cond ≥ 3839; crossing the widest direction at ε = 0.28 ≈ 200 leapfrog steps
250 steps:  λ_min ≈ 0.0023, cond ≥ 5460
```
~200+ leapfrog steps per crossing means tree depth 8 (255 steps) saturates. This
is the saturation, and **it is already present at the MAP**. It is not caused by
the geometry changing along trajectories.

Where the softest directions live (Ritz vectors mapped back to `u`):
- λ = 0.0032: `tage` 0.89 (plus `dust2`, `logzsol`), centred near (41, 47).
- λ = 0.0056: `tage` 0.45, `logzsol` 0.34, `tau` 0.19, at the corner (4, 0).
- λ = 0.0097: `logzsol` 0.66, `tau` 0.19, at the edge (0, 56).
- The largest single-pixel share is about 0.002, so each direction is
  **smooth and spread over ≳500 pixels**, in the **faint** outskirts, edges and
  corners.

Number of Ritz values below each threshold (a lower bound on the true count):

| threshold | 120 steps | 250 steps |
|---|---|---|
| < 0.01 | 3 | 7 |
| < 0.03 | 5 | 13 |
| < 0.1 | 10 | 26 |
| < 0.3 | 18 | 45 |

The counts keep growing with more Lanczos steps, so the soft end of the spectrum
is **dense**, probably hundreds of directions.

### 2d. Interpretation of the soft directions
In faint pixels the data barely constrain `tage`, `logzsol` and `tau`, so the
GMRF and 1D priors dominate. The per-pixel block contains the full GMRF
**diagonal** (≈ 4·lam/s²), which is the right curvature for a checkerboard
pattern. A smooth pattern only feels about lam·k²/s² from the GMRF, and the
constant mode over a faint region feels nothing at all, since it is in the
Laplacian's null space. Relative to the block, smooth faint-region directions
therefore come out at **λ ≈ 1/(4·lam)**:
- lam = 100 predicts 0.0025, against 0.0023–0.0032 measured;
- lam = 46 for tau predicts 0.0055, against the tau-bearing 0.0056 direction.

No per-pixel (block-diagonal) mass matrix can fix this.

Consequence for choosing lam: the crossing length grows like √lam. Raising lam
makes sampling *worse* (it narrows neighbour differences but leaves the regional
mean as wide as before), and lowering lam helps (lam = 25 gives about 100 steps).
lam should still be chosen on scientific grounds.

## 3. Rejected fixes

### 3a. `whiten_gmrf` on all 5 parameters
This is a global 2D-DCT non-centered reparameterization that diagonalizes the
GMRF Laplacian, combined with `mass_chol` built with `add_gmrf_diag=False`.
```
λ_min = 0.0097   (logzsol/logmass in the bright core)
λ_max = 1141     (tage at the faint right edge, x ≈ 63–68)
cond ≥ 117120    (was 3839), crossing ≈ 1075 steps
```
It is much worse. The whitening is prior-only and applies to the whole image:
- it over-stretches data-dominated smooth modes in the core;
- at faint edge pixels, a smooth prior on `tage` doesn't stay smooth through the
  bounded sigmoid, so the prior is not isotropic in the whitened coordinates.

The same failure happened earlier on an 87×87 grid, where whitening stretched
data-dominated smooth modes by up to about 6000×.

### 3b. Low-rank Lanczos correction
Rescale the k softest Ritz directions: `z = P y`, with
`P = I + V (Λ^{-1/2} − I) Vᵀ`.

A rank-45 correction (every Ritz value below 0.3 from 250 steps) gave:
```
smallest 0.0048, 0.0074, 0.0108 ... largest 12.3; cond 5460 → 2566
```
The next soft directions sit right behind the corrected ones, because the
spectrum is dense. This would need a rank in the hundreds or more.

## 4. Sparse block + GMRF precision preconditioner (current best)

M is built in `z` coordinates:
`M_z = I + offpixel( L^{-1} J Q_gmrf J L^{-T} )`.

It is the per-pixel blocks (identity in `z`) plus the **off-pixel GMRF
couplings**, taken through the sigmoid Jacobian at the MAP. It was assembled
exactly from 25 HVPs of the GMRF-only log-prior, using 5 pixel colours
`(y + 2x) mod 5` × 5 parameter slots. The matrix has 493k nonzeros and was
factorized with `scipy.sparse.linalg.factorized`. The spectrum of M⁻¹A was
estimated with preconditioned-CG Lanczos (150 iterations):

```
mass_chol only (sanity check):  λ_min 0.0025, λ_max 12.3, cond ≥ 4852, ~219 steps
block + GMRF sparse M:          λ_min 0.0473, λ_max 55.8, cond ≥ 1180, ~108 steps
```

- **The soft end is fixed as predicted** (λ_min is up 19×), which confirms that
  the soft directions come from the GMRF.
- **The stiff end got worse** (λ_max is up 4.5×). Net: 2× fewer leapfrog steps.

### Current hypothesis for the new λ_max
The per-pixel GN block treats each pixel's photometry as independent (PSF+rebin
enters only through its diagonal). For a smooth change, the PSF-convolved changes
add coherently across neighbouring pixels, so the true data curvature of smooth
modes is larger than the block claims, by roughly the effective PSF area in model
pixels, `(Σ psf)² / Σ psf²`. The GMRF diagonal inside the blocks used to pad
over this. M cancels that padding for smooth modes, which exposes the missing PSF
coupling. This is the same effect that broke whitening in the core.

**Pending test.** Find where the new stiffest and softest directions live. A
dense Cholesky of M on the GPU (n = 23805, 2.3 GB in float32, next to the
model's own HVP memory) **ran out of GPU memory**. So even at 69×69 a dense M on
this GPU is tight, which argues for sparse or banded factors in any real
implementation. The test is being redone matrix-free: Lanczos for the
generalized problem `A x = λ M x` in the M inner product, using the sparse LU
of M on the host:
- if the stiffest directions are `logmass`/`dust2` in the bright core at PSF
  scale, the hypothesis is confirmed;
- the softest direction (0.047) is what limits sampling now.

### Proposed next step (not yet implemented)
M = the **full Gauss-Newton matrix including PSF coupling**, plus the GMRF
precision (through the bijection Jacobian), plus the 1D prior and bijection
terms:

```
M[(a,p),(b,q)] = Σ_f G[p,f,a] · N_f[p,q] · G[q,f,b]  + J Q_gmrf J + prior/bijection diag
```

- `G[p,f,:]` is the per-pixel photometry gradient. The existing fast GN
  estimator already computes it with 10 reverse-mode passes.
- `N_f = K_fᵀ W_f K_f` is filter f's conv+rebin normal matrix (4761×4761),
  computable by pushing unit images through conv+rebin on the GPU.
- M would be built in the `mass_chol` coordinates (cond ~ 5000, not the raw
  u-space cond) so a float32 Cholesky is safe. It would then be used as a dense
  metric or linear transform (BlackJAX accepts a dense inverse mass matrix;
  about 6×10⁸ flops per leapfrog step).
- **Scaling issue:** the production grid is 87×87 (ndim = 68121), where a dense
  M is 18.6 GB in float32 and a Cholesky is about 1×10¹⁴ flops. The server GPU
  may be pre-Ampere. Larger grids would need a banded or sparse factor, or a
  PSF-truncated sparse GN.

## 5. Questions for a second opinion

1. Is the PSF-coupling explanation for λ_max going from 12 to 56 plausible, or is
   something else in `M_z` (for example the sigmoid Jacobian at near-bound
   pixels) the more likely cause?
2. Is a full GN + GMRF metric (Laplace/INLA-style Gaussian precision) the right
   end point, or is there a cheaper structured preconditioner? Options include a
   PSF-truncated sparse GN, a multigrid or hierarchical-basis
   reparameterization, a region-adaptive partial whitening, or
   Riemannian-manifold HMC. What are the pitfalls in float32?
3. For 87×87 (ndim ≈ 68k) on one GPU: what is the best way to apply
   `L^{-1}` / `L^{-T}` from a sparse Cholesky of a block-sparse 2D-grid
   precision inside a JAX-jitted leapfrog? Options include dense, banded,
   nested-dissection with a custom kernel, or PCG-based implicit metrics.
4. Would CG-preconditioned alternatives, such as a matrix-free metric via a few
   PCG iterations per step, or a delayed-rejection or ChEES-style tuning, beat
   an explicit dense metric here?
5. Given ~100-step crossings with the current sparse M (a 2× gain), is it worth
   running production with it now, and what should the step size or
   max_tree_depth policy be?

## 6. Constraints
- float32 only; never x64.
- `logsfr_ratios` (when used) must stay bounded to the emulator's training range.
- AGN is modelled as a spatial amplitude plus a radial prior, not a point source.
- Every code change is tested on the GPU server; nothing runs locally.

## Appendix: key snippets

Lanczos with full reorthogonalization on the operator `Av(v) = A·v`:
```python
logp, constrain, unconstrain = model.build_log_posterior_fn(
    obs_list, sm, spatial_priors=spatial_priors, mass_chol=mass_chol, u_ref="init")
z0 = unconstrain(jnp.asarray(model.theta))
grad_lp = jax.grad(logp)
A_plain = jax.jit(lambda v: -jax.jvp(grad_lp, (z0,), (v,))[1])

def lanczos(k=120, seed=1):
    n = z0.shape[0]
    Q = np.zeros((k, n), np.float32); al = np.zeros(k); be = np.zeros(k)
    q = np.array(jax.random.normal(jax.random.PRNGKey(seed), (n,)), np.float32)
    q /= np.linalg.norm(q)
    for j in range(k):
        Q[j] = q
        w = np.array(Av(jnp.asarray(q)), np.float32)
        al[j] = q @ w
        for _ in range(2):
            w -= Q[:j+1].T @ (Q[:j+1] @ w)
        be[j] = np.linalg.norm(w)
        q = w / be[j]
    T = np.diag(al) + np.diag(be[:-1], 1) + np.diag(be[:-1], -1)
    evals, S = np.linalg.eigh(T)
    return evals, S.T @ Q
```

Sparse M assembly (GMRF-only Hessian in `z`, probed with 5 pixel colours) and
the PCG-Lanczos spectrum of M⁻¹A:
```python
names = list(model.theta_index); sl = [model.theta_index[nm] for nm in names]
ny, nx = np.shape(model.params[names[0]]); npix, nb, n = ny*nx, len(names), z0.shape[0]
yy, xx = np.divmod(np.arange(npix), nx); color = (yy + 2*xx) % 5

def lp_gmrf(z):
    params = model.layout.unpack(constrain(z))
    return sum(g.log_prior(params, model.layout) for g in gms)
g_gmrf = jax.grad(lp_gmrf)
Gv = jax.jit(lambda v: -jax.jvp(g_gmrf, (z0,), (v,))[1])

rows, cols, vals = [], [], []
for c in range(5):
    for a in range(nb):
        v = np.zeros(n, np.float32); v[sl[a].start + np.flatnonzero(color == c)] = 1.0
        h = np.array(Gv(jnp.asarray(v)), np.float64)
        for dy, dx in [(1,0),(-1,0),(0,1),(0,-1)]:
            py, px = yy+dy, xx+dx
            ok = (py >= 0) & (py < ny) & (px >= 0) & (px < nx)
            q, p = np.flatnonzero(ok), py[ok]*nx + px[ok]
            keep = color[p] == c; q, p = q[keep], p[keep]
            for b in range(nb):
                rows.append(sl[b].start+q); cols.append(sl[a].start+p); vals.append(h[sl[b].start+q])
Off = ssp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
M = (ssp.identity(n, format="csc") + 0.5*(Off + Off.T)).tocsc()
solve_M = spla.factorized(M)

def pcg_spectrum(solve, n_iter=150, seed=0):
    r = np.random.default_rng(seed).standard_normal(n)
    zr = solve(r); p = zr.copy(); rz = r @ zr; al, be = [], []
    for _ in range(n_iter):
        Ap = np.array(A_plain(jnp.asarray(p, jnp.float32)), np.float64)
        alpha = rz / (p @ Ap)
        r = r - alpha*Ap; zr = solve(r); rz_new = r @ zr
        al.append(alpha); be.append(rz_new/rz); rz = rz_new; p = zr + be[-1]*p
    k = len(al)
    d = [1/al[0]] + [1/al[j] + be[j-1]/al[j-1] for j in range(1, k)]
    e = [np.sqrt(be[j])/al[j] for j in range(k-1)]
    return np.linalg.eigvalsh(np.diag(d) + np.diag(e, 1) + np.diag(e, -1))
```

## 7. Update: where the extreme directions of (A, M) live

Generalized Lanczos (`A x = λ M x`, M inner product, 120 steps). The spectrum is
unchanged from the PCG estimate: λ_min 0.047, then 0.130, 0.140; λ_max 55.8,
then 30.5, 27.2.

| λ | parameters | location | extent |
|---|---|---|---|
| 0.047 | `logmass` 0.97 | bright core, around (34, 34) | ≈ 2 px |
| 0.130 | `logmass` 0.98 | bright core | ≈ 2 px |
| 30.5 | `dust2` 0.78, `tage` 0.20 | around (30, 20) | ≳ 1300 px |
| 55.8 | `dust2` 0.84, `tage` 0.13 | around (32, 31) | ≳ 1000 px |

Reading: once the GMRF couplings are in M, **both** ends look like PSF/rebin
effects.
- **Soft:** logmass redistributed between neighbouring core pixels below the PSF
  scale is nearly invisible to the data, even though the per-pixel block, whose
  weight is dominated by the high SNR, is huge there.
- **Stiff:** smooth dust2/tage patterns add up coherently through the PSF (and
  the rebin), so their data curvature exceeds the per-pixel diagonal.

Caveats raised in review (agreed):
- Bad conditioning at the MAP shows the problem exists there; it does not rule
  out further geometry changes away from the MAP.
- cond predicts a separation of timescales, not a specific tree depth.
- The per-pixel blocks use the Gauss-Newton GMRF diagonal (JQJ) and omit
  `diag[θ''(u) ⊙ (Qθ)]`, which can have either sign; the off-pixel assembly
  doesn't restore it.

Next: a directional curvature decomposition along these vectors (data GN,
exact GMRF, GMRF JQJ, remainder); the number of severe generalized eigenvalues
(if few, a low-rank correction on top of the sparse M might suffice); an α sweep
of `M = I + α·Off`.

### 7a. Results of the checks

Counts of generalized eigenvalues of (A, M) from 120 steps (lower bounds): 1 below
0.1, 6 below 0.3, 9 below 0.5; 81 above 5, 61 above 10, 14 above 20. The soft end
is sparse and the stiff end is dense, so a low-rank correction for the stiff end
is not viable.

Directional decomposition (vectors normalized so that vᵀMv = 1):

| λ | total | M_block | M_off | data_GN | gmrf_JQJ | gmrf_θ'' | rest |
|---|---|---|---|---|---|---|---|
| 0.047 | 0.047 | 0.996 | 0.004 | 0.014 | 0.072 | −0.007 | −0.032 |
| 0.130 | 0.130 | 1.000 | −0.001 | 0.025 | 0.151 | −0.006 | −0.040 |
| 30.5 | 30.5 | 96 | −95 | 29.8 | 0.142 | −0.015 | 0.59 |
| 55.8 | 55.8 | 159 | −158 | 54.8 | 0.105 | −0.036 | 0.98 |

- **Stiff end:** the smooth dust2/tage blocks are about 99% GMRF diagonal, which
  M's off-pixel term cancels, so M assigns curvature about 1. The full-GN data
  curvature with the PSF is 30–55. PSF/rebin coherence is confirmed.
- **Soft end:** the block claims about 1, but the full-GN data curvature is only
  0.014 (sub-PSF logmass redistribution in the core), and mostly the GMRF holds
  it. The `rest` term is negative (the exact data Hessian is below GN, probably
  from residuals in the core).
- **Sigmoid term θ''(Qθ):** negligible in all four directions.
- **α sweep of M = I + α·Off:** α = 0.8 gives cond 1200 (no gain), α = 0.5 gives
  2062 (worse). It trades the faint soft modes against the smooth stiff ones, as
  predicted.

Conclusion: the preconditioner needs the PSF data coupling. A dense
n×n factor doesn't fit on this GPU, and a truncated sparse GN with a PSF area of
about 30–55 model pixels would have around 10⁸ nonzeros. Next test: a two-level
(coarse-grid Galerkin) correction `T = I + V (S^{-1/2} − I) Vᵀ` on top of
`mass_chol`, where V is a piecewise-constant 5×5-patch basis per slot (about 1000
dofs) and `S = Vᵀ A V` is dense. Smooth stiff modes and smooth faint GMRF modes
both lie in span(V), and only the few sub-PSF core modes stay outside it.

## 8. Coarse-grid Galerkin correction: result

`T = I + V (S^{-1/2} − I) Vᵀ` on top of `mass_chol`. V is piecewise constant over
5×5 patches per z-slot, normalized by each patch's actual pixel count (so
VᵀV = I, boundary patches included). That gives 980 coarse dofs, and
`S = Vᵀ A V` took 980 HVPs (about 1–2 min, so roughly 0.1 s per HVP; an earlier 21.5 min estimate wrongly included JIT compile time). S has eigenvalues
0.0036 … 11.15, none negative.

Lanczos on the full `T A T`, which includes the coarse/complement cross-coupling:

| | λ_min | λ_max | cond | leapfrog steps per crossing |
|---|---|---|---|---|
| mass_chol only | 0.0025 | 12.3 | ~4850 | ~219 |
| sparse block + GMRF M | 0.047 | 55.8 | 1180 | ~108 |
| **coarse correction (5×5)** | **0.045** | **5.25** | **≥ 117** | **~34** |

Remaining extreme directions:
- 0.0449: `tage`, intermediate scale (~115 px) around (42, 44). Probably a
  smooth mode poorly represented by the staircase basis.
- 0.0458: `logmass`/`tage` in the core, ~4 px. The expected sub-PSF mode.
- 4.34, 5.25: `logmass` near the core, ~43 px. PSF-scale smooth modes below the
  patch scale.

The review points on the staircase effect, basis coordinates and intermediate
scales are consistent with the remaining modes. The gate is passed. Next: a
short BlackJAX NUTS pilot on `logp(T y)` to check that the spectrum translates
to U-turns, before writing library code. Possible refinements: a bilinear basis
built in bare u and mapped with `u_to_z` then orthonormalized, and building S by
coloured probing (S couples only patches within ~2–3 patches of each other, so
about 16 colours × n_slots HVPs instead of one per dof).

**Correction to the "leapfrog steps per crossing" column above.** It is
π·√cond, which assumes a step size at the stability limit (ε·√λ_max ≈ 1). At
0.8 acceptance and d ≈ 24k the adapted step is about (1.4–2.1)·d^(−1/4)/√λ_max,
so trajectories are about 6× longer: roughly π/(2·ε·√λ_min) steps. At the same
ε = 0.075, mass_chol alone implies about 840 steps (hence permanent saturation
at 255), and the coarse correction implies about 100–200. The ~6× relative
improvement stands.

## 9. NUTS pilot with the coarse correction

Setup: BlackJAX NUTS on `logp(T y)` (T fixed, constant Jacobian), started at
`y0 = T⁻¹ z0` (the MAP), `window_adaptation` (step size plus diagonal inverse
mass matrix), target acceptance 0.8, `max_num_doublings = 8`. About 22 ms per
gradient.

**Warmup** (150 iterations, 301 s): step size 0.075 (ε·√λ_max = 0.17, in line
with the d^(−1/4) scaling). Mean leapfrog steps were 89, 70 and 99 per
50-iteration window, against the 255 cap. There were 3 divergences.

**Sampling** (100 draws, 269 s, 2.7 s per draw):
- 100% of trajectories ended by U-turn, almost all at depth 7 (127 steps), with
  0 divergences and 0.85 acceptance. **The original symptom (never U-turning) is
  resolved.**
- lnp: −17032 ± 437, against about −11902 ± 109 for a Gaussian with the MAP
  curvature, and still drifting down (−700 from the first to the last 25
  draws). The chain is not yet equilibrated. The lnp spread is 4× the
  Gaussian's, and each NUTS iteration moves lnp by only about √(d/2) ≈ 109,
  which suggests a low E-BFMI (not yet measured directly).
- Amplitudes along the MAP's extreme directions (y coordinates):

  | direction (MAP λ) | std | expected 1/√λ | lag-1 autocorrelation |
  |---|---|---|---|
  | 0.045 (tage, intermediate scale) | 3.35 | 4.72 | 0.43 |
  | 0.046 (core logmass) | 5.34 | 4.67 | −0.32 |
  | 5.25 (stiff, logmass near core) | 1.53 | 0.44 | 0.40 |

  The soft directions now move well. The stiff direction is 3.5× wider than
  its MAP curvature allows. Since its local curvature is unchanged (below), this
  is most likely drift of the mean during transit, or coupling to other
  directions.

### 9a. Curvature at the chain's position after 100 draws

Rayleigh quotients of the MAP's extreme directions, at the current position:
0.045 → 0.40, 0.046 → 0.041, 4.34 → 4.34, 5.25 → 4.79. **T still preconditions
the directions it was built for.**

A Lanczos run on `T A(z_now) T` (120 steps) finds new structure:

| λ | parameters | location | extent |
|---|---|---|---|
| −1.84 | tage 0.85, tau 0.09 | bottom edge row y = 68, x ≈ 45–53 | ≳ 320 px |
| −1.41 | tage 0.91 | bottom edge row y = 68, x ≈ 49–53 | ≳ 120 px |
| 10.9 | logzsol 0.98 | bottom edge row y = 68, x ≈ 34–48 | ≳ 500 px |
| 30.2 | tage 0.61, tau 0.35 | centred on the core | ≳ 1100 px |

- **At least 24 negative eigenvalues.** Each negative Ritz value guarantees a
  negative eigenvalue, so this is a lower bound. The posterior is not locally
  log-concave here: the chain sits on a slope, not in a basin, which is
  consistent with the ongoing lnp drift.
- **λ_max rose from 5.25 to 30.2** (core tage/tau), so the step size tuned at
  the MAP is less safe here, although acceptance stayed at 0.85.

**Working hypothesis (not yet verified).** tage and logzsol in the bottom-edge
pixels are drifting toward their prior bounds. Edge pixels have fewer GMRF
neighbours and may be faint or poorly covered by the data. The negative
curvature would then come from the sigmoid term θ''(u)·(Qθ). It was
negligible at the MAP but grows once a pixel moves into the flat part of the
sigmoid while its GMRF neighbours pull it back. In other words, the MAP geometry
does not represent the posterior in the prior-dominated edge region (the caveat
raised in review).

**Pending checks:**
1. Where the bottom-edge pixels sit within their prior range, at the MAP and
   now, and what fraction of each parameter is within 2% of a bound.
2. Whether the data cover the bottom rows of the model grid, or whether the grid
   extends past the image footprint or into masked or very faint pixels.
3. A continued run of 300 draws from the current state, tracking: whether lnp
   levels off; E-BFMI from the recorded energies; and whether the amplitudes
   along the negative-curvature directions keep growing (the chain rolling
   toward a bound) or wander back and forth (local non-convexity it passes
   through).

**Possible remedies, depending on the checks:**
- In the model setup: crop the grid to the data footprint, or handle
  unconstrained edge pixels differently.
- In the sampler: rebuild T at a posterior draw rather than the MAP, using
  Gauss-Newton curvature so S stays positive definite; and a longer warmup, so
  the step size is tuned in the typical set.

Deferred until the fitting work is finished: `assess_inverse_mass_matrix`
should use Lanczos rather than power iteration, and report expected
trajectory lengths using the d^(−1/4) step-size scaling.

### 9b. Corrections from review (agreed)

- **The pilot adapted a diagonal inverse mass matrix D** (`window_adaptation`),
  so the sampler's local geometry is `D^{1/2} T A(z) T D^{1/2}`, not `T A T`.
  The comparisons ε·√λ_max = 0.17, the step-size constant 2.1, and λ_max rising
  from 5.25 to 30.2 all need re-measuring with D included. The number of
  negative-curvature directions doesn't depend on D.
- **Negative curvature means local non-convexity. It does not show that the
  chain is in transit** or sliding toward a bound, since an equilibrated chain
  can revisit non-convex regions. The Gaussian −d/2 is a benchmark, not an
  equilibrium target. What matters is the temporal drift of lnp.
- **Test A result:** the chain is not heading for the bounds. Only 0–1% of
  pixels are within 2% of a bound. Along the bottom row the MAP values of
  tau/dust2 are identical in every pixel (0.52/0.53 of the range), so the
  optimizer apparently never moved them from their starting values. The chain
  now explores the prior there (tau moved together from 0.52 to 0.1–0.2).
- **E-BFMI** should use the total Hamiltonian energy (`info.energy`) and be
  computed only on segments without a trend, because a trend inflates the
  denominator.
- **The sigmoid hypothesis needs the directional decomposition of the new
  modes** (data GN, exact data minus GN, GMRF JQJ, sigmoid θ'' term, 1D prior plus
  log-Jacobian). Being close to a bound is not evidence either way.
- **Coverage** should be judged from each pixel's noise-weighted response
  through PSF and rebin (the data share of its GN curvature), not from
  footprint geometry.
- **Don't crop on this evidence:** border pixels feed PSF contributions, and
  cropping changes the GMRF boundary conditions. If a better sampler setup is
  needed, build a GN coarse metric averaged over several warmup positions
  (check that it is positive definite), freeze it, and retune the step size.

### 9c. How much of the image does the data constrain, per pixel?

The data share of each parameter's per-pixel curvature at the MAP. This is the
diagonal Gauss-Newton curvature through PSF and rebin, divided by the full
block diagonal (data + GMRF diagonal + log-Jacobian). The ratio doesn't depend
on the sigmoid Jacobian, but it is relative to the GMRF with λ ≈ 100.

| parameter | pixels with share > 0.5 | pixels with share > 0.1 | bottom row (median) | core (34, 34) |
|---|---|---|---|---|
| logzsol | 0% | 0% | 0.000 | 0.06 |
| logmass | 1% | 60% | 0.132 | 0.97 |
| tage | 0% | 0% | 0.007 | 0.34 |
| tau | 0% | 0% | 0.000 | 0.00 |
| dust2 | 0% | 0% | 0.002 | 0.46 |

Reading:
- **At pixel scale the GMRF outweighs the data almost everywhere**, for 4 of the
  5 parameters. Only logmass is data-dominated, and only in the core.
  - Converted to a λ-independent measure (data-only precision per pixel, in
    units of 1/prior-width²), this is ≈ 4λ·share/(1 − share). For example, core
    tage 0.34 → σ_data ≈ 0.07 prior widths, and bottom-row tage 0.007 →
    ≈ 0.6 prior widths.
  - **tau has essentially no per-pixel data information anywhere**, not even in
    the core.
- **Large scales are a different story.** The stiff smooth dust2/tage modes
  (§7a) have data curvature 30–55, because the data add up coherently over many
  pixels. So these maps are effectively smooth fields: the data set the large
  scales and the GMRF sets pixel-scale structure.
- **For sampling**, roughly 19k of the 23.8k dimensions are prior-shaped at pixel
  scale: TopHat × GMRF seen through the sigmoid, which is non-Gaussian and not
  log-concave. That is consistent with the negative curvature, the wide lnp
  distribution and the slow energy mixing.

Model-side options (the user's decision, kept separate from sampler fixes):
- make tau shared or fixed;
- a multi-resolution parameterization: logmass at full resolution, and
  tage/logzsol/dust2 on a coarse grid matched to where the data carry
  information;
- keep the model and pay for it in the sampler (a GN coarse metric averaged
  over several warmup positions).

### 9d. Continuation, spectrum with D included, and decomposition of the new modes

**Continuation** (100 more draws with the same kernel, 271 s): 100% of
trajectories U-turned at 127 steps, with 0 divergences and 0.83–0.87
acceptance. The mean lnp over the last 25 draws went from −16432 to −17382 over
the run, **still falling** (about 350 iterations after leaving the MAP). E-BFMI
fell from 0.83 to 0.14, but a trend inflates the denominator, so the value can't
be interpreted yet. The amplitude along the first negative direction settled
around −10 to −20 and fluctuates; it is not growing steadily.

**Adapted diagonal D:** median 1.32, range [0.18, **95**]. Spectrum of
`D^{1/2} T A T D^{1/2}`:

| position | λ_min | λ_max | negative | ε·√λ_max | ε·√λ_max·d^¼ |
|---|---|---|---|---|---|
| MAP | 0.056 | 99.3 | 0 | 0.75 | 9.3 |
| now | −4.0 | 168.6 | 17 | 0.98 | 12.1 |

Without D the MAP λ_max was 5.25. **The diagonal adaptation made the stiff end
about 20× worse**, and the step size (0.075) is set by directions D stretched.
D was probably learned from a chain still in transit from the MAP (drift
inflates the variance estimates) and from coordinates whose per-pixel variance
is prior-dominated but whose smooth combinations are data-constrained, which a
diagonal can't represent.

**Decomposition at the current position (with D):**

| λ | where | data_GN | data (exact − GN) | gmrf_JQJ | gmrf_θ'' | prior1D + logJac |
|---|---|---|---|---|---|---|
| −4.0 | tage 0.70 / tau 0.25, core (35, 33) | 0.29 | **−5.52** | 1.01 | −0.18 | +0.39 |
| −1.63 | tage 0.81 / tau 0.13, core (34, 33) | 0.12 | **−2.32** | 0.73 | −0.29 | +0.13 |
| 87.1 | logzsol 1.00, bottom edge | 0.05 | +0.47 | **87.3** | −1.43 | +0.69 |
| 168.6 | tau 0.91, core | **163.6** | +0.15 | 2.80 | +1.50 | +0.54 |

- **The most negative directions are now in the core** (tage/tau), and they are
  driven by **data nonlinearity** (the residual-weighted second derivative of
  the model, exact − GN), not by the sigmoid term. **The sigmoid–GMRF hypothesis
  is refuted for these directions.** This fits a curved tage–tau degeneracy (a
  banana): residuals grow as the chain moves to lower lnp, which makes the
  non-GN term more negative.
- **Stiff end:** edge logzsol is pixel-scale GMRF stiffness exposed by a large
  D. Core tau is a smooth pattern with strong **data** curvature (163), even
  though its per-pixel data share is 0 (§9c). "tau carries no information" was
  too strong: it carries none per pixel, but core-scale tau patterns are well
  constrained.

Next:
1. Split Δlnp (MAP → now) into data, GMRF, and 1D prior + log-Jacobian, plus
   chi²/pix per band. Is the chain trading fit for prior volume?
2. Continue from the current state with **identity inverse mass and step-size
   adaptation only**, to see whether a larger step is possible and whether lnp
   levels off.

### 9e. Where the lnp drift goes

Δlnp from the MAP to the current position is −17148, split as:
- **data: −79** (Δchi² = +159 summed over all bands);
- **GMRF: −11563**;
- **1D prior + log-Jacobian: −5506.**

Per-band chi²/pix, MAP → now: castor_uv 2.43 → 2.44, castor_u 1.40 → 1.10,
castor_g 0.51 → 0.44, f087 2.97 → 2.60, f106 1.46 → 1.59, f129 3.99 → 3.43,
f158 1.66 → 1.66, f184 0.60 → 0.58, f213 0.88 → 0.90, f146 0.62 → 0.70.

Reading:
- **The fit hasn't got worse.** The drift is almost entirely prior volume,
  which is benign.
- **The GMRF term** matches the equilibrium expectation for pixel-scale
  fluctuations. A Gaussian GMRF term contributes about ½ per prior-dominated
  mode, and its precision has rank about 5 × (4761 − 1) = 23800, which gives
  about −11900 minus a few hundred for data-dominated smooth modes. The MAP is
  maximally smooth (GMRF term ≈ 0), which is atypical. The chain is adding the
  pixel-scale roughness the prior implies, and is already close to equilibrium
  (−11563).
- **The log-Jacobian term** (−5506) reflects bounded parameters spreading across
  their ranges in sigmoid coordinates. This is the non-Gaussian part, beyond the
  −d/2 benchmark, and it may still be settling.
- **Prediction:** the GMRF term levels off near −11.5k to −11.9k (±~80), and
  total lnp at roughly −17.5k to −18.5k.
- **Warmup implication:** starting at the MAP forces a long transit. Starting
  from y_MAP + ξ with ξ ~ N(0, I) in the T-whitened coordinates puts the start
  at typical Gaussian roughness right away.
- **Persistent misfits** (castor_uv, f087, f129 with chi²/pix of about 2.4–3.4)
  are a separate model or data issue.

### 9f. Review corrections, round 3 (agreed)

- **The diagonal D distorts the relative scales**, not just the time units:
  MAP cond goes from about 117 to 99.3/0.056 ≈ 1773 (15× worse). That transient
  variance estimates caused it is plausible but not established. A clean
  comparison would branch both kernels from the same position, retune each step
  size, and compare ESS per second.
- **"Benign" and "close to equilibrium" are premature.** The MAP → now
  decomposition doesn't say which component drives the *remaining* drift.
  Record data, GMRF and Jacobian terms throughout future runs, and check whether
  GMRF roughness has settled while the regional means and the Jacobian still
  move, or whether all of them fluctuate around stable levels.
- **The GMRF rank/2 is a benchmark, not a predicted plateau.**
  E[U_G] = ½·tr(QΣ) + ½·μᵀQμ, which reduces to about rank(Q)/2 only if the
  posterior covariance resembles the prior covariance on the penalized
  subspace. Bounds, data information and the spatially varying mean all modify
  it. The −11.5k to −11.9k plateau (±80) is a hypothesis. The Jacobian term is
  part of expressing the same posterior in sigmoid coordinates, not extra
  degrees of freedom on top of a Gaussian benchmark.
- **"Residuals grow as the chain moves to lower lnp" is withdrawn.** §9e shows
  the data term changed by only −79. The negative modes do come from data
  nonlinearity (exact − GN), but residual patterns and model second derivatives
  can change a lot while total chi² barely moves. A curved tage–tau degeneracy
  remains plausible but unconfirmed; confirming it needs joint trajectories or
  conditional slices of core tage vs tau.

### 9g. Branched comparison from the same position: identity vs adapted diagonal D

Both kernels started from the chain's current position, retuned the step size
over 60 iterations (dual averaging, target 0.8), then sampled for about 340 s
each.

| kernel | ε | draws | leapfrog | accept | div | E-BFMI | ESS min/median | gradients per effective draw (worst) |
|---|---|---|---|---|---|---|---|---|
| identity | 0.109 | 125 | 127 | 0.85 | 0 | 0.25 | 2 / 5 | 9858 |
| diag D | 0.071 | 120 | 128 | 0.88 | 0 | 0.16 | 2 / 22 | 7549 |

Slowest summaries: identity: dust2[mid], logmass[mid], logzsol[outer], and the
amplitude along the MAP's stiffest direction. D: tau[mid], tage[outer],
logmass[outer], dust2[outer].

Energy components, relative to the MAP, recorded every 10 draws: **no trend in
either branch.**
- Δdata ≈ −112 ± 18
- ΔGMRF ≈ −11470 ± 130 (the rank/2 benchmark, about −11.9k, fits roughly)
- Δjac ≈ −5450 ± 330

Reading:
- **The transit is over.** The energy terms are stationary, so E-BFMI is now
  interpretable. At 0.16–0.25 it is low: the energy spread (dominated by the
  Jacobian term, ±330) is several times what a momentum refresh supplies
  (√(d/2) ≈ 109).
- **Large-scale regional summaries mix slowly**, with autocorrelation times of
  tens of iterations: roughly 7.5k–10k gradients (about 3 min) per effective
  draw for the slowest summary. The fact that 100% of trajectories U-turn at
  127 steps does not mean good mixing.
- **The two kernels can't be ranked from ~120 draws** (min ESS ≈ 2 in both).
  D's higher median ESS despite its smaller step suggests D captures real
  breadth that the curvature-based T misses. This matters for prior-dominated
  bounded parameters, whose spread is set by the bounds rather than by
  curvature. The spectral argument against D (§9d) was therefore incomplete.
- **Candidate causes** of the slow collective motion: (1) prior-dominated bounded
  parameters whose large-scale modes wander across their ranges, which no MAP
  curvature can capture; (2) curved, data-driven degeneracies such as core
  tage/tau and possibly mass–dust at mid radii.

Next: the correlations and autocorrelations of the slowest summaries, and
their spread relative to the prior range, from draws already in memory. This
separates prior-breadth random walks from coupled degeneracies.

### 9h. What the slow summaries are

For the slowest regional summaries, std/range is only 0.001–0.009: every one is
constrained to about 1% of its prior range or better. **So this is not a
prior-breadth random walk.** Lag-1 autocorrelations are 0.55–0.88, and lag-10
ones are 0.2–0.6.

Correlations among the slowest summaries (from ~120 draws, so noisy):
- **D branch (outskirts):** tage[outer]–logmass[outer] +0.95,
  tage[outer]–dust2[outer] −0.93, logmass[outer]–dust2[outer] −0.86. That is the
  classic age–dust–mass degeneracy (older ↔ more massive ↔ less dust, keeping
  fluxes and colours).
- **Identity branch (mid radii):** dust2[mid]–logmass[mid] −0.76,
  dust2[mid]–logzsol[outer] +0.61, dust2[outer]–logmass[mid] −0.68. The same
  family, including metallicity.
- **The amplitude along the MAP's stiffest direction** (λ = 5.25) has std 1.86
  against a predicted 0.44, drifts by +2.6, and correlates −0.65 with
  dust2[mid]. Near the typical set, the MAP's stiff direction is tied into the
  slow degeneracy.

Reading: the slow collective motion is a **data-driven, large-scale
age–dust–mass(–metallicity) degeneracy**. The coarse T spans exactly these
large-scale combinations, so if the degeneracy were linear and matched the MAP
curvature, T would have whitened it. Either it is **broader in the typical
set than the MAP curvature says**, or it is **curved**.

Next test: the predicted std of each summary under the T-whitened Gaussian
(‖∂summary/∂y‖) against its observed std.
- Ratio ≫ 1: T under-stretches the degeneracy. Fix with a sample-based
  low-rank rescaling along the top principal components of the draws (needs a
  run that stores positions).
- Ratio ≈ 1 but still slow: a curved ridge, which needs a nonlinear
  reparameterization or a position-dependent metric.

### 9i. Observed spread vs ‖∂summary/∂y‖, and review corrections (round 4)

Observed std of each summary (identity / D branch) against ‖g‖, the std under
y ~ N(0, I):
- amp(0.046) 5.86 / 5.27 against 1.00
- amp(0.045) 3.54 / 4.48 against 1.00
- amp(5.252) 1.86 / 1.54 against 1.00
- every regional summary 1.8–3.8× above ‖g‖ except logzsol[outer] (1.07).
  Largest: dust2[outer] 3.8, tau[mid] 3.4, dust2[mid] 3.1, dust2[core] 3.0,
  tage[outer] 2.9, logzsol[core] 2.9, logmass[outer] 2.7.

**Caveat (review):** y ~ N(0, I) is the preconditioner's reference, not the MAP
Gaussian. The MAP Gaussian predicts σ² = gᵀ H_y⁻¹ g with H_y = T A_MAP T,
which still has cond ~117. The soft-amplitude rows show the difference: their
MAP-Gaussian std is 1/√λ ≈ 4.7, which matches what was observed. The one
unambiguous anomaly is **amp(5.252): observed 1.5–1.9 against a MAP-Gaussian
0.44, 3.5–4.2× broader.**

Other corrections (agreed):
- **"Tightly constrained" is withdrawn.** With ESS ≈ 2 the small std describes
  only the region this run explored. The right reference for a regional
  average is its distribution under the bounded GMRF prior, not the
  single-pixel range. The correlations do show coupled motion, but not its full
  extent.
- **"The transit is over" is withdrawn**, in favour of: *the energy components
  appear stable over the observed segment; regional equilibration is
  unresolved.* A chain can move slowly along a ridge with an almost unchanged
  density (for example, the stiff-direction amplitude drifted by +2.6).
- **Neither a matching nor a mismatching variance ratio can tell a linear
  degeneracy from a curved one:** a Gaussian with unit variances and
  correlation 0.95 has cond 39. Also, T whitens only the coarse restriction
  VᵀAV; coupling to the complement remains.
- **Next:** compare the joint covariance of the summaries (observed, both
  branches pooled) with the MAP-Gaussian benchmark G·H_y⁻¹·Gᵀ (solved by CG),
  using generalized eigenvalues. Then look at time-coloured joint trajectories
  from longer or independent runs. Current preference: a regularized, fixed
  low-rank correction for the collective directions, before trying any
  position-dependent metric.

### 9j. Joint covariance against the MAP-Gaussian benchmark G·H_y⁻¹·Gᵀ

CG solves on H_y = T A_MAP T took 39 iterations per summary. The solver
reproduces the known answers for the eigen-direction amplitudes exactly
(4.72 and 0.44).

Observed std / MAP-Gaussian std, both branches pooled (~245 draws):
- **Broader than the MAP Gaussian:** amp(5.252) 3.98, dust2[outer] 3.53,
  logmass[outer] 2.61, tage[outer] 2.57, dust2[mid] 2.01, dust2[core] 1.93.
- **Within about 1.3×:** logmass core/mid, logzsol (all regions), tage
  core/mid, and the soft-direction amplitudes.
- **Narrower:** tau outer/mid 0.85, and **tau[core] 0.21** (std 0.04 against a
  predicted 0.20). Either tau[core] is under-explored, or the bounds truncate
  it.

Generalized eigenvalues of (Σ_obs, Σ_pred): 55, 19, 11, … down to 0.01, with
loadings dominated by the amplitude summaries. With an effective sample size
well below the 18 summaries, Σ_obs is nearly rank-deficient (the smallest
ratio, 0.01, shows this), so **the extreme generalized eigenvalues are mostly
noise.** Only the per-summary marginals are usable.

Reading:
- **The MAP Gaussian describes most regional summaries reasonably well.**
- **The age–dust–mass degeneracy in the outskirts is 2.5–3.5× broader in std
  (6–12× in variance) than the MAP curvature implies**, and the MAP's stiffest
  direction is 4× broader (16× in variance). This is a scale mismatch in
  specific directions, which supports a fixed, regularized correction learned
  from samples. It is also consistent with the adapted D having helped the
  median ESS.
- **tau[core]** needs watching.

Next: two chains of about 10 minutes each, storing positions. Chain A continues
from the current state; chain B starts fresh from MAP + ξ. That gives
between-chain agreement (R-hat), the settling time from a randomized start, and
principal components of the draws compared with the MAP-Gaussian variance
along them.

### 9k. Two chains, ~40 min each (A: continued; B: fresh from MAP + ξ)

766 draws per chain were used (B: first 50 dropped). Identity mass, ε = 0.103
(A) and 0.092 (B), 127–130 leapfrog steps, 0 divergences, 100% U-turns. E-BFMI
0.14 (A) and 0.21 (B).

Energy terms, first half → second half:

| chain | Δdata | ΔGMRF | Δjac |
|---|---|---|---|
| A | −110 → −118 | −11414 → −11398 | −5717 → −5791 (±420) |
| B | −127 → −117 | −11436 → −11426 | −4969 ± 820 → −5441 ± 285 |

The data and GMRF terms agree between the chains. **B's Jacobian term is still
converging toward A's.**

Rank-normalized split R-hat over the 2 chains:
- **Core summaries converged** (R-hat ≤ 1.007, ESS 113–278 from 1532 draws).
- **Not converged:** tau[outer] 1.114 (ESS 16, chain means 0.8 std apart),
  tage[outer] 1.084 (22), tau[mid] 1.078 (39), logmass[outer] 1.037,
  tage[mid] 1.032, dust2[outer] 1.029, logzsol[mid] 1.021.

Principal components of the draws, centred within each chain, in y:
- **Top-8 variances 480–710, against MAP-Gaussian variances of 4–5 along the
  same directions: ratios of 93–176.**
- They are dominated by **tau (0.65–0.80) and logzsol (0.14–0.25)**, spread over
  roughly 10–126 px, with lag-10 autocorrelations of 0.5–0.77.
- The variance spectrum is **flat** (no gap).
- **The two chains' top-5 PC subspaces are nearly orthogonal** (principal-angle
  cosines 0.16, 0.11, 0.06, 0.03, 0.02).
- The chain means differ by |d| = 36.6 in y units.

Reading:
- **There are many broad directions, and they differ between chains.** So there
  are not a few stable ones, and a sample-learned low-rank correction is not
  viable.
- **Working hypothesis: a funnel caused by the sigmoid.** The GMRF is defined in
  θ. In u, its stiffness between neighbours scales with J_i·J_j, where
  J = dθ/du = w·f(1 − f) and f is the fractional position in the range. For a
  prior-dominated parameter wandering toward a bound, J → 0, so its
  u-variance grows like 1/J²: about 8× at f = 0.1 and about 75× at f = 0.03.
  The scales therefore depend on position, which fits:
  - the low E-BFMI (the textbook funnel signature);
  - the drifting, differing Δjac term;
  - PCs that are not reproducible between chains;
  - the failure of every fixed linear metric (T, D, low-rank).
- **Test:** per-pixel var(u) against mean distance to the nearest bound, and
  whether var(u)·J² stays roughly constant.

### 9l. Review corrections, round 5 (agreed)

- **The PCA ratios are probably mostly a high-dimensional sampling artifact.**
  With p ≈ 24k and n = 766 strongly autocorrelated draws (n_eff perhaps
  50–150), the largest sample eigenvalue of an *isotropic* unit-variance
  distribution is already about (1 + √(p/n_eff))² ≈ 150–500. The observed
  480–710 is of that order. With a flat spectrum, two chains from the *same*
  Gaussian can give nearly orthogonal leading subspaces. Also, selecting
  directions and measuring their variance on the same draws biases the result.
  **Withdrawn:** "variance 100–175× the MAP Gaussian" and "no fixed correction
  can work". The tau/logzsol loading and the poor R-hat of mid/outer tau/tage
  still stand. The low-rank correction on top of T was never tested, so it is
  not evidence either way.
- **1/J² is a curvature factor, not a variance.** The prior Hessian in u is
  JQJ + diag[θ''⊙Qθ] + diag[2f(1 − f)] (the last term from the log-Jacobian).
  A uniform bounded scalar has a logistic distribution in logit coordinates,
  with finite variance. **Small J alone does not make a funnel.**
- **The var(u)·J² cell only checks the change-of-variables relation**
  Var(f) ≈ [f(1 − f)]²·Var(u). A positive result means "logit stretching is
  substantial here; investigate whether its variation causes the slow motion".
  A negative result means "this marginal statistic doesn't explain it".
- **More discriminating test:** within one outer region, check whether the
  conditional scales of local contrasts change with the regional mean's
  distance to the bounds, in each chain separately. Then measure curvature along
  fixed contrast directions at several draws, decomposed into GMRF JQJ, θ'',
  log-Jacobian and data.
- **A prior-preserving candidate: the probit transform**, θ = lo + w·Φ(v). For
  an isolated uniform parameter, v is exactly N(0, 1), and the log-Jacobian
  adds a constant unit curvature everywhere, whereas the logit's 2f(1 − f)
  vanishes near the bounds. The GMRF-in-θ stiffness still scales with
  φ(v_i)φ(v_j), so this is a candidate, not a cure. It needs float32-safe tails
  (erfc on both sides) and a rebuilt mass_chol and T.
- **Immediate check:** learn PCs on chain A, measure their variance on chain B
  (and the reverse), and compare with the MAP-Gaussian variance along the same
  fixed directions and along random directions.

### 9m. Cross-chain PC check and logit-stretching diagnostic

Variance on the *other* chain along PCs learned on one chain, divided by the
MAP-Gaussian variance along the same direction:

| directions | in-sample var | other-chain var | MAP-G var | other / MAP-G |
|---|---|---|---|---|
| top-6 PCs of A | 830–1030 | 46–70 | 4.4–5.0 | 9–15 |
| top-6 PCs of B | 820–1320 | 44–64 | 3.9–5.5 | 10–16 |
| 4 random unit directions | 4.5–5.0 | 4.0–4.9 | 1.5 | 2.7–3.2 |

Reading:
- **The in-sample PC variances are mostly selection and noise**: about 17×
  larger than the same directions measured on the other chain.
- **The excess breadth is partly real and reproducible.** Directions learned on
  one chain are 9–16× the MAP Gaussian on the other chain, against about 3×
  for random directions. That makes them 3–5× broader in variance (1.7–2.2× in
  std) than a typical direction, relative to T. The subspace is
  tau/logzsol-dominated, and its dimension is unknown (the spectrum is flat).
- **Random directions are about 3× broader in variance than the MAP Gaussian.**
  The typical set is systematically wider than the Laplace approximation. A
  global factor is absorbed by the step size; the relative 3–5× anisotropy
  is not.
- A fixed correction learned from samples is a candidate again, to be tested
  as a frozen correction on fresh draws.

Logit stretching (chain A): per-pixel var(u) by mean distance to the nearest
bound.
- **tau:** 0.76–0.81 for the 66 px within 0.05 of a bound, 0.27 at 0.05–0.10
  (772 px), 0.21 at 0.10–0.20 (3923 px).
- **logzsol:** all pixels 0.05–0.20 from the lower bound, var(u) 0.09–0.17.
- **tage:** 0.06; **dust2:** 0.012; **logmass:** 0.006–0.009.

Stretching near the bounds is modest and affects only ~70 tau pixels. Most of
the slow outer/mid pixels sit 0.1–0.2 from the lower bound. **This marginal
statistic doesn't explain the slow motion** (the negative-result reading).

Next, a cheap check: correlate the slow regional summaries (tau/tage outer and
mid) with the recorded energy terms (Δjac, ΔGMRF, Δdata).
- A strong link to Δjac: the slow variable is tied to the Jacobian energy, so
  the mixing is energy-limited (low E-BFMI) and a probit transform is the
  targeted test.
- A weak link: a geometric slow direction; try a metric correction (learned
  from samples, or T from typical-set curvature).

### 9n. Slow summaries against the energy terms

Spearman correlation with Δjac, chain A / chain B (about 76 points each,
autocorrelated, so |r| ≲ 0.3–0.4 is not distinguishable from zero):

| summary | A | B |
|---|---|---|
| tau[outer] | +0.64 | +0.68 |
| tau[mid] | +0.32 | +0.41 |
| logzsol[mid] | +0.36 | +0.22 |
| tage[outer] | +0.34 | +0.27 |
| tage[mid] | +0.14 | +0.11 |
| logmass[outer] | +0.06 | +0.01 |

Correlations with ΔGMRF and Δdata are small or inconsistent between chains.

Reading:
- **tau[outer]'s collective position drives the large Jacobian-energy swings,
  consistently in both chains.** The sign is the expected one: tau sits
  0.1–0.2 of its range from the lower bound, so moving it inward raises Σ log J.
- **Partly by construction:** Δjac = Σ log J is itself a function of where tau
  sits. So the correlation shows *which* variable carries the energy variance;
  on its own it doesn't prove that the energy limits the mixing.
- **Candidate mechanism: a high-dimensional mild funnel.** For prior-dominated
  parameters under a θ-space GMRF, the collective position within the range
  sets the u-scale of thousands of local contrast directions, since u-contrasts
  ≈ θ-contrasts / J. Each scale changes only mildly (J grows by about 1.8×
  from f = 0.10 to f = 0.20), but N ≈ 3500 outer pixels turn that into energy
  swings of order N·log(scale ratio), i.e. hundreds to thousands. A NUTS
  iteration moves the energy by only about √(d/2) ≈ 109, which fits the low
  E-BFMI and the slow collective motion.
- **Implication (if confirmed):** any nonlinear bounded transform with a θ-space
  GMRF has this coupling. The probit changes its form (log J = −v²/2) but may
  not remove it. Two structural options remove it:
  1. sample θ directly with **reflective boundaries**: the prior is unchanged,
     the GMRF is exactly Gaussian in the sampler coordinates, and there is no
     Jacobian;
  2. put the GMRF on the transformed coordinate (a prior change).
- **Next:** a conditional check, per draw within the outer region. Measure the
  spatial RMS of neighbour contrasts in θ and in u, against tau[outer]. The
  funnel coupling predicts that the u-contrast scale varies with tau[outer]
  while the θ-contrast scale stays roughly constant. The size of the variation
  over the explored range sets the energy consequences.

### 9o. Conditional contrast check, review round 6, and the next intervention

**Conditional contrast check** (chain A, outer region r ≥ 15, 4064 px). Per
draw, the RMS of tau's neighbour contrasts, in θ and in u, against tau[outer]:

| tau[outer] tercile | θ-contrast RMS | u-contrast RMS |
|---|---|---|
| 0 (1.075–1.219) | 0.2815 | 0.3468 |
| 1 (1.219–1.278) | 0.2822 | 0.3231 |
| 2 (1.278–1.492) | 0.2827 | 0.3024 |

Spearman against tau[outer]: θ-contrast +0.17, u-contrast **−0.94**. The
u-contrast scale from the top tercile to the bottom is 0.87.

Reading:
- **tau's collective position rescales the sampler's coordinates** in about
  8000 neighbour-contrast directions at once. The rescaling comes entirely from
  the bounded transform, since the θ-contrasts are constant.
- **The modulation is mild per direction (about 13%) but large in total.** It
  implies an energy change of about N·|log 0.87| ≈ 560 across the explored
  range, the same size as the observed Δjac swings (±420). A NUTS iteration moves
  the energy by only about √(d/2) ≈ 109, so traversing that range takes on the
  order of (560/109)² ≈ 25 iterations of random walk. That is the right order
  for tau[outer]'s slow mixing.
- **Status:** an association with quantitative magnitude consistency. No
  intervention has tested it yet.

**Revised views:**
- **Probit transform:** over this range of tau it would give a similar
  modulation (φ(v) changes by about 15–20%), so it does not address this
  mechanism. It is removed as a candidate fix for it.
- **Frozen linear correction:** it can't remove a position-dependent coupling,
  but it may still help the other slow directions (tage, logzsol).
- **The coupling is proportional to d log J/df = (1 − 2f)/(f(1 − f))**, and it is
  strong because tau sits about 10–15% of its range from the lower bound.
  Mid-range it would almost vanish. (Correction, review round 7: a
  log-uniform tau prior is **not** a predictable geometry remedy. It favours
  small physical tau and changes the posterior.)
- **Structural option that removes the coupling:** sample θ directly with
  reflective boundaries. The prior is preserved, and there is no Jacobian and no
  position-dependent scale. The cost: the bounds become oblique planes in the
  preconditioned coordinates.

**Review round 6 (agreed):**
- **Random projections measure average breadth.** Read the ~3× as "average
  projected variance is larger than the MAP Gaussian predicts", not uniform
  inflation. It may be concentrated in the tau/logzsol subspace.
- **(1 + √(p/n_eff))² (§9l) is an illustration,** not a calibrated noise level
  for correlated multivariate draws.
- **Energy correlations identify associations, not causes.** The binary rule
  "strong Δjac correlation → probit, weak → metric" (§9m) is dropped. A weak
  correlation wouldn't exclude an energy problem either.
- **Next step: an intervention, not another diagnostic.**

**Planned intervention: a frozen correction P on top of T.**
- **Directions:** the top 12 PCs learned on chain A.
- **Covariance:** their joint covariance measured on chain B (cross-validated),
  shrunk 30% toward the typical projected variance σ_typ² (the random-direction
  level).
- **Transform:** y = P w, with P = I + Vₖᵀ(√Λ/σ_typ − 1)Vₖ. This scales those
  directions down to the bulk level rather than whitening them to 1.
- **Comparison and criterion:** T+P against T, with the step size retuned;
  judged by ESS per second and R-hat of the slow regional summaries on new
  draws.
- **Cost:** 5 min per run is too short (the warmup alone takes ~3 min, leaving
  ~45 draws, and tau[outer] reached ESS 16 per 1532 draws). Minimum: two T+P
  runs of 25–30 min each, with the existing chain A/B draws reused as the T
  baseline (not matched starts) and `n_warm` of about 30.
- **If the gain is small:** reflective θ-space sampling.

**Open questions for review:**
1. Is the conditional-contrast magnitude argument (a mild modulation summed
   over thousands of directions, giving energy swings of order 500 against about
   109 per iteration) sound evidence for energy-limited mixing, or is it still
   mainly change-of-variables bookkeeping?
2. For reflective NUTS with about 48k oblique linear constraints in the
   preconditioned coordinates: what are the pitfalls (exactness of reflections
   within leapfrog, interaction with the U-turn criterion, float32)? Is there a
   better structural alternative that preserves the θ-space prior?
3. For the frozen-correction test, is reusing the existing chain A/B draws as
   the T baseline acceptable instead of matched new runs?

### 9p. Review round 7 (agreed) and the plan for two interventions

Refinements to the §9o energy argument:
- **The contrasts are not independent.** About 8000 neighbour differences span
  at most 4063 dimensions in a connected 4064-px region. The volume change
  depends on a covariance determinant, not on one RMS statistic.
- **√(d/2) ≈ 109 is the std of one kinetic-energy draw**, not the RMS energy
  change between NUTS iterations. The latter is measurable from the recorded
  energies: mean(ΔE²) = E-BFMI · Var(E).
- **The agreement with the Δjac swings is partly expected,** because both come
  from the same coordinate transform.
- Status: **a credible mechanism with compatible magnitudes; its practical
  importance still needs an intervention.**

Other points:
- **Frozen correction P:** it must use the full projected covariance, i.e.
  rotate the directions by the eigenvectors of C_shr, and start at
  w = P⁻¹y_current. (The planned cell already does both: Vₖ = Qᵀ·V_A, and the
  start is Pinv(y).) The 30% shrinkage is an experimental choice.
- **Reusing the chain A/B baseline** is fine for screening. A large,
  reproducible gain would still need a matched-start confirmation. A modest
  difference can't be attributed to P, because later, more equilibrated
  starting positions also help. Keep the old and new segments separate.
- **Reflective sampling:** prototype reflective **HMC** with a fixed or random
  trajectory length before reflective NUTS. It needs the earliest-collision
  drift with the metric-dependent reflection p' = p − 2(nᵀM⁻¹p / nᵀM⁻¹n)·n,
  repeated for further collisions; clipping or endpoint reflection is not
  equivalent. It also needs an affine physical-space preconditioner, since the
  sigmoid mapping can't be kept once its Jacobian is removed. Validate on known
  bounded targets first.
- **New, smaller structural test: collective physical-space slice moves**,
  interleaved with NUTS.
  - **The move:** θ' = θ + a·b for fixed smooth patterns b (e.g. a whole-field
    constant and an outer-region ramp, for tau, tage and logzsol).
  - **The slice update:** a 1-D slice update in a on the physical-space
    posterior (no sigmoid Jacobian), with a restricted to the interval the
    bounds allow. Afterwards, map back to NUTS coordinates and re-initialize
    the NUTS state.
  - **Properties:** it preserves the prior and keeps every parameter spatial.
    The composition of kernels is valid because each leaves the target
    invariant. It changes the energy freely, directly targeting the collective
    motion that is limited by energy.
  - **Cost:** about 6 forward evaluations per move.

Plan: screen T+P and T+slice against the chain A/B baseline (T only), judged
by ESS per second and R-hat of the slow regional summaries on new draws. If
either screens well, confirm with a matched-start comparison. Reflective NUTS
comes only after these.

### 9q. Screening results, and the discovery that the MAP was a local optimum

**Energy change per iteration (measured):** RMS ΔE is about 160 per NUTS
iteration (not √(d/2) ≈ 109), against an energy std of 355–427. Traversing
the ~560 energy lever takes about 12 iterations of random walk. tau[outer]'s
autocorrelation time is about 100 iterations, so the energy mechanism may
explain part of the slowness, but probably not all of it.

**Screening against the chain A/B baseline** (T only; 2 chains per kernel,
about 23 min each, `n_warm` = 30):
- **T+P** (rank-12 frozen correction, stretch factors 2.2–3.7): ESS/s gains on
  tage[outer] 3.2×, tau[mid] 2.7×, logmass[core] 2.4×, logmass/tage[mid]
  1.5–1.7×, dust2[outer] and logzsol[mid] 1.4×. No gain on tau[outer]
  (R-hat 1.19), as expected for a position-dependent coupling. Soft-direction
  amplitudes are 0.5–0.7× slower. The step sizes differed between the chains
  (0.089 / 0.132). The summary means stay within ±0.9 baseline std, so there is
  no bias. Promising, unconfirmed.
- **T+slice:** ESS/s fell 5–50× and R-hat rose to 1.2–1.7. Slice chain A
  stayed consistent with the baseline. **Slice chain B jumped in its last
  quarter**: energy +5000 (about 11σ), tage[outer] +76σ, tage[core] +43σ,
  logmass[core] +14σ, dust2[outer] −55σ. That is roughly 5–6 Gyr older, much
  less dust, and more mass: the other end of the age–dust–mass degeneracy.

**Decisive test: the MAP optimizer started from an old, dust-free point**
(tage + 5 Gyr, dust2 = 0.05):

| | physical lnP | tage | dust2 | logmass | tau | logzsol |
|---|---|---|---|---|---|---|
| "MAP" used so far | −46825.4 | 1.51 | 2.03 | 6.20 | 5.39 | −1.78 |
| old-start optimum | **−45072.6** | 2.56 | 0.18 | 6.28 | 0.20 | −0.97 |

(medians over pixels.)

**The optimum from the old start is better by about 1750 in lnP (about 3500 in
chi²).** The reference used for everything in §§2–9p (mass_chol, T, the
centering, all the chains) was a **local optimum**: young, dusty, metal-poor,
with long tau. The better solution is older, nearly dust-free, more
metal-rich, with short tau. That changes the physical interpretation.

Consequences:
- The NUTS-only chains were confined to the worse mode. Slice chain B,
  moving in physical space, escaped to the better region. In sigmoid
  coordinates that region costs a large Jacobian penalty (dust2 and tau near
  their lower bounds), which is why its energy looked *worse* even though its
  physical density is higher.
- **The MAP pipeline needs multiple starts.** A single start lands on whichever
  side of the degeneracy the initialization favours.
- **All the geometry work must be repeated at the better optimum.** The new mode
  has parameters near their bounds (dust2 → 0, tau → its lower range), so the
  bounded-transform issues may matter more there.
- The general lessons stand: the coarse T works; Lanczos rather than power
  iteration; identity vs diagonal mass is an experimental choice. The specific
  numbers do not carry over.

Next:
1. Check the new optimum: per-band chi², the fraction of each parameter at its
   bounds, whether the maps look physical.
2. Multi-start optimization (several starts across the age–dust plane) to find
   out whether more optima exist and which is best.
3. Rebuild mass_chol and T at the best optimum, then redo the Lanczos spectrum
   and a short pilot.

### 9r. Multi-start optimization: one dominant optimum

Four more starts across the age–dust plane, plus the old-start run. tage,
dust2 and tau were changed; logmass and logzsol started from the old MAP.

| start | lnP | tage | dust2 | tau | logzsol | logmass |
|---|---|---|---|---|---|---|
| young, dust-free | −45072.5 | 2.526 | 0.189 | 0.199 | −0.979 | 6.272 |
| old-start optimum | −45072.6 | 2.561 | 0.182 | 0.203 | −0.973 | 6.276 |
| mid age, some dust | −45072.7 | 2.556 | 0.180 | 0.204 | −0.966 | 6.275 |
| very old, dust-free, short tau | −45072.7 | 2.515 | 0.189 | 0.199 | −0.979 | 6.275 |
| old but dusty | −45073.0 | 2.519 | 0.194 | 0.198 | −0.988 | 6.274 |
| old MAP (single start used before) | −46825.4 | 1.506 | 2.031 | 5.388 | −1.776 | 6.199 |

(medians over pixels.)

- **All five new starts converge to the same optimum,** within 0.5 lnP (the
  optimizer's tolerance) and with matching medians. Even "old but dusty" and
  "young, dust-free" end there.
- **The old MAP's basin is a narrow trap,** 1750 lnP worse, reached from the
  pipeline's particular initialization. It is not a competing mode.
- **There is a single dominant mode.** Sample it only, and treat a cheap
  multi-start as the safeguard.
- **Next:** rebuild mass_chol and T at the best optimum, then redo the Lanczos
  spectrum (mass_chol only, and T A T) and a short NUTS pilot with two chains.

### 9s. Geometry at the true optimum

The reference was set to the best multi-start optimum (`theta_best.npy`).
mass_chol was rebuilt there (0 jittered blocks), and S rebuilt (980 HVPs, 49 s;
eigenvalues 0.0033 … 27.1, none negative). Files: `theta_best.npy`,
`mass_chol_best.npy`, `S_coarse_best.npy`.

**Fit quality, chi²/pix (mean chi):** castor_uv 0.07 (−0.03), castor_u 0.11
(−0.10), castor_g 0.11 (+0.04), f087 0.31 (+0.16), f106 0.87 (+0.22),
f129 1.22 (+0.56), f158 1.67 (+0.90), f184 0.96 (+0.67), f213 0.76 (−0.07),
f146 0.62 (−0.15).
- Much better than at the old MAP.
- f129–f184 are still systematically under-predicted.
- The CASTOR bands are suspiciously far below chi²/pix = 1 (noise model or
  overfitting).

**Position within the prior range (median), and fraction within 2% of a
bound:**

| parameter | median position | within 2% of lower bound | within 2% of upper bound |
|---|---|---|---|
| tage | 0.283 | 0% | 0% |
| dust2 | 0.047 | **24.4%** | 0% |
| tau | 0.010 | **75.3%** | 0% |
| logzsol | 0.461 | 0% | 0% |
| logmass | 0.325 | 0% | 0% |

**Lanczos spectra (120 steps):**

| | λ_min | λ_max | negative | note |
|---|---|---|---|---|
| mass_chol only | −0.0025, 0.0001, 0.007 | 29.3 | 1 | cond meaningless |
| with T | −0.0156, 0.0000, 0.0001 | 6.15 | 1 | |

Extreme directions with T:
- **−0.0156:** tau 0.62 / tage 0.36, core (34, 34), ≳22 px.
- **≈0:** tau 0.98 at scattered pixels such as (60, 42), (9, 52), (60, 58),
  (4, 9), (8, 1), ≳14 px.
- **Stiffest** (5.54, 6.15): tau 0.99–1.00, core and scattered pixels.

Reading:
- **Tau dominates both ends of the spectrum.** The near-zero directions sit on
  bound-pinned tau pixels. In logit coordinates their data, GMRF and
  log-Jacobian curvature (2f(1 − f)) all vanish, so the posterior has an
  exponential tail toward the bound.
- **The negative eigenvalue** comes from evaluating at the θ-space optimum: the
  u-space density includes the Jacobian and has no exact mode there for pinned
  pixels.
- **The coarse T still brings λ_max down from 29 to 6.**
- **The leading geometric issue at the true optimum is parameters piled at the
  bounds** under the sigmoid transform.
- **Next:** a two-chain NUTS pilot with T at the true optimum. Possibly revisit
  the probit transform, whose unit Jacobian curvature avoids the zero-curvature
  tails, or reflective θ-space sampling. Also check whether tau's lower bound
  is scientifically appropriate.

### 9t. Finite, Jacobian-adjusted reference (the mode in sampler coordinates)

**At the physical optimum:** tau is *exactly* on its lower bound in 6.2% of
pixels and within 2% of it in 75.3%. For dust2 the figures are 0.7% exactly at
zero and 24.4% within 2%.

**Optimization of log p_u = log p_θ + log|J| in the bare sigmoid coordinates**
(L-BFGS, 592 iterations, 33 s, starting from the physical optimum):
- **log p_u rose by 26,609** (physical change −2406, Jacobian change about
  +29,000).
- **Physical lnP: −45,072.5 → −47,478.9**, below even the old trap (−46,825).
- **The parameters moved to mid-range.** Position in range, 5/50/95%: tau
  0.497/0.502/0.507, dust2 0.32/0.39/0.42, tage 0.46/0.48/0.49, logzsol
  0.40/0.43/0.44. Compare the physical optimum's medians: tau 0.010, dust2
  0.047, tage 0.283, logzsol 0.461.

**Geometry at this reference** (mass_chol and T rebuilt; S eigenvalues 0.0025 …
11.1, none negative):
- With T: λ = 0.044 … 5.27, **no negative eigenvalues, cond ≥ 120**, with
  converged Ritz pairs (residuals ≤ 0.007).
- Extremes: the soft end is logmass in the core (sub-PSF), then tage/logzsol in
  the core and at (40, 49). The stiff end is logmass near the core. This is the
  same PSF-type structure as at the old trap.

Reading:
- **The per-pixel stellar-population parameters are only weakly constrained
  compared with the Jacobian.** The data's preference for tau at its bound,
  relative to mid-range, is only about 0.5 lnP per pixel (2406 in total), less
  than the log-Jacobian gain of a few nats per pixel. So the physical MAP's
  pile-up at the bounds is what the mode of a nearly flat, slightly tilted
  bounded posterior looks like. It does **not** mean the posterior mass sits at
  the bounds.
- **None of the three special points is necessarily typical:** the old trap, the
  physical optimum (bound-piled), and the u-space mode (mid-range,
  Jacobian-dominated). In about 24k weakly constrained dimensions, only
  sampling can locate the typical set.
- **The u-space reference is a clean place to build the preconditioner**: no
  negative curvature, and cond 120 with T. For prior-dominated pixels it also
  sits at the centre of the logistic distribution in u.
- **Next:** a four-chain pilot with T built here (identity mass). Chains start
  at the reference plus ξ (×2), at the physical optimum, and at the old trap.
  Track physical lnP, the Jacobian term and the regional summaries in physical
  units, to see whether chains from different regions converge to a common
  distribution.

### 9u. Four-chain pilot with T built at the finite reference

Identity mass, step size tuned per chain (0.100–0.113 after tuning), 20 min
each. Starts: the reference + ξ (×2), the physical optimum ("physbest"), and
the old trap.

Starting points:

| start | physical lnP | Jacobian term | tau[outer] |
|---|---|---|---|
| ref+ξ1 | −59818 | −57 | 5.07 |
| ref+ξ2 | −59801 | −68 | 5.19 |
| physbest | −45073 | −29015 | 0.20 |
| oldtrap | −46825 | −7773 | 5.38 |

Sampler behaviour: 127–208 leapfrog steps, accept 0.88–0.91 (above the 0.8
target), no divergences after tuning.

Where the chains went (last third of each):

| chain | physical lnP | Jacobian term | tau[outer] | dust2[core] |
|---|---|---|---|---|
| ref+ξ1 | −58433 | −13358 | ~1.3 | ~1.55 |
| ref+ξ2 | −58358 | −13505 | ~1.25 | ~1.57 |
| oldtrap | −58402 | −13487 | ~1.25 | ~1.5 |
| physbest | −56841 | −21293 | ~0.88 | ~1.18 |

Jacobian term, first third → last third: ref+ξ1 −7831 → −13358, ref+ξ2
−8374 → −13505, oldtrap −9505 → −13487, **physbest −17851 → −21293 (still
falling)**.

Reading:
- **Three chains from very different starts converge within ~100 iterations
  to the same region ("A")**: the two from the reference and the one from the
  old trap, which started at tau[outer] 5.4. Region A is where the earlier long
  chains sat (tau[outer] ~1.1–1.5, §9n). The old trap was only an *optimizer*
  trap, not a separate region for the sampler. **T built at the finite reference
  works from distant starts.**
- **The chain from the physical optimum sits elsewhere ("B")** and was still
  drifting after 123 sampling draws. Region B has higher physical lnP (by about
  1600) but a much lower Jacobian term (by about 8000), so its density in the
  sampler's coordinates is lower by about 6400. It has less dust and shorter
  tau, the same direction as the slice chain B's jump in §9q.
- **Two readings remain open:**
  - B is still in transit toward A. The start was extreme: exact-bound pixels
    interiorized at 10⁻⁴.
  - A and B are separate regions that NUTS doesn't cross in sigmoid coordinates.
    The gap would then be largely the Jacobian (B's pixels sit near the bounds),
    an artificial barrier created by the coordinates. The physical-space slice
    moves crossed A → B once.
- **Posterior mass** in A vs B is unresolved. Estimating it needs either
  chains that cross between the regions (validated physical-space moves, or a
  probit/reflective θ-space sampler), or a longer physbest run that shows B
  draining into A.

### 9v. Two NUTS-stable regions: A (young, dusty) and B (old, nearly dust-free)

Second-half means per chain (92 draws each):

| summary | ref+ξ1 | ref+ξ2 | physbest (B) | oldtrap |
|---|---|---|---|---|
| tage[core] | 2.11 | 2.17 | **7.69** | 2.12 |
| tage[outer] | 1.41 | 1.52 | **7.87** | 1.45 |
| dust2[core] | 1.57 | 1.54 | 1.19 | 1.55 |
| dust2[outer] | 1.97 | 1.92 | **0.33** | 1.94 |
| tau[core] | 0.45 | 0.44 | 1.60 | 0.44 |
| tau[outer] | 1.32 | 1.23 | 0.87 | 1.26 |
| logzsol[mid] | −1.79 | −1.79 | −1.71 | −1.78 |
| logmass[core] | 8.32 | 8.33 | 8.56 | 8.32 |

R-hat over all four chains is 1.6–2.6, driven by B.

**Within region A** (3 chains, ~100 draws each): core summaries have R-hat
1.06–1.09 (ESS 24–44), but tau/tage/dust2[outer] and logzsol[mid] have R-hat
1.37–1.77 (ESS 4–7). The outskirts mix slowly even within A.

**Data fit at each chain's last position:**

| chain | total chi² |
|---|---|
| A chains | 11,693 / 11,819 / 11,752 |
| **B (physbest)** | **9,069** |

B is much better in castor_uv/u/g, f087, f106 and f129, slightly worse in f184,
and better in f213. **The data prefer B by about 2700 in chi² (about 1350 in
lnP)**, which accounts for most of B's ~1600 physical-lnP advantage.

**physbest continuation** (30 min, 540 iterations, fixed ε): **stable in B.**
Physical lnP −56.7k to −57.1k, Jacobian term −20.9k to −21.9k, tau[outer]
0.85–0.89, dust2[core] 1.14–1.27. No drift toward A.

Reading:
- **Two regions, each stable under NUTS in sigmoid coordinates,** at the two
  ends of the age–dust degeneracy across the whole galaxy:
  - A: about 2 Gyr, dusty, metal-poor.
  - B: about 8 Gyr, nearly dust-free outskirts, about 0.24 dex more mass in the
    core.
- **B fits the data better**, but its density in sampler coordinates is about
  6400 lower, because of its near-bound pixels (the Jacobian).
- **No chain crossed in either direction** with plain NUTS. Only the
  physical-space slice moves crossed, A → B, once.
- **Relative posterior mass is unresolved and scientifically decisive:** the maps
  differ completely (2 vs 8 Gyr; dust2 1.9 vs 0.3 in the outskirts). The physical
  MAP (tage ~2.6, dust2 ~0.18) lies in neither typical set.
- **Next: a mode-jump importance check** in y-coordinates from the stored draws.
  A translation by Δ = mean_B − mean_A preserves volume, so
  P(B)/P(A) = E_A[π(y + Δ)·1_B / π(y)], and the reverse from B draws. Both
  estimates are biased low when the regions' shapes differ. Consistent signs in
  the two directions indicate which region dominates. The same translation,
  used as a symmetric MH proposal (±Δ), is also a cheap candidate move for the
  pipeline to cross between regions ("darting" MCMC).

### 9w. Estimating the A/B mass ratio: two attempts, both inconclusive

**1. Translation importance check (y-coordinates).** Δy = mean_B − mean_A,
volume-preserving, using the last ~150 iterations of each chain.
- The shifted A draws land exactly on B's summaries: tage[outer] 7.84 vs 7.85,
  dust2[outer] 0.34 vs 0.35.
- **A → B:** per-draw log ratio median −6179 (range −8473 … −4847). The
  physical part is **+1751** and the Jacobian part about −7900. The log
  P(B)/P(A) estimate is −4851.
- **B → A:** per-draw median −36,659. The physical part is **−43,355**. The
  log P(A)/P(B) estimate is −31,445.
- **Both directions negative**: the regions' shapes don't match, so this only
  gives very loose bounds (roughly −4.9k ≲ log P(B)/P(A) ≲ +31k).
- **The split is informative, though.** Moving A's draws toward B *raises* the
  physical density, and only the sigmoid Jacobian lowers it. B's fluctuations
  are physically incompatible with A.

**2. Physical density profile along the straight θ-line from A draws toward
B** (θ + a·Δθ, Δθ = mean_B − mean_A):
- **The line leaves the prior bounds almost immediately.** For a = −0.1 and
  a ≥ 0.1–0.4, at least one of the 23,805 coordinates falls outside its
  bounds (pixels near a bound, moved by the full regional shift). Only a = 0
  and at most a ≤ 0.3 stayed inside.
- The density values printed were NaN because of a snippet bug: they were
  referenced to the a = −0.1 point, which was out of bounds. In any case, a
  straight collective θ-move between the regions is infeasible.
- Slice chain B crossed A → B gradually: many small single-parameter slice
  moves, interleaved with NUTS adjusting the other parameters. It did not take
  one straight jump.

**Problem statement for review.** Two regions exist, each stable under NUTS in
sigmoid coordinates:
- **A:** ~2 Gyr, dusty.
- **B:** ~8 Gyr, nearly dust-free outskirts; it fits the data better (Δchi²
  ≈ 2700) but has many near-bound pixels.

Plain NUTS never crossed between them. The relative posterior mass decides the
science and is still unknown. Candidate approaches:
1. **A sampler in physical coordinates:** reflective HMC at the bounds, which
   removes the Jacobian barrier, or the probit transform (Gaussian rather than
   exponential tails). Run long chains from both regions and measure transition
   frequencies and time fractions.
2. **Validated physical-space collective slice moves** (single-parameter
   patterns, interleaved with NUTS), which crossed once. Run long chains from
   both regions and count transitions.
3. **Region-wise evidence:** thermodynamic integration or stepping-stone from
   the prior (or a reference distribution) to the posterior, restricted to each
   region. This is sampler-independent but costly (many temperatures in ~24k
   dimensions).
4. **Bridge or importance sampling with a shape-matched map**, for example a
   per-coordinate quantile map θ' = F_B⁻¹(F_A(θ)), which stays within bounds
   and has a tractable Jacobian, or a learned transport map. Probably
   high-variance in 24k dimensions.
5. **Tempering** (parallel or simulated) across the regions. It is expensive
   at this dimension.

### 9x. Review round 9, corrected path diagnostic, slice validation

**Review corrections (agreed):**
- **§9w's "straight θ-path infeasible" is withdrawn.** The test translated an
  A draw by the mean difference, which keeps A's fluctuations and can leave the
  bounds. The segment between two *valid* states, (1 − a)·θ_A + a·θ_B, always
  stays in the box.
- **The translation estimates are failed overlap diagnostics, not bounds.** The
  identity yields Z(B ∩ (A + Δ))/Z(A), and finite samples miss the rare large
  weights.
- **The Jacobian is correct bookkeeping for the change of coordinates**, not an
  artificial penalty. Reflective HMC may change how chains move between the
  regions, but not their relative mass.

**Slice-move algorithm validation** (2-D bounded, correlated, near-bound
target; 4 fixed directions, including ones with negative components; 38k
iterations; exact moments from a grid):
- mean θ₀ 0.1893 ± 0.0010 vs 0.1901 exact; θ₁ 0.7734 ± 0.0009 vs 0.7719.
- variances 0.01672 vs 0.01691 and 0.01948 vs 0.01965.

**The slice algorithm is sound.** Slice chain B's crossing was not an
algorithmic bug.

**Density along straight segments, relative to a = 0** (a = 0, 0.1, …, 1; A
end at 0, B end at 1):
- **Between actual A and B draws** (4 pairs):
  - **physical:** +400–650 at a = 0.1, a shallow dip (≥ −500) around
    a = 0.2–0.4, a peak of +2500–2800 at a = 0.9, and +1260–1630 at the B end;
  - **sampler (with Jacobian):** +2000–2900 through the middle, then
    −6500 to −7600 at the B end.
- **Between the region means:**
  - **physical:** a smooth valley down to **−6630 at a = 0.5**, then +911 at
    the B mean;
  - **sampler:** decreasing to −4550 mid-way and −6520 at B.

Reading:
- **The draw-to-draw profiles mainly show the GMRF roughness artifact** (the
  review's warning). Averaging two independent rough fields roughly halves the
  roughness energy, a gain of ~5700 at a = 0.5 against the ~11.5k GMRF term.
  That masks the underlying valley.
- **The mean-to-mean path has no roughness artifact.** It shows a genuine
  physical valley of **~6600** between A and B along the straight path through
  regional-mean space. Intermediate solutions (~4–5 Gyr, intermediate dust)
  fit worse. Along this path the degeneracy is bimodal, not a continuous ridge.
  Curved paths, and volume effects in the other dimensions, could make the
  free-energy barrier smaller.
- **Implication for umbrella sampling with MBAR:** if the free-energy barrier
  along s = tage[outer] is in the thousands, overlapping harmonic windows would
  need roughly ΔF/4 windows (κ ≳ F'²/4 to hold each window in place, with
  spacing ≈ 4/F'), i.e. hundreds to thousands. That is infeasible.
- **Plan: umbrella integration (thermodynamic integration of the mean
  restraint force)** along s. Use stiff harmonic restraints at ~9 centres
  c_k from s_A ≈ 1.45 to s_B ≈ 7.85 Gyr. Estimate F'(⟨s⟩_k) ≈ κ(c_k − ⟨s⟩_k)
  and integrate: ΔF = ∫F' ds. Windows need no overlap, only local equilibrium.
  Choose κ so that κ·|∇_y s|² ≈ 2 (comparable to λ_max with T).
  - **Two passes** (dragged from the A side and from the B side): disagreement
    in F'_k at the same window reveals barriers hidden in other variables.
  - **Then** log P(B)/P(A) ≈ −(F_B − F_A) + log(σ_B/σ_A), where σ is the
    within-region spread of s.

### 9y. Review round 10 (agreed): restrained-sampling plan revised

- **The mean-to-mean valley (~6600) is a density valley along one
  interpolation, not a free-energy barrier.** F(s) = −log p_s(s) integrates
  over all the other configurations, and dust, mass, metallicity and spatial
  structure can adjust along other paths. Withdrawn: "MBAR would need hundreds
  to thousands of windows" and "the odds will be thousands either way".
- **Exact meaning of the mean force:** for the restrained free energy
  G_κ(c) = −log ∫ π·exp[−κ(s − c)²/2], exactly G_κ'(c) = κ(c − ⟨s⟩_c).
  Integrate it over the **centres c**, not over the observed ⟨s⟩, which is
  only the approximate umbrella-integration route.
- **Endpoint treatment, explicit:** if each endpoint restraint isolates its
  region, log P(B)/P(A) ≈ −[G_κ(c_B) − G_κ(c_A)] + log h_A − log h_B, with
  h_R = E_{π|R}[exp(−κ(s − c_R)²/2)] estimated from unrestrained regional
  samples. This replaces the Gaussian-width correction.
- **Sampling needs per window:** "no overlap needed" means equilibration within
  each window, enough grid resolution, and control of the restraint
  approximation. The proposed warmup left only ~9 iterations at the final
  centre.
- **Feasibility test first:** a single central restraint (s ≈ 4.5–4.7 Gyr),
  centre held fixed, started independently from A and from B, plus one run
  with a softer κ.
  - **Checks:** that s is localized; that dust, tau, mass and lnP agree between
    the two starts; that the mean force stabilizes as sampling continues;
    sensitivity to κ.
  - **If the two starts sit on distinct branches at the same age,** a 1-D
    calculation won't equilibrate, so add dust as a second coordinate.
  - **If it succeeds:** run the 9-centre grid, refine it where F' changes
    quickly, and only then convert to regional odds.
- The slice result is phrased as "passed a known-target validation", not proof
  that the full-model integration is bug-free.

## Implementation backlog (after the investigation is finished)

1. **Coarse-grid correction** as a library option next to `mass_chol` in
   `build_log_posterior_fn` and `run_jax_nuts`, stored and validated in
   `warmup_result`. Options for building S: exact HVPs at the MAP; coloured
   probing, validated against the directly built S including its smallest
   eigenvalues; or GN curvature averaged over several warmup positions.
2. **Randomized initialization (test before making it a default):** start at
   `y = y_MAP + ξ` with `ξ ~ N(0, I)` in the T-whitened coordinates, instead of at
   the maximally smooth MAP. T only approximately whitens (standard deviations
   range from 0.44 to 4.72 at the MAP), so compare against the MAP start on the
   initial data/GMRF/Jacobian energies and the settling time first.
3. **Identity vs adapted diagonal inverse mass:** keep this an experimental
   option, not a default. §9g showed the worse MAP spectrum with D did not
   translate into worse sampling efficiency.
4. **`assess_inverse_mass_matrix`:** Lanczos instead of power iteration, with
   residual and convergence information; show parameter/pixel breakdowns for
   both ends of the spectrum. Trajectory estimates must use the actual step size
   and metric and be labelled as heuristics, not a deterministic d^(−¼) rule.
5. **Optional, experimental:** a sample-learned, regularized low-rank correction
   on top of T. Adopt it only if frozen-correction runs show better ESS per
   second.
6. **Experimental: probit bijection for doubly bounded parameters** (deprioritized in §9o for
   the old-mode coupling; reconsidered in §9s for bound-piled parameters at the true optimum)
   (θ = lo + w·Φ(v)), as a prior-preserving alternative to the sigmoid. It
   needs erfc-based tails for float32 and matching GN/bijection diagonal terms
   in the IMM estimators.
7. **Candidate structural fix (pending the §9o intervention): reflective
   θ-space sampling** for bounded parameters. It preserves the prior and has no
   Jacobian. It needs a reflective leapfrog step against oblique constraints in
   the preconditioned coordinates.
8. **Candidate (pending the §9p screening): collective physical-space slice
   moves** interleaved with NUTS, as an option in `run_jax_nuts`.
9. **Multi-start MAP** in `run_jax_optimize` (or a wrapper): several
   initializations across the age–dust degeneracy, keeping the best. A single
   start found a local optimum 1750 lnP below a better one (§9q).
10. **Implementation checks:** transform/inverse consistency, unchanged physical
   target, correct gradients, resume behaviour.

Scope constraint (user): everything must work with **all** stellar-population
parameters spatial (tau, tage, logzsol, dust2). Fixing or sharing parameters is
a separate scientific choice, not the sampler fix.

Timing note: S at 69×69 took 980 HVPs in about 1–2 min (about 0.1 s per HVP).
The 1.3 s per HVP figure in earlier drafts was a mis-estimate that included
JIT compile time. At 87×87 with 9 parameters per pixel the HVP cost is larger
(perhaps 2–4×) and S has about 2900 dofs, so expect roughly 10–20 min. Measure
it in the 87×87 pilot.

Validation target: four or more dispersed chains; rank-normalized split R-hat;
bulk and tail ESS; Monte Carlo errors on the scientific quantities. A fair
MAP-start vs randomized-start comparison needs fresh chains under identical
settings (a later experiment).

## 10. Archived condensed notes (2026-10-02)

The condensed summary file was trimmed on 2026-10-02. Its previous content,
including the overnight run, the restrained-sampling feasibility test, the
population-method screens and the gradient audit, is kept here verbatim
(headings demoted one level).

Status as of 2026-10-01. The full chronological record, with every
intermediate number and the review exchanges, is in
`nuts_geometry_investigation_full.md`. All runs use the GPU server in float32.

### Bottom line (2026-10-01): planned changes and expected effect on posteriors

The investigation is finished as far as pipeline decisions go. From here on,
tests are run only if they change a general pipeline decision; answers
specific to this galaxy (such as the A/B weight) are out of scope.

**Changes** (numbers refer to the backlog below; implemented 2026-10-01 except
where the status table says otherwise, not yet run):

| # | Change | What it fixes | Evidence |
|---|---|---|---|
| 1 | Coarse-grid correction T next to `mass_chol` | Trajectories that never U-turned: smooth, extended directions in the faint outskirts that the per-pixel blocks miss | Condition number 3.8×10³ → about 120; the pilot U-turned 100% of the time, with no divergences |
| 2 | Build the preconditioner at the Jacobian-adjusted mode, not the physical MAP | At the MAP many parameters sit on their bounds, which spoils the geometry there | At this mode: condition number 120, no negative eigenvalues |
| 3 | Multi-start, staged MAP | Starting in a trap: the original MAP was a local optimum 1,750 lnP below the best | All 5 starts reached the same best optimum |
| 4 | Identity vs diagonal inverse mass as an option | The diagonal mass worsened the spectrum, yet gave better median ESS in one test | Undecided; A/B it once implemented |
| 5 | `assess_inverse_mass_matrix`: Lanczos with residuals, both ends of the spectrum, step size and trajectory length from the actual metric | Power iteration underestimated the condition number by about 80× | Lanczos vs power iteration on this fit |
| 8 | Multimodality detection: chains from dispersed starts and from each distinct optimum, per-chain summaries, a warning when they disagree | Chains silently settling in different regions | Regions A and B (§3) |
| 9 | SSP basis column split | Half of the basis matmul work is wasted | About 1.35× faster (exact, §6) |
| 6 | Experimental, off by default: slice moves, randomized init, probit, reflective HMC, restrained integration | Not needed for the main path | Varies; restrained integration passed its feasibility test (§4) |
| 7 | Checks: transform round-trip, physical target unchanged, gradients, resume | Bugs | n/a |

**Expected effect on the posteriors:** clearly better within a region; only
partly better globally.

What improves:
- **The chains start in the right basin.** Previously the whole fit could sit
  in a local optimum that was 1,750 lnP worse, and nothing flagged it.
- **NUTS stops running out of tree depth.** The saturation was geometric, and
  T fixes it at almost no cost.
- **Each sample costs about 1.35× less.**
- **The diagnostics report the geometry honestly.**

What these changes don't fix:
1. **Distinct posterior regions.** Plain NUTS doesn't cross between region A
   (young, dusty) and region B (old, dust-free outskirts). The pipeline will
   notice that chains disagree and warn, but it won't weight the regions, so
   the posterior reflects where the chains started. Weighting stays a manual
   step (restrained integration). Population methods don't fit the budget on
   this GPU (§5, §6).
2. **Slow mixing of the outskirt parameters.** tau and tage in the faint
   outskirts are mostly set by the prior. They mixed slowly even with T:
   R-hat 1.03–1.11 in the earlier two-chain run, and region A's outskirts were
   still slow in the later pilot. This has not been re-measured with the full
   new setup at a long run length. The budget of about 800k gradients per 10 h
   is about 6,000–8,000 NUTS iterations at 100×100. That's fine for the
   well-constrained parameters, but the outskirt summaries may stay borderline.
3. **Model mismatch.** F129–F184 are still under-predicted at the best fit.
   That's a model or data question, not a sampler one.

**How to verify after implementation:**
- Fit a mock galaxy generated from the model itself, so there's no mismatch,
  with the full pipeline and 4 dispersed chains.
- Check recovery of the true parameters, R-hat and bulk/tail ESS for the
  outskirt summaries, and whether the multimodality warning fires.
- This separates sampler problems from model problems, which this galaxy
  can't do. If the outskirts still mix too slowly, the next candidates are
  slice moves or randomized initialization, tested on that mock.

### Overnight run results (2026-10-01/02, new pipeline, 69×69)

T1 regression passed first: S reproduced to 8×10⁻⁷, cond ≥ 120, 15.9 ms per
gradient (was 21.9), no saturation. The step-size heuristic was widened to
(1.4–3.4)·d^(−1/4)/√λ_max after the adapted ε (0.118) exceeded it.

Stages: single-start MAP, multi-start MAP (5 starts), Jacobian reference,
`mass_chol` + T, then 4 production chains with slice moves (200 + 1000), 2
control chains without (150 + 600), and a mock (truth = a region-A production
draw, real noise) with 2 slice chains (150 + 600).

| finding | numbers | pipeline consequence |
|---|---|---|
| Multi-start beats the single start | best −45,073 (3 of 5 starts) vs single start −46,837; 3 distinct optima | Keep multi-start |
| Geometry is solved, in both regions | all 8 chains: 0% saturation, ~127 steps, accept 0.80–0.87, 0 divergences; ε 0.12–0.15; the preconditioner built in A also works in B | Keep T + Jacobian reference; nothing more needed for geometry |
| Slice moves: about 2× ESS/h | Region B (both chains stationary, last 600 draws): median ratio 2.1 (range 1.0–4.2; tage 1.2–1.4), cost +7%. Region A (matched draws 0–372, before ctrl_ref1 crossed): median 2.7 (tage 3.0–3.4, tau 0.7–0.9), cost +18%. Slowest summary per chain: 39 vs 18 ESS/h (B), 39 vs 19 (A). The first estimate (10×) was invalid: the plain chain crossed regions | Slice moves on by default |
| Slice moves do not cross regions | mean \|a\| ≈ 0.02 prior scales per update (largest on ring3, the outskirts); no slice chain left its region in 4 × 1200 iterations | Crossing needs something else |
| Two regions again, as in §3 | A (ref1, ref2, from optimum 1): tage[mid] 1.45, dust2[mid] 2.0; B (from the best MAP): tage 7.85, dust2 0.34, logmass +0.35 dex; physical lnP B − A ≈ +1500 at the typical sets, Jacobian term −8000 | — |
| Crossings are one-way so far | A → B: twice (ctrl_ref1 here, plain NUTS; one notebook slice chain earlier). B → A: never, in ~3,500 B iterations over 4 chains. Every chain from the best MAP went to B (3 of 3) | Suggestive of B carrying more weight; not a measurement |
| Region A on its own is nearly converged | 3 chains × 1000: R-hat 1.005–1.022, ESS 98–166, except tau[mid/outer] (R-hat 1.047/1.084, ESS 79–82; tau[outer] still drifting 1.39 → 1.50) | The A maps are a region-A posterior; tau outskirts provisional |
| Cheap region weights fail | Fitted maps A → B in u (shift; shift + per-coordinate scale): per-draw log-ratio spreads 800–3600; ln(Z_B/Z_A) bracket [−4076, 5928] even with scaling; EXP and BAR disagree by thousands | No automatic weighting. Report regions separately |
| Mock: chains still relaxing from the reference | Truth tage/tau[outer] 1.31/1.38; the chains came down from 1.84/1.99 to 1.65/1.64 and were still moving. Per-pixel z = (mean − truth)/sd: coherent offsets (tage +0.5…+1.4, tau +0.7…+0.8, logzsol +0.7…+0.8, dust2 −0.7…−0.9) with scatter ≤ 1; logmass calibrated (0 ± 1) | Under-coverage is from unfinished relaxation, not narrow posteriors. Mock still unvalidated |
| The Jacobian reference sits at the prior centre in the outskirts | ref tage/dust2/tau[outer] 4.27/1.54/5.09 (real) vs 4.29/1.54/5.08 (mock): the u-space centre of the bounds, far from the posterior there | Fine for preconditioning; a slow place to start chains |

The "slices moved 100%" statistic is uninformative (a slice update always
moves); mean |a| per pattern is the useful one. `compare_chains` grouped the
crossing chain with a B chain, because the crossing inflated its own sd. It
now also checks each chain for drift: the spread of the means of up to 6
consecutive windows, in median within-window sds, so the one window that
contains a crossing doesn't inflate the scale (a first-vs-last-third version
missed ctrl_ref1 at 3.6 sd). On synthetic traces: a crossing gives about 70 sd,
a stationary AR(0.97) chain about 3. ctrl_ref1 crossed between draws ~400 and
~450, after tage[outer] had drifted from 1.25 to 1.85.

### Setup

- **Model:** a 69×69 model grid, 10 filters (CASTOR uv/u/g and Roman F087,
  F106, F129, F146, F158, F184, F213), and 5 spatial parameters per pixel
  (logmass, tage, tau, logzsol, dust2) with a delayed-tau SFH. No free shared
  parameters, so ndim = 23,805.
- **Priors:** TopHat priors through a sigmoid bijection. A θ-space GMRF with
  dimensionless λ: logmass, logzsol and dust2 100, tage 95, tau 46.
- **Sampler:** BlackJAX NUTS. Sampling coordinates are `mass_chol` (a per-pixel
  5×5 Gauss-Newton block transform) plus centering on a reference point.
- **Constraints:** float32 only. Every stellar-population parameter must be able
  to stay spatial (fixing or sharing parameters is a separate scientific choice,
  not a sampler fix). logsfr_ratios stay bounded when used.

### Main findings

#### 1. Why NUTS never U-turned, and the fix

- **The ill-conditioning was already present at the MAP.**
  `assess_inverse_mass_matrix` reported cond ≈ 58 ("depth ~4") because its
  λ_min comes from unconverged power iteration. Lanczos with full
  reorthogonalization gives cond ≳ 4850.
  - **Soft end:** smooth GMRF modes in faint regions. The per-pixel blocks
    over-count the GMRF diagonal, giving λ ≈ 1/(4·lam).
  - **Both ends:** PSF/rebin coupling. Smooth patterns are stiffer, and sub-PSF
    core patterns softer, than the per-pixel blocks assume. A directional
    curvature decomposition confirmed this.
- **Fix: a coarse-grid Galerkin correction on top of `mass_chol`.**
  - The transform is `T = I + V(S^{-1/2} − I)Vᵀ`.
  - V is piecewise constant over 5×5 patches per z-slot, normalized by the
    actual pixel count (~980 dofs).
  - S = VᵀAV, from exact HVPs (~1 min; ~0.1 s per HVP).
  - The result: cond went from ~4850 to ~120. Trajectories U-turn, with 0
    divergences, at ~127–208 leapfrog steps and ~22 ms per gradient.
- **Trajectory-length expectations** should use the measured step size and the
  actual metric. π√cond assumes a step at the stability limit, which in these
  runs was far from the case (e.g. ε = 0.075–0.11 against 1/√λ_max ≈ 0.44).
  Spectral timescales are heuristics, not predictions of tree depth.

#### 2. The original MAP was a local optimum

**How it was found.** A NUTS chain with interleaved physical-space slice moves
jumped from the usual region to an "old, dust-free" one (energy +5000 in
sampler coordinates, tage +5–6 Gyr, dust2[outer] much lower). An optimizer
started from an old, dust-free point (tage + 5 Gyr, dust2 = 0.05) then found a
better optimum.

**Multi-start check.** All starts reach the same optimum (medians over pixels):

| start | physical lnP | tage | dust2 | tau | logzsol | logmass |
|---|---|---|---|---|---|---|
| young, dust-free | −45,072.5 | 2.53 | 0.19 | 0.20 | −0.98 | 6.27 |
| old, dust-free (+5 Gyr) | −45,072.6 | 2.56 | 0.18 | 0.20 | −0.97 | 6.28 |
| mid age, some dust | −45,072.7 | 2.56 | 0.18 | 0.20 | −0.97 | 6.28 |
| very old, dust-free, short tau | −45,072.7 | 2.52 | 0.19 | 0.20 | −0.98 | 6.28 |
| old but dusty | −45,073.0 | 2.52 | 0.19 | 0.20 | −0.99 | 6.27 |
| **old single-start MAP** | **−46,825.4** | 1.51 | 2.03 | 5.39 | −1.78 | 6.20 |

- **This is the best physical-density optimum found, and it is reproducible.**
  The old MAP was reached from the pipeline's initialization. *Hypothesis, not
  established:* a logmass initialization inconsistent with the initial stellar
  populations sent the optimizer down the age–dust degeneracy. The optimizer
  history (L-BFGS-B accepted iterates are normally non-increasing in the
  objective, but this depends on the implementation and the centred
  multi-stage termination) and the initial state's lnP would test it.
- **Its posterior mass relative to other regions is a separate question** (see
  §3). In ~24k dimensions, peak density does not determine mass.

**Fit at the best optimum** (chi²/pix, mean chi): castor_uv 0.07 (−0.03),
castor_u 0.11 (−0.10), castor_g 0.11 (+0.04), f087 0.31 (+0.16), f106 0.87
(+0.22), f129 1.22 (+0.56), f158 1.67 (+0.90), f184 0.96 (+0.67), f213 0.76
(−0.07), f146 0.62 (−0.15).
- At the old MAP, castor_uv, f087 and f129 had chi²/pix 2.4–4.0.
- f129–f184 are still systematically under-predicted.
- Low CASTOR chi² does not distinguish over-fitting from inflated
  uncertainties or masks.

**Bounds at the best optimum:** tau is within 2% of its lower bound in 75.3% of
pixels (*exactly* on it in 6.2%; median position 0.010 of the range). dust2 is
within 2% of zero in 24.4% (exactly 0 in 0.7%). tage, logzsol and logmass are
not near bounds.

**Finite, Jacobian-adjusted reference.** A physical optimum on a bound has no
finite logit coordinate. The code maps exact endpoints to 10⁻⁴ of the range, a
numerical choice, not a transformed-density mode. With T built there, the
spectrum had one negative eigenvalue (−0.016, core tau/tage) and near-zero ones
(scattered bound-pinned tau pixels). So the reference was moved:
- **Method:** maximize log p_u = log p_θ + log|J| in bare sigmoid coordinates
  (L-BFGS, 592 iterations, 33 s, starting from the best optimum).
- **Result:** log p_u +26,609 (physical −2406, Jacobian ≈ +29,000). Physical
  lnP −45,073 → **−47,479**. Positions in range (5/50/95%): tau
  0.497/0.502/0.507, dust2 0.32/0.39/0.42, tage 0.46/0.48/0.49, logzsol
  0.40/0.43/0.44.
- **Reading (narrow):** boundary pile-up at the physical MAP does not
  establish boundary-concentrated posterior mass. The move of a
  coordinate-dependent mode says nothing directly about the marginals. The
  −2406 physical-density change involves all parameters and the prior terms,
  not just the data's preference for tau.
- **Geometry here:** `mass_chol` and T rebuilt (S eigenvalues 0.0025 … 11.1,
  none negative). With T: λ = 0.044 … 5.27, no negative eigenvalues,
  cond ≥ 120, converged Ritz pairs (residuals ≤ 0.007). Extremes: logmass in the
  core (soft, sub-PSF), tage/logzsol in the core, and stiff logmass near the
  core.
- **This is the best demonstrated reference for these experiments** (it has
  good measured geometry), not a universal prescription. It is not necessarily
  typical of the posterior; none of the three special points is.

#### 3. The posterior has two regions that plain NUTS doesn't connect

**Four-chain pilot.** T built at the finite reference, identity mass, step size
tuned per chain (60 iterations of dual averaging, target 0.8; ε ≈ 0.10–0.11
after tuning), max tree depth 10, 20 min per chain.

| start | physical lnP | Jacobian term | tau[outer] |
|---|---|---|---|
| ref + ξ1 | −59,818 | −57 | 5.07 |
| ref + ξ2 | −59,801 | −68 | 5.19 |
| physical optimum ("physbest") | −45,073 | −29,015 | 0.20 |
| old trap | −46,825 | −7,773 | 5.38 |

Sampler behaviour: 127–208 leapfrog steps, acceptance 0.88–0.91, no divergences
after tuning.

Second-half means (92 draws per chain):

| summary | ref+ξ1 | ref+ξ2 | old trap | **physbest** |
|---|---|---|---|---|
| tage[core] | 2.11 | 2.17 | 2.12 | **7.69** |
| tage[outer] | 1.41 | 1.52 | 1.45 | **7.87** |
| dust2[core] | 1.57 | 1.54 | 1.55 | 1.19 |
| dust2[outer] | 1.97 | 1.92 | 1.94 | **0.33** |
| tau[core] | 0.45 | 0.44 | 0.44 | 1.60 |
| tau[outer] | 1.32 | 1.23 | 1.26 | 0.87 |
| logzsol[mid] | −1.79 | −1.79 | −1.78 | −1.71 |
| logmass[core] | 8.32 | 8.33 | 8.32 | 8.56 |

Energy terms, first third → last third:

| chain | physical lnP | Jacobian term |
|---|---|---|
| ref+ξ1 | −58,522 → −58,433 | −7,831 → −13,358 |
| ref+ξ2 | −58,486 → −58,358 | −8,374 → −13,505 |
| old trap | −58,482 → −58,402 | −9,505 → −13,487 |
| physbest | −56,710 → −56,841 | −17,851 → −21,293 |

- **Region A** (three chains from very different starts, within ~100
  iterations): ~2 Gyr, dusty, metal-poor. It coincides with where all the
  earlier long chains sat.
  - Within A, core summaries mix better than the outskirts (R-hat 1.06–1.09,
    ESS 24–44), but this short pilot has not established convergence.
  - The outskirts don't: tau/tage/dust2[outer] and logzsol[mid] have R-hat
    1.37–1.77, ESS 4–7, from ~100 draws per chain.
- **Region B** (the physbest chain): ~8 Gyr, nearly dust-free outskirts, core
  logmass +0.24 dex. The chain started at the physical optimum (tage ~2.6) and
  drifted there.
- **B is stable.** A 30-minute continuation (540 iterations, fixed ε) kept
  physical lnP at −56.7k … −57.1k, the Jacobian term at −20.9k … −21.9k,
  tau[outer] at 0.85–0.89 and dust2[core] at 1.14–1.27. No drift toward A.
- **Data fit at each chain's last position (total chi², per band):**

  | chain | total | castor_uv | castor_u | castor_g | f087 | f106 | f129 | f158 | f184 | f213 | f146 |
  |---|---|---|---|---|---|---|---|---|---|---|---|
  | ref+ξ1 (A) | 11,693 | 663 | 328 | 148 | 751 | 456 | 992 | 465 | 165 | 4350 | 3376 |
  | ref+ξ2 (A) | 11,819 | 710 | 344 | 156 | 736 | 486 | 930 | 457 | 161 | 4423 | 3416 |
  | old trap (A) | 11,752 | 671 | 299 | 153 | 748 | 480 | 949 | 464 | 161 | 4438 | 3391 |
  | **physbest (B)** | **9,069** | 142 | 73 | 79 | 155 | 309 | 361 | 458 | 265 | 3850 | 3378 |

  **B fits better by Δchi² ≈ 2700**, mostly in the CASTOR bands, f087, f106
  and f129. Much of B's ~1600 physical-lnP advantage is the fit.
- **Sampler-coordinate density:** B is ~6400 *lower* (the Jacobian; many
  near-bound pixels). The Jacobian is correct bookkeeping for the change of
  coordinates, not a penalty to be removed.
- **Crossings:** plain NUTS never crossed, in either direction. The only crossing
  seen was A → B, by a slice-augmented chain, once.

**Slice-move validation.** The 1-D slice update in physical space (randomized
stepping-out, interval clipped to the bounds, shrinkage) was tested on a 2-D
bounded, correlated, near-bound target, with 4 fixed directions (including
negative components) and 38k iterations:
- mean θ₀ 0.1893 ± 0.0010 vs 0.1901 exact; θ₁ 0.7734 ± 0.0009 vs 0.7719.
- variances 0.01672 vs 0.01691 and 0.01948 vs 0.01965.

It passed a known-target validation. That isn't proof that the full-model
integration (the θ ↔ y conversions) is bug-free. The round trip
y → θ → y has Euclidean norm error 6×10⁻⁴ over all 23,805 coordinates in
whitened y units (float32), i.e. ~4×10⁻⁶ RMS per coordinate. Its effect on the
physical parameters and log density was not measured separately.

**Mass-ratio attempts so far (inconclusive):**
1. **Translation importance check** in y (Δy = mean_B − mean_A, last ~150
   iterations of each chain). Shifted A draws land on B's summaries
   (tage[outer] 7.84 vs 7.85, dust2[outer] 0.34 vs 0.35).
   - **A → B:** per-draw log ratio median −6179 (physical part **+1751**,
     Jacobian part ≈ −7900).
   - **B → A:** median −36,659 (physical part **−43,355**).
   - **Both directions negative:** failed overlap diagnostics, not bounds. The
     identity only gives Z(B ∩ (A + Δ))/Z(A), and finite samples miss the rare
     large weights.
2. **Density along straight segments between valid states,** relative to a = 0
   (a = 0, 0.1, …, 1):

   | segment | physical lnP profile | sampler-density profile |
   |---|---|---|
   | A draw → B draw (4 pairs) | +400–650 at 0.1; shallow dip ≥ −500 at 0.2–0.4; +2500–2800 at 0.9; +1260–1630 at 1 | +2000–2900 through the middle; −6500 to −7600 at 1 |
   | mean_A → mean_B | 0, −2035, −4185, −5733, −6558, **−6632**, −5965, −4592, −2701, −679, +911 | 0, −648, −2059, −3291, −4137, −4546, −4542, −4218, −3889, −4217, −6521 |

   - **The draw-to-draw profiles are dominated by roughness averaging.**
     Averaging two independent rough GMRF fields halves the roughness penalty,
     a gain of ~5700 at a = 0.5.
   - **The mean-to-mean line shows a density valley of ~6600** along that
     interpolation. It is not a measured free-energy barrier: dust, mass,
     metallicity and spatial structure can adjust along other paths.

**The central open question is the relative posterior mass of A and B.** The maps
differ completely between the two (2 vs 8 Gyr; dust2[outer] 1.9 vs 0.3).

#### 4. Restrained sampling along s = tage[outer] (stopped after the feasibility test)

**Scope decision (2026-10-01):** the A/B weight for this particular galaxy is
out of scope. Tests continue only where they change a general pipeline
decision. The full restrained grid was therefore **not run**. What carries
over to the pipeline is the method and its feasibility result: restrained
integration is a working, but manual, way to weight regions once they are
detected. It needs a collective variable that separates them, which has to be
chosen per object.

**Method.**
- **Collective variable:** s(y) = mean tage over the outer region (r ≥ 15 px
  from the core), in physical units. It is differentiable through T and the
  sigmoid. s_A ≈ 1.45, s_B ≈ 7.85 Gyr.
- **Restrained target:** π_c(y) ∝ π(y)·exp[−κ(s(y) − c)²/2], i.e.
  `logdens(y) − κ(s − c)²/2`, keeping the original Jacobian and priors. Every
  spatial parameter stays free.
- **Exact mean force:** for G_κ(c) = −log ∫ π·exp[−κ(s − c)²/2],
  G_κ'(c) = κ(c − ⟨s⟩_c). Integrate over the **centres c**, not the observed
  ⟨s⟩, which is only the approximate umbrella-integration route. **No
  stiff-restraint approximation is needed in this formulation.** The remaining
  errors come from sampling, numerical integration, endpoint isolation and the
  estimation of h_A and h_B. Different fixed κ give different mean-force curves
  but should give consistent *corrected* regional odds, which makes a useful
  check.
- **Regional odds with explicit endpoints:**
  log P(B)/P(A) ≈ −[G_κ(c_B) − G_κ(c_A)] + log h_A − log h_B, with
  h_R = E_{π|R}[exp(−κ(s − c_R)²/2)] from unrestrained regional samples.
  This requires each endpoint restraint to isolate its region.
- **Regions as explicit sets in physical-summary space,** not chain labels:
  A = {tage[outer] < 3 Gyr}, B = {tage[outer] > 6 Gyr}, to be refined with
  dust2[outer] if needed once the s-profile is known.
- **Uncertainty:** at a fixed centre, MCSE(Ĝ'_κ) = κ·MCSE(s̄), with MCSE(s̄)
  from autocorrelation-aware batch means or a spectral estimate, not bulk ESS.
  Propagate it through the quadrature, then check grid refinement and agreement
  between passes separately. **Acceptance criterion for a window:** extending
  it no longer changes its force estimate by more than its MCSE.
- **The endpoint correction may be the bottleneck.** With restraint width
  δ = 1/√κ much smaller than the regional spread σ_R (~0.07 Gyr), only a
  fraction ~δ/σ_R of the unrestrained draws contribute much to h_R. So inspect
  the weights and their effective number, computed in log space for float32.
  If too few contribute: use a softer common κ, or release each endpoint
  restraint in stages within its defined region. Don't fall back silently on a
  Gaussian-width approximation.
- **Why not overlapping windows with MBAR (yet):** feasibility depends on the
  actual F(s) profile, which isn't known. The ~6600 path valley does not imply
  a free-energy barrier that large. Mean-force integration avoids the overlap
  requirement but needs equilibration within each window, enough grid
  resolution, and control of the restraint approximation.

**Implementation details.**
- κ = 2/|∇_y s|², evaluated at an A state, so that the restraint adds a
  stiffness of ~2 in sampler coordinates, comparable to λ_max with T. This
  controls only the local sampler stiffness; it doesn't guarantee confinement
  elsewhere.
- **Per run:** the centre is dragged linearly from the starting s to c over 40
  iterations, held for 20 iterations while the step size adapts (dual
  averaging, target 0.8), then 150 draws at the fixed centre. The NUTS state is
  re-initialized whenever c changes.
- **Recorded:** s, the regional summaries, physical lnP every 10 draws, and
  leapfrog counts and divergences.

**Feasibility test:** one central window at
c = (s_A + s_B)/2 ≈ 4.65 Gyr:
- run A_k: started from an A state, κ;
- run B_k: started from the B state, κ;
- run A_k4: started from an A state, κ/4.

Checks:
- **Localization:** ⟨s⟩ close to c, small sd(s).
- **Agreement between A_k and B_k** on dust2, tau, logmass and physical lnP at
  the same restrained age, as distributions and traces, not just final means.
  If they disagree, first tell continued relaxation apart from persistent
  branches. Persistent branches would make a second restrained coordinate (dust)
  a plausible remedy, not an automatic requirement.
- **Stability:** mean force in the first half vs the second half, against its
  batch-means MCSE.
- **Softer κ:** whether the window stays localized. The exact mean force is a
  different quantity for each κ, so the values aren't directly comparable.

If the test succeeds, the plan is a 9-centre grid in two passes (dragged from
A and from B), refined where F' changes quickly. Then a sensitivity test in κ,
the endpoint correction, and uncertainties including grid error and
autocorrelation.

**Feasibility result** (2026-10-01; runs A_k and B_k; A_k4 skipped):
- **Setup:** s_A = 1.438 ± 0.080, s_B = 7.838 ± 0.027 Gyr; κ = 3.49×10³
  (restraint width δ = 0.0169 Gyr); centre c = 4.638 Gyr. Each run: 150 draws at
  the fixed centre, ε 0.113–0.118, 255 leapfrog steps, 0 divergences, ~5.8 s
  per draw.
- **Localization:** ⟨s⟩ = 4.722 in both runs (sd 0.015–0.017), offset 4.9
  restraint widths: localized.
- **Mean force, G_κ'(c) ± batch-means MCSE:** A_k −291.8 ± 4.8 (halves
  −295.9 / −287.6); B_k −291.1 ± 8.7 (halves −298.8 / −283.4). The two
  starts agree, and it is stable within ~1–1.5σ between halves.
- **Conditional distribution at c, second halves (A-start vs B-start):**

  | summary | A-start | B-start | diff/err |
  |---|---|---|---|
  | tage[core] | 4.672 | 4.697 | −0.7 |
  | dust2[core] | 1.251 | 1.242 | +1.2 |
  | dust2[mid] | 0.909 | 0.897 | +1.5 |
  | dust2[outer] | 0.635 | 0.626 | +1.3 |
  | tau[core] | 0.842 | 0.870 | −1.3 |
  | tau[outer] | 0.610 | 0.605 | +1.2 |
  | logzsol[mid] | −1.755 | −1.727 | −1.5 |
  | logmass[core] | 8.473 | 8.468 | +2.5 (Δ = 0.005 dex) |
  | physical lnP | −56,748 ± 114 | −56,734 ± 98 | |

  Trends between halves are small. **The two starts reach the same
  conditional distribution, so a single coordinate s is adequate at this
  window;** no hidden branch in dust or tau.
- **Endpoint correction is feasible at this κ:** h_A has an effective 23.8 of
  90 draws carrying weight, log h_A ≈ −1.73; h_B has 42.2 of 60, log h_B ≈
  −0.69. So log h_A − log h_B ≈ −1.0, negligible next to the ΔG scale.
- **Reading:**
  - **The mean force at mid-age is strongly negative** (G decreases toward B).
    For A to be a basin, G' must change sign somewhere between s_A and c,
    i.e. there is a barrier on the A side of the midpoint.
  - **The physical density at the window (−56.7k) matches region B's
    (−56.8k) and exceeds A's (−58.4k).** Once the other parameters relax,
    mid-age states fit as well as B. The ~6600 "valley" along the straight
    mean-to-mean line was an artifact of that interpolation.
  - **The magnitude of log P(B)/P(A) is not established** from one window.
    The full grid is needed: at least 8 more centres in one pass, ~20 min each
    at the current settings, ~2.5–3 h. Optionally a "release" test: drop the
    restraint from the window's final states and see which region unrestrained
    chains fall into.

**Alternatives kept in reserve:**
- Replica exchange between adjacent windows.
- Validated physical-space collective slice moves, including fixed, coupled
  age–dust–mass directions, run from both regions while recording occupancy.
  Occupancy estimates mass; transition counts don't.
- Reflective θ-space HMC: a structural pipeline project, prototyped as
  fixed-length HMC first. Its crossing benefit is untested.
- General tempering.
- Separate per-region evidence calculations. These need a common
  normalization: region-restricted priors require their prior-mass ratio.

**Open questions for review:**
1. Is s = tage[outer] an adequate restraint coordinate, or should dust (or a
   combined age–dust–mass direction) be restrained from the start?
2. Is the restraint stiffness and the window length (150 draws, slow outskirt
   mixing) adequate for mean-force estimation, and how should its uncertainty
   be quantified?
3. Is the endpoint correction via h_A and h_B practical when the regional s
   spreads (~0.07 Gyr) are much wider than the restraint width?

#### 5. Population-method screens (SMC / parallel tempering feasibility)

**GPU throughput of a fixed-length HMC move** (20 leapfrog steps, ε = 0.1,
vmapped over particles):

| batch B | s per move | ms per particle-gradient | accept |
|---|---|---|---|
| 1 | 0.42 | 20.9 | 1.00 |
| 4 | 1.48 | 18.6 | 1.00 |
| 8 | 3.08 | 19.2 | 0.86 |
| 16 | out of memory (7.6 GB allocation) | — | — |

**One particle already saturates the GPU.** Batching gives no throughput
gain, so any population method (SMC particles, PT replicas) costs about
N × the single-chain gradient cost. Rematerialization could fit larger
batches in memory, but wouldn't make them faster. **The total budget is
therefore set by the number of gradient evaluations:**
- at 69×69, ~19 ms per gradient;
- at 100×100, roughly ~45 ms;
- so a 10-hour run is ~800k gradients, i.e. ~4000 NUTS iterations of ~200
  leapfrog steps in total, across all chains, particles or replicas.

**Reference quality** (spread of log π − log q):

| reference | q-draw sd per component | sd within A draws | sd within B draws | mean(B) − mean(A) |
|---|---|---|---|---|
| single N(y_ref, I) | 54 | 8478 | 11,093 | +171,581 |
| N(μ_A, I) + N(μ_B, I) | 130 / 248 | 7419 | 9613 | +86,768 |
| N(μ, 0.5I) mixture | 129 / 228 | 15,035 | 19,481 | +179,966 |
| diagonal A/B fit (shrunk) | 1262 / 6737 | 252 | 218 | +2032 |

(An earlier version pooled the A and B draws, mixing the between-region gap
into the "spread"; this per-region version supersedes it.)

Reading:
- **Unit Gaussians in y are good locally** (their own draws vary by only
  ~50–250 in log π), but they don't cover the regions' posterior draws (spreads
  of thousands).
- **The diagonal fits cover the draws** (spreads ~250) but their own samples are
  implausible (they ignore correlations).
- **No simple Gaussian reference works in both directions.** A usable reference
  would need its own preconditioner per region (T_A, T_B). Caveat: the A
  chains' Jacobian term was still drifting, so the "posterior draws" may not be
  stationary.

**Conclusion:**
- **On this GPU, general population methods are unlikely to fit ~10 h at
  100×100.** With no batching gain, N particles cost N chains. A useful SMC
  (tens of particles × hundreds of tempering steps × rejuvenation moves) needs
  far more than ~800k gradients.
- **The biggest lever for every method is the cost per gradient.** Profiling and
  optimizing the forward-model gradient is a general priority.
- **Pragmatic pipeline:** baseline chains → detect multiple regions → targeted
  weighting only when needed. The restrained integration along a coordinate
  validated by two-sided agreement passed its feasibility test. SMC stays an
  option if the gradient cost drops substantially.

#### 6. Gradient cost audit (GTX 1080 Ti, 69×69, 10 bands)

The sampler gradient takes 21.9 ms. Cumulative value-and-gradient timings:

| stage | v+g (ms) |
|---|---|
| spectral model (`SSPStars` ssp basis + delayed tau, nebular lines/continuum, Calzetti, DL07) | 18.7 |
| + filter projection | 19.5 |
| + PSF + rebin | 21.1 |
| + likelihood + priors | 22.0 |
| + bijection, `mass_chol`, coarse T | 21.9 (no measurable cost) |

- **The backward pass costs about 2.2× the forward pass.** Temporary memory is
  about 0.4 GB per gradient.
- **The SSP basis matmuls dominate.** The basis is (13 Z × 107 ages = 1391) ×
  1936 wavelengths. One (4761 × 1391) @ (1391 × 1936) product takes 3.0 ms
  forward, about 8 TFLOP/s, close to the card's peak, so it is compute-bound
  and already efficient. The code does two such products (young and old), and
  each needs an equal-sized product in the backward pass, so about 11–12 ms of
  the 18.7 ms.
- **The SFH integration** on the 3002-point time grid takes 2.5 ms (v+g).
- **The rest** (about 4–5 ms) is nebular, dust, dust emission and the elementwise
  work.
- **Nebular components** (θ → photometry v+g, by removing each component in
  turn):
  - **Lines, 166 of them:** 1.4 ms (7%). A shorter line list (only lines
    strong in the bands) would save about 1 ms at most.
  - **Nebular continuum:** 2.25 ms (11%), plus 140 MB of temporary memory. The
    cost is the two extra full (pixel × wavelength) channels, not the
    12-component SVD. Since nebc_young/old get the same attenuation as
    stellar_young/old, adding them into the stellar channels before dust would
    be exact and recover most of it (optional backlog item).
  - **Neither is a major lever.**
- **The wavelength grid is already binned to R = 500,** with 1936 points. About
  460 of them lie at 100 µm – 1 cm rest.
- **Achievable speed-up:** about 1.35× from the exact young/old column split
  (backlog 9). Up to about 2× with an approximate low-rank basis plus far-IR
  trimming. This is below the 3× threshold set beforehand, so population
  methods stay out, and the compute limit (about 800k gradients per 10 h at
  100×100) stands.

### What was tested and didn't work (or was withdrawn)

- **Global GMRF whitening** (`whiten_gmrf`, all 5 parameters): cond worsened to
  ~1.2×10⁵. It over-stretches data-dominated core modes, and the bounded
  transform breaks its isotropy.
- **A low-rank Lanczos correction alone:** the soft spectrum is dense
  (hundreds of directions); rank 45 only halved cond.
- **A sparse block + GMRF-coupling metric:** it fixed the soft end but made the
  stiff end 4.5× worse (missing PSF coupling); cond ~1180.
- **The partial-GMRF α sweep:** no gain.
- **A dense metric:** it doesn't fit in GPU memory, even at 69×69.
- **Diagonal mass adaptation (`window_adaptation`):** it worsened the MAP
  spectrum (cond 117 → 1773) yet gave a higher median ESS in one short test.
  Undecided; keep identity vs diagonal as an option.
- **PCA of the draws as a guide to a correction:** mostly a high-dimensional
  sampling artifact. A reproducible tau/logzsol subspace was 3–5× broader than
  typical directions.
- **A frozen rank-12 PCA correction P:** 1.4–3× ESS/s gains on some slow
  summaries, none on tau[outer]. Screened at the old reference only;
  unconfirmed.
- **Marginal logit-stretching diagnostic:** modest, and not explanatory.
- **The conditional contrast check** (u-contrast scale tracking tau[outer]):
  an association only. The "energy-limited mixing" argument was never tested
  by intervention.
- **The probit transform:** not implemented. Deprioritized for the old-mode
  coupling; possibly relevant to bound-seeking parameters.
- **Translation-based mode-jump importance estimates of P(B)/P(A):** failed
  overlap diagnostics (both directions strongly negative). Not bounds.
- **A straight translated θ-path from A draws:** it leaves the bounds. The
  correct test uses segments between valid states.
- **Withdrawn claims:**
  - "cond ~42–58 means the geometry is fine";
  - "the bound pile-up means the mass is at the bounds";
  - "a single dominant mode, sample it only";
  - "the barrier is an artifact of the coordinates" (the Jacobian is correct
    bookkeeping; reflection may change the dynamics, not the mass);
  - "MBAR would need thousands of windows" (inferred from a density valley,
    not a free-energy barrier).

### Pipeline lessons and implementation backlog

**Lessons:**
1. **Find the right basin deliberately:** an integrated-SED global fit
   (5 parameters), a logmass initialization consistent with those stellar
   populations, staged optimization (logmass first), and a cheap multi-start
   check (3–5 starts).
2. **Build the preconditioner and centre at the Jacobian-adjusted (u-space)
   optimum,** not at the physical MAP, when parameters sit on bounds.
3. **Validate sampling** with ≥4 dispersed chains (including starts from every
   known region), rank-normalized split R-hat, bulk/tail ESS and occupancy.
4. **Test on mock data** generated from known parameters, to separate sampler
   issues from model mismatch.

**Implementation status (2026-10-01).** Implemented in the library;
syntax-checked only, not yet run (see "Tests to run next").

| # | Item | Status | Where |
|---|---|---|---|
| 1 | Coarse-grid correction T | done | `estimate_coarse_correction`; `coarse_correction=` in `build_log_posterior_fn`, `run_jax_nuts`, `assess_inverse_mass_matrix`; stored and validated in `warmup_result`; identity IMM by default |
| 2 | Jacobian-adjusted reference | done | `run_jax_optimize(jacobian=True)`; results now carry `physical_log_posterior` |
| 3 | Multi-start / staged MAP | done | `make_map_starts`, `run_multistart_optimize` (logmass first, then all; distinct optima grouped); `run_jax_optimize(freeze=...)` |
| 4 | Identity vs diagonal IMM | already there | identity by default with `mass_chol`/T; `adapt_imm_with_mass_chol=True` gives the diagonal |
| 5 | `assess_inverse_mass_matrix` | done | Lanczos with full reorthogonalization and residuals, both ends with parameter/pixel breakdowns, heuristic step size and trajectory (or from `step_size=`), counts below 0.01–0.3 and above 10 |
| 6 | Experimental | partly | `run_jax_nuts(init_jitter=...)` (randomized start); `run_jax_nuts(slice_moves=True)` with `make_slice_patterns` (collective physical-space slice moves, on device, see T5). Not implemented: probit, reflective HMC, restrained integration |
| 7 | Checks | partly | unit tests for the coarse basis (orthonormality, exact inverse, unit coarse curvature) and for the SSP split; the integration checks are in "Tests to run next" |
| 8 | Multimodality detection | done | `diagnostics.compare_chains` (regional summaries, physical lnP, log-Jacobian, groups of chains, split R-hat); `run_jax_nuts(init_theta=...)` starts chains at other optima with the same reference and transforms |
| 9 | Gradient cost | split done | `SSPStars(basis="ssp")` multiplies young and old ages separately (exact). Nebular-continuum merge **not done**: reading the code, it saves only one exp pass and one matvec per nebular channel (likely ≤ 1 ms), and it would cost separate per-channel output. Measure before doing it |

The saved notebook files work with the library: for this model (all free
parameters spatial, in declaration order) the library's coarse basis has the
notebook's ordering, so `coarse_correction=dict(S=np.load("S_coarse_ref.npy"),
patch=5)` with `mass_chol_ref.npy` and `model.theta = theta_ref` reproduces the
notebook transform.

### Tests to run next

Each test names the pipeline decision it informs (standing rule: no
object-specific tests).

**T1. Regression on the current object (new kernel; about 15 minutes).**
Decides whether the library code is correct before anything relies on it.
- `python -m pytest tests/test_ssp.py tests/test_coarse_correction.py` on the
  server.
- The gradient profile row 6 should drop from about 21.9 ms to about 16 ms with
  identical values. Compare `jax_predict` at `theta_ref` before and after: run
  the old commit or compare against saved predictions; expect agreement to
  float32 rounding.
- `estimate_coarse_correction` at `theta_ref` with `mass_chol_ref.npy` should
  reproduce `S_coarse_ref.npy` to float32 noise. `assess_inverse_mass_matrix`
  with it should give cond ≈ 120 (λ ≈ 0.044 … 5.3), no negative values, small
  residuals.
- A short `run_jax_nuts` with `coarse_correction` (100 warmup + 100 samples)
  should show U-turns well below the depth limit, as in the notebook pilot.

**T2. Full pipeline on a mock galaxy (main validation; a few hours,
unattended).** Decides whether the pipeline gives correct posteriors when the
model is right, separating sampler problems from model mismatch.
- Truth: the reference fit of this object (or a smoothed version), so the mock
  has realistic structure, faint outskirts and bound-seeking parameters.
- Mock images from `model.predict(theta_true, obs_list, sm)` plus Gaussian
  noise with the real uncertainties and masks.
- Pipeline: multi-start MAP, then the Jacobian reference, `mass_chol`, T,
  assess, 4 chains (reference with and without jitter, plus each distinct
  optimum or a dispersed start), then `compare_chains`.
- Check: fraction of the truth inside the central 68/95% intervals per
  parameter and region (coverage), R-hat and bulk/tail ESS for the outskirt
  summaries, tree-depth saturation, whether the multimodality warning fires,
  and ESS per hour.

**T3. Option A/B tests on the mock (each one run pair, a few hours).**
Decides the defaults.
- Identity vs diagonal IMM (`adapt_imm_with_mass_chol`).
- `init_jitter` 0 vs 1.
- `patch` 5 vs 3 (and 7 at 100×100 for the S build cost).
- Metric: ESS per gradient for the slowest summaries (outskirt tau/tage)
  and the lnP/Jacobian traces.

**T5. Slice moves (`slice_moves=True`) on the mock and on this object.**
Decides whether collective slice moves become part of the pipeline.
- *Evidence so far:* one A → B crossing, once, by the notebook version. That
  move was downhill in physical density (towards the better fit). In that
  screen the slice-augmented chains had 5–50× lower ESS/s and higher R-hat,
  partly from the per-evaluation Python round trips the library version
  removes. No B → A crossing was ever seen.
- *On this object* (the only known two-region case): two chains from A and
  two from B, slice moves on, same budget as the NUTS-only chains. Do chains
  cross, in both directions, and do A/B occupancies agree across seeds
  (`compare_chains`)? Is the fraction of moved updates and the mean |a| per
  pattern non-negligible?
- *On the mock:* ESS per hour for the slowest summaries with slice moves off
  vs on (`slice_every` 1 and 5). It must not make a unimodal fit much worse.

**T4. A second, different real source at the production size (100×100).**
Decides whether the pipeline generalizes and fits the 10 h budget.
- Ideally brighter or star-forming, unlike this object.
- Measure: S build time, cond with T, saturation, number of distinct optima,
  ms per gradient, and ESS for 10 h.

### To explore (research items, ordered by expected value for the pipeline)

1. **Collective slice moves along smooth directions (global moves within
   budget).** *Now implemented as an experimental option; T5 tests it.*
   - *Motivation:* the only cross-region move we observed was a physical-space
     slice move; it found the better optimum. Slice updates along a direction
     chosen independently of the current state are exact. NUTS then relaxes
     everything else.
   - *Candidate directions:* the coarse basis vectors V (a whole patch of one
     parameter at once) or region-mean shifts of tage/dust2/tau.
   - *Cost:* a few density evaluations per move, so cheap next to population
     methods.
   - *Test:* on the mock, and on this object from region A: do chains reach B,
     and are A/B occupancies stable across seeds? The slice kernel is already
     validated on a toy problem.
2. **Moves between known optima (darting / wormhole MC).** These propose
   jumps between optimizer-found modes.
   - *Caveat:* in 24k dimensions, independent jumps have essentially zero
     acceptance unless the map between modes is accurate to O(1) in log
     density, and the translation test failed for that reason. Worth it only
     as low-dimensional jumps (on a collective variable, with NUTS relaxing
     the rest), which is item 1 again.
3. **Region weights as a reported quantity.**
   - *Restrained integration:* passed its feasibility test, but it needs a
     collective variable chosen per object, so it can't be a default.
   - *General alternative:* report each region separately with its occupancy
     and fit quality, and flag it. Revisit tempered SMC only if the gradient
     cost drops 3× or more.
4. **Cheaper gradients.**
   - Low-rank SSP basis compression (validate in σ units of the photometry).
   - Far-IR grid trimming where no band or dust model needs it.
   - Nebular-continuum merge (measure first).
   - Coloured probing for S, about 16 colours × slots HVPs instead of one per
     coarse unknown, so the S build stays minutes at 100×100.
5. **Geometry refinements.**
   - S rebuilt from warmup positions: negative curvature in core tage/tau
     appears away from the reference.
   - Multi-level T (patches of two sizes) or a bilinear basis.
   - Probit or reflective treatment of bound-seeking parameters (tau): only if
     T2 shows the outskirts still mixing too slowly.
6. **Model side, separate from the sampler.** The F129–F184 under-prediction
   at the best fit is worth checking with a non-parametric SFH or with
   error floors. Not a sampler question.

### Saved files (server)

| file | contents |
|---|---|
| `theta_map.npy` | old-trap MAP |
| `theta_best.npy` | best physical optimum |
| `theta_ref.npy` | Jacobian-adjusted reference |
| `mass_chol_ref.npy`, `S_coarse_ref.npy` | preconditioner at the reference |
| `pilot4_*.npz`, `pilot4_physbest_cont.npz` | four-chain pilot and B continuation (summaries, energies, positions every 5 draws) |
| `chain_A/B.npz`, `screen_*.npz` | older runs at the trap reference |
| `restrained_*.npz` | feasibility test (in progress) |
