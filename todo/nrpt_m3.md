# M3 mathematics and implementation contract

17 December 2026 · Proposed design for arm C of the
[three-way experiment](12_17_plan.md#required-end-to-end-comparison-on-the-mock-galaxy).
Use the same [readiness policy](nrpt_readiness.md) as arm B. This document specifies a
change to the physical NRPT metric in development. The target, public API and stored
physical maps stay fixed. The independent numerical review and experiments are still to come.

## 1. Coordinates and scope

Use the convention of [scalable_metric](../spased/dev/scalable_metric.py).
For the current unsheared physical NRPT path, $\theta=c+Az$. The metric covariance in
physical coordinates is $AA^T$. Changing $A$ changes how proposals move. Each retained
physical state still has all $d$ parameters, the original bounds and the same GMRF prior.
Keep the existing SMC, shear, M2 and B0 paths untouched in this experiment.

Write $D$ for the current $p\times d$ extractor of shared values followed by grid means.
Let $F$ append $q$ nonconstant spatial rows and $E=[D^T,F^T]^T$ have $k=p+q$ rows.
Use the [structure](../spased/dev/scalable_metric.py#L178) indices, including the component
index of vector fields. For a grid length $n$ define

$$
\phi_{j,n}(i)=
\sqrt{(2-\mathbf 1_{j=0})/n}\cos\!\left(\pi j(i+1/2)/n\right),
\quad 0\le i,j<n.
$$

**Use six DCT-II modes per spatial component.** Keep nonnegative indices $(j,l)=(k_y,k_x)$
with $j+l\le2$, $j<n_y$ and $l<n_x$. Keep the original $D$ first, including each map's
$(0,0)$ mode as its arithmetic mean. The orthonormal constant coefficient would multiply
that mean by $\sqrt{n_y n_x}$. Preserve M1's units and count the mean once.

Each row of $F$ is $\phi_{j,n_y}(y)\phi_{l,n_x}(x)$ on one component and zero elsewhere.
Append rows by component in the order of $D$ and then lexicographically by $(j,l)$.
The five detail rows in storage order are $(0,1),(0,2),(1,0),(1,1),(2,0)$.
Omit unavailable frequencies on small grids. Check $FD^T=0$, $FF^T=I$.
If no new row exists, use ordinary M1. Use separable projections or indexed row products.
The existing collective-direction helper ([smc_mutation.py:452](../spased/dev/smc_mutation.py#L452))
divides by row sums and would fail on zero-mean rows; `_collective_rows` itself does not divide.

For $s$ shared values and $m$ map components on grids at least three pixels along both
axes, $p=s+m$, $q=5m$ and $k=s+6m$.

| Case | Shared | Maps | M1 | M3 |
|---|---:|---:|---:|---:|
| Mock galaxy, $d=974$ | 2 | 3 | 5 | 20 |
| Mock quasar, $d=2312$ | 8 | 1 | 9 | 14 |
| Illustrative 100 × 100 galaxy, $d=50000$ | 0 | 5 | 5 | 30 |

**Radial gradients.** The two first-order modes describe horizontal and vertical gradients.
The mixed mode $(1,1)$ describes diagonal variation. All three give zero on a field symmetric
under reflection about each grid axis. The even modes $(0,2)$ and $(2,0)$ measure broad
curvature along each axis. For their coefficients $f_{jl}$, record in all three arms

$$
f_{\rm centre}=-(f_{02}+f_{20})/\sqrt{2},\qquad
f_{\rm axis}=(f_{02}-f_{20})/\sqrt{2}.
$$

The first contrast is positive for a centrally peaked circular Gaussian on the square mock.
The second measures differences in curvature between the axes. These are diagnostics derived
from existing rows. Appending them to $E$ would duplicate directions and make it rank deficient.
On rectangular grids the modes follow the fractional extent of each axis. This basis captures
broad centre-to-outskirts changes without fixing a physical radius or fitting a radial profile.
The pixel maps retain finer structure and off-centre features. A tilted elliptical profile, such
as the mock galaxy's (PA 40°), is symmetric only under a half turn: its odd modes $(0,1),(1,0)$ vanish
but its gradients also load on the mixed mode $(1,1)$, so the tilt is held there.

## 2. What the base factor must keep

Let $H_0$ be the existing local physical curvature applied with completion disabled.
For each slot the ordinary source gives a full centre $c$ and covariance $C_a$ of $D\theta$.
The base uses

$$
\bar H=H_0+D^TC_a^{-1}D.
$$

Leave pixel blocks, patch Galerkin factors and the shared coupling $M_s$ unchanged. In
particular the map part of the completion in a pixel block is the map-map block of
$C_a^{-1}$ divided by $n_{\rm pix}^2$. Using $E$ in this expression would give the wrong
pixel weights. Keep the original $p$ in start curvature, reference effective-size checks,
initial ladder selection and [the base builder](../spased/dev/scalable_metric.py#L1088).

Call the resulting factor **before** collective correction and decoupling $A_f$.
Call the complete, decoupled ordinary M1 factor at the identical centre, β and patch $A_1$.
Use $A_1$ to define the shrinkage target and as a recoverable fallback. Use $A_f$ to
construct M3. Reuse its spatial factors. Do not compose a second correction on top of $A_1$.

## 3. Estimate a covariance for the enlarged block

### Statistics and timing

For a time-ordered source let $y_t=E\theta_t$. Use float64 centred accumulators for
$c=\sum w_t\theta_t$, $\bar y=\sum w_t y_t$ and

$$
\widehat C=\frac{\sum_t w_t(y_t-\bar y)(y_t-\bar y)^T}{1-\sum_t w_t^2},
\qquad \sum_t w_t=1.
$$

Require a positive denominator. For equally weighted states this gives the current
$n-1$ convention. Correlated states can still give a biased and noisy estimate. Use this one
centred float64 accumulation for M1's moments too, replacing the driver's raw sums
($\sum aa^T/n-\bar a\bar a^T$), so that the leading block equals $C_a$ by construction. For adjacent unweighted blocks of lengths
$n_1,n_2$, add their centred sums of products plus
$n_1n_2(\bar y_1-\bar y_2)(\bar y_1-\bar y_2)^T/(n_1+n_2)$ before dividing by $n-1$.
Check $Ec=\bar y$ to rounding. Keep the full centre in physical units.

**First implementation choice.** Keep A, B and C on ordinary M1 through the penultimate
tuned window. Attempt M3 in C when constructing the final ladder's slots and on any
readiness rebuild. This gives B and C the same pre-comparison trajectory up to numerical
variation. It avoids estimating expanded covariance from single starts and short early
windows. Do not change the number of rungs merely by changing $k$. Record the source
rung using the previous ladder's nearest-log-β mapping. On a readiness rebuild use the
actual build rung of the unchanged ladder and **repeat the selection** on the rebuild window.
The source window may still be drifting (the selection uses round 9's tuned half, before the
readiness look; a rebuild during drift uses a late half-window). The held-out score is centred on
the training mean, so drift inflates $u^2$ and rewards a larger variance along it. Store the
window's readiness scores (the within-window drift statistics of [nrpt_readiness](nrpt_readiness.md#2-a-deterministic-screen-for-the-first-experiment))
next to every selected weight, so that a weight learned from a drifting window is visible.

During the penultimate tuned window accumulate for every eligible rung the full and
first-half centres and projected moments, plus the ordered $k$-vectors. During a refresh
only the affected build rung needs these. No history of full maps is required. Memory on the
host scales as $O(N(d+Wk+k^2))$ for $N$ rungs and $W$ source sweeps. If optional diagnostic
logging is off these build statistics must still be checkpointed.

### Baseline, shrinkage and positive definiteness

Apply the ordinary M1 transpose to the $k$ rows to form $Y_1=A_1^TE^T$. Define

$$
C_0=Y_1^TY_1,\quad L_0L_0^T=C_0,\quad B=L_0^{-1}\widehat C L_0^{-T},
\quad C_\lambda=L_0[(1-\lambda)I+\lambda B]L_0^T.
$$

This is the convex mixture $(1-\lambda)C_0+\lambda\widehat C$. Both leading $p\times p$
blocks must agree with $C_a$ within factor error. Hence the mixture preserves the original
collective marginal in exact arithmetic. Verify the agreement first. For finite precision,
make the leading block exact in $C_0$ by preserving its conditional regression and residual
covariance. With $R=C_{0,fa}C_{0,aa}^{-1}$ and $K=C_{0,ff}-RC_{0,aa}R^T$, reconstruct

$$
C_0\leftarrow
\begin{bmatrix}C_a&C_aR^T\\ RC_a&K+RC_aR^T\end{bmatrix}.
$$

For $\widehat C$ use the same centred moments for its leading block and the M1 build.
Use triangular solves and symmetrise. With full-rank $E$ and invertible $A_1$, $C_0$
is positive definite. Even if the sample covariance is singular, each eigenvalue in
whitened coordinates is $1-\lambda+\lambda b_i>0$ for $0\le\lambda<1$ and $b_i\ge0$.
Allow $\lambda=1$ only when the sample passes the rank and factor checks. Treat a negative
eigenvalue beyond rounding, failed Cholesky or inaccurate projection as a failed candidate.
Use the [existing rank rule](../spased/dev/physical_kernel.py#L55) on the matrices to be
factored, then check the float32 operations. No diagonal jitter or silent eigenvalue repair.

### Choosing the weight from the slot's own warmup

Use one chronological split for the first screen to bound the number of expensive M1 builds.
The finite-sample rule below is an experimental choice. It is a predictive score for the
metric, with no assumption that the physical posterior is Gaussian.

1. Take the first half as training, ending on an even sweep count. Using training alone,
   estimate $2\tau$ for the $y$ coordinates and their centred squares and cross-products
   from the two [batch lengths](nrpt_readiness.md#dependence-and-information). Skip structurally
   constant products. Use the largest finite variance ratio $\widehat V_\ell/\mathrm{var}$,
   at least one, as $t$. Set a gap and validation block length $g$ to the smallest even
   integer at least $\max(2b,t)$. Discard the next $g$ sweeps, then use whole validation
   blocks of $g$ sweeps. Require at least four for this trial. A gap reduces dependence and
   cannot guarantee independence. For a 256-sweep source, $n_{\rm tr}=128$, $b=8$.
   A gap of 16 leaves seven whole validation blocks. A gap of 26 leaves only three.
   If information is insufficient, use the fallback below.
2. Build $C_0^{\rm tr}$ from an M1 fitted to **training only**, at the slot's build β.
   Use its training centre and $\widehat C^{\rm tr}$ throughout scoring. No future
   Jacobians, full-window M1 factors or validation centring. Share this one training build
   across candidate weights and release it before constructing the full-window factor.
3. Diagonalise $B^{\rm tr}=Q\,\mathrm{diag}(b_i)Q^T$. For a validation state let
   $u=Q^T(L_0^{\rm tr})^{-1}(y-\bar y_{\rm tr})$ and $s_i=1+\lambda(b_i-1)$.
   The Gaussian negative log score **relative to ordinary M1** per observation is

   $$
   \Delta_\lambda(y)=\tfrac12\sum_i
   \left[\log s_i+u_i^2(1/s_i-1)\right].
   $$

   This follows by cancelling the common determinant and quadratic term at $\lambda=0$.
   As a scalar check, if $b_1=3$ and $\lambda=1/2$, the variance doubles. The score
   difference is $(\log 2-u_1^2/2)/2$, favouring the larger variance when $u_1^2>2\log 2$.
   The score at zero must be exactly zero. Use a deterministic grid $\lambda=j/n_{\rm tr}$,
   $j=0,\ldots,n_{\rm tr}$, dropping invalid candidates. Only the block means of $u_i^2$
   are needed for the grid. These are small host calculations.
4. Average each candidate's scores over equal validation blocks. Let $j_*$ minimise the
   average, ties to the smaller weight. For each candidate form **paired** differences
   of block scores to $j_*$. Select the smallest weight whose mean excess score is at
   most the sample standard deviation of those differences divided by the square root
   of the number of blocks. This conservative one-standard-error heuristic favours
   shrinkage. Selection on the same blocks prevents interpreting it as a significance test.
5. Refit $C_0,\widehat C$ on the full eligible source, including the gap, using the selected
   weight. Recheck rank, factor and projection accuracy on the refit; no data remain for a
   further held-out score. Store the split, gap, block scores, $\lambda$, ranks, source
   identity and final moments. Never use production to choose a weight in a live run.
   For fixed-β diagnostics with production-derived states, preserve their chronological
   order and score on fresh trajectories. Unordered or weighted reference samples only
   support the original M1 path in this first design.

**Zero weight needs a separate label.** The projected marginal then matches M1, but changing
the span of the decoupling solve can still change the remaining regression. For the required
experiment, run the expanded solve at zero weight when validation selects it and label it
**M3 geometry only**. Report how often a positive empirical weight was used, especially at
the cold slot. Never attribute a geometry-only improvement to learned spatial correlations.
An invalid source, insufficient blocks, failed solve or unsafe allocation instead uses the
actual M1 factor. A run consisting entirely of fallbacks leaves the test unresolved.

## 4. Collective correction

Use a thin QR decomposition and a lower Cholesky factor

$$
A_f^T E^T=V R^T,\qquad V^T V=I,\qquad
L L^T=C_\lambda,\qquad G=R^{-1}L.
$$

Here $R$ is **lower** triangular, the transpose of the usual QR output. Set

$$
U=I+V(G-I)V^T,\qquad A_c=A_f U.
$$

Since $EA_f=RV^T$, $EA_c=LV^T$ and therefore $EA_c A_c^T E^T=C_\lambda$.
The inverse replaces $G$ by $G^{-1}$ and the transpose replaces it by $G^T$.
The component of a standard normal input orthogonal to $V$ is unchanged. Thus the
conditional covariance of the remaining directions given $E\theta$ stays that of $A_f$.
These identities already fit [collective_correction](../spased/dev/scalable_metric.py#L909).
Pass $E,C_\lambda$ here, while keeping $D,C_a$ everywhere in the base completion.

## 5. Collective decoupling

The correction sets the right marginal. It still leaves the base's prediction for how the
rest of each map moves with that marginal. Replace this prediction using the resolved curvature.

Let $S$ be an orthonormal basis of the columns of $E^T$ and $P=I-SS^T$. Write $a_S=S^Tx$
and $b=Px$ for $x=\theta-c$. The covariance in these orthonormal coordinates is

$$
C_S=(ES)^{-1}C_\lambda(ES)^{-T}=Y^TY,\qquad Y=A_c^TS.
$$

Using $C_\lambda$ directly for $C_S$ would be wrong because grid means are not unit rows.
With $Q_Y$ an orthonormal basis of $Y$, the current regression and conditional covariance are

$$
U_c=P A_c Y C_S^{-1},\qquad
M=P A_c(I-Q_YQ_Y^T)A_c^T P.
$$

At fixed $a_S$, minimise $(Sa_S+b)^TH_0(Sa_S+b)/2$ over $b$ in the range of $P$.
The minimiser is $b=U_d a_S$, where

$$
(P H_0 P)U_d=-P H_0 S,\qquad S^T U_d=0.
$$

Use the existing matrix-free $H_0$ with completion disabled. Since $PD^T=0$ the completion
would vanish in these projected equations anyway. Only the restriction to the complement
must be positive definite. This permits the constant null modes of $H_0$ at β = 0.

Solve by preconditioned conjugate gradients, starting at $U_c$ with preconditioner $M$.
In production-sized builds apply $P$ by subtraction. Never form a $d\times d$ projector.
For the best iterate $\widehat U_d$ set

$$
\Delta=P(\widehat U_d-U_c),\qquad
\Lambda=I+\Delta S^T,\qquad A=\Lambda A_c.
$$

Since $S^T\Delta=0$, $(\Delta S^T)^2=0$, $\Lambda^{-1}=I-\Delta S^T$ and
$E\Lambda=E$. In coordinates $(a_S,b)$ the last operation adds $\Delta a_S$ to $b$.
It leaves both the learned marginal and the conditional covariance intact. Approximate solves
affect the regression accuracy. They do not invalidate the inverse when the orthogonality
condition holds. Reproject in float64 and check the stored float32 result.

| Kernel operation | Factor action |
|---|---|
| Forward | $\Lambda A_f U z$ |
| Transpose | $U^T A_f^T (I+S\Delta^T)y$ |
| Inverse | $U^{-1} A_f^{-1} (I-\Delta S^T)x$ |
| Physical wall $i$ | $A^T e_i$ |

The factor stays fixed for each transition. Its constant change-of-variables determinant
cancels in the Metropolis difference. No state-dependent adaptation, change to the reflection
law, likelihood, prior, swap ratio or stored map is required.

### Guard the iterative solve

**Implemented 2026-12-17 in the dev copy** (`_block_pcg` in [scalable_metric.py](../spased/dev/scalable_metric.py),
tests `test_block_pcg_*`; `spased/inference` still has the unguarded solver). The earlier solver
divided by the search curvature and the previous preconditioned residual for **every** column.
A column whose residual is exactly zero gave 0/0, the NaN entered the accuracy indicator, and the
solve silently returned its start for all columns. The criterion is a zero *residual*, not a zero
right-hand side: the solve starts from the existing regression, so a column can start converged
with a nonzero right-hand side, and symmetry alone need not zero every odd mode. Handle exact zero columns before
either division. Mask converged columns in subsequent updates and in the Ritz history. Never
evaluate a zero denominator in an inactive vectorised branch. For an empty complement return
the identity decoupling. A nonpositive denominator on a live column requires a recomputed
projected residual and a failed solve if it persists.

For residual $R_s=-PH_0(S+U_{\rm iter})$, retain the existing indicator
$\widehat\mu^2=\mathrm{tr}(C_S R_s^T M R_s)$ and its best finite iterate. It approximates
the squared regression error weighted by conditional precision and collective covariance.
Keep the existing float32 floor and Ritz stagnation rule. Recompute residuals from the chosen
iterate before acceptance, log initial and final values and reject a nonfinite or worsening
solve. For dense tests measure the actual error below. Keep the ordinary M1 path available
even if an expanded solve fails.

## 6. Independent small-grid reference

For tests only, complete $S$ to an orthonormal basis $[S,J]$. Materialise $H_0$ by a separate
dense calculation on an analytic target where possible. Define

$$
H_{bb}=J^TH_0J,\quad H_{ba}=J^TH_0S,\quad
R_*=-H_{bb}^{-1}H_{ba},\qquad
K_f=J^T M J .
$$

Compute $K_f$ independently as the Schur complement of the $SS$ block in the covariance of
$A_f$ in this basis. The expected covariance in the same basis after exact decoupling is

$$
\begin{bmatrix}
C_S & C_S R_*^T\\
R_* C_S & K_f+R_* C_S R_*^T
\end{bmatrix}.
$$

With an exact base $A_f A_f^T=\bar H^{-1}$, $K_f=H_{bb}^{-1}$. Only in that case require
agreement with [affine_dense_covariance](../spased/dev/physical_kernel.py#L311) for the full
matrix. An approximate spatial factor is allowed to retain its own $K_f$. Separately, for
positive definite $H_0$, the curvature-implied marginal is
$(S^TH_0S-H_{ba}^TH_{bb}^{-1}H_{ba})^{-1}$. It generally differs from both
$(S^TH_0S)^{-1}$ and the empirically supplied $C_S$. Never invert singular $H_0$ at β = 0.

**Hand-checkable fixture.** In orthonormal coordinates take two collective directions
(one mean and one detail) and one remaining direction. Set

$$
H_0=\begin{bmatrix}3&0&2\\0&2&-1\\2&-1&4\end{bmatrix},
\qquad C_S=\begin{bmatrix}2&1\\1&3\end{bmatrix}.
$$

Then $R_*=(-1/2,1/4)$, $K_f=1/4$ for the exact base, $R_*C_S=(-3/4,1/4)$,
and the remaining marginal variance is $11/16$. For a two-pixel map mean in an otherwise
orthonormal fixture, scale that extractor by $1/\sqrt2$ and transform the supplied covariance
accordingly. The physical answer must agree. A second fixture with a zero coupling column
and a nonzero other column exercises partial convergence.

### Acceptance checks

Use benign, well-conditioned fixtures for fixed tolerances. Report conditioning separately
for stress cases. Inherit the [existing metric checks](../tests/dev/test_scalable_metric.py#L244).

| Test | Expected result |
|---|---|
| Basis | Direct cosine sums agree with indexed projections on odd, even, rectangular and multi-component grids. Constants have zero detail. Each unit detail mode projects onto itself alone. Check the row order and omission of out-of-range modes on narrow grids. |
| Radial response | On odd and even square grids a centred circular Gaussian has zero odd-mode coefficients, equal negative even coefficients and a positive centre contrast. A unit difference of the two even modes isolates the axis contrast. An off-centre clump exercises odd modes. |
| Moments and split | Direct versus merged moments agree in float64 to conditioning-scaled rounding. Changing validation data leaves training centre, baseline and eigensystem identical. Verify held-out scores against dense log determinants and solves. |
| Dense exact base | Relative covariance error below $10^{-8}$ in float64 for β = 0 with the original completion, intermediate β and β = 1. Test correlated detail and shared coordinates. |
| Float32 operations | Relative inverse and norm-scaled adjoint errors below $10^{-4}$. Wall rows use relative tolerance $10^{-4}$ and absolute $10^{-6}\max_{ij}\lvert A_{ij}\rvert$. Projected covariance error below $10^{-3}$. |
| Decoupling | Relative change in collective marginal below $10^{-4}$ and conditional covariance below $10^{-3}$. On a coupled fixture require $\lVert L_b^T(R-R_*)L_a\rVert_2<0.1$ and below 1% of its pre-solve value, with $L_bL_b^T=H_{bb}$ and $L_aL_a^T=C_S$. Test initially exact cases separately. |
| Physical kernel | Identical density and gradient at the same physical state. Compare forward and reversed reflected trajectories with a materialised copy of the same factor using the existing kernel tolerances. |
| Recovery | Across seeds recover the analytic mean and variance, transition weights and local feature. Compare uncertainty in estimates with the independent reference. Keep noisy map bias separate from sampler error. |

## 7. Storage, fallback and replay

- In [the driver](../spased/dev/nrpt_physical.py#L343) keep the base kind M1 and a separate
  experimental basis rank. Do not pass a new spatial factor kind through the existing M1 dispatch.
  Split the builder after shared coupling. Reuse the same spatial arrays for ordinary and expanded
  solves. Charge the training build, full M1, extra projections and augmented solves to C.
- For mixed final slots, pad M1's $V,S,\Delta$ on the right with zero columns and $G,G^{-1}$
  with identity diagonal blocks. This gives exactly the M1 actions. Record active rank separately.
  If even padded slots exceed available memory, use an all-M1 allocation and record the failure.
  The [factor storage estimates](12_17_plan.md#gpu-memory-and-timing-checks) exclude training
  and solve workspace. Measure peak allocation while building and stacking, including host copies.
- Save the original $(c,C_a)$, selected $C_\lambda$, source and basis identity (DCT-II convention,
  ordered frequency pairs per component, grid shape, indices and mean normalisation), active rank,
  regularisation and fallback reason, solver settings, version and per-rung pilot distributions.
  Restore the selected covariance directly, without rerunning training or model selection.
  A forced fallback restores the original M1 factor and padding. Include the new fields in
  [the kernel digest](../spased/dev/nrpt_physical.py#L1365) and fixed-β replay identity.
  A selected M3 that cannot be rebuilt on resume must stop explicitly. Substituting M1 would
  change the frozen kernel. Test mixed slots, low-rank sources, invalid inputs, interrupted
  selection, resumed production and rejected incompatible bases.
- The mock-galaxy benchmark is complete only with a recorded active 20-coordinate path. Separate full
  fallback, geometry-only slots and positive-weight slots. If C wins, check both total time
  to equal precision and precision at equal time on the other three scenes before adoption.
