# Exactness review of Map B, draft 2

Reviewed 2026-10-06 against `new_plan.md`, “Map B: the feature-preserving
map (draft 2, after two reviews)”. This is a review, not an implementation
or a replacement work order.

The feature-preserving construction and bordered determinant are valid for
exact roots in a specified, nonsingular coordinate chart. The random-offset
window can also be proved reversible with symmetric failed links. Draft 2
does not yet specify an exact numerical kernel: finite Newton solves and
tolerance-based inverse checks do not establish either the exact inverse or
the Jacobian of the implemented map. There are also coordinate and rank
conditions to add, and the claimed reduction to A needs correction.

## 1. Coordinate chart and target density

For each menu entry, specify independent coordinates

    q = (d, c, a),

where d is one scalar driver, c contains all active pixel and shared
follower coefficients, and a contains the unchanged complement. The map is

    (d, c, a) -> (d + h, c', a).

This must be a genuine full-dimensional chart. In particular, a shared
driver must not also lie in the span of its shared followers. A common
stiff eigenbasis U_s cannot automatically be used unchanged for every
single-parameter driver. Remove the driven component or construct a
driver-specific independent basis. The feature/follower dimensions may
then differ between menu entries, but must stay fixed during production
for that entry.

A simple convention is to put all shared parameters in u and use a fixed
invertible linear basis [driver, shared followers, complement] there.
Spatial follower fields can still use z. This is a proposed clarification;
the draft does not yet adopt it. Mixing a rotated driver in u with
overlapping follower directions in z is not the stated affine chart.

Let theta = Theta(q) be the full physical-coordinate conversion. Define

    rho_beta(q) = pi_beta_physical(Theta(q)) * |det DTheta(q)|.

Use this density in every orbit weight. The coordinate determinant is
not tempered by beta. A rotated shared move generally changes several
physical shared parameters, so all their nonlinear conversion factors
enter. “Driver |dtheta/du|” is insufficient if interpreted as just one
scalar factor. With shared coordinates in u, use the product of their
scalar bijection derivatives; z coordinates contribute h(x). Constant
linear-basis determinants cancel along a move. Do not also include the
HMC amplitude-map/preconditioner Jacobian when starting from the physical
density.

## 2. Exact implicit-map Jacobian: approved conditionally

Collect every preserved feature into C(d,c,a), with dim(C) = dim(c), and
write

    M(q) = partial C / partial c.

Assume C is continuously differentiable, M is nonsingular at the relevant
points, and an exact root is selected on a locally differentiable branch:

    C(d+h,c',a) = C(d,c,a).

Differentiating with respect to c, holding d and a fixed, gives

    M(q') * (partial c' / partial c) = M(q).

The other diagonal blocks of the full map Jacobian are identities, hence

    log |det DT_h(q)| = log |det M(q)| - log |det M(q')|.

Derivatives of the features with respect to the driver and complement
are off-diagonal blocks; no extra determinant is missing. For iterated
exact links the determinant telescopes. Equivalent orbit weights are

    w_k = rho_beta(q_k) * |det DF^k(q_0)|
        proportional to rho_beta(q_k) / |det M(q_k)|.

This last expression is a useful independent implementation check. The
absolute value is required; a negative determinant is not itself invalid.

For the border,

    M = [[A, B], [C_border, D]],
    A = blockdiag(A_p),
    S = D - C_border * A^{-1} * B,

and therefore

    log |det M| = sum_p log |det A_p| + log |det S|.

This is a Schur complement of the actual feature Jacobian. It is not the
approximate posterior-Hessian Schur complement warned against in
CLAUDE.md. Pixel-coupling priors can remain entirely in the target density
without invalidating this block structure.

A compensated jvp computes the same S only when its pixel tangent solves
A delta_c_pixel = -B delta_c_shared using the current exact feature
derivatives. Do not substitute the old regularized least-squares tangent,
a stale chord matrix, or a damped Newton matrix in the endpoint
determinant. Such matrices may help find the root; they are not M.

## 3. Border rank is a separate requirement from prior stiffness

Linear global features are allowed, but their derivatives must supply
independent constraints after pixel compensation. Full-prior stiffness
does not establish this rank condition.

Example: f_p = exp(y_p+s), and each local feature preserves log f_p.
Then delta y_p = -delta s preserves every flux. Any global linear sum of
these same fluxes is already fixed, so S = 0. Pixel level priors can still
make this combined direction very stiff. Thus the draft's full-prior
eigenproblem can nominate a shared follower that no proposed global flux
constraint can determine.

At setup, choose independent global rows and shared follower directions
by the rank of their compensated feature response as well as the desired
curvature criterion. Keep other shared directions as drivers or fixed
complements for this menu entry. Rank must also be checked at endpoints.
Failure should close the link symmetrically. Adding jitter to S and
using that determinant would not repair a singular feature map.

Unioning subspaces from several fitting states needs a final compression
and rank check: the union can exceed the number of independent features.

## 4. Truncated random-offset windows: proof and precise rule

The window is valid under the following assumptions:

1. F is a partial, piecewise differentiable bijection with a known
   determinant, and the backward map is its actual inverse.
2. An edge x -> y exists exactly when both deterministic raw solves
   succeed, F_raw(x) = y and B_raw(y) = x, with any additional endpoint
   checks applied symmetrically. Edge validity depends on this pair,
   not the starting point of the whole window, its history, or a remaining
   compute budget.
3. Choose L and h independently of the moving state (fixed per slot is
   sufficient), and r uniformly in {0,...,L-1}.
4. Attempt at most r backward links and L-1-r forward links. Stop each
   direction at its first failed edge. Retain all reached points,
   including the current point. Do not redistribute unused steps to the
   other side or redraw the offset based on the surviving length.
5. Sample from these points with the cumulative-Jacobian weights above.

Proof: label a connected orbit component by integer indices I, with the
current state at i. The surviving window is

    W(i,r) = I intersect [i-r, i+L-1-r].

For any j in this window, r' = r+j-i is in {0,...,L-1} and
W(j,r') = W(i,r). The offsets are paired with equal probability 1/L.
In a common orbit reference measure, write w_i for the target weight
including the map's cumulative Jacobian. The paired transition masses
are both

    (1/L) * w_i*w_j / sum_{k in W} w_k.

Thus detailed balance holds. Multiple offsets producing the same clipped
window are harmless: pair offsets rather than deduplicating windows.
This argument applies locally in continuous state space with the map's
change-of-variables determinant; it does not assume ordinary point masses
are the continuous target.

A continuous group law is unnecessary for this proof. Iterates of a
single invertible F suffice. Exact feature preservation only establishes
the group law when all T_s consistently select the same branch. A
successful reverse check for one step does not establish composition for
arbitrary step sizes.

The existing `transport_lattice_update` evaluates T_(kh) directly from
the starting state. B should construct and retain successive F and
F^{-1} iterates instead of assuming a fresh long solve selects that same
branch. Return the stored chosen endpoint rather than recomputing it
with a different solve.

## 5. Finite solves are the main unresolved exactness issue

An inverse check with a nonzero tolerance is a numerical diagnostic, not
the equality required above. Two directions can disagree at the gate,
and accepted forward and backward maps need not be actual inverses.
Even when every check passes, the ideal implicit determinant need not
equal the Jacobian of the finite-iteration algorithm.

Write the implemented constraint residual as

    r(q) = C(d+h, c_hat'(q), a) - C(d,c,a).

Then, within a smooth branch of that algorithm,

    M(q_hat') * partial c_hat'/partial c = M(q) + partial r/partial c.

The draft's endpoint determinant omits the residual-derivative term.
Small residual values and small round-trip errors alone do not bound it.

A one-dimensional example makes the distinction concrete. Preserve
C(d,c) = d+exp(c), shift d by h, and perform one Newton step starting
from c. The implemented update is c' = c-h*exp(-c). At c=0, h=0.001:

- feature residual: 4.9983337502e-7;
- reverse-step error: 1.0005001667e-6;
- actual log determinant: log(1.001) = 0.0009995003331;
- draft's endpoint log determinant: c-c' = 0.001.

Both residual and reverse checks can pass a 1e-5 tolerance, while the
inverse and determinant are still wrong. This example is about finite
solver error even in real arithmetic, not just unavoidable machine
rounding. Errors can accumulate over the image's many follower blocks.

Replace “the fixed iteration count and the reversibility check keep the
map exact” with a conditional mathematical claim plus a numerical
validation requirement. Chord iterations are acceptable for finding an
exact root; a loose finite chord solve does not inherit that theorem.

For the float32 prototype, measure root errors, reversibility, window
reconstruction, and whole-move determinant error as tolerances and
iteration counts change. Compare the endpoint formula against autodiff
through the *actual finite solver* on small scenes. Implicit differentiation
that assumes the root equation would merely reproduce the formula under
test. No float64 production requirement is imposed by this review.

Toys can expose bias but cannot prove finite-tolerance exactness. If
numerical errors remain material, the endpoint-weight kernel cannot be
declared exact; it needs a different invertible construction or a valid
correction for the actual proposal. A generic MH acceptance using the
same wrong inverse and determinant is not such a correction.

The cited projection paper also explicitly separates its exact-constraint
argument from finite-tolerance behavior: Zappa, Holmes-Cerfon and Goodman,
Section 2.2, remark on PDF page 8:
https://arxiv.org/pdf/1702.08446 . It is precedent, not a proof of this
particular window or finite-solver implementation.

## 6. Other answers and corrections

**Invariant-dependent settings:** allowed when they depend only on an
explicitly defined, common unchanged complement a, are reproducible in
both directions, and the resulting full coordinate chart and determinant
are used. In that chart their derivatives with respect to a are
off-diagonal. Do not infer this merely because a quantity happened to be
constant on one numerically generated path. Keep the draft's fixed
settings for the first implementation.

**The lambda cutoff:** a frozen binary cutoff does not by itself threaten
stationarity. It controls the proposal, not the target. There is no
exactness requirement to match A's fractional pinning weights. Define
the eigenproblem for singular or indefinite prior-curvature matrices,
freeze the resulting rank, and enforce feature rank separately. Changing
rank at each current state without another construction is outside this
proof. Fixed menu probabilities or a fixed composition of invariant
kernels are valid; state-dependent menu selection needs its own balance
argument.

**A is not generally B's k=1 special case as written.** A linear P acting
on log band fluxes does not in general equal log(sum_b w_b f_b). That
requires allowing a nonlinear scalar feature. More importantly, if
x is physical log10 amplitude and z=H(x), a single scaling component has

    partial log f / partial z = ln(10) * h(x),

not constant ln(10) near an edge. B's exactly flux-preserving amplitude
map then has determinant h(x_start)/h(x_end), whereas A's additive z
shift has determinant one and gives up exact flux cancellation near the
edge. Fractional pinning also breaks that feature-preserving equivalence.
With several additive components, total log flux has an additional
component-fraction derivative. Remove the general “one band reduces to
A” claim; retain only a carefully stated undamped single-amplitude
special case with an appropriate feature.

**Numerical walls:** a failed solve is an algorithmic boundary, not proof
that the requested feature level is unreachable. The draft's later F2
interpretation recognizes this; make the earlier “honest wall” claim
consistent. Edge damping maps the open box to the real line mathematically;
underflow can still reach a bound in float32. Treat that as a numerical
failure, not clipping that silently changes the map.

## 7. Checks performed for this review

- Enumerated all random offsets and resulting transition probabilities
  using exact rational arithmetic for 432 finite-orbit cases: orbit
  lengths 1–12, window lengths 1–9, four random positive-weight and
  symmetric-link configurations per pair. Every transition matrix was
  stochastic and obeyed detailed balance exactly, including windows
  larger than a component and disconnected components.
- Checked an analytic bordered map with one pixel follower and one
  shared follower against a dense finite-difference Jacobian. The
  start-minus-end formula gave 0.0095081164921 and the dense result
  0.0095081164207 for the log determinant.
- Evaluated the finite-Newton counterexample above.

These are checks of the mathematical claims, not scene benchmarks or
tests of an implemented B kernel. No sampler code or active plan was
changed. Before online use, the chart, symmetric-link rule, and numerical
error contract need to be made explicit and tested as described above.
