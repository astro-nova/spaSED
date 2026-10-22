"""
jax_pt_dev.py -- the replica-exchange driver with its development hooks
(frozen copy of spased/fitting/jax_pt.py at driver revision 2026-10-16a,
taken 2026-10-16 when the production driver dropped the hooks; see
todo/cleanup_review.md, C3).

It keeps everything the production driver no longer has: transport-assisted
swaps (``transport=``), per-slot CV restraints (``bias=``, umbrella windows),
``extra_move=``, MAMS, ``hmc_length="adapt"``, pooled metrics
(``metric_pool``), preconditioner re-estimation (``reestimate=``,
:func:`reestimate_preconditioners`), the Gaussian reference
(``reference={"gaussian_u": ...}``), shared-parameter slices
(``shared_slices``), photometric shared coupling
(``build_tempered_preconditioners(shared_coupling="photometric")``), per-lane
HMC lengths (NRST) and tempered transitions. The development modules (NRST,
umbrella, transport, compensated moves) and their tests run against this
copy. It is not maintained alongside the production driver: fixes there are
not carried over.

Original module description:

adaptive non-reversible replica exchange (experimental).

One global sampler for posteriors with several separated regions, adapting
itself by the same rules on every image (todo/mcmc_investigation_new.md, current
development decision and section 8). ``N`` replicas at inverse temperatures
``0 = beta_0 < ... < beta_{N-1} = 1`` target

    pi_beta(theta) ∝ q(theta)^(1 - beta) [p(theta) L(theta)]^beta
                   = q(theta) exp(beta V(theta)),   V = ln L + ln p - ln q,

with ``q`` an independently sampleable reference (the prior itself when its
joint draws are exact, ``V = ln L``). Every sweep:

1. the ``beta = 0`` replica is replaced by a fresh draw from ``q``;
2. every other replica takes NUTS transitions (batched, lockstep, in the
   coordinates of the preconditioner band nearest its temperature) and
   optional collective slice moves;
3. neighbours swap states with the deterministic even/odd (DEO) schedule,
   accepted with probability ``min(1, exp((beta_{i+1} - beta_i)(V_i - V_{i+1})))``.

Swaps exchange *physical* states; each replica maps its state into its own
band's sampling coordinates before moving, so replicas with different
preconditioners exchange correctly (the swap ratio involves only ``V``, a
density ratio, which does not depend on coordinates).

The first ladder's hot rungs are placed from importance-weighted reference
draws at the target pair rejection (geometric above), and replicas the
weights support start from resampled draws. Warmup runs in rounds of
doubling length (Syed et al. 2021, JRSS-B 84, 321): after each round the
ladder is respaced from the second half's swap statistics so that every
neighbour pair has the same estimated rejection rate, and
(``n_replicas="auto"``) the number of replicas is set from the estimated
global communication barrier ``Lambda`` by one rule, ``N = ceil(Lambda /
target_rejection) + 1``. Step sizes adapt per replica by dual averaging;
independence proposals from the reference run in the hottest replicas where
they are accepted; preconditioners can be re-estimated from the bands'
warmup states (experimental). A last phase adapts step sizes on the final
ladder; production then runs with everything frozen. Every sweep's records
are kept (movement split into local updates and swaps), the time budget
covers the whole call, and runs stop and resume exactly in warmup or
production. Output: the ``beta = 1``
sample stream, the replicas' temperature paths (round trips, tours from the
reference to ``beta = 1``), per-pair rejection rates and ``Lambda``, and
regional-summary traces per temperature.

:func:`replica_exchange` is the generic core (target given as functions);
:func:`run_replica_exchange` builds the target for a :class:`Model`.
"""

import os
import pickle
import time
import warnings

import numpy as np
import jax
import jax.numpy as jnp
import blackjax

from ..priors import SpatialPriorSet
from ..utils.jax_dtype import float_dtype as _float_dtype
from ..utils.verbosity import verbosity

__all__ = ["replica_exchange", "run_replica_exchange", "build_tempered_preconditioners",
           "reestimate_preconditioners", "pt_feasibility", "project_pt_cost", "pt_report", "compare_pt_runs",
           "pt_emulator_check", "clear_kernel_cache", "DRIVER_REVISION"]

_HIGHEST = jax.lax.Precision.HIGHEST

# dual averaging (Hoffman & Gelman 2014; blackjax defaults)
_DA_GAMMA, _DA_T0, _DA_KAPPA = 0.05, 10.0, 0.75

# stored in every result's settings and printed at the start of a call, so a
# run shows which driver code it actually used
DRIVER_REVISION = "2026-10-16a-dev"   # frozen development copy


def _da_init(eps, mu_factor=10.0):
    """Dual-averaging state started at ``eps``. ``mu = ln(mu_factor x eps)``:
    10 for a first guess (Hoffman & Gelman 2014), 1 when re-adapting from an
    adapted step. With 10, an acceptance at the target in the first sweep
    makes the next step exactly 10x larger, which diverges in nearly every
    replica of the scene targets."""
    eps = np.asarray(eps, dtype=float)
    return {"mu": np.log(float(mu_factor) * eps), "log_eps": np.log(eps),
            "log_eps_bar": np.log(eps), "log_eps0": np.log(eps),
            "h_bar": np.zeros_like(eps), "t": np.zeros_like(eps)}


def _da_restart(da):
    """Re-adaptation (kernel switch) centred on the step adapted so far: the
    averaged step where this adaptation has run >= 4 updates, else the step
    it started from (early iterates are noisy)."""
    t = np.asarray(da["t"], dtype=float)
    base = np.where(t >= 4, da["log_eps_bar"], da.get("log_eps0", da["log_eps_bar"]))
    return _da_init(np.exp(base), mu_factor=1.0)


def _da_update(da, acc, target, mask):
    acc = np.where(np.isfinite(acc), acc, 0.0)
    t = da["t"] + mask
    eta = np.where(mask, 1.0 / (t + _DA_T0), 0.0)
    da["h_bar"] = (1 - eta) * da["h_bar"] + eta * (target - acc)
    log_eps = da["mu"] - np.sqrt(t) / _DA_GAMMA * da["h_bar"]
    da["log_eps"] = np.where(mask, log_eps, da["log_eps"])
    w = np.where(mask, np.maximum(t, 1.0) ** (-_DA_KAPPA), 0.0)
    da["log_eps_bar"] = w * da["log_eps"] + (1 - w) * da["log_eps_bar"]
    da["t"] = t


def _initial_ladder(n, beta_1):
    return np.concatenate([[0.0], np.geomspace(beta_1, 1.0, n - 1)])


def _respace_ladder(betas, rejection, n_new):
    """Ladder with equal estimated rejection per pair (Syed et al. 2021).

    The cumulative rejection ``Lambda(beta)`` is known at the current
    temperatures; between them it is interpolated linearly in ``beta`` on
    the first interval and in ``ln beta`` above (the ladders are close to
    geometric). The new temperatures sit at equal steps of ``Lambda``.
    """
    r = np.maximum(np.nan_to_num(np.asarray(rejection, float), nan=1.0), 1e-4)
    cum = np.concatenate([[0.0], np.cumsum(r)])
    targets = np.linspace(0.0, cum[-1], int(n_new))
    i = np.clip(np.searchsorted(cum, targets, side="right") - 1, 0, len(r) - 1)
    f = np.clip((targets - cum[i]) / r[i], 0.0, 1.0)
    lo, hi = betas[i], betas[i + 1]
    new = np.where(i == 0, f * hi,
                   np.exp(np.log(np.maximum(lo, 1e-300))
                          + f * (np.log(hi) - np.log(np.maximum(lo, 1e-300)))))
    new[0], new[-1] = 0.0, 1.0
    return np.maximum.accumulate(new)


def _nearest_slots(new_betas, old_betas):
    """Old slot closest in ln beta to every new slot (slot 0 -> slot 0)."""
    out = np.zeros(len(new_betas), dtype=int)
    lo = np.log(old_betas[1:])
    for k, b in enumerate(new_betas):
        if b > 0:
            out[k] = 1 + int(np.argmin(np.abs(lo - np.log(b))))
    return out


def _assign_bands(betas, band_betas):
    """Preconditioner band per slot: nearest in ln beta (slot 0: none)."""
    lb = np.log(np.asarray(band_betas, float))
    return np.array([-1 if b <= 0 else int(np.argmin(np.abs(lb - np.log(b))))
                     for b in betas])


def _groups(band_of, batch_size):
    """Consecutive slots of one band, in chunks of at most ``batch_size``."""
    groups, cur, cur_band = [], [], None
    for k in range(1, len(band_of)):
        if cur and (band_of[k] != cur_band or len(cur) == batch_size):
            groups.append((cur_band, np.asarray(cur)))
            cur = []
        cur_band = band_of[k]
        cur.append(k)
    if cur:
        groups.append((cur_band, np.asarray(cur)))
    return groups


def _batches(band_of, batch_size, shared=False):
    """Local-move batches ``(band, slots, padded size)``. Per band (``shared``
    False): consecutive slots of one band in chunks of at most ``batch_size``,
    padded by :func:`_padded`. With one shared kernel: the ``n`` replicas in
    ``ceil(n / batch_size)`` equal batches of consecutive slots across band
    boundaries (one compiled size per ladder, padding < 1 replica per batch);
    ``band`` is then the band of the batch's first slot (records only)."""
    if not shared:
        return [(b, idx, _padded(len(idx), batch_size))
                for b, idx in _groups(band_of, batch_size)]
    slots = np.arange(1, len(band_of))
    n = len(slots)
    if n == 0:
        return []
    m = int(np.ceil(n / int(batch_size)))
    size = int(np.ceil(n / m))
    return [(int(band_of[slots[i]]), slots[i:i + size], size) for i in range(0, n, size)]


def _padded(n, batch_size):
    """Batch size used for ``n`` replicas: a multiple of ``batch_size / 4``
    (bounds the number of compiled sizes per band to four)."""
    g = max(1, int(batch_size) // 4)
    return min(int(batch_size), int(np.ceil(n / g)) * g)


def _make_observer(target, batch_size):
    """``observe_all(TH) -> (V, summaries)`` in padded batches (NumPy float64;
    non-finite V as -inf), and the summary names."""
    dtype = _float_dtype()
    ndim = int(target["ndim"])
    V_theta = target["V_theta"]
    A = target.get("summary_matrix")
    names = target.get("summary_names")
    if A is None:
        A = np.eye(ndim)
        names = [f"theta[{i}]" for i in range(ndim)]
    A_j = jnp.asarray(A, dtype=dtype)

    @jax.jit
    def _observe(TH):
        return jax.vmap(V_theta)(TH), jnp.matmul(TH, A_j, precision=_HIGHEST)

    def observe_all(TH):
        n = TH.shape[0]
        V, S = [], []
        for i in range(0, n, batch_size):
            idx = np.arange(i, min(n, i + batch_size))
            # few states (e.g. the refreshed reference state): a smaller padded size
            pidx = np.concatenate([idx, np.full(_padded(len(idx), batch_size) - len(idx), idx[-1])])
            v, s = _observe(TH[pidx])
            V.append(np.asarray(v, dtype=np.float64)[:len(idx)])
            S.append(np.asarray(s, dtype=np.float64)[:len(idx)])
        V = np.concatenate(V)
        return np.where(np.isfinite(V), V, -np.inf), np.concatenate(S)

    return observe_all, list(names)


def _replica_band(band, P_all, bidx):
    """The band's functions bound to replica's own band arrays: ``P_all`` holds
    every band's arrays stacked on a leading axis (shared by the batch),
    ``bidx`` the replica's band (shared kernels; None: ``band`` as it is)."""
    if P_all is None:
        return band
    return _bind_band(band, jax.tree.map(lambda a: a[bidx], P_all))


def _bind_band(band, P):
    """The band's functions with its arrays ``P`` bound (shared kernels: the
    functions come from one band, ``P`` from the replica's band)."""
    if P is None:
        return band
    pb = band["parametric"]
    out = {"to_u": lambda th: pb["to_u"](th, P), "to_theta": lambda u: pb["to_theta"](u, P),
           "tempered": lambda u, b: pb["tempered"](u, b, P)}
    if pb.get("parts") is not None:
        out["parts"] = lambda u: pb["parts"](u, P)
    else:
        out["log_ref"], out["V"] = (lambda u: pb["log_ref"](u, P)), (lambda u: pb["V"](u, P))
    return out


def _band_logdens(band, b):
    """Tempered log density ``log_ref(u) + b V(u)`` of one band's coordinates."""
    tempered = band.get("tempered")       # one transform evaluation for both parts
    if tempered is not None:
        return lambda u: tempered(u, b)
    log_ref, V = band["log_ref"], band["V"]
    return lambda u: log_ref(u) + b * V(u)


def _band_parts(band):
    """``u -> (log_ref(u), V(u))`` of one band (one transform evaluation when
    the band provides ``parts``)."""
    parts = band.get("parts")
    if parts is not None:
        return parts
    log_ref, V = band["log_ref"], band["V"]
    return lambda u: (log_ref(u), V(u))


def _restraint(theta, bias_p, cv):
    """Per-lane CV bias ``B(s) = -1/2 sum_j kappa_j (s_j - c_j)^2`` on the
    linear CVs ``s = theta @ cv`` (physical ``theta``); ``bias_p = (c,
    kappa)``, one row per lane. A function of the state only, so it is the
    same factor ``exp(B)`` in every coordinate system."""
    c, kappa = bias_p
    s = jnp.matmul(theta, cv, precision=_HIGHEST)
    return -0.5 * jnp.sum(kappa * (s - c) ** 2)


def _restraint_np(S_cv, c, kappa):
    """:func:`_restraint` from recorded CV values (NumPy; rows = states)."""
    return -0.5 * np.sum(np.asarray(kappa) * (np.asarray(S_cv) - np.asarray(c)) ** 2, axis=-1)


def _region_score(x, R, xp=jnp):
    """Scores of a frozen region's constraints at features ``x`` (``(..., F)``:
    the summaries and ``V``): ``z^T Q z + w . z + c`` per constraint, ``z =
    (x - mu) / sd``; ``R`` holds stacked ``mu, sd`` ``(k, F)``, ``Q`` ``(k, F,
    F)``, ``w`` ``(k, F)``, ``c`` ``(k,)`` and ``side`` ``(k,)``. Returns
    ``side * score`` ``(..., k)``: inside where every entry is > 0."""
    z = (x[..., None, :] - R["mu"]) / R["sd"]
    if xp is jnp:
        q = jnp.einsum("...kf,kfg,...kg->...k", z, R["Q"], z, precision=_HIGHEST)
    else:
        q = np.einsum("...kf,kfg,...kg->...k", z, R["Q"], z)
    return R["side"] * (q + xp.sum(R["w"] * z, axis=-1) + R["c"])


def _region_term(theta, v, R):
    """``ln 1_R``: 0 inside the frozen region, ``-inf`` outside, as a constant
    for the gradient (the dynamics feel the unrestricted density; states
    outside have zero density, so the Metropolis step, the multinomial NUTS
    weights and the slice moves never take them). Features: ``theta @
    summary`` and ``V`` (both computed by the lane density anyway)."""
    s = jnp.matmul(theta, R["summary"], precision=_HIGHEST)
    x = jnp.concatenate([s, jnp.reshape(v, (1,)).astype(s.dtype)])
    inside = jnp.all(_region_score(x, R) > 0)
    return jax.lax.stop_gradient(jnp.where(inside, 0.0, -jnp.inf).astype(s.dtype))


def _region_inside_np(S, V, R):
    """Host check of :func:`_region_term` from recorded summaries ``S``
    ``(n, n_summ)`` and ``V`` ``(n,)``: True inside (non-finite V: outside)."""
    x = np.concatenate([np.asarray(S, dtype=np.float64),
                        np.asarray(V, dtype=np.float64)[:, None]], axis=1)
    Rn = {k: np.asarray(v, dtype=np.float64) for k, v in R.items() if k != "summary"}
    with np.errstate(invalid="ignore"):
        sc = _region_score(x, Rn, xp=np)
    return np.all(sc > 0, axis=-1) & np.isfinite(np.asarray(V, dtype=float))


def region_constraint(model, kind, side):
    """One constraint of a frozen region from a fitted two-class
    discriminant on standardized features (summaries + V; e.g. the FR1b
    cells): ``kind="lda"``: ``model = {mu, sd, w, thr}`` (class 1 where
    ``z . w > thr``); ``kind="qda"``: ``model = {mu, sd, cl}`` with ``cl[k] =
    (mean_k, precision_k, logdet_k, log_prior_k)`` (class 1 where its
    Gaussian log score is larger). ``side`` +1 keeps class 1, -1 class 0.
    Returns a dict for ``replica_exchange(region={"constraints": [...]})``."""
    mu, sd = np.asarray(model["mu"], float), np.asarray(model["sd"], float)
    F = mu.size
    if kind == "lda":
        Q, w, c = np.zeros((F, F)), np.asarray(model["w"], float), -float(model["thr"])
    elif kind == "qda":
        (m0, P0, l0, p0), (m1, P1, l1, p1) = [tuple(np.asarray(a, float) for a in cl)
                                              for cl in model["cl"]]
        Q = -0.5 * (P1 - P0)
        w = P1 @ m1 - P0 @ m0
        c = float(-0.5 * (m1 @ P1 @ m1 - m0 @ P0 @ m0) - 0.5 * (l1 - l0) + (p1 - p0))
    else:
        raise ValueError("region_constraint: kind must be 'lda' or 'qda'")
    if side not in (1, -1):
        raise ValueError("region_constraint: side must be +1 or -1")
    return {"mu": mu, "sd": sd, "Q": Q, "w": w, "c": c, "side": float(side)}


def _lane_logdens(band, b, bias_p=None, cv=None, region=None):
    """A lane's target density in the band's coordinates: the tempered
    density, times the lane's CV bias when it has one, times the frozen
    region's indicator when the run has one (:func:`_region_term`)."""
    base = _band_logdens(band, b)
    if bias_p is None and region is None:
        return base
    to_theta = band["to_theta"]
    if region is None:
        return lambda u: base(u) + _restraint(to_theta(u), bias_p, cv)
    parts = _band_parts(band)

    def f(u):
        a, v = parts(u)
        th = to_theta(u)
        lp = a + b * v + _region_term(th, v, region)
        return lp if bias_p is None else lp + _restraint(th, bias_p, cv)
    return f


def _lane_args(rest, biased, parametric):
    """Split a kernel's trailing arguments: the lane's bias arrays (when the
    kernel was built with CVs), then the stacked band arrays and the lane's
    band index (parametric kernels)."""
    i = 0
    bias_p = None
    if biased:
        bias_p, i = rest[0], 1
    if parametric:
        return bias_p, rest[i], rest[i + 1]
    return bias_p, None, None


def _lane_axes(biased, parametric):
    """vmap axes of the trailing kernel arguments (see :func:`_lane_args`)."""
    return ((0,) if biased else ()) + ((None, 0) if parametric else ())


def _transport_maps(kind):
    """``(forward, inverse)`` of one slot's map ``A`` in the common
    coordinates, as functions ``(S, static, z) -> w`` / ``(S, static, w) ->
    z`` of the slot's arrays ``S`` (a dict) and the family's shared arrays.

    ``"affine"``: ``A(z) = m + sig * (z + U C U^T z)``, ``S = {m, sig, C,
    Ci}`` with ``(I + C)^-1 = I + Ci``, static ``U``. ``"blocks"``: per
    pixel ``A(z)_p = mu_p + G_p z_p`` on the pixel blocks ``static[p]``
    (indices into ``w``; the coordinates outside every block, e.g. shared
    parameters, are left as they are), ``S = {mu, F, G}`` with ``F_p =
    G_p^-1``."""
    mm = lambda a, b: jnp.matmul(a, b, precision=_HIGHEST)
    if kind == "affine":
        def fwd(S, U, z):
            return S["m"] + S["sig"] * (z + mm(U, mm(S["C"], mm(U.T, z))))

        def inv(S, U, w):
            v = (w - S["m"]) / S["sig"]
            return v + mm(U, mm(S["Ci"], mm(U.T, v)))
    elif kind == "blocks":
        def fwd(S, idx, z):
            zb = jnp.einsum("pjk,pk->pj", S["G"], z[idx], precision=_HIGHEST)
            return z.at[idx].set(S["mu"][idx] + zb)

        def inv(S, idx, w):
            wb = jnp.einsum("pjk,pk->pj", S["F"], (w - S["mu"])[idx], precision=_HIGHEST)
            return w.at[idx].set(wb)
    else:
        raise ValueError(f"transport: unknown map kind {kind!r}")
    return fwd, inv


def _make_transport_pairs(band, kind="affine"):
    """Vmapped transport swap proposal for neighbour pairs, in the common
    coordinates ``w`` of ``band`` (``jax_pt_transport``). Per pair: physical
    states ``x`` (slot ``i``) and ``y`` (slot ``j``), the pair's two maps
    ``Si``, ``Sj`` (dicts, :func:`_transport_maps`; from
    ``jax_pt_transport.transport_pair_arrays``), temperatures, and the
    family's shared arrays ``static``. With ``T = A_j A_i^-1`` the proposal is
    ``x' = T^-1 (y)`` at slot ``i`` and ``y' = T(x)`` at slot ``j``; ``ln r =
    l_i(T^-1 y) + l_j(T x) - l_i(x) - l_j(y)``, ``l_k(w) = log_ref(w) +
    beta_k V(w)`` the tempered density in ``w`` (band Jacobian included;
    the maps are affine, so their determinants cancel). ``Si = Sj`` gives
    the plain swap. Returns ``(ln r, theta for slot i,
    theta for slot j)``; non-finite ``ln r`` as ``-inf``."""
    parts = _band_parts(band)
    to_u, to_theta = band["to_u"], band["to_theta"]
    fwd, inv = _transport_maps(kind)

    def one(x, y, Si, Sj, bi, bj, static):
        wx, wy = to_u(x), to_u(y)
        wx2 = fwd(Sj, static, inv(Si, static, wx))          # T(x) -> slot j
        wy2 = fwd(Si, static, inv(Sj, static, wy))          # T^-1(y) -> slot i
        ax, vx = parts(wx)
        ay, vy = parts(wy)
        ax2, vx2 = parts(wx2)
        ay2, vy2 = parts(wy2)
        logr = (ax2 + bj * vx2) + (ay2 + bi * vy2) - (ax + bi * vx) - (ay + bj * vy)
        logr = jnp.where(jnp.isfinite(logr), logr, -jnp.inf)
        return logr, to_theta(wy2), to_theta(wx2)

    return jax.jit(jax.vmap(one, in_axes=(0, 0, 0, 0, 0, 0, None)))


def _coordinate_band(target, coords):
    """The band whose coordinates a transport family uses: ``("band", c)``
    (a preconditioner band) or ``("coordinate_band", c)`` (scene targets:
    band ``c``'s amplitude map without its linear preconditioner)."""
    what, c = coords[0], int(coords[1])
    pool = target["bands"] if what == "band" else target.get("coordinate_bands")
    if pool is None or c >= len(pool):
        raise ValueError(f"transport: the target has no {what} {c}")
    return pool[c]


def _metric_maps(sig, U, s):
    """Adapted metric as a linear change of coordinates on top of a band's:
    ``u = sig * (z + U (s * U^T z))`` (``U`` orthonormal columns, ``s =
    sqrt(lambda) - 1``), i.e. inverse mass matrix ``diag(sig) (I + U (Lambda -
    I) U^T) diag(sig)`` in the band coordinates. Constant Jacobian. ``U``
    with zero columns and ``sig = 1``: the identity."""
    def proj(v, c):
        return v + jnp.matmul(U, c * jnp.matmul(U.T, v, precision=_HIGHEST),
                              precision=_HIGHEST)
    s_inv = 1.0 / (1.0 + s) - 1.0
    return (lambda z: sig * proj(z, s)), (lambda u: proj(u / sig, s_inv))


def _finish_local(key, theta, b, slice_cfg, V_theta, band, collect, summary=None,
                  bias_p=None, cv=None, region=None):
    """Collective slice moves after the gradient-based transitions. Extra
    outputs: the state before the slice moves (to separate the kernel's
    displacement from the slice moves'); ``V`` and the summaries ``theta @
    summary`` at the end state (for the swaps and records; with slice moves,
    ``V`` comes from their last accepted evaluation, so it costs nothing
    extra); with ``collect`` the end state in the band's coordinates and the
    gradient of the slot's tempered density there (metric adaptation
    statistics); last, the number of slice-line density evaluations (0
    without slice moves; emulator table preparation not included).

    With ``slice_cfg["prepare"]`` (emulator conditional tables; only set when
    no slice pattern moves a shared parameter) the tables are evaluated once
    at the start and reused by every slice trial. ``slice_cfg["shared"]``
    (``{"patterns", "n_per"}``, optional): a second slice sweep along shared
    parameters after the spatial one, with the full ``V`` (no tables).
    ``bias_p`` / ``cv``: the lane's CV bias (:func:`_restraint`), part of the
    slice moves' density and of the collected gradient; ``V`` stays
    unbiased. ``region``: the frozen region's indicator in the slice moves'
    density (:func:`_region_term`)."""
    theta_kernel = theta
    if slice_cfg is not None:
        from ..fitting.jax_sampling import _slice_sweep
        phys_ref = slice_cfg["phys_log_ref"]
        prepare = slice_cfg.get("prepare")
        if prepare is not None:
            tables = prepare(theta)
            V_fn = lambda th: slice_cfg["V_tables"](th, tables)
        else:
            V_fn = V_theta

        def dens(th):
            v = V_fn(th)
            lp = phys_ref(th) + b * v
            if bias_p is not None:
                lp = lp + _restraint(th, bias_p, cv)
            if region is not None:
                lp = lp + _region_term(th, v, region)
            return lp, v

        sh = slice_cfg.get("shared")
        k_sp, k_sh = jax.random.split(key) if sh is not None else (key, None)
        theta, _, _, (_, V_end), n_eval = _slice_sweep(
            k_sp, theta, slice_cfg["patterns"], slice_cfg["n_per"], dens, slice_cfg["lo"],
            slice_cfg["hi"], slice_cfg["width"], slice_cfg["max_steps"], has_aux=True,
            count=True)
        if sh is not None:
            # shared-parameter slice moves (one unit pattern per free shared parameter, prior
            # scale): a shared change invalidates the emulator's conditional tables, so these
            # lines use the full V
            def dens_full(th):
                v = V_theta(th)
                lp = phys_ref(th) + b * v
                if bias_p is not None:
                    lp = lp + _restraint(th, bias_p, cv)
                if region is not None:
                    lp = lp + _region_term(th, v, region)
                return lp, v

            theta, _, _, (_, V_end), n_sh = _slice_sweep(
                k_sh, theta, sh["patterns"], sh["n_per"], dens_full, slice_cfg["lo"],
                slice_cfg["hi"], slice_cfg["width"], slice_cfg["max_steps"], has_aux=True,
                count=True)
            n_eval = n_eval + n_sh
    else:
        V_end = V_theta(theta)
        n_eval = jnp.zeros((), jnp.int32)
    S_end = theta if summary is None else jnp.matmul(theta, summary, precision=_HIGHEST)
    extra = (theta_kernel, V_end, S_end)
    if not collect:
        return theta, extra + (n_eval,)
    u = band["to_u"](theta)
    return theta, extra + (u, jax.grad(_lane_logdens(band, b, bias_p, cv, region))(u), n_eval)


def _make_local_kernel(band, slice_cfg, V_theta, n_local, max_tree_depth, ndim, dtype,
                       collect=False, parametric=False, summary=None, cv=None, region=None):
    """Vmapped local move for one preconditioner band: ``n_local`` NUTS
    transitions on ``log_ref(u) + beta V(u)`` from the physical state (in the
    replica's adapted metric, :func:`_metric_maps`), then optional collective
    slice moves in physical coordinates. ``parametric``: one kernel for every
    band with the same structure; last arguments: every band's arrays stacked
    (shared by the batch) and each replica's band index, so a batch can mix
    bands. ``cv`` ``(ndim, m)``: the kernel takes each lane's restraint
    ``(c, kappa)`` (``(m,)`` each) after the metric arrays and samples the
    tempered density times ``exp(B(theta @ cv))`` (:func:`_restraint`).
    ``region``: every lane samples the density restricted to the frozen
    region (:func:`_region_term`; points outside get zero multinomial
    weight)."""
    imm = jnp.ones(ndim, dtype=dtype)
    biased = cv is not None

    def one(key, theta, eps, b, sig, U, s, *rest):
        bias_p, P_all, bidx = _lane_args(rest, biased, parametric)
        bd = _replica_band(band, P_all, bidx)
        to_u, to_theta = bd["to_u"], bd["to_theta"]
        fwd, inv = _metric_maps(sig, U, s)
        logdens = _lane_logdens(bd, b, bias_p, cv, region)
        lz = lambda z: logdens(fwd(z))
        kernel = blackjax.nuts(lz, eps, imm, max_num_doublings=int(max_tree_depth))
        state = blackjax.mcmc.nuts.init(inv(to_u(theta)), lz)
        k_nuts, k_slice = jax.random.split(key)

        def body(carry, k):
            st, acc, nl, dv = carry
            st, info = kernel.step(k, st)
            return (st, acc + info.acceptance_rate,
                    nl + info.num_integration_steps.astype(jnp.int32),
                    dv | info.is_divergent), None

        init = (state, jnp.zeros((), dtype), jnp.zeros((), jnp.int32),
                jnp.zeros((), bool))
        (state, acc, nl, dv), _ = jax.lax.scan(
            body, init, jax.random.split(k_nuts, int(n_local)))
        theta, extra = _finish_local(k_slice, to_theta(fwd(state.position)), b, slice_cfg,
                                     V_theta, bd, collect, summary, bias_p, cv, region)
        return (theta, acc / n_local, nl, dv) + extra

    return jax.jit(jax.vmap(one, in_axes=(0,) * 7 + _lane_axes(biased, parametric)))


def _make_hmc_kernel(band, slice_cfg, V_theta, n_local, dtype, collect=False,
                     parametric=False, summary=None, per_lane=False, cv=None, region=None):
    """Like :func:`_make_local_kernel`, with ``n_local`` fixed-length HMC
    transitions: fresh momentum, ``L`` leapfrog steps (one ``L`` for the
    whole batch, so no replica waits for another), Metropolis correction on
    the Hamiltonian. ``L`` is an argument (no recompilation when it
    changes); exact for any ``L`` chosen independently of the state.
    ``per_lane``: ``L`` per replica (simulated tempering, where a batch mixes
    the whole ladder); the batch runs to its largest ``L``, finished lanes
    masked. ``cv``: per-lane CV restraints as in :func:`_make_local_kernel`.
    ``region``: the frozen region (an end state outside is rejected; the
    trajectory may pass outside, and is then flagged divergent)."""
    biased = cv is not None

    def one(key, theta, eps, b, L, sig, U, s, *rest):
        bias_p, P_all, bidx = _lane_args(rest, biased, parametric)
        bd = _replica_band(band, P_all, bidx)
        to_u, to_theta = bd["to_u"], bd["to_theta"]
        fwd, inv = _metric_maps(sig, U, s)
        logdens = _lane_logdens(bd, b, bias_p, cv, region)
        vg = jax.value_and_grad(lambda z: logdens(fwd(z)))
        z = inv(to_u(theta))
        lp, g = vg(z)
        k_hmc, k_slice = jax.random.split(key)

        def body(carry, k):
            z, lp, g, acc, nl, dv = carry
            k_p, k_u = jax.random.split(k)
            p0 = jax.random.normal(k_p, z.shape, dtype=z.dtype)
            H0 = -lp + 0.5 * jnp.sum(p0 * p0)

            def leap(i, c):
                z, p, lp, g, err = c
                p = p + 0.5 * eps * g
                z = z + eps * p
                lp, g = vg(z)
                p = p + 0.5 * eps * g
                e = (-lp + 0.5 * jnp.sum(p * p)) - H0
                return z, p, lp, g, jnp.maximum(err, jnp.where(jnp.isnan(e), jnp.inf, e))

            z1, p1, lp1, g1, err = jax.lax.fori_loop(
                0, L, leap, (z, p0, lp, g, jnp.zeros((), z.dtype)))
            dH = (-lp1 + 0.5 * jnp.sum(p1 * p1)) - H0
            dH = jnp.where(jnp.isnan(dH), jnp.inf, dH)
            take = jnp.log(jax.random.uniform(k_u, dtype=z.dtype)) < -dH
            z = jnp.where(take, z1, z)
            lp = jnp.where(take, lp1, lp)
            g = jnp.where(take, g1, g)
            # divergent as in BlackJAX NUTS: energy error > 1000 at any point
            # of the trajectory (not only at its end)
            return (z, lp, g, acc + jnp.exp(jnp.minimum(0.0, -dH)), nl + L,
                    dv | (err > 1000.0)), None

        init = (z, lp, g, jnp.zeros((), dtype), jnp.zeros((), jnp.int32),
                jnp.zeros((), bool))
        (z, lp, g, acc, nl, dv), _ = jax.lax.scan(
            body, init, jax.random.split(k_hmc, int(n_local)))
        theta, extra = _finish_local(k_slice, to_theta(fwd(z)), b, slice_cfg, V_theta,
                                     bd, collect, summary, bias_p, cv, region)
        return (theta, acc / n_local, nl, dv) + extra

    return jax.jit(jax.vmap(one, in_axes=(0, 0, 0, 0, 0 if per_lane else None, 0, 0, 0)
                            + _lane_axes(biased, parametric)))


def _make_mams_kernel(band, slice_cfg, V_theta, n_local, dtype, collect=False,
                      parametric=False, summary=None, per_lane=False, cv=None, region=None):
    """Like :func:`_make_hmc_kernel`, with Metropolis-adjusted microcanonical
    (isokinetic) dynamics (MAMS; Robnik, Cohn-Gordon & Seljak 2025): the
    velocity has unit norm, a full refresh per trajectory, leapfrog
    ``B(eps/2) A(eps) B(eps/2)`` with the ESH velocity update (as in
    BlackJAX's ``esh_dynamics_momentum_update_one_step``), and Metropolis
    correction on ``-ln p`` plus the accumulated kinetic-energy change.
    ``eps`` is in HMC-equivalent units (distance per step ``eps sqrt(d)``),
    so step sizes, integration times and leapfrog counts are comparable with
    HMC; ``L`` steps for the whole batch (``per_lane``: per replica).
    ``cv``: per-lane CV restraints and ``region`` as in :func:`_make_hmc_kernel`."""
    biased = cv is not None

    def one(key, theta, eps, b, L, sig, U, s, *rest):
        bias_p, P_all, bidx = _lane_args(rest, biased, parametric)
        bd = _replica_band(band, P_all, bidx)
        to_u, to_theta = bd["to_u"], bd["to_theta"]
        fwd, inv = _metric_maps(sig, U, s)
        logdens = _lane_logdens(bd, b, bias_p, cv, region)
        vg = jax.value_and_grad(lambda z: logdens(fwd(z)))
        z = inv(to_u(theta))
        lp, g = vg(z)
        d = z.shape[0]
        step = eps * jnp.sqrt(jnp.asarray(d, z.dtype))
        k_mams, k_slice = jax.random.split(key)

        def esh(u, g, h):
            """Isokinetic velocity update over time ``h``; kinetic-energy change."""
            gn = jnp.linalg.norm(g)
            e = jnp.where(gn > 1e-13, g / jnp.where(gn > 1e-13, gn, 1.0), g)
            ue = jnp.dot(u, e)
            delta = h * gn / (d - 1)
            zeta = jnp.exp(-delta)
            new = e * (1 - zeta) * (1 + zeta + ue * (1 - zeta)) + 2 * zeta * u
            new = new / jnp.linalg.norm(new)
            s_plus = 0.5 * jnp.sum((u + e) ** 2)
            dk = (delta - jnp.log(2.0) + jnp.log(s_plus * (1 - zeta ** 2) + 2 * zeta ** 2)) \
                * (d - 1)
            return new, dk

        def body(carry, k):
            z, lp, g, acc, nl, dv = carry
            k_p, k_u = jax.random.split(k)
            v0 = jax.random.normal(k_p, z.shape, dtype=z.dtype)
            v0 = v0 / jnp.linalg.norm(v0)

            def leap(i, c):
                z, v, lp_i, g, dK, err = c
                v, k1 = esh(v, g, 0.5 * step)
                z = z + step * v
                lp_i, g = vg(z)
                v, k2 = esh(v, g, 0.5 * step)
                dK = dK + k1 + k2
                e = dK - (lp_i - lp)
                return z, v, lp_i, g, dK, jnp.maximum(err, jnp.where(jnp.isnan(e), jnp.inf, e))

            zero = jnp.zeros((), z.dtype)
            z1, _, lp1, g1, dK, err = jax.lax.fori_loop(0, L, leap, (z, v0, lp, g, zero, zero))
            dH = dK - (lp1 - lp)
            # a degenerate velocity update can give a non-finite state with
            # dK = -inf: never accept it
            bad = jnp.isnan(dH) | ~jnp.all(jnp.isfinite(z1)) | ~jnp.isfinite(lp1)
            dH = jnp.where(bad, jnp.inf, dH)
            take = jnp.log(jax.random.uniform(k_u, dtype=z.dtype)) < -dH
            z = jnp.where(take, z1, z)
            lp = jnp.where(take, lp1, lp)
            g = jnp.where(take, g1, g)
            return (z, lp, g, acc + jnp.exp(jnp.minimum(0.0, -dH)), nl + L,
                    dv | (err > 1000.0)), None

        init = (z, lp, g, jnp.zeros((), dtype), jnp.zeros((), jnp.int32),
                jnp.zeros((), bool))
        (z, lp, g, acc, nl, dv), _ = jax.lax.scan(
            body, init, jax.random.split(k_mams, int(n_local)))
        theta, extra = _finish_local(k_slice, to_theta(fwd(z)), b, slice_cfg, V_theta,
                                     bd, collect, summary, bias_p, cv, region)
        return (theta, acc / n_local, nl, dv) + extra

    return jax.jit(jax.vmap(one, in_axes=(0, 0, 0, 0, 0 if per_lane else None, 0, 0, 0)
                            + _lane_axes(biased, parametric)))


def _fit_metric(X, G, rank, cutoff=2.0, max_stretch=30.0, shrinkage=5.0):
    """Metric correction from draws and gradients of one temperature slot
    (Fisher-divergence / nutpie-style estimators), in the band's coordinates.

    Diagonal: ``sig^2 = sqrt(Var x / Var g)``; for a Gaussian this is
    ``sqrt(Sigma_ii / (Sigma^-1)_ii)``, the marginal variance only when the
    coordinates are uncorrelated (a good metric, not a variance estimate: at
    correlation 0.9 it gives 0.44 of the marginal variance). Low rank, in the diagonally scaled coordinates: candidate
    directions are the leading singular vectors of the centred draws
    (stretched directions) and of the centred gradients (squeezed ones), at
    most ``(n - 1) // 2`` in all so that the projected covariances are well
    determined by the ``n`` draws; on their span the covariance ``Sigma``
    solving ``Sigma C_g Sigma = C_x`` (the matrix geometric mean of ``C_x``
    and ``C_g^{-1}``, exact for a Gaussian on an invariant subspace); its
    eigenvalues further than ``cutoff`` from 1 (at most ``rank``, largest
    ``|ln lambda|`` first) give ``U`` and ``lambda``. Regularized toward the
    current coordinates in log space: ``ln sig`` and ``ln lambda`` scaled
    by ``n / (n + shrinkage)`` (no bias toward 1 that grows with the
    stretch, unlike shrinking the covariances), ``sig`` and
    ``sqrt(lambda)`` clipped to ``[1/max_stretch, max_stretch]``.

    Returns ``(sig (d,), U (d, rank), s (rank,), info)`` with ``s = sqrt(lambda)
    - 1`` (zero-padded columns are inert).
    """
    X = np.asarray(X, dtype=np.float64)
    G = np.asarray(G, dtype=np.float64)
    n, d = X.shape
    w = n / (n + float(shrinkage))
    xc, gc = X - X.mean(axis=0), G - G.mean(axis=0)
    dof = max(n - 1, 1)
    vx = (xc ** 2).sum(axis=0) / dof
    vg = (gc ** 2).sum(axis=0) / dof
    tiny = 1e-30
    log_sig = 0.25 * w * (np.log(vx + tiny) - np.log(vg + tiny))
    log_sig = np.where((vx > 0) & (vg > 0), log_sig, 0.0)
    sig = np.exp(np.clip(log_sig, -np.log(max_stretch), np.log(max_stretch)))
    U = np.zeros((d, int(rank)))
    s = np.zeros(int(rank))
    info = {"n": n, "sig_min": float(sig.min()), "sig_max": float(sig.max()),
            "eigenvalues": np.zeros(0)}
    r_c = min(2 * int(rank), (n - 1) // 2)
    if rank > 0 and r_c >= 1:
        xt, gt = xc / sig, gc * sig
        r_x = (r_c + 1) // 2
        _, _, Vx = np.linalg.svd(xt, full_matrices=False)
        _, _, Vg = np.linalg.svd(gt, full_matrices=False)
        Q, R = np.linalg.qr(np.concatenate([Vx[:r_x], Vg[:r_c - r_x]]).T)
        Q = Q[:, np.abs(np.diag(R)) > 1e-8]                # (d, m) orthonormal
        m = Q.shape[1]
        px, pg = xt @ Q, gt @ Q
        Cx, Cg = px.T @ px / dof, pg.T @ pg / dof
        Cx += 1e-10 * np.trace(Cx) / m * np.eye(m)
        Cg += 1e-10 * np.trace(Cg) / m * np.eye(m)
        wg, Vgm = np.linalg.eigh(Cg)
        wg = np.maximum(wg, 1e-300)
        Cg_h, Cg_ih = (Vgm * np.sqrt(wg)) @ Vgm.T, (Vgm / np.sqrt(wg)) @ Vgm.T
        wm, Vm = np.linalg.eigh(Cg_h @ Cx @ Cg_h)
        mid = (Vm * np.sqrt(np.maximum(wm, 0.0))) @ Vm.T
        Sig = Cg_ih @ mid @ Cg_ih
        lam, V = np.linalg.eigh(0.5 * (Sig + Sig.T))
        lam = np.exp(np.clip(w * np.log(np.maximum(lam, 1e-300)),
                             -2 * np.log(max_stretch), 2 * np.log(max_stretch)))
        keep = np.flatnonzero((lam > cutoff) | (lam < 1.0 / cutoff))
        keep = keep[np.argsort(-np.abs(np.log(lam[keep])))][:int(rank)]
        r = len(keep)
        U[:, :r] = Q @ V[:, keep]
        s[:r] = np.sqrt(lam[keep]) - 1.0
        info["eigenvalues"] = lam[keep]
    return sig.astype(np.float32), U.astype(np.float32), s.astype(np.float32), info


def _fit_metric_pooled(Xs, Gs, rank, cutoff=2.0, max_stretch=30.0, shrinkage=5.0,
                       holdout=True):
    """One metric from several chains at one temperature (:func:`_fit_metric`
    on their pooled draws and gradients), each chain's draws and gradients
    centred on that chain's own means first.

    Centring per chain keeps offsets between chains (configurations the
    chains stay in) out of the metric: on a mixture of components with a
    common covariance, the matrix geometric mean of the within-chain draw and
    gradient covariances is the within-component scale, whereas pooling raw
    draws adds the offsets to the width. The overall scale of the two
    covariances cancels in the geometric mean, so the degrees of freedom lost
    to the chain means do not matter.

    ``holdout`` (at least 4 chains): the number of low-rank directions is
    chosen on held-out chains. The chains are split in two (alternately); a
    direction fitted on one half counts if its scale on the other half,
    ``sqrt(Var(x.u) / Var(g.u))`` in the fitted diagonal coordinates, lies
    beyond ``cutoff`` on the side it was fitted on; the rank is the smaller of
    the two halves' counts (at most ``rank``). The final fit uses every chain.

    Returns ``(sig, U (d, rank), s (rank,), info)`` as :func:`_fit_metric`;
    ``info`` adds ``n_chains`` and, with ``holdout``, ``holdout_counts`` and
    per half ``(fitted eigenvalues, held-out scales)``.
    """
    Xc = [np.asarray(x, np.float64) - np.asarray(x, np.float64).mean(axis=0) for x in Xs]
    Gc = [np.asarray(g, np.float64) - np.asarray(g, np.float64).mean(axis=0) for g in Gs]
    rank = int(rank)
    r_use, ho = rank, None
    if holdout and rank > 0 and len(Xc) >= 4:
        halves = [np.arange(len(Xc))[h::2] for h in (0, 1)]
        counts, pairs = [], []
        for h in (0, 1):
            fit, other = halves[h], halves[1 - h]
            sg, Uh, _, fi = _fit_metric(np.concatenate([Xc[i] for i in fit]),
                                        np.concatenate([Gc[i] for i in fit]), rank,
                                        cutoff=cutoff, max_stretch=max_stretch,
                                        shrinkage=shrinkage)
            lam_in = np.asarray(fi["eigenvalues"], dtype=float)
            r_h = len(lam_in)
            if r_h == 0:
                counts.append(0)
                pairs.append((lam_in, np.zeros(0)))
                continue
            sg = np.asarray(sg, np.float64)
            P = np.asarray(Uh, np.float64)[:, :r_h]
            px = np.concatenate([Xc[i] for i in other]) / sg @ P
            pg = np.concatenate([Gc[i] for i in other]) * sg @ P
            lam_ho = np.sqrt(np.sum(px ** 2, axis=0) / np.maximum(np.sum(pg ** 2, axis=0), 1e-300))
            ok = np.where(lam_in > 1.0, lam_ho > cutoff, lam_ho < 1.0 / cutoff)
            counts.append(int(ok.sum()))
            pairs.append((lam_in, lam_ho))
        r_use = min(counts + [rank])
        ho = {"holdout_counts": counts, "holdout": pairs}
    sig, U_r, s_r, info = _fit_metric(np.concatenate(Xc), np.concatenate(Gc), r_use,
                                      cutoff=cutoff, max_stretch=max_stretch,
                                      shrinkage=shrinkage)
    U = np.zeros((U_r.shape[0], rank), np.float32)
    s = np.zeros(rank, np.float32)
    U[:, :r_use], s[:r_use] = U_r, s_r
    info = dict(info, n_chains=len(Xc), rank_used=int(len(info["eigenvalues"])))
    if ho is not None:
        info.update(ho)
    return sig, U, s, info


def _settled_hmc_times(tr, eps_fallback, min_sweeps=1):
    """Per-slot integration time ``T = eps x NUTS leapfrog`` from the settled
    NUTS sweeps of one trace: the second half of its NUTS sweeps, and per
    slot only transitions that accepted >= 0.5 without diverging (a
    step-size spike leaves NUTS work counts unrelated to the trajectory
    length). Median per slot; NaN where nothing qualifies. None with fewer
    than ``min_sweeps`` NUTS sweeps. NUTS counts tree-building work, so
    ``T`` is a heuristic HMC length (``hmc_length_scale`` rescales it)."""
    nl = np.asarray(tr.get("n_leapfrog", []), dtype=float)
    if nl.ndim != 2 or len(nl) == 0:
        return None
    hs = tr.get("hmc_steps")
    nuts = (np.all(np.asarray(hs) == 0, axis=1)
            if hs is not None and len(hs) == len(nl) else np.ones(len(nl), bool))
    rows = np.flatnonzero(nuts)
    if rows.size < max(1, int(min_sweeps)):
        return None
    rows = rows[rows.size // 2:]
    ep = tr.get("step_size")
    ep = (np.asarray(ep, dtype=float) if ep is not None and len(ep) == len(nl)
          else np.broadcast_to(np.asarray(eps_fallback, dtype=float), nl.shape))
    ok = np.ones((len(rows), nl.shape[1]), bool)
    acc, dv = tr.get("acceptance"), tr.get("divergent")
    if acc is not None and len(acc) == len(nl):
        ok &= np.nan_to_num(np.asarray(acc, dtype=float)[rows]) >= 0.5
    if dv is not None and len(dv) == len(nl):
        ok &= ~np.asarray(dv, dtype=bool)[rows]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        T = np.nanmedian(np.where(ok, nl[rows] * ep[rows], np.nan), axis=0)
    return np.where(T > 0, T, np.nan)


def _ensure_compilation_cache(verbose):
    """Persistent XLA compilation cache (``~/.cache/spased/jax``) unless the
    user configured one: a band kernel takes ~150 s to compile."""
    try:
        if not jax.config.jax_compilation_cache_dir:
            path = os.path.join(os.path.expanduser("~"), ".cache", "spased", "jax")
            os.makedirs(path, exist_ok=True)
            jax.config.update("jax_compilation_cache_dir", path)
            if verbose:
                print(f"[replica exchange] persistent compilation cache: {path}")
    except Exception:                                   # pragma: no cover
        pass


def _note(msg):
    """Print without breaking an active tqdm bar."""
    try:
        from tqdm.auto import tqdm
        tqdm.write(msg)
    except ImportError:                                  # pragma: no cover
        print(msg, flush=True)


def _ref_weights(Vr, b):
    """Normalized importance weights of reference draws at temperature ``b``."""
    lw = b * Vr
    lw = lw - lw.max()
    w = np.exp(lw)
    return w / w.sum()


def _pair_rejection(Vr, a, b):
    """Exact swap rejection between temperatures ``a < b`` from weighted
    reference draws: ``1 - E min(1, exp((b - a)(V_X - V_Y)))``, ``X ~ pi_a``,
    ``Y ~ pi_b`` independent."""
    wa, wb = _ref_weights(Vr, a), _ref_weights(Vr, b)
    acc = np.exp(np.minimum(0.0, (b - a) * (Vr[:, None] - Vr[None, :])))
    return float(1.0 - wa @ acc @ wb)


def _first_ladder(Vr, n_total, target_rejection, min_ess):
    """Hot rungs placed greedily at the target pair rejection from weighted
    reference draws (while their importance ESS >= ``min_ess``), then a
    geometric fill to 1. Returns ``(betas, n_hot)`` or None when no hot rung
    can be placed (too few finite draws)."""
    Vr = np.asarray(Vr, dtype=np.float64)
    Vr = Vr[np.isfinite(Vr)]
    if Vr.size < 2 * min_ess or n_total < 3:
        return None
    hot, a = [0.0], 0.0
    while len(hot) < n_total - 2:
        if _pair_rejection(Vr, a, 1.0) <= target_rejection:
            break
        lo, hi = (np.log(a) if a > 0 else -690.0), 0.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if _pair_rejection(Vr, a, np.exp(mid)) < target_rejection:
                lo = mid
            else:
                hi = mid
        b = float(np.exp(lo))
        w = _ref_weights(Vr, b)
        if b <= a * (1.0 + 1e-9) or 1.0 / np.sum(w ** 2) < min_ess:
            break
        hot.append(b)
        a = b
    if len(hot) < 2:
        return None
    fill = np.geomspace(hot[-1], 1.0, n_total - len(hot) + 1)[1:]
    return np.concatenate([hot, fill]), len(hot) - 1


_TRACE_KEYS = ("V", "swap_prob", "acceptance", "n_leapfrog", "divergent", "seconds",
               "top_summaries", "move_local", "move_swap", "independence_p", "groups",
               "step_size", "hmc_steps", "local_change", "kernel_change", "hmc_T",
               "swap_prob_plain", "swap_prob_transport", "swap_transport",
               "transport_seconds", "extra_seconds", "slice_evals")


def replica_exchange(target, init_theta=None, n_replicas="auto", initial_replicas=16,
                     target_rejection=0.3, min_replicas=4, max_replicas=256,
                     warmup_rounds=(16, 32, 64, 128), step_adapt_sweeps=64,
                     num_sweeps=1000, n_local=1, initial_step_size=0.05,
                     target_acceptance=None, max_tree_depth=10, batch_size=32,
                     keep_every=10, keep_ladder_every=None, trace_every=5,
                     min_round_trips=10, time_budget=None, checkpoint_path=None,
                     checkpoint_every=50, continue_from=None, result_extras=None,
                     n_reference_draws=1024, min_reference_ess=64,
                     independence=True, independence_min_acceptance=0.02,
                     reestimate_after=(), n_reestimate_states=3,
                     local_kernel="nuts", hmc_length_scale=1.0, hmc_length_quantile=0.75,
                     hmc_jitter=0.5, hmc_calibration_fraction=0.25, hmc_calibration_min=4,
                     hmc_length="nuts", hmc_length_init=float(np.pi / 2),
                     hmc_length_window=10, hmc_length_rate=0.3,
                     metric="fixed", metric_rank=16, metric_window=32, metric_cutoff=2.0,
                     metric_max_stretch=30.0, metric_shrinkage=5.0, metric_pool=False,
                     keep_warmup_states=0,
                     shared_kernel=True, transport="inherit", transport_probability=0.5,
                     exchange=True, extra_move=None, bias="inherit", region="inherit",
                     stop_after_sweeps=None, call_start=None, compilation_cache=True,
                     rng_seed=0, verbose=1):
    """Adaptive non-reversible replica exchange on a generic target.

    Parameters
    ----------
    target : dict
        ``ndim``; ``bands``: list of preconditioner bands, each a dict with
        ``beta`` (> 0, the temperature it was built for), ``to_u`` /
        ``to_theta`` (physical <-> sampling coordinates, JAX), ``log_ref(u)``
        (``ln q`` at ``theta(u)`` plus the log-Jacobian of ``theta(u)``,
        up to a constant) and ``V(u)`` (optional ``tempered(u, beta)``: both
        in one evaluation); ``V_theta(theta)`` (the same ``V`` in physical
        coordinates, used for swaps); ``sample_reference(rng, n)`` -> ``(n,
        ndim)`` independent physical draws from ``q`` (NumPy ``Generator``).
        Optional: ``summary_matrix`` ``(ndim, n_summ)`` and
        ``summary_names`` (default: theta itself); ``slice`` (dict:
        ``patterns``, ``n_per``, ``width``, ``max_steps``, ``lo``, ``hi``,
        ``phys_log_ref(theta)``) for collective slice moves; ``rebuild``
        (callable ``states_by_band -> (bands, extras)``) for
        ``reestimate_after``.
    init_theta : (ndim,) or (k, ndim) array, optional
        Physical starting states for the replicas too cold for the weighted
        reference draws (rows used cyclically). Default: reference draws.
    n_replicas : "auto" or int
        ``"auto"``: after each warmup round ``N = ceil(Lambda /
        target_rejection) + 1``, clipped to ``[min_replicas, max_replicas]``
        (``ladder_capped`` in the result when the cap binds). An int fixes
        ``N``; the temperatures still adapt.
    initial_replicas : int
        ``N`` for the first round with ``"auto"``.
    n_reference_draws, min_reference_ess :
        The first ladder: ``n_reference_draws`` draws from ``q`` with their
        ``V``; hot rungs are placed one by one so that the exact pair
        rejection computed from the importance-weighted draws equals
        ``target_rejection``, as long as the weights at the new rung keep an
        ESS of at least ``min_reference_ess``; the remaining rungs are
        geometric up to 1 (fallback without hot rungs: geometric from
        ``beta_1 = min(0.1, 1 / sd(V))``). Replicas at rungs the weights
        support start from resampled weighted draws, colder ones from
        ``init_theta``. The draws also set the summary scales of the movement
        records (prior sd).
    target_rejection : float
        Rejection per neighbour pair the replica count aims at.
    warmup_rounds : sequence of int
        Sweeps per adaptation round. The ladder is respaced after each round
        from the swap statistics of its *second half* (states and step sizes
        still adapt in the first half).
    step_adapt_sweeps : int
        Sweeps adapting step sizes on the final ladder.
    num_sweeps : int
        Production sweeps (everything frozen).
    n_local : int
        NUTS transitions per replica per sweep.
    batch_size : int
        Maximum replicas evaluated together (GPU memory bound). With one
        shared kernel (``shared_kernel``) the replicas form
        ``ceil(n / batch_size)`` equal batches of consecutive temperatures
        across band boundaries: one compiled size per ladder, padding below
        one replica per batch. Otherwise batches stay within a band, padded
        to a multiple of ``batch_size / 4``.
    keep_every, keep_ladder_every, trace_every : int
        Production storage: the ``beta = 1`` state every ``keep_every``
        sweeps, every replica's state every ``keep_ladder_every`` (None:
        never), every replica's summaries every ``trace_every`` (``V``,
        ``beta = 1`` summaries and movement records every sweep).
    min_round_trips : int
        Fewer production round trips set ``exploration_unresolved``.
    independence : bool
        Independence proposals from ``q`` (``theta' ~ q``, accepted with
        ``min(1, exp(beta (V' - V)))``; one forward evaluation) before the
        local moves: every replica in the first round, then the hottest
        contiguous replicas whose mean acceptance in the previous round was at
        least ``independence_min_acceptance``; frozen for production.
    reestimate_after : sequence of int
        Experimental: warmup round indices after which the target's
        ``rebuild`` re-estimates each band's preconditioner from
        ``n_reestimate_states`` states its replicas visited in the second
        half of that round (physical states are kept; step sizes readapt in
        the following rounds). Must leave at least one ladder round after.
    time_budget : float, optional
        Seconds of wall time for the whole call, counted from
        ``call_start`` (default: entry); checked before every sweep. On
        expiry the run stops with a resumable checkpoint (warmup or
        production) and ``stopped_early``; a single operation in progress
        (a compilation, a preconditioner build) is not interrupted, and the
        overrun is reported (``budget_overrun`` seconds).
    target_acceptance : float, optional
        Dual-averaging target: 0.8 for ``"nuts"`` and ``"hmc"``, 0.9 for
        ``"mams"`` (the MAMS paper's setting) by default.
    local_kernel : {"nuts", "hmc", "mams"}
        Local move of the replicas. ``"nuts"``: batched NUTS (each batch
        waits for its longest tree). ``"hmc"``: fixed-length HMC, one
        leapfrog count per batch, so no replica waits. ``"mams"``:
        fixed-length Metropolis-adjusted microcanonical dynamics
        (:func:`_make_mams_kernel`; step sizes in HMC-equivalent units, same
        length rules as ``"hmc"``; the paper's uniform step-count rule
        corresponds to ``hmc_jitter=1``). For both fixed-length kernels: every warmup phase
        starts with NUTS for ``hmc_calibration_fraction`` of its sweeps (at
        least ``hmc_calibration_min``, default 4; 0: no NUTS sweeps, ``T`` from the latest earlier round with
        NUTS sweeps, interpolated in ``ln beta``), which measure each
        replica's integration time ``T`` (median of step size x NUTS
        leapfrog over the second half of the NUTS sweeps, transitions with
        acceptance >= 0.5 and no divergence); then HMC with step-size
        adaptation restarted from the adapted steps. A transition is
        divergent when the energy error exceeds 1000 anywhere along the
        trajectory. Per batch and sweep the leapfrog count is the
        ``hmc_length_quantile`` of ``hmc_length_scale * T_k / eps_k`` over the
        batch, times ``1 + hmc_jitter * (2 u - 1)``, ``u`` uniform and
        independent of the state; capped at ``2**max_tree_depth - 1``. Exact
        (momentum refreshed, Metropolis-corrected); in production ``T``,
        step sizes and the jitter rule are frozen. Resuming a checkpoint
        with another kernel restarts the step-size adaptation once, centred
        on the steps adapted so far (warmup only); resuming with the same
        kernel keeps the adaptation state. Dual averaging starts at ``mu =
        ln(10 eps)`` only in round 0 (from ``initial_step_size``); every
        later phase re-adapts around its inherited steps (``mu = ln eps``).
    hmc_length : {"nuts", "adapt"}
        Integration times of the fixed-length kernels. ``"nuts"``: calibrated
        from NUTS sweeps (above), times ``hmc_length_scale``. ``"adapt"``: no
        NUTS at all; every slot starts at ``hmc_length_init`` (pi/2, the half
        period of a unit Gaussian in well-whitened coordinates) and after
        every warmup sweep each batch's time moves by
        ``exp(hmc_length_rate * clip(a - 1, -1, 1))``, ``a`` the growth
        exponent of the slower half of the summaries' squared kernel
        displacement with the jittered leapfrog count over the last
        ``hmc_length_window`` sweeps (:func:`adapt_T` in the driver):
        longer while the slow directions still move ballistically, shorter
        once they saturate. Warmup only (frozen for production); a metric
        change keeps the adapted times. ``hmc_length_scale`` is ignored.
    metric : {"fixed", "diag", "lowrank"}
        Mass-matrix adaptation on top of the bands' preconditioners.
        ``"fixed"``: the band coordinates as they are. ``"diag"`` /
        ``"lowrank"``: per temperature slot (statistics belong to slots, not
        to travelling replicas), from the end states of the local moves in
        the second half of each ladder round (at most ``metric_window``
        sweeps) and the gradients of the slot's tempered density there,
        :func:`_fit_metric` fits a diagonal (plus, for ``"lowrank"``, up to
        ``metric_rank`` eigen-directions further than ``metric_cutoff`` from
        1) correction, regularized toward the band coordinates
        (``metric_shrinkage`` pseudo-draws, stretch <= ``metric_max_stretch``).
        Applied from the next phase on (fixed within a phase, frozen after the
        last ladder round, so production is exact); after a respacing each
        slot takes the metric of its nearest old slot in the same band
        (identity otherwise). Fixed-length kernels recalibrate their
        integration times with NUTS sweeps after every metric change
        (``hmc_calibration_min`` sweeps with ``hmc_calibration_fraction=0``,
        otherwise its rule).
        All modes run the same compiled kernels (rank-``metric_rank`` metric
        arrays, zero columns when unused), so switching modes between calls
        does not recompile; changing ``metric_rank`` does.
    metric_pool : bool
        Slots that share a temperature and band (fixed-temperature runs with
        several chains, e.g. dispersed chains quenched to one temperature)
        get one metric, :func:`_fit_metric_pooled` on their buffers: each
        chain's draws and gradients centred on its own means, so offsets
        between chains are not fitted as width, and the low-rank count chosen
        on held-out chains (at most ``metric_rank``). Slots alone at their
        temperature (an exchanging ladder) are fitted per slot as before.
    shared_kernel : bool
        Compile one kernel per kernel kind (and batch size) for all
        preconditioner bands when every band carries a ``parametric`` form
        (``{"P", "signature", "to_u", "to_theta", "tempered", ...}``, the
        functions taking the band's arrays ``P`` as an argument; scene targets
        provide it) and the signatures and array shapes agree: every band's
        ``P`` is stacked and each replica selects its own, so a batch can mix
        bands (see ``batch_size``). Otherwise (or False) one kernel per band.
    transport : "inherit", dict or None
        Transport-assisted swaps (experimental): a temperature-indexed affine
        family from :func:`spased.dev.jax_pt_transport.fit_pt_transport`,
        frozen for the call. Every attempted DEO pair then proposes, with
        probability ``transport_probability`` (fixed, independent of the
        state), the transport swap ``(x, y) -> (T^-1 y, T x)`` of
        :func:`_make_transport_pairs` instead of the plain swap; both are
        exact, so the mixture is. The transported states' ``V`` and summaries
        are recomputed on acceptance. Both acceptance probabilities are
        computed for every attempted pair (``swap_prob_plain``,
        ``swap_prob_transport`` per sweep; ``swap_transport``: which was
        attempted); ``swap_prob`` (respacing, ``Lambda``) is the mixture's
        expected acceptance. Costs four evaluations of the band's density
        (no gradient) per pair, i.e. two per replica, per sweep
        (``transport_seconds``). ``"inherit"``: the family of
        ``continue_from`` if it has one, else none; None: plain swaps only.
    exchange : bool
        False: no swaps (diagnostic for fixed-temperature chains from
        :func:`fixed_temperature_start`): every slot keeps its temperature
        and only the local update runs. In warmup the ladder is then fixed
        (no respacing, no replica count change); ladder rounds still adapt
        step sizes, integration times and the metric.
    extra_move : callable, optional
        An additional move after the local kernels of every sweep (e.g. the
        compensated collective moves of :mod:`spased.dev.jax_compensated`):
        ``extra_move(key, theta, betas, active) -> (theta_new, info)`` with
        ``theta`` the physical states ``(N, ndim)`` (device array), ``betas``
        and ``active`` (False for slot 0, which must not change) per slot.
        Each replica's update must leave its tempered target
        ``q * exp(beta * V)`` invariant. Changed replicas are observed again
        (V and summaries). ``info`` (any picklable value) is recorded per
        production sweep in ``extra_info``, its seconds in ``extra_seconds``
        (also in warmup traces). Not part of the checkpoint: pass the same
        callable when continuing. With it, every sweep draws one more JAX
        key, so runs with and without it follow different random streams.
    bias : "inherit", dict or None
        Per-slot restraints on linear CVs (umbrella windows; fixed-temperature
        runs only, ``exchange=False``): ``{"cv": summary column indices (m,),
        "center": (N, m), "kappa": (N, m)}``, or with ``"cv_weights"``
        ``(n_summaries, m)`` in place of ``"cv"`` for CVs that combine
        summaries (``s = summaries @ cv_weights``). Slot ``k`` samples ``q
        exp(beta_k V) exp(B_k(s))`` with ``s = theta @ A @ cv_weights`` (``A``
        the target's summary matrix, physical ``theta``; column indices are
        one-hot weights) and ``B_k(s) = -1/2
        sum_j kappa_kj (s_j - c_kj)^2``; slot 0 (the reference) must have
        ``kappa = 0``. The restraint enters the kernels as per-lane arrays
        (one compiled kernel for every window), the slice moves, the metric
        statistics and the independence proposals; recorded ``V`` stays
        unbiased, and the summaries carry the CVs, so the windows can be
        reweighted afterwards (:mod:`spased.dev.jax_umbrella`). Stored in the result
        (``"bias"``); ``"inherit"``: the bias of ``continue_from`` (none for
        a fresh run). Not with swaps, transport or ``extra_move``.
    region : "inherit", dict or None
        A frozen region (hierarchical weights: restricted ladders): every slot
        but slot 0 samples its tempered density restricted to ``{theta: all
        constraints > 0}`` (``{"constraints": [...]}``, each from
        :func:`region_constraint`: a quadratic score on the standardized
        features ``(theta @ A, V)``, the target's summaries and ``V`` as
        recorded). The indicator is part of every kernel's lane density and
        of the slice moves' (states outside have zero density, so a
        Metropolis step, NUTS's multinomial weights and the slice shrinkage
        never take them; the gradient is the unrestricted one; tested with
        HMC + slice moves, the production configuration), and of the
        independence proposals; a swap moves slot 0's (unrestricted
        reference) state into slot 1 only when it lies inside (a host-side
        float64 check: near the boundary the float32 lane densities of
        different bands may disagree at rounding level, counted in
        ``region_outside``). Round trips and tours are counted between the
        ladder's own ends (slot 1 and the top). Needs
        ``continue_from`` with every slot >= 1 inside (e.g.
        :func:`fixed_temperature_start` from member states). Not with
        transport or ``extra_move``. Stored in the result (``"region"``;
        ``"inherit"``: the region of ``continue_from``); ``region_outside``
        counts host-side states found outside (float32 rounding at the
        boundary; should stay 0).
    keep_warmup_states : int
        If > 0, every ``keep_warmup_states``-th sweep of each ladder round's
        second half keeps every slot's physical state after the local moves
        (before swaps) in ``rounds[i]["slot_states"]`` ``(n_kept, N, ndim)``
        float32, with ``slot_state_sweeps`` (e.g. for evaluating transport
        maps on held-out states; ~N x ndim x 4 bytes per kept sweep).
    stop_after_sweeps : int, optional
        Stop (resumably) after this many sweeps in this call.
    checkpoint_path : str, optional
        Pickle the result there after each warmup round, every
        ``checkpoint_every`` sweeps and when stopping.
    continue_from : dict, optional
        A previous result or checkpoint, in warmup or production: continue
        exactly where it stopped (``num_sweeps`` production sweeps after
        warmup ends).
    compilation_cache : bool
        Turn on JAX's persistent compilation cache when none is configured.
    result_extras : dict, optional
        Added to every result and checkpoint.

    Returns
    -------
    dict
        ``betas``, ``step_size``, ``band_of_slot``, ``first_ladder``,
        ``rounds`` (per warmup round: ladder, second-half ``rejection`` and
        ``attempts`` per pair, ``Lambda``, step sizes, acceptance, leapfrog
        (mean and 90th percentile per slot), median local and swap movement
        per slot, ``frozen_fraction``, ``independence_acceptance``, seconds,
        and ``trace``: every sweep's records), ``timing`` (``setup``,
        ``compile``, ``warmup``, ``production``, ``reestimation`` seconds),
        ``rejection`` (production, per pair), ``Lambda``, ``round_trips``,
        ``tours`` and ``tour_sweeps``; per production sweep ``V`` (n, N),
        ``identity``, ``acceptance``, ``n_leapfrog``, ``divergent``,
        ``swap_prob``, ``move_local`` / ``move_swap`` (RMS change of the
        summaries in reference-sd units by the local update / by swaps, per
        slot), ``local_change`` / ``kernel_change`` (per slot and summary, in
        reference-sd units: the complete local update, i.e. independence
        proposal, kernel and slice moves, and the gradient-based kernel
        alone), ``independence_p``, ``groups`` (per group call: band, padded
        size, replicas, max leapfrog, seconds, compiled, kernel kind,
        configuration ``"kernel|metric|slices on/off"``), ``top_summaries``,
        ``lockstep_efficiency``, ``seconds``; ``summaries``; ``samples``
        with ``sample_sweeps``; ``ladder_samples`` with ``ladder_sweeps``;
        ``exploration_unresolved`` and ``unresolved_reasons``; ``state``
        (for ``continue_from``); ``stopped_early``.
    """
    lvl = verbosity(verbose)
    call_start = time.time() if call_start is None else float(call_start)
    if compilation_cache:
        _ensure_compilation_cache(lvl >= 2)
    dtype = _float_dtype()
    ndim = int(target["ndim"])
    bands = list(target["bands"])
    band_betas = np.array([float(b["beta"]) for b in bands])
    if np.any(band_betas <= 0):
        raise ValueError("replica_exchange: preconditioner bands need beta > 0")
    V_theta = target["V_theta"]
    batch_size = int(batch_size)
    # jitted kernels are kept in the target ("_compiled"): a target reused
    # across calls (run_replica_exchange keeps one per session) skips
    # recompilation for shapes it has already run
    cache = target.setdefault("_compiled", {})

    def cached(key, make):
        if key not in cache:
            cache[key] = make()
        return cache[key]

    observe_all, names = cached(("observer", batch_size),
                                lambda: _make_observer(target, batch_size))
    A_sum = target.get("summary_matrix")
    A_sum = np.eye(ndim) if A_sum is None else np.asarray(A_sum, dtype=np.float64)
    A_dev = jnp.asarray(A_sum, dtype=dtype)       # V and summaries come out of the local kernels
    # ---- per-slot CV restraints (umbrella windows) ---------------------------
    if isinstance(bias, str):
        if bias != "inherit":
            raise ValueError("bias must be 'inherit', a dict or None")
        bias = (continue_from or {}).get("bias")
    bias_rec, cv_dev, cv_key = None, None, None
    if bias is not None:
        if exchange:
            raise ValueError("bias: restrained windows are fixed-temperature runs "
                             "(exchange=False, from a fixed-temperature start)")
        if extra_move is not None:
            raise ValueError("bias: not with extra_move (it would ignore the restraint)")
        bias_rec = {}
        if bias.get("cv_weights") is not None:
            # CVs as linear combinations of the summaries, s = summaries @ cv_weights
            # (e.g. jax_umbrella.quench_direction); the recorded summaries carry them
            Wcv = np.asarray(bias["cv_weights"], dtype=np.float64)
            Wcv = Wcv[:, None] if Wcv.ndim == 1 else Wcv
            if Wcv.ndim != 2 or Wcv.shape[0] != A_sum.shape[1] or not np.all(np.isfinite(Wcv)):
                raise ValueError("bias['cv_weights']: finite (n_summaries, m) weights")
        else:
            cv_cols = np.atleast_1d(np.asarray(bias["cv"], dtype=int))
            if cv_cols.min() < 0 or cv_cols.max() >= A_sum.shape[1]:
                raise ValueError("bias['cv']: summary column indices out of range")
            Wcv = np.eye(A_sum.shape[1])[:, cv_cols]
            bias_rec["cv"] = cv_cols
        b_c = np.atleast_2d(np.asarray(bias["center"], dtype=float))
        b_k = np.atleast_2d(np.asarray(bias["kappa"], dtype=float))
        if b_c.shape != b_k.shape or b_c.shape[1] != Wcv.shape[1]:
            raise ValueError("bias: center and kappa need shape (n_slots, number of CVs)")
        if np.any(b_k < 0) or np.any(b_k[0] != 0):
            raise ValueError("bias: kappa must be >= 0, and 0 at slot 0 (the reference)")
        A_cv = A_sum @ Wcv
        cv_dev = jnp.asarray(A_cv, dtype=dtype)
        cv_key = ("cv", Wcv.shape[1], hash(np.ascontiguousarray(A_cv).tobytes()))
        bias_rec.update(cv_weights=Wcv, center=b_c, kappa=b_k)
        for lab in ("window", "group"):          # chain labels (jax_umbrella), carried along
            if bias.get(lab) is not None:
                bias_rec[lab] = np.asarray(bias[lab], dtype=int)
    # ---- frozen region (restricted ladders) ----------------------------------
    if isinstance(region, str):
        if region != "inherit":
            raise ValueError("region must be 'inherit', a dict or None")
        region = (continue_from or {}).get("region")
    region_rec, reg_dev, reg_np, reg_key = None, None, None, None
    if region is not None:
        if continue_from is None:
            raise ValueError("region: needs continue_from with every slot >= 1 inside the region")
        if extra_move is not None:
            raise ValueError("region: not with extra_move (it would ignore the region)")
        cons = list(region["constraints"])
        if not cons:
            raise ValueError("region: no constraints")
        n_feat = A_sum.shape[1] + 1
        stk = {}
        for k_ in ("mu", "sd", "Q", "w", "c", "side"):
            stk[k_] = np.stack([np.asarray(cc[k_], dtype=np.float64) for cc in cons])
        if (stk["mu"].shape != (len(cons), n_feat) or stk["sd"].shape != stk["mu"].shape
                or stk["Q"].shape != (len(cons), n_feat, n_feat)
                or stk["w"].shape != stk["mu"].shape or np.any(stk["sd"] <= 0)):
            raise ValueError(f"region: constraints on {n_feat} features (the summaries and V)")
        region_rec = {"constraints": [{k_: np.array(cc[k_], copy=True) for k_ in
                                       ("mu", "sd", "Q", "w", "c", "side")} for cc in cons]}
        reg_np = stk
        reg_dev = {k_: jnp.asarray(v_, dtype=dtype) for k_, v_ in stk.items()}
        reg_dev["summary"] = A_dev
        reg_key = ("region", hash(b"".join(np.ascontiguousarray(stk[k_]).tobytes()
                                           for k_ in sorted(stk))))
    extras = dict(result_extras or {})
    reestimate_after = tuple(int(r) for r in (reestimate_after or ()))
    if reestimate_after:
        if "rebuild" not in target:
            raise ValueError("reestimate_after needs a target with 'rebuild'")
        if max(reestimate_after) >= len(tuple(warmup_rounds)) - 1:
            raise ValueError("reestimate_after: leave at least one ladder round after "
                             "the last re-estimation")

    if local_kernel not in ("nuts", "hmc", "mams"):
        raise ValueError("local_kernel must be 'nuts', 'hmc' or 'mams'")
    use_hmc = local_kernel != "nuts"          # a fixed-length kernel (hmc or mams)
    if target_acceptance is None:
        target_acceptance = 0.9 if local_kernel == "mams" else 0.8
    if hmc_length not in ("nuts", "adapt"):
        raise ValueError("hmc_length must be 'nuts' or 'adapt'")
    adapt_len = use_hmc and hmc_length == "adapt"
    if metric not in ("fixed", "diag", "lowrank"):
        raise ValueError("metric must be 'fixed', 'diag' or 'lowrank'")
    # every metric mode runs the same compiled kernels (rank-k metric arrays,
    # zero columns when unused; end states + gradients always returned), so
    # switching modes between calls never recompiles
    adapt = metric != "fixed"                 # collect statistics and fit
    collect = True
    k_rank = int(metric_rank)
    max_L = 2 ** int(max_tree_depth) - 1
    slices_on = "on" if target.get("slice") is not None else "off"
    if lvl >= 1:
        _note(f"[replica exchange] driver revision {DRIVER_REVISION}, local kernel "
              f"{local_kernel}, metric {metric}, slice moves {slices_on}")

    def band_sharing():
        """Every band's arrays stacked on a leading axis when all bands carry
        a parametric form with one structure (one kernel for all bands, each
        replica selecting its band's arrays); else None."""
        if not shared_kernel or len(bands) < 2:
            return None
        par = [b.get("parametric") for b in bands]
        if any(p is None for p in par) or any(p["signature"] != par[0]["signature"]
                                              for p in par):
            return None
        shapes = [jax.tree.map(lambda a: (np.shape(a), str(jnp.asarray(a).dtype)), p["P"])
                  for p in par]
        if any(sh != shapes[0] for sh in shapes):
            return None
        return jax.tree.map(lambda *xs: jnp.stack([jnp.asarray(x) for x in xs]),
                            *[p["P"] for p in par])

    band_P = band_sharing()

    def kernels():
        if band_P is not None:
            k = cached(("nuts", "shared", int(n_local), int(max_tree_depth), k_rank, collect,
                        cv_key, reg_key),
                       lambda: _make_local_kernel(bands[0], target.get("slice"), V_theta,
                                                  int(n_local), max_tree_depth, ndim, dtype,
                                                  collect, parametric=True, summary=A_dev,
                                                  cv=cv_dev, region=reg_dev))
            return [k] * len(bands)
        return [cached(("nuts", i, int(n_local), int(max_tree_depth), k_rank, collect, cv_key,
                        reg_key),
                       lambda b=b: _make_local_kernel(b, target.get("slice"), V_theta,
                                                      int(n_local), max_tree_depth, ndim,
                                                      dtype, collect, summary=A_dev,
                                                      cv=cv_dev, region=reg_dev))
                for i, b in enumerate(bands)]

    def hmc_kernels():
        if not use_hmc:
            return None
        make = _make_mams_kernel if local_kernel == "mams" else _make_hmc_kernel
        if band_P is not None:
            k = cached((local_kernel, "shared", int(n_local), k_rank, collect, cv_key, reg_key),
                       lambda: make(bands[0], target.get("slice"), V_theta, int(n_local),
                                    dtype, collect, parametric=True, summary=A_dev,
                                    cv=cv_dev, region=reg_dev))
            return [k] * len(bands)
        return [cached((local_kernel, i, int(n_local), k_rank, collect, cv_key, reg_key),
                       lambda b=b: make(b, target.get("slice"), V_theta, int(n_local),
                                        dtype, collect, summary=A_dev, cv=cv_dev,
                                        region=reg_dev))
                for i, b in enumerate(bands)]

    if lvl >= 1 and len(bands) > 1:
        _note("[replica exchange] " + ("one compiled kernel per kernel kind for all "
                                       f"{len(bands)} preconditioner bands" if band_P is not None
                                       else "one compiled kernel per preconditioner band"
                                       + (" (bands differ in structure)" if shared_kernel
                                          else "")))
    local_fns = kernels()
    hmc_fns = hmc_kernels()
    seen_shapes = cache.setdefault("shapes", set())    # (kind, band, batch) already run

    # ---- state -------------------------------------------------------------
    warm_state = None
    if continue_from is not None:
        st = dict(continue_from["state"])
        if st.get("phase") not in ("warmup", "production"):
            raise ValueError("continue_from: unknown phase")
        if not np.allclose(np.asarray(continue_from["band_betas"]), band_betas):
            raise ValueError("continue_from: the preconditioner bands differ")
        rng = np.random.default_rng()
        rng.bit_generator.state = st["rng_state"]
        key = jnp.asarray(st["key"])
        # copies throughout: the run updates these in place, and several runs
        # may continue from the same in-memory result
        betas = np.array(continue_from["betas"], dtype=float)
        eps = np.array(continue_from["step_size"], dtype=float)
        TH = jnp.asarray(st["theta"], dtype=dtype)
        if st.get("V") is None:                 # new states (fixed_temperature_start)
            V, S_cur = observe_all(TH)
            V, S_cur = np.array(V, dtype=float), np.array(S_cur, dtype=float)
            sd_ref = np.asarray(st["sd_ref"], dtype=float)
            indep_mask = np.asarray(st["independence_mask"], dtype=bool)
        elif "S" in st:
            V = np.array(st["V"], dtype=float)
            S_cur = np.array(st["S"], dtype=float)
            sd_ref = np.asarray(st["sd_ref"], dtype=float)
            indep_mask = np.asarray(st["independence_mask"], dtype=bool)
        else:                                   # result of an older version
            V = np.array(st["V"], dtype=float)
            _, S_cur = observe_all(TH)
            sd_ref = np.ones(S_cur.shape[1])
            indep_mask = np.zeros(len(betas), bool)
        ident = np.asarray(st["identity"]).copy()
        last_end = np.asarray(st["last_end"]).copy()
        rounds = list(continue_from["rounds"])
        T_hmc = st.get("T_hmc")
        T_hmc = None if T_hmc is None else np.asarray(T_hmc, dtype=float)
        kernel_switched = (continue_from.get("settings", {}).get("local_kernel", "nuts")
                           != local_kernel)
        if kernel_switched and st["phase"] == "production":
            raise ValueError("continue_from: production runs with the kernel it was "
                             "warmed up with (frozen); continue a warmup checkpoint to "
                             "switch local_kernel")
        first_ladder = continue_from.get("first_ladder")
        timing = dict(continue_from.get("timing", {}))
        prev = continue_from
        warmup_end = continue_from.get("warmup_end")
        if st["phase"] == "warmup":
            warm_state = st["warm"]
    else:
        rng = np.random.default_rng(int(rng_seed))
        key = jax.random.PRNGKey(int(rng_seed))
        n0 = (min(int(initial_replicas), int(max_replicas)) if n_replicas == "auto"
              else int(n_replicas))
        if n0 < 3:
            raise ValueError("replica_exchange: need at least 3 replicas")
        n_draw = max(int(n_reference_draws), batch_size)
        if lvl >= 1:
            _note(f"[replica exchange] evaluating V at {n_draw} reference draws "
                  "(first ladder and starts)")
        draws = np.asarray(target["sample_reference"](rng, n_draw))
        Vr, Sr = observe_all(jnp.asarray(draws, dtype=dtype))
        ok = np.isfinite(Vr)
        sd_ref = np.std(Sr[ok], axis=0) if ok.sum() > 1 else np.ones(Sr.shape[1])
        sd_ref = np.where(sd_ref > 0, sd_ref, 1.0)
        fl = _first_ladder(Vr, n0, float(target_rejection), float(min_reference_ess))
        if fl is None:
            sd = float(np.std(Vr[ok])) if ok.sum() > 1 else 0.0
            beta_1 = min(0.1, 1.0 / sd) if sd > 0 else 0.1
            betas, n_hot = _initial_ladder(n0, beta_1), 0
            first_ladder = {"method": "geometric from 1/sd(V)", "beta_1": beta_1}
        else:
            betas, n_hot = fl
            first_ladder = {"method": "reweighted reference draws", "n_hot": n_hot}
        first_ladder["betas"] = betas.copy()
        eps = np.full(n0, float(initial_step_size))
        # starts: resampled weighted draws where the weights support the rung
        starts, n_weighted, cold = [], 0, 0
        if init_theta is not None:
            init_rows = np.atleast_2d(np.asarray(init_theta, dtype=float))
        Vr_ok, draws_ok = Vr[ok], draws[ok]
        for k in range(1, n0):
            w = _ref_weights(Vr_ok, betas[k]) if Vr_ok.size else None
            if w is not None and 1.0 / np.sum(w ** 2) >= float(min_reference_ess):
                starts.append(draws_ok[rng.choice(len(draws_ok), p=w)])
                n_weighted += 1
            elif init_theta is not None:
                starts.append(init_rows[cold % len(init_rows)])
                cold += 1
            else:
                starts.append(np.asarray(target["sample_reference"](rng, 1))[0])
        first_ladder["n_weighted_starts"] = n_weighted
        TH = jnp.asarray(np.concatenate([draws[:1], np.stack(starts)]), dtype=dtype)
        del draws, draws_ok
        V, S_cur = observe_all(TH)
        if not np.all(np.isfinite(V[1:])):
            raise FloatingPointError("replica_exchange: non-finite V at a start")
        ident = np.arange(n0)
        last_end = np.full(n0, -1)
        indep_mask = (np.arange(n0) > 0) if independence else np.zeros(n0, bool)
        T_hmc = None
        kernel_switched = False
        rounds = []
        prev = None
        warmup_end = None
        timing = {}
        if lvl >= 1:
            print(f"[replica exchange] first ladder: {n0} replicas, "
                  + (f"{n_hot} hot rungs from {int(ok.sum())} weighted reference draws "
                     f"(beta {betas[1]:.3g} ... {betas[n_hot]:.3g}), geometric above"
                     if n_hot else f"geometric from beta_1 = {betas[1]:.3g}")
                  + f"; {n_weighted} replicas start from weighted reference draws")
    for k in ("setup", "compile", "warmup", "production", "reestimation"):
        timing.setdefault(k, 0.0)
    if bias_rec is not None and bias_rec["center"].shape[0] != len(betas):
        raise ValueError(f"bias: {bias_rec['center'].shape[0]} rows for {len(betas)} slots")
    if reg_np is not None:
        ins0 = _region_inside_np(S_cur[1:], V[1:], reg_np)
        if not ins0.all():
            raise ValueError(f"region: {int((~ins0).sum())} of the {len(ins0)} slots >= 1 start "
                             "outside the region")

    # ---- adapted metric per slot (identity = the band coordinates) ----------
    def identity_metric(n):
        return {"sig": np.ones((n, ndim), np.float32),
                "U": np.zeros((n, ndim, k_rank), np.float32),
                "s": np.zeros((n, k_rank), np.float32)}

    met, met_version = identity_metric(len(betas)), 0
    met_reset = False                         # coordinates changed at this resume
    if continue_from is not None:
        prev_metric = continue_from.get("settings", {}).get("metric", "fixed")
        if prev_metric != metric and continue_from["state"]["phase"] == "production":
            raise ValueError("continue_from: production runs with the metric mode it was "
                             "warmed up with (frozen)")
        stored = continue_from["state"].get("metric") or {}
        met_version = int(stored.get("version", 0))
        if stored.get("sig") is not None:
            r_st = np.shape(stored["U"])[-1]
            same_rank = r_st == k_rank
            if prev_metric == metric and r_st <= k_rank:
                # a larger metric_rank keeps the metric: zero columns are inert
                pad = k_rank - r_st
                met = {"sig": np.array(stored["sig"], np.float32),
                       "U": np.pad(np.array(stored["U"], np.float32),
                                   [(0, 0)] * (np.ndim(stored["U"]) - 1) + [(0, pad)]),
                       "s": np.pad(np.array(stored["s"], np.float32),
                                   [(0, 0)] * (np.ndim(stored["s"]) - 1) + [(0, pad)])}
            elif {prev_metric, metric} == {"diag", "lowrank"} and same_rank:
                # the diagonal of a low-rank fit is the diagonal-only fit
                # (same estimator): keep it, drop the low-rank directions
                met = {"sig": np.array(stored["sig"], np.float32),
                       "U": np.zeros_like(np.asarray(stored["U"], np.float32)),
                       "s": np.zeros_like(np.asarray(stored["s"], np.float32))}
                if metric == "diag" and np.any(np.asarray(stored["s"]) != 0):
                    met_reset, met_version = True, met_version + 1
                if lvl >= 1:
                    _note(f"[replica exchange] metric {prev_metric} -> {metric}: keeping the "
                          "fitted diagonal" + (", dropping the low-rank directions"
                                               if metric == "diag" else ""))
            else:                             # an adapted metric is dropped
                met_reset, met_version = True, met_version + 1
                if lvl >= 1:
                    _note(f"[replica exchange] metric {prev_metric} -> {metric}: starting "
                          "from the band coordinates")
        if met_reset:
            T_hmc = None                      # integration times belong to the old metric
    met_dev = [None]

    def push_metric():
        met_dev[0] = tuple(jnp.asarray(met[k], dtype=dtype) for k in ("sig", "U", "s"))

    push_metric()

    # ---- transport-assisted swaps (one frozen family per call) --------------
    if isinstance(transport, str):
        if transport != "inherit":
            raise ValueError("transport must be 'inherit', a fitted family or None")
        family = (continue_from or {}).get("transport")
    else:
        family = transport
    if family is not None and bias_rec is not None:
        raise ValueError("bias: not with transport swaps")
    if family is not None and region_rec is not None:
        raise ValueError("region: not with transport swaps")
    tr_fn, tr_key, tr_static = None, None, None
    tr_chunk = max(1, batch_size // 2)       # four density evaluations per pair
    if family is not None:
        from .jax_pt_transport import family_kind, family_coords, family_static
        kind, coords = family_kind(family), family_coords(family)
        cb = _coordinate_band(target, coords)
        if int(family["ndim"]) != ndim:
            raise ValueError("transport: the family was fitted for another dimension")
        if coords[0] == "band" and not np.isclose(float(family["band_beta"]),
                                                  band_betas[int(coords[1])]):
            raise ValueError("transport: the family was fitted for other preconditioner "
                             "bands")
        if not 0.0 < float(transport_probability) <= 1.0:
            raise ValueError("transport_probability must be in (0, 1]")
        if reestimate_after:
            raise ValueError("transport with reestimate_after: re-estimation changes the "
                             "band coordinates the family was fitted in")
        tr_key = ("transport", kind) + tuple(coords)
        tr_fn = cached(tr_key, lambda: _make_transport_pairs(cb, kind))
        tr_static = family_static(family, dtype)
        if lvl >= 1:
            _note(f"[replica exchange] transport swaps ({kind}) with probability "
                  f"{float(transport_probability):g} per pair, coordinates {coords[0]} "
                  f"{int(coords[1])} (beta = {band_betas[int(coords[1])]:g})")
    tr_slots = {"key": None, "arr": None}

    def transport_slots():
        """The family's maps of every neighbour pair on the current ladder,
        ``(left, right)`` indexed by the pair's lower slot (recomputed when
        the temperatures change)."""
        k = np.asarray(betas, dtype=float).tobytes()
        if tr_slots["key"] != k:
            from .jax_pt_transport import transport_pair_arrays
            tr_slots["arr"] = tuple({n: jnp.asarray(v, dtype=dtype) for n, v in d_.items()}
                                    for d_ in transport_pair_arrays(family, betas))
            tr_slots["key"] = k
        return tr_slots["arr"]

    def transport_pairs(pairs):
        """Transport proposals for the pairs ``(k, k + 1)``: ``ln r``, the
        proposed physical states for slots ``k`` and ``k + 1``, and the
        compilation seconds spent."""
        left, right = transport_slots()
        n = len(pairs)
        lr = np.empty(n)
        th_i, th_j = [], []
        comp = 0.0
        for a in range(0, n, tr_chunk):
            sel = pairs[a:a + tr_chunk]
            pad = np.concatenate([sel, np.full(tr_chunk - len(sel), sel[-1])])
            i, j = jnp.asarray(pad), jnp.asarray(pad + 1)
            shape = tr_key + (tr_chunk,)
            if lvl >= 1 and shape not in seen_shapes:
                _note(f"[replica exchange] compiling the transport swap, batch {tr_chunk} "
                      "pairs (once per shape)")
            tg = time.time()
            r_, ti, tj = tr_fn(TH[i], TH[j], {k_: v[i] for k_, v in left.items()},
                               {k_: v[i] for k_, v in right.items()},
                               jnp.asarray(betas[pad], dtype=dtype),
                               jnp.asarray(betas[pad + 1], dtype=dtype), tr_static)
            lr[a:a + len(sel)] = np.asarray(r_, dtype=np.float64)[:len(sel)]
            th_i.append(ti[:len(sel)])
            th_j.append(tj[:len(sel)])
            if shape not in seen_shapes:
                comp += time.time() - tg
                timing["compile"] += time.time() - tg
                seen_shapes.add(shape)
        return lr, jnp.concatenate(th_i), jnp.concatenate(th_j), comp

    def new_buffer(n):
        if not adapt:
            return None
        W = max(1, int(metric_window))
        return {"X": np.zeros((n, W, ndim), np.float32), "G": np.zeros((n, W, ndim), np.float32),
                "count": np.zeros(n, np.int64)}

    cnt = {"round_trips": 0, "tours": 0, "sweeps": 0}
    tour_sweeps = []
    rec = None
    stopped = False
    overrun = 0.0
    first_sweep = [True]

    def out_of_time():
        nonlocal overrun
        if stop_after_sweeps is not None and cnt["sweeps"] >= int(stop_after_sweeps):
            return True
        if time_budget is not None:
            el = time.time() - call_start
            if el > float(time_budget):
                overrun = el - float(time_budget)
                return True
        return False

    def batch_length(idx):
        """Leapfrog count of one batch: quantile of T_k / eps_k, jittered."""
        Lk = (1.0 if adapt_len else float(hmc_length_scale)) * T_hmc[idx] / eps[idx]
        Lk = Lk[np.isfinite(Lk) & (Lk > 0)]
        if Lk.size == 0:
            return None
        L = np.ceil(np.quantile(Lk, float(hmc_length_quantile)))
        L = L * (1.0 + float(hmc_jitter) * (2.0 * rng.uniform() - 1.0))
        return int(np.clip(np.round(L), 1, max_L))

    def adapt_T(trace, T):
        """``hmc_length="adapt"``: one multiplicative step of each batch's
        integration time from this phase's recent fixed-length sweeps. The
        per-sweep length jitter is the experiment: per summary, the slope
        ``a`` of log(mean squared kernel displacement over the batch's
        replicas) on log(leapfrog count) over the last ``hmc_length_window``
        sweeps (displacement^2 ~ L^a, movement per gradient ~ L^(a-1));
        ``a`` averaged over the slower half of the summaries (fast
        directions saturate first and would favour short trajectories);
        ``T *= exp(hmc_length_rate * clip(a - 1, -1, 1))``."""
        hs, kc, ss = trace["hmc_steps"], trace["kernel_change"], trace["step_size"]
        n = min(len(hs), len(kc), len(ss))
        if n < 4:
            return T
        w = min(n, int(hmc_length_window))
        H = np.asarray(hs[len(hs) - w:], dtype=float)
        KC = np.asarray(kc[len(kc) - w:], dtype=float)
        EP = np.asarray(ss[len(ss) - w:], dtype=float)
        T = np.array(T, dtype=float)
        for band, idx, P in groups:
            rows = np.flatnonzero(H[:, idx[0]] > 0)
            if rows.size < 4:
                continue
            # integration time of the batch per sweep (step sizes still adapt)
            x = np.log(H[rows, idx[0]] * np.median(EP[np.ix_(rows, idx)], axis=1))
            if np.ptp(x) < 0.05:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                msd = np.nanmean(KC[np.ix_(rows, idx)] ** 2, axis=1)   # (rows, n_summ)
            ok = np.all(np.isfinite(msd) & (msd > 0), axis=0)
            if not ok.any():
                continue
            y = np.log(msd[:, ok])
            xc = x - x.mean()
            a = (xc @ (y - y.mean(axis=0))) / (xc @ xc)
            rate = (y - x[:, None]).mean(axis=0)
            slow = rate <= np.median(rate)
            g = float(np.clip(np.mean(a[slow]) - 1.0, -1.0, 1.0))
            T[idx] = T[idx] * np.exp(float(hmc_length_rate) * g)
        return T

    def calibrate(trace, min_sweeps=1):
        """Integration times per slot from this phase's settled NUTS sweeps."""
        T = _settled_hmc_times(trace, eps, min_sweeps)
        if T is None:
            return None
        T[0] = np.nan
        return T if np.isfinite(T[1:]).any() else None

    def calibrate_previous():
        """Integration times from the settled NUTS sweeps of the latest
        earlier round that has them, interpolated in ln beta onto the
        current ladder."""
        for rd in reversed(rounds):
            tr = rd.get("trace")
            if not tr or rd.get("metric_version", 0) != met_version:
                continue                    # none, or measured in other coordinates
            T_old = _settled_hmc_times(tr, rd["step_size"])
            if T_old is None:
                continue
            b_old = np.asarray(rd["betas"], dtype=float)
            ok = np.isfinite(T_old[1:]) & (T_old[1:] > 0)
            if not ok.any():
                continue
            T = np.full(len(betas), np.nan)
            T[1:] = np.exp(np.interp(np.log(betas[1:]), np.log(b_old[1:][ok]),
                                     np.log(T_old[1:][ok])))
            return T
        return None

    def run_sweep(sweep_index, da, hmc_now=False, buf=None):
        """One sweep (refresh, independence proposals, local moves, DEO swaps).
        ``buf``: metric statistics buffer to fill (end states and gradients of
        the local moves, per slot)."""
        nonlocal key, TH, V, ident, S_cur
        if first_sweep[0]:
            timing["setup"] += time.time() - call_start
            first_sweep[0] = False
        N = len(betas)
        t0 = time.time()
        key, k_loc = jax.random.split(key)
        th0 = np.asarray(target["sample_reference"](rng, 1))[0]
        TH = TH.at[0].set(jnp.asarray(th0, dtype=dtype))
        S_before = S_cur.copy()
        S_start = S_cur.copy()                    # at the start of the kernels
        S_kernel = np.full_like(S_cur, np.nan)    # after the kernels, before slice moves
        indep_p = np.full(N, np.nan)
        if indep_mask.any():
            idx = np.flatnonzero(indep_mask)
            prop = np.asarray(target["sample_reference"](rng, len(idx)))
            Vp, Sp = observe_all(jnp.asarray(prop, dtype=dtype))
            with np.errstate(invalid="ignore"):
                logr = betas[idx] * (Vp - V[idx])
                if bias_rec is not None:
                    cc, kk, Wcv = bias_rec["center"][idx], bias_rec["kappa"][idx], bias_rec["cv_weights"]
                    logr = (logr + _restraint_np(np.asarray(Sp) @ Wcv, cc, kk)
                            - _restraint_np(S_cur[idx] @ Wcv, cc, kk))
                if reg_np is not None:
                    logr = np.where(_region_inside_np(Sp, Vp, reg_np), logr, -np.inf)
            logr = np.where(np.isnan(logr), -np.inf, logr)
            indep_p[idx] = np.exp(np.minimum(0.0, logr))
            take = np.log(rng.uniform(size=len(idx))) < logr
            if take.any():
                a = idx[take]
                TH = TH.at[jnp.asarray(a)].set(jnp.asarray(prop[take], dtype=dtype))
                V[a] = Vp[take]
                S_start[a] = Sp[take]
        acc = np.full(N, np.nan)
        nl = np.zeros(N, dtype=np.int32)
        dv = np.zeros(N, dtype=bool)
        useful = padded = 0
        grp = []
        V_loc = np.full(N, np.nan)                # V and summaries after the local moves
        S_loc = np.full((N, A_sum.shape[1]), np.nan)
        hsteps = np.zeros(N, dtype=np.int32)
        slice_ev = np.zeros(N, dtype=np.int32)     # slice-line density evaluations
        eps_used = eps.copy()
        for band, idx, P in groups:
            pidx = np.concatenate([idx, np.full(P - len(idx), idx[-1])])
            k_loc, kg = jax.random.split(k_loc)
            L = batch_length(idx) if (hmc_now and T_hmc is not None) else None
            kind = local_kernel if L is not None else "nuts"
            shape = (kind, "shared" if band_P is not None else int(band), int(P), k_rank,
                     collect, cv_key, reg_key)
            if lvl >= 1 and shape not in seen_shapes:
                _note(f"[replica exchange] compiling the local move ({kind}) for "
                      + ("all bands" if band_P is not None
                         else f"band beta = {band_betas[band]:g}")
                      + f", batch {P} (once per shape; can take a few minutes)")
            tg = time.time()
            jp = jnp.asarray(pidx)
            mets = tuple(m[jp] for m in met_dev[0])
            args = (jax.random.split(kg, P), TH[pidx],
                    jnp.asarray(eps[pidx], dtype=dtype), jnp.asarray(betas[pidx], dtype=dtype))
            extra_P = ((band_P, jnp.asarray(band_of[pidx], dtype=jnp.int32))
                       if band_P is not None else ())
            if bias_rec is not None:
                extra_P = ((jnp.asarray(bias_rec["center"][pidx], dtype=dtype),
                            jnp.asarray(bias_rec["kappa"][pidx], dtype=dtype)),) + extra_P
            try:
                if L is None:
                    res = local_fns[band](*args, *mets, *extra_P)
                else:
                    res = hmc_fns[band](*args, jnp.asarray(L, dtype=jnp.int32), *mets,
                                        *extra_P)
                    hsteps[idx] = L
            except Exception as err:            # XLA reports GPU memory as RESOURCE_EXHAUSTED
                if "RESOURCE_EXHAUSTED" not in str(err):
                    raise
                raise MemoryError(
                    f"replica exchange: out of GPU memory in a batch of {P} replicas "
                    f"({kind}); pass a smaller batch_size (e.g. {max(1, P // 2)}). The "
                    "result or checkpoint this call continued from is unchanged; rerun "
                    "from it.") from err
            th_new, a, n, d = res[:4]
            a, n, d = np.asarray(a, float), np.asarray(n), np.asarray(d)
            S_kernel[idx] = np.asarray(res[4][:len(idx)], dtype=np.float64) @ A_sum
            V_loc[idx] = np.asarray(res[5][:len(idx)], dtype=np.float64)
            S_loc[idx] = np.asarray(res[6][:len(idx)], dtype=np.float64)
            if buf is not None:
                Xb, Gb = np.asarray(res[7][:len(idx)]), np.asarray(res[8][:len(idx)])
                W = buf["X"].shape[1]
                for j, slot in enumerate(idx):
                    pos = int(buf["count"][slot] % W)
                    buf["X"][slot, pos], buf["G"][slot, pos] = Xb[j], Gb[j]
                    buf["count"][slot] += 1
            dt = time.time() - tg
            compiled = shape not in seen_shapes
            seen_shapes.add(shape)
            if compiled:
                timing["compile"] += dt
            TH = TH.at[idx].set(th_new[:len(idx)])
            k = len(idx)
            acc[idx], nl[idx], dv[idx] = a[:k], n[:k], d[:k]
            slice_ev[idx] = np.asarray(res[-1])[:k]
            useful += int(n[:k].sum())
            padded += int(P * max(int(n.max()), 1))
            grp.append((int(band), int(P), int(k), int(n.max()), float(dt), bool(compiled),
                        kind, f"{kind}|{metric}|slices {slices_on}"))
        x_sec, x_info = 0.0, None
        if extra_move is not None:
            t_x = time.time()
            key, k_x = jax.random.split(key)
            TH_x, x_info = extra_move(k_x, TH, betas.copy(), np.arange(N) > 0)
            TH_x = jnp.asarray(TH_x, dtype=dtype).at[0].set(TH[0])
            changed = np.flatnonzero(np.any(np.asarray(TH_x != TH), axis=1))
            TH = TH_x
            if changed.size:
                Vc, Sc = observe_all(TH[jnp.asarray(changed)])
                V_loc[changed], S_loc[changed] = Vc, Sc
            x_sec = time.time() - t_x
        TH_local = TH                                    # after local moves, before swaps
        # every slot but the refreshed reference state (slot 0) came out of a local kernel
        V0, S0 = observe_all(TH[:1])
        V_loc[0], S_loc[0] = V0[0], S0[0]
        V, S = np.where(np.isfinite(V_loc), V_loc, -np.inf), S_loc
        with np.errstate(invalid="ignore"):
            # complete local update (independence proposal, kernel, slice
            # moves) and the gradient-based kernel alone, per slot and summary
            local_change = (S - S_before) / sd_ref
            kernel_change = (S_kernel - S_start) / sd_ref
            move_local = np.sqrt(np.mean(local_change ** 2, axis=1))
        move_local[0] = np.nan
        local_change[0] = np.nan
        kernel_change[0] = np.nan
        if da is not None:
            _da_update(da, acc, float(target_acceptance), np.arange(N) > 0)
            eps[:] = np.exp(da["log_eps"])
        # DEO swaps
        pairs = (np.arange(sweep_index % 2, N - 1, 2) if exchange
                 else np.zeros(0, dtype=int))
        logr = (betas[pairs + 1] - betas[pairs]) * (V[pairs] - V[pairs + 1])
        logr = np.where(np.isfinite(logr), logr, -np.inf)
        if reg_np is not None and pairs.size and pairs[0] == 0:
            # slot 0 (the unrestricted reference) enters slot 1 only from inside the region
            if not _region_inside_np(S[:1], V[:1], reg_np)[0]:
                logr[0] = -np.inf
        p_acc = np.exp(np.minimum(0.0, logr))
        swap_prob = np.full(N - 1, np.nan)
        sp_plain, sp_tr, sw_tr = swap_prob.copy(), swap_prob.copy(), swap_prob.copy()
        sp_plain[pairs] = p_acc
        S_pre = S
        t_tr = comp_tr = 0.0
        if family is None:
            accept = rng.uniform(size=len(pairs)) < p_acc
            if accept.any():
                perm = np.arange(N)
                i = pairs[accept]
                perm[i], perm[i + 1] = i + 1, i
                TH = TH[jnp.asarray(perm)]
                V, S, ident = V[perm], S[perm], ident[perm]
            swap_prob[pairs] = p_acc
        else:
            # mixture per pair: transport with a fixed probability, else plain
            # (both exact); both acceptance probabilities recorded
            t_tr = time.time()
            lr_t, th_i, th_j, comp_tr = transport_pairs(pairs)
            p_t = np.exp(np.minimum(0.0, lr_t))
            use_t = rng.uniform(size=len(pairs)) < float(transport_probability)
            accept = rng.uniform(size=len(pairs)) < np.where(use_t, p_t, p_acc)
            if accept.any():
                # states move to the neighbour slot (identities follow them);
                # transported ones are then replaced by their images
                perm = np.arange(N)
                i = pairs[accept]
                perm[i], perm[i + 1] = i + 1, i
                TH = TH[jnp.asarray(perm)]
                V, S, ident = V[perm], S[perm], ident[perm]
                acc_t = accept & use_t
                if acc_t.any():
                    k = np.flatnonzero(acc_t)
                    slots = np.concatenate([pairs[k], pairs[k] + 1])
                    th_new = jnp.concatenate([th_i[jnp.asarray(k)], th_j[jnp.asarray(k)]])
                    TH = TH.at[jnp.asarray(slots)].set(th_new.astype(dtype))
                    V_new, S_new = observe_all(th_new)
                    V[slots], S[slots] = V_new, S_new
            pt_ = float(transport_probability)
            swap_prob[pairs] = pt_ * p_t + (1.0 - pt_) * p_acc
            sp_tr[pairs] = p_t
            sw_tr[pairs] = use_t
            t_tr = time.time() - t_tr
        with np.errstate(invalid="ignore"):
            move_swap = np.sqrt(np.mean(((S - S_pre) / sd_ref) ** 2, axis=1))
        move_swap[0] = np.nan
        S_cur = S
        if reg_np is not None:
            out_n = int((~_region_inside_np(S_cur[1:], V[1:], reg_np)).sum())
            if out_n:
                cnt["region_outside"] = cnt.get("region_outside", 0) + out_n
                if lvl >= 1 and not cnt.get("region_warned"):
                    cnt["region_warned"] = True
                    _note(f"[replica exchange] region: {out_n} state(s) outside on the host check "
                          "(float32 rounding at the boundary is expected to be rare)")
        # temperature paths: a round trip is bottom -> top -> bottom of one
        # replica, a tour bottom -> top; a replica that reaches the top before
        # ever visiting the bottom starts counting only at its first bottom
        # visit (no half trips). With a region the ladder's own ends count
        # (slot 1 to the top): slot 0 is the decoupled unrestricted reference
        bottom, top = ident[1 if reg_np is not None else 0], ident[-1]
        trip = last_end[bottom] == 1
        last_end[bottom] = 0
        tour = last_end[top] == 0
        if tour:
            last_end[top] = 1
        cnt["sweeps"] += 1
        sec = time.time() - t0
        return {"V": V.copy(), "S": S, "identity": ident.copy(), "acceptance": acc,
                "n_leapfrog": nl, "divergent": dv, "swap_prob": swap_prob,
                "lockstep": useful / max(padded, 1), "trip": bool(trip),
                "tour": bool(tour), "seconds": sec, "move_local": move_local,
                "move_swap": move_swap, "independence_p": indep_p, "groups": grp,
                "step_size": eps_used, "hmc_steps": hsteps, "slice_evals": slice_ev,
                "local_change": local_change.astype(np.float32),
                "kernel_change": kernel_change.astype(np.float32), "TH_local": TH_local,
                "hmc_T": (np.full(N, np.nan) if T_hmc is None
                          else np.asarray(T_hmc, dtype=float).copy()),
                "swap_prob_plain": sp_plain, "swap_prob_transport": sp_tr,
                "swap_transport": sw_tr, "transport_seconds": float(t_tr),
                "extra_seconds": float(x_sec), "extra_info": x_info,
                "compile_seconds": sum(g[4] for g in grp if g[5]) + comp_tr}

    def make_result(phase, warm=None):
        out = {"betas": betas.copy(), "n_replicas": len(betas),
               "step_size": eps.copy(), "band_betas": band_betas,
               "band_of_slot": band_of.copy(), "rounds": rounds,
               "first_ladder": first_ladder, "timing": dict(timing),
               "summary_names": list(names), "ndim": ndim,
               "settings": {"target_rejection": float(target_rejection),
                            "n_replicas": n_replicas, "max_replicas": int(max_replicas),
                            "n_local": int(n_local), "max_tree_depth": int(max_tree_depth),
                            "batch_size": batch_size, "keep_every": int(keep_every),
                            "keep_ladder_every": keep_ladder_every,
                            "trace_every": int(trace_every),
                            "target_acceptance": float(target_acceptance),
                            "independence": bool(independence),
                            "reestimate_after": list(reestimate_after),
                            "local_kernel": local_kernel,
                            "hmc_length_scale": float(hmc_length_scale),
                            "hmc_length_quantile": float(hmc_length_quantile),
                            "hmc_jitter": float(hmc_jitter),
                            "hmc_calibration_fraction": float(hmc_calibration_fraction),
                            "hmc_calibration_min": int(hmc_calibration_min),
                            "hmc_length": hmc_length,
                            "hmc_length_init": float(hmc_length_init),
                            "hmc_length_window": int(hmc_length_window),
                            "hmc_length_rate": float(hmc_length_rate),
                            "metric": metric, "metric_rank": k_rank,
                            "metric_window": int(metric_window),
                            "metric_cutoff": float(metric_cutoff),
                            "metric_max_stretch": float(metric_max_stretch),
                            "metric_shrinkage": float(metric_shrinkage),
                            "metric_pool": bool(metric_pool),
                            "keep_warmup_states": int(keep_warmup_states),
                            "shared_kernel": band_P is not None,
                            "transport": family is not None,
                            "transport_probability": float(transport_probability),
                            "exchange": bool(exchange), "region": region_rec is not None,
                            "slices": target.get("slice") is not None,
                            "slice_patterns_per_sweep": (int(target["slice"]["n_per"])
                                                         if target.get("slice") is not None
                                                         else 0),
                            "driver_revision": DRIVER_REVISION},
               "transport": family, "warmup_end": warmup_end,
               "bias": (None if bias_rec is None
                        else {k: np.array(v, copy=True) for k, v in bias_rec.items()}),
               "region": region_rec, "region_outside": int(cnt.get("region_outside", 0)),
               "ladder_capped": any(r.get("capped", False) for r in rounds)}
        if rec is not None:
            for k, v in rec.items():
                if k in ("samples", "ladder_samples"):
                    out[k] = (np.stack(v) if v else
                              np.zeros((0,) + ((ndim,) if k == "samples"
                                               else (len(betas), ndim)), np.float32))
                elif k in ("groups", "extra_info"):
                    out[k] = list(v)
                else:
                    out[k] = np.asarray(v)
            rej_n = out["swap_prob"]
            with warnings.catch_warnings():          # no swaps (exchange=False): all NaN
                warnings.simplefilter("ignore", RuntimeWarning)
                out["rejection"] = (1.0 - np.nanmean(rej_n, axis=0)
                                    if len(rej_n) else np.full(len(betas) - 1, np.nan))
            out["Lambda"] = float(np.nansum(out["rejection"]))
            out["round_trips"] = cnt["round_trips"]
            out["tours"] = cnt["tours"]
            out["tour_sweeps"] = np.asarray(tour_sweeps, dtype=int)
            reasons = []
            if cnt["round_trips"] < int(min_round_trips):
                reasons.append(f"{cnt['round_trips']} round trips < {int(min_round_trips)}")
            if out["ladder_capped"]:
                reasons.append("replica count capped at max_replicas: the ladder is "
                               "sparser than the rule asks")
            out["exploration_unresolved"] = bool(reasons)
            out["unresolved_reasons"] = reasons
        out["state"] = {"phase": phase, "theta": np.asarray(TH), "V": V.copy(),
                        "S": np.asarray(S_cur), "sd_ref": sd_ref,
                        "identity": ident.copy(), "last_end": last_end.copy(),
                        "independence_mask": indep_mask.copy(),
                        "T_hmc": None if T_hmc is None else np.asarray(T_hmc),
                        "metric": {"version": met_version,
                                   **({k: met[k].copy() for k in ("sig", "U", "s")}
                                      if adapt else {"sig": None})},
                        "key": np.asarray(key), "rng_state": rng.bit_generator.state,
                        "sweep": n_done, "warm": warm}
        out["stopped_early"] = stopped
        out["budget_overrun"] = float(overrun)
        out.update(extras)
        return out

    def save(phase, warm=None):
        if checkpoint_path:
            tmp = checkpoint_path + ".tmp"
            with open(tmp, "wb") as f:
                pickle.dump(make_result(phase, warm), f)
            os.replace(tmp, checkpoint_path)

    def stop_message(where):
        if lvl >= 1:
            print(f"[replica exchange] stopped in {where} after {cnt['sweeps']} sweeps in "
                  f"this call ({(time.time() - call_start) / 60:.1f} min"
                  + (f"; budget overrun {overrun:.0f} s by the last operation"
                     if overrun > 0 else "")
                  + "); continue with continue_from=<this result or the checkpoint>")

    n_done = 0 if prev is None else int(prev["state"]["sweep"])
    band_of = _assign_bands(betas, band_betas)
    groups = _batches(band_of, batch_size, band_P is not None)

    # ---- warmup: ladder rounds, then step sizes on the final ladder ---------
    phases = [(int(n), True) for n in warmup_rounds] + [(int(step_adapt_sweeps), False)]
    in_warmup = continue_from is None or warm_state is not None
    if not exchange and continue_from is None:
        raise ValueError("exchange=False is a diagnostic for fixed-temperature chains: "
                         "continue from fixed_temperature_start(...)")
    if in_warmup:
        r0 = 0 if warm_state is None else int(warm_state["round"])
        # a fixed-temperature warmup that starts from a result's adapted settings
        # (fixed_temperature_start(keep_adaptation=True)) re-adapts around them
        inherited = bool(warm_state is not None and warm_state.get("inherit_adaptation"))
        for r in range(r0, len(phases)):
            n_sw, respace = phases[r]
            if n_sw <= 0:
                continue
            N = len(betas)
            if warm_state is not None and r == r0 and not warm_state.get("fresh"):
                da = {k: np.array(v, copy=True) for k, v in warm_state["da"].items()}
                trace = {k: list(v) for k, v in warm_state["trace"].items()}
                for k in _TRACE_KEYS:
                    trace.setdefault(k, [])
                t_round = float(warm_state["round_seconds"])
                snaps = list(warm_state["snapshots"])
                s_start = int(warm_state["sweep"])
                trips = int(warm_state["trips"])
                calibrated = (bool(warm_state.get("calibrated", False)) and not kernel_switched
                              and not met_reset)
                if kernel_switched:
                    da = _da_restart(da)        # step sizes readapt for the new kernel
                kept = list(warm_state.get("slot_states", []))
                kept_at = list(warm_state.get("slot_state_sweeps", []))
                buf = warm_state.get("metric_buf")
                if buf is not None:
                    buf = {k: np.array(v, copy=True) for k, v in buf.items()}
                if adapt and (buf is None or buf["X"].shape[0] != N
                              or buf["X"].shape[1] != max(1, int(metric_window))):
                    buf = new_buffer(N)
                if not adapt:
                    buf = None
            else:
                # round 0 starts from initial_step_size (a guess); later phases
                # from the previous phase's adapted steps
                da = _da_init(eps, mu_factor=10.0 if (r == 0 and not inherited) else 1.0)
                trace = {k: [] for k in _TRACE_KEYS}
                t_round, snaps, s_start, trips = 0.0, [], 0, 0
                calibrated = False
                ident = np.arange(N)
                last_end = np.full(N, -1)
                buf = new_buffer(N)
                kept, kept_at = [], []
            phase_version = met_version
            # coordinates changed since the integration times were measured:
            # recalibrate with NUTS sweeps in this phase
            force_cal = bool((rounds and rounds[-1].get("metric_updated"))
                             or (met_reset and r == r0))
            if not use_hmc:
                n_cal = n_sw
            elif adapt_len:
                n_cal = 0             # lengths adapt from the HMC sweeps themselves
            elif float(hmc_calibration_fraction) <= 0 and not force_cal:
                n_cal = 0             # integration times from earlier NUTS rounds
            else:                     # >= 4 (calibration uses the second half),
                                      # leaving at least one HMC sweep; a forced
                                      # recalibration alone takes the minimum
                frac = max(float(hmc_calibration_fraction), 0.0)
                n_min = max(int(hmc_calibration_min), 1)
                n_cal = min(max(n_sw - 1, 1), max(n_min, int(np.ceil(frac * n_sw))))
            reest = respace and r in reestimate_after
            snap_at = {n_sw // 2, (3 * n_sw) // 4, n_sw - 1} if reest else set()

            def warm(s):
                return {"round": r, "sweep": s, "da": da, "trace": trace,
                        "round_seconds": t_round, "snapshots": snaps, "trips": trips,
                        "calibrated": calibrated, "metric_buf": buf,
                        "slot_states": kept, "slot_state_sweeps": kept_at}

            rbar = None
            if lvl >= 1:
                try:
                    from tqdm.auto import tqdm
                    # the bar ends where this call will stop (stop_after_sweeps),
                    # not at the nominal round length
                    end = n_sw
                    if stop_after_sweeps is not None:
                        end = min(n_sw, s_start + max(int(stop_after_sweeps)
                                                      - cnt["sweeps"], 0))
                    rbar = tqdm(total=end, initial=s_start,
                                desc=(f"PT round {r} ({N} replicas"
                                      + (f", stops at sweep {end} of {n_sw}" if end < n_sw
                                         else "") + ")" if respace
                                      else f"PT step sizes ({N} replicas)"))
                except ImportError:
                    pass
            for s in range(s_start, n_sw):
                if out_of_time():
                    stopped = True
                    if rbar is not None:
                        rbar.close()
                    save("warmup", warm(s))
                    stop_message(f"warmup round {r}")
                    return make_result("warmup", warm(s))
                hmc_now = use_hmc and s >= n_cal
                if hmc_now and not calibrated:
                    if adapt_len:
                        # no NUTS: start at T0 (or keep the adapted times)
                        if T_hmc is None or len(T_hmc) != N:
                            T_hmc = np.full(N, float(hmc_length_init))
                            T_hmc[0] = np.nan
                    else:
                        # this phase's settled NUTS sweeps if there are enough,
                        # else the previous round's, else whatever this phase has
                        T_new = calibrate(trace, min_sweeps=max(int(hmc_calibration_min), 1))
                        if T_new is None and T_hmc is None:
                            T_new = calibrate_previous()
                        if T_new is None and T_hmc is None:
                            T_new = calibrate(trace, min_sweeps=1)
                        if T_new is not None:
                            T_hmc = T_new
                    if T_hmc is None:
                        hmc_now = False
                    else:
                        da = _da_restart(da)    # HMC-specific step-size adaptation
                        calibrated = True
                collect_now = buf is not None and respace and s >= n_sw // 2
                out = run_sweep(n_done, da, hmc_now, buf if collect_now else None)
                n_done += 1
                t_round += out["seconds"]
                timing["warmup"] += out["seconds"] - out["compile_seconds"]
                for k in _TRACE_KEYS:
                    if k == "top_summaries":
                        trace[k].append(np.asarray(out["S"][-1], dtype=np.float32))
                    elif k == "groups":
                        trace[k].append(out["groups"])
                    else:
                        trace[k].append(out[k])
                trips += out["trip"]
                if adapt_len and hmc_now:
                    T_hmc = adapt_T(trace, T_hmc)
                ks = int(keep_warmup_states)
                if ks > 0 and respace and s >= n_sw // 2 and (s - n_sw // 2) % ks == 0:
                    kept.append(np.asarray(out["TH_local"], dtype=np.float32))
                    kept_at.append(s)
                if s in snap_at:
                    snaps.append((np.asarray(TH, dtype=np.float32), band_of.copy()))
                if rbar is not None:
                    rbar.update(1)
                    rbar.set_postfix(refresh=False, s_per_sweep=f"{out['seconds']:.1f}",
                                     leapfrog=f"{np.mean(out['n_leapfrog'][1:]):.0f}/"
                                              f"{np.max(out['n_leapfrog'][1:])}",
                                     acc1=f"{out['acceptance'][-1]:.2f}",
                                     lockstep=f"{out['lockstep']:.2f}")
                if checkpoint_path and (s + 1) % int(checkpoint_every) == 0 and s + 1 < n_sw:
                    save("warmup", warm(s + 1))
            if rbar is not None:
                rbar.close()
            eps = np.exp(da["log_eps_bar"])
            tr = {k: (np.asarray(v) if k != "groups" else list(v)) for k, v in trace.items()}
            half = slice(n_sw // 2 if n_sw >= 4 else 0, None)
            sp_h = tr["swap_prob"][half]
            with np.errstate(invalid="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)    # all-NaN slots
                rej = 1.0 - np.nanmean(sp_h, axis=0)
                ml = np.nanmedian(tr["move_local"][half], axis=0)
                ms = np.nanmedian(tr["move_swap"][half], axis=0)
                ind = np.nanmean(tr["independence_p"], axis=0)
                sw_slot = np.nanmean(np.concatenate([np.full((len(sp_h), 1), np.nan), sp_h],
                                                    axis=1), axis=0)
                sw_slot2 = np.nanmean(np.concatenate([sp_h, np.full((len(sp_h), 1), np.nan)],
                                                     axis=1), axis=0)
            attempts = np.sum(np.isfinite(sp_h), axis=0)
            rej = np.where(np.isfinite(rej), rej, 1.0)
            Lam = float(rej.sum())
            swap_around = np.fmax(np.nan_to_num(sw_slot, nan=0.0),
                                  np.nan_to_num(sw_slot2, nan=0.0))
            frozen = (np.nan_to_num(ml, nan=np.inf) < 1e-3) & (swap_around > 0.05)
            frozen[0] = False
            nl_arr = tr["n_leapfrog"].astype(float)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                acc_mean = np.nanmean(tr["acceptance"], axis=0)
            info = {"betas": betas.copy(), "rejection": rej, "attempts": attempts,
                    "Lambda": Lam, "n_sweeps": n_sw, "seconds": t_round,
                    "step_size": eps.copy(), "round_trips": trips,
                    "acceptance": acc_mean,
                    "n_leapfrog": np.mean(nl_arr, axis=0),
                    "n_leapfrog_p90": np.percentile(nl_arr, 90, axis=0),
                    "V_mean": np.mean(tr["V"], axis=0), "V_sd": np.std(tr["V"], axis=0),
                    "move_local": ml, "move_swap": ms,
                    "frozen_fraction": float(frozen[1:].mean()) if N > 1 else 0.0,
                    "independence_acceptance": ind, "independence_slots":
                    int(indep_mask.sum()), "band_of_slot": band_of.copy(),
                    "local_kernel": local_kernel, "hmc_calibration_sweeps":
                    int(n_cal) if use_hmc else 0,
                    "hmc_time": None if T_hmc is None else np.asarray(T_hmc).copy(),
                    "metric_version": phase_version, "metric_updated": False,
                    "respaced": respace, "trace": tr}
            if family is not None and len(tr["swap_prob_transport"]) == len(tr["swap_prob"]):
                # both moves' second-half rejection per pair (rejection above is
                # the mixture's, which the respacing uses)
                with np.errstate(invalid="ignore"), warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    info["rejection_plain"] = 1.0 - np.nanmean(tr["swap_prob_plain"][half],
                                                               axis=0)
                    info["rejection_transport"] = 1.0 - np.nanmean(
                        tr["swap_prob_transport"][half], axis=0)
                info["transport_seconds"] = float(np.sum(tr["transport_seconds"]))
            if kept:
                info["slot_states"] = np.stack(kept)
                info["slot_state_sweeps"] = np.asarray(kept_at)
            if reest:
                t_re = time.time()
                states = {}
                for TH_s, bo in snaps:
                    for k in range(1, len(bo)):
                        states.setdefault(int(bo[k]), []).append(TH_s[k])
                picked = {}
                for b, lst in states.items():
                    sel = np.unique(np.linspace(0, len(lst) - 1,
                                                int(n_reestimate_states)).round().astype(int))
                    picked[b] = np.stack([lst[i] for i in sel]).astype(np.float64)
                if lvl >= 1:
                    print(f"[replica exchange] re-estimating preconditioners from "
                          + ", ".join(f"{len(v)} states (band {band_betas[b]:g})"
                                      for b, v in sorted(picked.items())))
                bands, ext = target["rebuild"](picked)
                extras.update(ext or {})
                # the target's cached kernels belong to its original bands
                cache = {("observer", batch_size): (observe_all, names)}
                band_P = band_sharing()
                groups = _batches(band_of, batch_size, band_P is not None)
                local_fns = kernels()
                hmc_fns = hmc_kernels()
                seen_shapes = cache.setdefault("shapes", set())
                timing["reestimation"] += time.time() - t_re
                info["reestimated_bands"] = sorted(picked)
                # new band coordinates: the adapted metric starts over
                met = identity_metric(N)
                info["metric_updated"] = True
            elif buf is not None and respace:
                fits = {}
                W = buf["X"].shape[1]
                r_fit = k_rank if metric == "lowrank" else 0
                fit_kw = dict(cutoff=float(metric_cutoff), max_stretch=float(metric_max_stretch),
                              shrinkage=float(metric_shrinkage))
                ready = [k for k in range(1, N) if min(buf["count"][k], W) >= 4]
                pools = {}
                for k in ready:
                    key_p = (int(band_of[k]), float(betas[k])) if metric_pool else k
                    pools.setdefault(key_p, []).append(k)
                for ks in pools.values():
                    cs = [int(min(buf["count"][k], W)) for k in ks]
                    if len(ks) > 1:
                        sg, Uk, sk, fi = _fit_metric_pooled(
                            [buf["X"][k, :c] for k, c in zip(ks, cs)],
                            [buf["G"][k, :c] for k, c in zip(ks, cs)], r_fit, **fit_kw)
                    else:
                        sg, Uk, sk, fi = _fit_metric(buf["X"][ks[0], :cs[0]],
                                                     buf["G"][ks[0], :cs[0]], r_fit, **fit_kw)
                    for k in ks:
                        met["sig"][k] = sg
                        met["U"][k], met["s"][k] = 0.0, 0.0
                        met["U"][k][:, :r_fit], met["s"][k][:r_fit] = Uk, sk
                        fits[k] = fi
                if fits:
                    info["metric_updated"] = True
                    info["metric_fits"] = fits
                    if lvl >= 1:
                        nlr = [len(f["eigenvalues"]) for f in fits.values()]
                        lam = np.concatenate([f["eigenvalues"] for f in fits.values()])
                        print(f"[replica exchange] metric ({metric}) fitted in {len(fits)} "
                              f"slots from <= {W} states each: diagonal "
                              f"{min(f['sig_min'] for f in fits.values()):.3g} - "
                              f"{max(f['sig_max'] for f in fits.values()):.3g}"
                              + (f"; low-rank directions per slot median {np.median(nlr):.0f}"
                                 + (f", eigenvalues {lam.min():.3g} - {lam.max():.3g}"
                                    if lam.size else "") if metric == "lowrank" else ""))
                        pooled = [(ks, fits[ks[0]]) for ks in pools.values() if len(ks) > 1]
                        for ks, f in pooled:
                            print(f"   pooled over {f['n_chains']} chains at beta = "
                                  f"{betas[ks[0]]:g}: rank {f['rank_used']}"
                                  + (f" (held-out counts {f['holdout_counts']})"
                                     if "holdout_counts" in f else ""))
            if info["metric_updated"]:
                met_version += 1
                if not adapt_len:
                    T_hmc = None          # integration times belong to the old metric
            if independence and indep_mask.any():
                k = 1
                while k < N and indep_mask[k] and np.isfinite(ind[k]) \
                        and ind[k] >= float(independence_min_acceptance):
                    k += 1
                beta_ind = betas[k - 1] if k > 1 else 0.0
            if respace and exchange:
                if n_replicas == "auto":
                    want = int(np.ceil(Lam / float(target_rejection))) + 1
                    N_new = int(np.clip(want, max(3, int(min_replicas)), int(max_replicas)))
                    info["capped"] = want > int(max_replicas)
                else:
                    N_new = N
                new = _respace_ladder(betas, rej, N_new)
                src = _nearest_slots(new, betas)
                pos_old, pos_new = np.log(betas[1:]), np.log(new[1:])
                eps_new = np.concatenate([[eps[0]], np.exp(np.interp(
                    pos_new, pos_old, np.log(eps[1:])))])
                if T_hmc is not None:
                    ok_T = np.isfinite(T_hmc[1:]) & (T_hmc[1:] > 0)
                    T_new = np.full(len(new), np.nan)
                    if ok_T.any():
                        T_new[1:] = np.exp(np.interp(pos_new, pos_old[ok_T],
                                                     np.log(T_hmc[1:][ok_T])))
                    T_hmc = T_new
                TH = TH[jnp.asarray(src)]
                V = V[src]
                S_cur = S_cur[src]
                band_old = band_of
                betas, eps = new, eps_new
                band_of = _assign_bands(betas, band_betas)
                groups = _batches(band_of, batch_size, band_P is not None)
                # each new slot takes the metric of its nearest old slot when it
                # stays in the same band (identity otherwise)
                met = {k: v[src].copy() for k, v in met.items()}
                other = np.flatnonzero(band_of != band_old[src])
                met["sig"][other], met["U"][other], met["s"][other] = 1.0, 0.0, 0.0
                info["n_replicas_next"] = N_new
            push_metric()
            if independence and indep_mask.any():
                indep_mask = (betas > 0) & (betas <= beta_ind)
            elif len(indep_mask) != len(betas):
                indep_mask = np.zeros(len(betas), bool)
            rounds.append(info)
            if lvl >= 1:
                acc_top = info["acceptance"][-1]
                print(f"[replica exchange] {'round ' + str(r) if respace else 'step sizes'}: "
                      f"{N} replicas, {n_sw} sweeps in {t_round / 60:.1f} min; "
                      f"Lambda = {Lam:.2f} (second half, >= {int(attempts.min())} attempts "
                      f"per pair), max pair rejection {rej.max():.2f}, {trips} round trips; "
                      f"beta=1 acceptance {acc_top:.2f}, leapfrog "
                      f"{info['n_leapfrog'][1:].mean():.0f}; median movement local "
                      f"{np.nanmedian(ml[1:]):.2g} / swap {np.nanmedian(ms[1:]):.2g} "
                      f"(reference sd), frozen {100 * info['frozen_fraction']:.0f}%"
                      + (f"; HMC leapfrog per batch {np.median(tr['hmc_steps'][n_cal:][tr['hmc_steps'][n_cal:] > 0]):.0f} (median)"
                         if use_hmc and np.any(tr["hmc_steps"][n_cal:] > 0) else "")
                      + (f"; independence accepts in {int(indep_mask.sum())} hottest"
                         if independence else "")
                      + (f"; Lambda if all swaps were plain {np.nansum(info['rejection_plain']):.2f}"
                         f" / all transport {np.nansum(info['rejection_transport']):.2f}, "
                         f"transport {info['transport_seconds'] / max(t_round, 1e-9):.0%} of "
                         "the time" if "rejection_transport" in info else "")
                      + (f" -> {len(betas)} replicas" if respace else "")
                      + (" (capped)" if info.get("capped") else ""))
            warm_state = None
            # resumable at the start of the next round (fresh round state)
            save("warmup", {"round": r + 1, "fresh": True})
        ident = np.arange(len(betas))
        last_end = np.full(len(betas), -1)
        # every slot's state at the end of warmup (e.g. the start of simulated
        # tempering, jax_st.st_start_from_pt; ladder_samples[0] comes after
        # the first production sweep)
        if exchange:
            warmup_end = {"theta": np.asarray(TH, dtype=np.float32), "V": V.copy(),
                          "S": np.asarray(S_cur, dtype=np.float32), "betas": betas.copy()}

    # ---- production ---------------------------------------------------------
    keys = ("V", "identity", "acceptance", "n_leapfrog", "divergent", "swap_prob",
            "move_local", "move_swap", "independence_p", "hmc_steps", "local_change",
            "kernel_change", "swap_prob_plain", "swap_prob_transport", "swap_transport",
            "transport_seconds", "extra_seconds", "slice_evals", "extra_info", "groups",
            "top_summaries", "lockstep_efficiency", "seconds", "summaries",
            "summary_sweeps", "samples", "sample_sweeps", "ladder_samples",
            "ladder_sweeps")
    rec = {k: [] for k in keys}
    if prev is not None and warm_state is None and prev["state"]["phase"] == "production":
        for k in keys:
            if k in prev and len(prev[k]):
                rec[k] = list(prev[k])
        if len(rec["slice_evals"]) < len(rec["V"]):     # results from before 2026-10-15a
            rec["slice_evals"] = ([np.full(len(betas), -1, np.int32)]
                                  * (len(rec["V"]) - len(rec["slice_evals"]))
                                  + rec["slice_evals"])
        cnt["round_trips"] = int(prev.get("round_trips", 0))
        cnt["tours"] = int(prev.get("tours", 0))
        tour_sweeps = list(prev.get("tour_sweeps", []))
    n_prod0 = len(rec["V"])
    bar = None
    if lvl >= 1:
        try:
            from tqdm.auto import tqdm
            n_bar = int(num_sweeps)
            if stop_after_sweeps is not None:
                n_bar = min(n_bar, max(int(stop_after_sweeps) - cnt["sweeps"], 0))
            bar = tqdm(total=n_bar, desc=f"replica exchange ({len(betas)} replicas)")
        except ImportError:
            pass
    if use_hmc and int(num_sweeps) > 0 and T_hmc is None:
        raise ValueError(f"local_kernel={local_kernel!r}: no integration times calibrated "
                         "in warmup")
    for s in range(int(num_sweeps)):
        if out_of_time():
            stopped = True
            break
        j = n_prod0 + s                       # production sweep index
        out = run_sweep(n_done, None, use_hmc)
        n_done += 1
        timing["production"] += out["seconds"] - out["compile_seconds"]
        cnt["round_trips"] += out["trip"]
        if out["tour"]:
            cnt["tours"] += 1
            tour_sweeps.append(j)
        for k in ("V", "identity", "acceptance", "n_leapfrog", "divergent", "swap_prob",
                  "move_local", "move_swap", "independence_p", "hmc_steps", "local_change",
                  "kernel_change", "swap_prob_plain", "swap_prob_transport",
                  "swap_transport", "transport_seconds", "extra_seconds", "slice_evals"):
            rec[k].append(np.asarray(out[k], dtype=np.float32 if k in
                                     ("V", "acceptance", "swap_prob", "move_local",
                                      "move_swap", "independence_p", "local_change",
                                      "kernel_change", "swap_prob_plain",
                                      "swap_prob_transport", "swap_transport") else None))
        rec["groups"].append(out["groups"])
        rec["extra_info"].append(out["extra_info"])
        rec["top_summaries"].append(np.asarray(out["S"][-1], dtype=np.float32))
        rec["lockstep_efficiency"].append(out["lockstep"])
        rec["seconds"].append(out["seconds"])
        if j % int(trace_every) == 0:
            rec["summaries"].append(np.asarray(out["S"], dtype=np.float32))
            rec["summary_sweeps"].append(j)
        if j % int(keep_every) == 0:
            rec["samples"].append(np.asarray(TH[-1], dtype=np.float32))
            rec["sample_sweeps"].append(j)
        if keep_ladder_every and j % int(keep_ladder_every) == 0:
            rec["ladder_samples"].append(np.asarray(TH, dtype=np.float32))
            rec["ladder_sweeps"].append(j)
        if bar is not None:
            bar.update(1)
            bar.set_postfix(refresh=False, trips=cnt["round_trips"], tours=cnt["tours"],
                            acc1=f"{out['acceptance'][-1]:.2f}",
                            lockstep=f"{out['lockstep']:.2f}")
        if checkpoint_path and (s + 1) % int(checkpoint_every) == 0:
            save("production")
    if bar is not None:
        bar.close()
    result = make_result("production")
    save("production")
    if stopped:
        stop_message("production")
    if lvl >= 1 and int(num_sweeps) > 0 and len(rec["V"]) and exchange:
        # (fixed-temperature runs have no ladder, tours or beta = 1 stream to report)
        pt_report(result)
    return result


# ---------------------------------------------------------------------------
# scene model
# ---------------------------------------------------------------------------

def build_tempered_preconditioners(observations, model, sps, spatial_priors=None,
                                   betas=(1.0, 0.1, 0.01, 0.001), patch=5,
                                   shared_block="auto", amplitude="auto", amplitude_kwargs=None,
                                   curvature="gauss-newton", gn_kwargs=None,
                                   shared_coupling="block", verbose=None):
    """Per-temperature preconditioners for :func:`run_replica_exchange`.

    At every ``beta``, for the target ``prior x likelihood**beta`` at
    ``model.theta`` (the reference the run is centred on): the per-pixel
    blocks (:func:`~spased.fitting.jax_sampling.estimate_gn_block_diag_imm_fast`),
    a dense block for the free shared parameters
    (:func:`~spased.fitting.jax_sampling.estimate_shared_block`: exact
    Hessian, eigenvalues floored at 1, so a weakly constrained shared
    direction keeps unit scale) and the coarse correction built on both
    (:func:`~spased.fitting.jax_sampling.estimate_coarse_correction`).
    Replicas use the band nearest their temperature in ``ln beta``.

    All of it is built in the flux-level coordinates of the amplitude
    parameters (:func:`~spased.models.amplitude_map.build_amplitude_map`,
    scaled to each ``beta``), which the bands then sample in.

    Parameters
    ----------
    shared_block : "auto" or bool
        ``"auto"``: whenever the model has free shared parameters.
    amplitude : "auto" or bool
        Flux-level coordinates for the free spatial parameters the spectral
        model declares as amplitudes. ``"auto"``: whenever there are any;
        ``True`` raises if there are none.
    amplitude_kwargs : dict, optional
        Passed to ``build_amplitude_map`` (e.g. ``shared="reference"``).
    curvature : {"gauss-newton", "exact"}
        Curvature of the shared block and coarse correction. Default
        ``"gauss-newton"``: the likelihood part is PSD by construction and
        the prior part is PSD-projected, so bands built away from their own
        mode (every tempered band at ``model.theta``) get a valid metric;
        coarse modes are stretched at most ``max_stretch`` (30) times beyond
        the per-pixel blocks. ``"exact"``: Hessian products (only right at a
        mode).
    shared_coupling : {"block", "photometric"}
        How the free shared parameters enter (with ``shared_block``).
        ``"block"`` (default): :func:`~spased.fitting.jax_sampling.estimate_shared_block`,
        their conditional curvature (pixels held fixed, ``K = 0``): the
        shared-pixel ridge is left to the sampler. ``"photometric"``
        (experimental): ``K != 0`` from
        ``estimate_gn_block_diag_imm_fast(..., shared_coupling=True)`` at each
        temperature, so a shared step carries every pixel's compensating
        change (matched at the photometry level, in the amplitude-map
        coordinates); ``S`` along the coupled directions is Gauss-Newton plus
        the PSD-projected exact prior (as ``curvature="gauss-newton"``), its
        eigenvalues floored at 1 like the uncoupled block. With ``K = 0`` the
        two agree up to the prior's projection.

    Returns
    -------
    list of dict ``{"beta", "mass_chol", "shared_coupling", "coarse_correction",
    "amplitude_map"}``
    """
    from ..fitting.jax_sampling import (estimate_gn_block_diag_imm_fast, estimate_coarse_correction,
                               estimate_shared_block)
    from ..models.amplitude_map import build_amplitude_map
    lvl = verbosity(verbose, model)
    if shared_block == "auto":
        shared_block = any(n in model.theta_index for n in model.layout.shared_names)
    if shared_coupling not in ("block", "photometric"):
        raise ValueError("shared_coupling must be 'block' or 'photometric'")
    amap = None
    if amplitude:
        amap = build_amplitude_map(observations, model, sps, beta=1.0, verbose=lvl >= 1,
                                   **(amplitude_kwargs or {}))
        if not amap["names"]:
            if amplitude is True:
                raise ValueError("amplitude=True: the model has no free spatial "
                                 "amplitude parameter")
            amap = None
    out = []
    for b in betas:
        t0 = time.time()
        # the spatial response does not depend on beta; only the scale does
        am = None if amap is None else dict(amap, beta=float(b))
        coupled = bool(shared_block) and shared_coupling == "photometric"
        mass_chol, _, gn_info = estimate_gn_block_diag_imm_fast(
            observations, model, sps, spatial_priors=spatial_priors, beta=float(b),
            amplitude_map=am, verbose=lvl >= 2, shared_coupling=coupled,
            **({"coupling_min_curvature": 1.0} if coupled else {}), **(gn_kwargs or {}))
        if coupled:
            sc = gn_info["shared_coupling"]
        elif shared_block:
            sc = estimate_shared_block(observations, model, sps, spatial_priors=spatial_priors,
                                       beta=float(b), amplitude_map=am, curvature=curvature,
                                       verbose=lvl >= 2)
        else:
            sc = None
        cc = estimate_coarse_correction(
            observations, model, sps, mass_chol=mass_chol, spatial_priors=spatial_priors,
            shared_coupling=sc, patch=patch, beta=float(b), progress=lvl >= 1,
            amplitude_map=am, curvature=curvature, verbose=lvl >= 2)
        out.append({"beta": float(b), "mass_chol": np.asarray(mass_chol),
                    "shared_coupling": sc, "coarse_correction": cc, "amplitude_map": am})
        if lvl >= 1:
            ev = cc["eigenvalues"]
            print(f"[preconditioners] beta = {b:g}: built in {(time.time() - t0) / 60:.1f} "
                  f"min; coarse curvature eigenvalues {ev[0]:.3g} ... {ev[-1]:.3g}"
                  + (f", {cc['n_negative']} non-positive (left at the per-pixel metric)"
                     if cc["n_negative"] else "")
                  + (f", {cc['n_floored']} floored" if cc.get("n_floored") else "")
                  + (f"; shared {'coupled (K != 0)' if coupled else 'block'} eigenvalues "
                     f"{sc['eigenvalues'][0]:.3g} ... "
                     f"{sc['eigenvalues'][-1]:.3g} ({sc['n_floored']} floored at 1)"
                     if sc is not None else "")
                  + (f"; compensation residual |h - GK|/|h| median "
                     f"{np.nanmedian(sc['residual_fraction']):.2g}, step gain "
                     f"{np.nanmin(sc['step_gain']):.2g} - {np.nanmax(sc['step_gain']):.2g}"
                     if coupled else ""))
    return out


def _scene_reference(model, spatial_priors, reference):
    """Spatial priors of the reference ``q`` and those left to the ratio.

    ``q`` is the joint prior when its draws are exact. Otherwise ``q`` keeps
    the GMRF priors and the radial priors on parameters without a GMRF, and
    the other spatial priors move into ``V`` (``ln p - ln q``), tempered
    with the likelihood. Anything still not exactly sampleable is an
    explicit implementation requirement.
    """
    from ..fitting.prior_draws import _exact_prior_plan, _continuity_precision, _is_a
    from ..priors.continuity_prior import ContinuityPrior
    from ..priors.radial_prior import RadialDecayPrior
    plan, reason = _exact_prior_plan(model, spatial_priors)
    if plan is not None:
        return spatial_priors, [], "exact joint prior draws (q = prior)"
    if reference == "prior":
        raise NotImplementedError(f"exact prior draws do not apply ({reason})")
    precision = _continuity_precision(spatial_priors, model)
    kept, omitted = [], []
    for p in (spatial_priors.priors if spatial_priors is not None else []):
        if _is_a(p, ContinuityPrior):
            kept.append(p)
        elif _is_a(p, RadialDecayPrior) and not any(
                np.any(np.asarray(precision.get(n, 0.0)) > 0) for n in p.param_names):
            kept.append(p)
        else:
            omitted.append(p)
    q_set = SpatialPriorSet(kept) if kept else None
    plan, reason_q = _exact_prior_plan(model, q_set)
    if plan is None or not omitted:
        raise NotImplementedError(
            "replica exchange needs an independently sampleable reference covering "
            f"the prior's support: exact joint prior draws do not apply ({reason})"
            + (f", nor without {', '.join(type(p).__name__ for p in omitted)} "
               f"({reason_q})" if omitted else "")
            + ". A sampler for this prior structure has to be implemented; the "
            "scientific prior is not changed to suit the sampler.")
    desc = ("q = prior without " + ", ".join(type(p).__name__ for p in omitted)
            + f" (exact prior draws do not apply: {reason}); the omitted terms are "
            "tempered with the likelihood")
    return q_set, omitted, desc


def _regularized_blocks(H, L_old, max_stretch):
    """Per-pixel Cholesky factors of ``H`` (``(n_pix, b, b)``), regularized
    relative to the current factors ``L_old``: in the current metric's
    coordinates non-positive eigenvalues keep the current metric (1) and
    positive ones are floored at ``1 / max_stretch**2`` (no direction
    stretched more than ``max_stretch`` beyond the current blocks)."""
    L_old = np.asarray(L_old, dtype=np.float64)
    Li = np.linalg.inv(L_old)
    M = Li @ np.asarray(H, dtype=np.float64) @ np.swapaxes(Li, 1, 2)
    ev, U = np.linalg.eigh(0.5 * (M + np.swapaxes(M, 1, 2)))
    floor = 1.0 / float(max_stretch) ** 2
    ev = np.where(ev <= 0, 1.0, np.maximum(ev, floor))
    M_reg = (U * ev[:, None, :]) @ np.swapaxes(U, 1, 2)
    H_reg = L_old @ M_reg @ np.swapaxes(L_old, 1, 2)
    H_reg = 0.5 * (H_reg + np.swapaxes(H_reg, 1, 2))
    return np.linalg.cholesky(H_reg)


def reestimate_preconditioners(observations, model, sps, preconditioners, states_by_band,
                               spatial_priors=None, max_stretch=30.0, verbose=None):
    """Experimental: rebuild tempered preconditioner bands from states the
    replicas of each band visited (instead of the single reference).

    For band ``i`` with states ``states_by_band[i]`` (physical ``(n, ndim)``):
    the per-pixel Gauss-Newton blocks, the shared block (Gauss-Newton) and the
    coarse curvature (Gauss-Newton, in the new blocks' coordinates) are
    averaged over the states; the blocks are regularized relative to the
    current ones and the coarse curvature as in
    :func:`~spased.fitting.jax_sampling.estimate_coarse_correction` (no
    direction stretched more than ``max_stretch``). The band's amplitude map
    and centring reference (``model.theta``) are kept; bands without states
    are returned unchanged. Preconditioning only: the sampled density is
    unchanged, so physical states carry over.
    """
    from ..fitting.jax_sampling import (estimate_gn_block_diag_imm_fast, estimate_coarse_correction,
                               estimate_shared_block, _regularize_coarse_curvature)
    lvl = verbosity(verbose, model)
    dtype = _float_dtype()
    out = []
    for i, pc in enumerate(preconditioners):
        states = states_by_band.get(i)
        if states is None or len(states) == 0 or pc.get("mass_chol") is None:
            out.append(pc)
            continue
        t0 = time.time()
        b = float(pc["beta"])
        am = pc.get("amplitude_map")
        _, _, unc = model.build_log_posterior_fn(observations, sps, spatial_priors=spatial_priors,
                                                 amplitude_map=am)
        us = [np.asarray(unc(jnp.asarray(th, dtype=dtype))) for th in np.atleast_2d(states)]
        H = 0.0
        for u in us:
            L = np.asarray(estimate_gn_block_diag_imm_fast(
                observations, model, sps, u_map=u, spatial_priors=spatial_priors, beta=b,
                amplitude_map=am, verbose=False)[0], dtype=np.float64)
            H = H + L @ np.swapaxes(L, 1, 2)
        mass_chol = _regularized_blocks(H / len(us), pc["mass_chol"],
                                        max_stretch).astype(np.float32)
        sc = None
        if pc.get("shared_coupling") is not None:
            Hs, last = [], None
            for u in us:
                last = estimate_shared_block(observations, model, sps, u_map=u,
                                             spatial_priors=spatial_priors, beta=b,
                                             amplitude_map=am, curvature="gauss-newton",
                                             verbose=False)
                Hs.append(last["H_shared"])
            Hm = np.mean(Hs, axis=0)
            Hm = 0.5 * (Hm + Hm.T)
            ev, Q = np.linalg.eigh(Hm)
            mc = float(last["min_curvature"])
            sc = dict(last, L_S=np.linalg.cholesky((Q * np.maximum(ev, mc)) @ Q.T),
                      H_shared=Hm, eigenvalues=ev, n_floored=int(np.sum(ev < mc)),
                      n_states=len(us))
        cc_old, cc = pc.get("coarse_correction"), None
        if cc_old is not None:
            Ss, last = [], None
            for u in us:
                last = estimate_coarse_correction(
                    observations, model, sps, mass_chol=mass_chol, spatial_priors=spatial_priors,
                    shared_coupling=sc, u_ref=u, patch=int(cc_old["patch"]), beta=b,
                    amplitude_map=am, curvature="gauss-newton", max_stretch=max_stretch,
                    progress=False, verbose=False)
                Ss.append(last["S_raw"])
            S_raw = np.mean(Ss, axis=0)
            S_used, ev, ev_used, n_neg, n_fl, floor = _regularize_coarse_curvature(
                S_raw, max_stretch)
            cc = dict(last, S=S_used, S_raw=S_raw, eigenvalues=ev, eigenvalues_used=ev_used,
                      n_negative=n_neg, n_floored=n_fl, eig_floor=floor,
                      u_ref=np.asarray(cc_old["u_ref"]), n_states=len(us))
        out.append(dict(pc, mass_chol=mass_chol, shared_coupling=sc, coarse_correction=cc,
                        reestimated_from=len(us)))
        if lvl >= 1:
            msg = f"[preconditioners] beta = {b:g}: re-estimated from {len(us)} states in " \
                  f"{(time.time() - t0) / 60:.1f} min"
            if cc is not None:
                msg += (f"; coarse eigenvalues {cc['eigenvalues'][0]:.3g} ... "
                        f"{cc['eigenvalues'][-1]:.3g} (before: {cc_old['eigenvalues'][0]:.3g}"
                        f" ... {cc_old['eigenvalues'][-1]:.3g})")
            print(msg)
    return out


def _slice_tables(model, sps, phys, R, patterns):
    """Slice moves that leave every shared parameter unchanged keep the
    emulator's conditional tables fixed: ``prepare(theta) -> tables`` and
    ``V_tables(theta, tables)`` (the same V with those tables), evaluated once
    per slice sweep instead of once per trial. Empty when the model has no
    conditional emulator terms or a pattern moves a shared parameter."""
    import dataclasses
    from ..models.amplitude_map import _EmulatorWithTables
    cfm = getattr(model, "_combined_filter_matrix", None)
    emu = getattr(cfm, "emulator", None)
    if emu is None or not any(t.get("conditional") for t in emu.terms):
        return {}
    lay = model.layout
    shi = np.asarray(lay.shared_indices()[0], dtype=int).reshape(-1)
    if shi.size and np.any(np.asarray(patterns)[:, shi] != 0):
        return {}

    def prepare(theta):
        return emu.conditional_tables(dict(lay.unpack(theta)), sps, cfm)

    def V_tables(theta, tables):
        proj = dataclasses.replace(cfm, emulator=_EmulatorWithTables(emu, tables))
        v = phys.log_likelihood(theta, proj)
        return v if R is None else v - R(theta)

    return {"prepare": prepare, "V_tables": V_tables}


def _scene_target(observations, model, sps, spatial_priors, preconditioners,
                  precondition_betas=(1.0, 0.1, 0.01, 0.001), reference="auto",
                  slice_moves="auto", slice_patterns_per_sweep=5, slice_width=0.1,
                  slice_max_steps=8, regions=None, reestimate_max_stretch=30.0,
                  shared_slices=False, verbose=None):
    """The :func:`replica_exchange` target of a scene model, and the result
    extras (reference description, preconditioners, reference point).
    ``shared_slices``: also slice moves along every free shared parameter
    (see :func:`run_replica_exchange`)."""
    from ..fitting.prior_draws import draw_exact_prior
    from ..fitting.diagnostics import summary_matrix
    from ..fitting.jax_sampling import _physical_move_box, make_slice_patterns
    lvl = verbosity(verbose, model)
    dtype = _float_dtype()
    theta_ref = np.asarray(model.theta, dtype=float)
    gauss = isinstance(reference, dict)
    if gauss:
        q_priors, omitted = None, []
        ref_desc = ("diagonal Gaussian in a band's sampler coordinates (experimental; "
                    "V = ln p + ln L - ln q)")
    else:
        q_priors, omitted, ref_desc = _scene_reference(model, spatial_priors, reference)
    if lvl >= 1:
        print(f"[replica exchange] reference: {ref_desc}")
    if preconditioners is None:
        preconditioners = build_tempered_preconditioners(
            observations, model, sps, spatial_priors=spatial_priors,
            betas=precondition_betas, verbose=verbose)
    elif isinstance(preconditioners, str):
        if preconditioners != "identity":
            raise ValueError(f"preconditioners: unknown option {preconditioners!r}")
        preconditioners = [{"beta": 1.0, "mass_chol": None, "coarse_correction": None}]

    R = None
    if omitted:
        lp_q, _, _ = model.build_log_posterior_fn(observations, sps,
                                                  spatial_priors=q_priors, u_ref="init")
    if gauss:
        # q(theta) = N(u(theta); mu, var) |du/dtheta| in the chosen band's coordinates;
        # R = ln q - ln p enters exactly as the omitted-prior terms do (reference
        # ln p + R = ln q, V = ln L - R = ln p + ln L - ln q)
        b_q = float(reference.get("band_beta", max(float(pc["beta"]) for pc in preconditioners)))
        pc_q = next(pc for pc in preconditioners if float(pc["beta"]) == b_q)
        lp_g, con_g, uncon_g = model.build_log_posterior_fn(
            observations, sps, spatial_priors=spatial_priors, mass_chol=pc_q.get("mass_chol"),
            shared_coupling=pc_q.get("shared_coupling"),
            coarse_correction=pc_q.get("coarse_correction"),
            amplitude_map=pc_q.get("amplitude_map"), u_ref="init")
        mu_q, var_q = (np.asarray(x, dtype=float) for x in reference["gaussian_u"])
        if mu_q.shape != (model.ndim,) or var_q.shape != (model.ndim,) or np.any(var_q <= 0):
            raise ValueError("reference['gaussian_u']: (mu, var) of shape (ndim,), var > 0")
        mu_j, ivar_j = jnp.asarray(mu_q, dtype=dtype), jnp.asarray(1.0 / var_q, dtype=dtype)

        def R(th):
            u = uncon_g(th)
            return -0.5 * jnp.sum((u - mu_j) ** 2 * ivar_j) - lp_g.log_prior(u)
        con_g_v = jax.jit(jax.vmap(con_g))
    phys = None

    def make_bands(pcs):
        nonlocal phys, R
        out = []
        for pc in pcs:
            lp, con, uncon = model.build_log_posterior_fn(
                observations, sps, spatial_priors=spatial_priors,
                mass_chol=pc.get("mass_chol"), shared_coupling=pc.get("shared_coupling"),
                coarse_correction=pc.get("coarse_correction"),
                amplitude_map=pc.get("amplitude_map"), u_ref="init")
            cc = pc.get("coarse_correction")
            if cc is not None and not np.allclose(np.asarray(cc["u_ref"]),
                                                  np.asarray(lp.u_ref), atol=1e-4):
                raise ValueError(f"preconditioner beta={pc['beta']}: built at a different "
                                 "reference than model.theta")
            if phys is None:
                phys = lp.physical
                if omitted:
                    R = (lambda th, a=lp_q.physical.log_prior, b=phys.log_prior:
                         a(th) - b(th))
            if R is None:
                log_ref, V = lp.log_prior, lp.log_likelihood
                parts = lp.log_prior_and_likelihood

                def tempered(u, b, lp=lp):
                    a, v = lp.log_prior_and_likelihood(u)
                    return a + b * v
            else:
                log_ref = lambda u, lp=lp, con=con: lp.log_prior(u) + R(con(u))
                V = lambda u, lp=lp, con=con: lp.log_likelihood(u) - R(con(u))

                def parts(u, lp=lp, con=con):
                    a, v = lp.log_prior_and_likelihood(u)
                    r = R(con(u))
                    return a + r, v - r

                def tempered(u, b, lp=lp, con=con):
                    a, v = lp.log_prior_and_likelihood(u)
                    r = R(con(u))
                    return a + r + b * (v - r)
            band = {"beta": float(pc["beta"]), "to_u": uncon, "to_theta": con,
                    "log_ref": log_ref, "V": V, "tempered": tempered, "parts": parts}
            par = getattr(lp, "parametric", None)
            if par is not None:
                # the same density with the band's arrays as an argument: one
                # compiled kernel serves every band with the same structure
                f_pl, f_con = par["log_prior_and_likelihood"], par["to_theta"]
                if R is None:
                    def tempered_p(u, b, P, f=f_pl):
                        a, v = f(u, P)
                        return a + b * v
                    log_ref_p, V_p = par["log_prior"], par["log_likelihood"]
                    parts_p = f_pl
                else:
                    def tempered_p(u, b, P, f=f_pl, con=f_con):
                        a, v = f(u, P)
                        r = R(con(u, P))
                        return a + r + b * (v - r)

                    def parts_p(u, P, f=f_pl, con=f_con):
                        a, v = f(u, P)
                        r = R(con(u, P))
                        return a + r, v - r
                    log_ref_p = (lambda u, P, f=par["log_prior"], con=f_con:
                                 f(u, P) + R(con(u, P)))
                    V_p = (lambda u, P, f=par["log_likelihood"], con=f_con:
                           f(u, P) - R(con(u, P)))
                band["parametric"] = {"P": par["params"],
                                      "signature": (par["signature"], R is None),
                                      "to_u": par["to_u"], "to_theta": f_con,
                                      "log_ref": log_ref_p, "V": V_p, "tempered": tempered_p,
                                      "parts": parts_p}
            out.append(band)
        return out

    bands = make_bands(preconditioners)

    def make_coordinate_bands(pcs):
        """Each band's amplitude map alone (no linear preconditioner),
        centred at the reference: the common coordinates of curvature
        transport families (``("coordinate_band", c)``). Closures only;
        compiled on first use."""
        out = []
        for pc in pcs:
            lp, con, uncon = model.build_log_posterior_fn(
                observations, sps, spatial_priors=spatial_priors,
                amplitude_map=pc.get("amplitude_map"), u_ref="init")
            if R is None:
                parts = lp.log_prior_and_likelihood
            else:
                def parts(u, lp=lp, con=con):
                    a, v = lp.log_prior_and_likelihood(u)
                    r = R(con(u))
                    return a + r, v - r
            out.append({"beta": float(pc["beta"]), "to_u": uncon, "to_theta": con,
                        "parts": parts,
                        "log_ref": lambda u, f=parts: f(u)[0],
                        "V": lambda u, f=parts: f(u)[1]})
        return out

    coordinate_bands = make_coordinate_bands(preconditioners)
    if R is None:
        V_theta, phys_log_ref = phys.log_likelihood, phys.log_prior
    else:
        V_theta = lambda th: phys.log_likelihood(th) - R(th)
        phys_log_ref = lambda th: phys.log_prior(th) + R(th)

    lo_m, hi_m = _physical_move_box(phys.bounds)
    lo_np, hi_np = np.asarray(lo_m, dtype=float), np.asarray(hi_m, dtype=float)

    def sample_reference(rng, n):
        if gauss:
            u = mu_q + np.sqrt(var_q) * rng.standard_normal((int(n), model.ndim))
            # in chunks: the amplitude-map inverse holds ~40 MB per draw on the device
            th = np.concatenate([np.asarray(con_g_v(jnp.asarray(u[i:i + 32], dtype=dtype)),
                                            dtype=float) for i in range(0, len(u), 32)])
        else:
            th, _ = draw_exact_prior(model, q_priors, int(n), rng)
        # endpoints have no finite sampling coordinate: stay a hair inside
        return np.clip(th, lo_np, hi_np)

    slice_cfg = None
    if isinstance(slice_moves, str):
        if slice_moves != "auto":
            raise ValueError(f"slice_moves: unknown option {slice_moves!r}")
        slice_moves = True if any(n in model.theta_index
                                  for n in model.layout.spatial_names) else None
    if slice_moves is not None and slice_moves is not False:
        if slice_moves is True:
            slice_moves = make_slice_patterns(model)
        P = np.asarray(slice_moves["patterns"] if isinstance(slice_moves, dict)
                       else slice_moves, dtype=np.float32)
        slice_cfg = {"patterns": jnp.asarray(P, dtype=dtype),
                     "n_per": int(max(1, min(slice_patterns_per_sweep, P.shape[0]))),
                     "width": jnp.asarray(slice_width, dtype=dtype),
                     "max_steps": int(slice_max_steps), "lo": lo_m, "hi": hi_m,
                     "phys_log_ref": phys_log_ref}
        slice_cfg.update(_slice_tables(model, sps, phys, R, P))
    if shared_slices:
        if slice_cfg is None:
            raise ValueError("shared_slices needs the spatial slice moves on")
        shi = np.asarray(model.layout.shared_indices()[0], dtype=int).reshape(-1)
        if shi.size == 0:
            raise ValueError("shared_slices: the model has no free shared parameters")
        scales = np.asarray(model.layout.prior_scales(), dtype=float)
        Ps = np.zeros((shi.size, model.ndim), np.float32)
        Ps[np.arange(shi.size), shi] = scales[shi]
        # the same rule as the spatial patterns: up to slice_patterns_per_sweep per sweep,
        # drawn without replacement
        slice_cfg["shared"] = {"patterns": jnp.asarray(Ps, dtype=dtype),
                               "n_per": int(max(1, min(slice_patterns_per_sweep, shi.size)))}
        if lvl >= 1:
            print(f"[replica exchange] shared-parameter slice moves: {shi.size} parameters, "
                  f"{slice_cfg['shared']['n_per']} per sweep (full V per trial)")

    A, snames = summary_matrix(model, regions=regions)
    target = {"ndim": model.ndim, "bands": bands, "V_theta": V_theta,
              "sample_reference": sample_reference, "summary_matrix": A,
              "summary_names": snames, "slice": slice_cfg,
              "coordinate_bands": coordinate_bands}
    current = {"pcs": preconditioners}

    def rebuild(states_by_band):
        if R is not None:
            raise NotImplementedError(
                "preconditioner re-estimation with an omitted-prior reference: the "
                "bands' curvature would need the bridge terms (open issue 5)")
        new = reestimate_preconditioners(
            observations, model, sps, current["pcs"], states_by_band,
            spatial_priors=spatial_priors, max_stretch=reestimate_max_stretch,
            verbose=verbose)
        current["pcs"] = new
        return make_bands(new), {"preconditioners": new}

    target["rebuild"] = rebuild
    extras = {"reference": ref_desc, "preconditioners": preconditioners,
              "theta_ref": theta_ref}
    return target, extras


# scene targets (with their compiled kernels) kept from earlier
# run_replica_exchange calls in this session; a module reload starts empty
_TARGET_CACHE = []
_TARGET_CACHE_SIZE = 2


def clear_kernel_cache():
    """Forget the scene targets and compiled kernels kept from earlier
    :func:`run_replica_exchange` calls. Needed after editing model code in a
    running session, or after changing the model, observations, priors or
    preconditioners in place (the reuse check compares objects, not their
    contents, except ``model.params`` and ``model.theta``)."""
    _TARGET_CACHE.clear()


def _target_key(observations, model, sps, spatial_priors, preconditioners, settings):
    """Identity of a scene target: the objects it closes over (by identity),
    the model's current parameter values (by content), dtype and settings."""
    import hashlib
    h = hashlib.sha1(np.asarray(model.theta, dtype=np.float64).tobytes())
    params = getattr(model, "params", None) or {}
    for k in sorted(params):
        h.update(str(k).encode())
        try:
            h.update(np.ascontiguousarray(np.asarray(params[k], dtype=np.float64)).tobytes())
        except (TypeError, ValueError):
            h.update(repr(params[k]).encode())
    objs = (observations, model, sps, spatial_priors, preconditioners,
            getattr(model, "emulator", None))
    return tuple(id(o) for o in objs) + (h.hexdigest(), str(_float_dtype()), settings), objs


def _cached_scene_target(observations, model, sps, priors_arg, spatial_priors,
                         preconditioners, precondition_betas=(1.0, 0.1, 0.01, 0.001),
                         reference="auto", slice_moves="auto", slice_patterns_per_sweep=5,
                         slice_width=0.1, slice_max_steps=8, regions=None, reestimate=None,
                         reuse_kernels=True, lvl=1, shared_slices=False):
    """The scene target, reused (with its compiled kernels) from an earlier
    call in this session when it was built from the same objects and
    settings; not with re-estimation (it changes the target's bands during
    the run). ``priors_arg``: the spatial priors as passed (the key compares
    objects); ``spatial_priors``: as a prior set."""
    reest = dict(reestimate or {})
    simple = lambda x: x if x is None or isinstance(x, (str, bool)) else ("id", id(x))
    settings = (tuple(float(b) for b in precondition_betas), simple(reference), simple(slice_moves),
                int(slice_patterns_per_sweep), float(slice_width), int(slice_max_steps),
                simple(regions), bool(shared_slices))
    reusable = (reuse_kernels and reestimate is None and preconditioners is not None
                and not isinstance(preconditioners, str))
    hit = None
    if reusable:
        key, _ = _target_key(observations, model, sps, priors_arg, preconditioners, settings)
        hit = next((e for e in _TARGET_CACHE if e["key"] == key), None)
    if hit is not None:
        target, extras = hit["target"], dict(hit["extras"])
        if lvl >= 1:
            print(f"[replica exchange] reference: {extras['reference']}")
            print("[replica exchange] reusing the target and compiled kernels of an earlier "
                  "call in this session (same model, data, priors and preconditioners; "
                  "clear_kernel_cache() after editing model code or changing them in place)")
        return target, extras
    target, extras = _scene_target(
        observations, model, sps, spatial_priors, preconditioners,
        precondition_betas=precondition_betas, reference=reference,
        slice_moves=slice_moves, slice_patterns_per_sweep=slice_patterns_per_sweep,
        slice_width=slice_width, slice_max_steps=slice_max_steps, regions=regions,
        reestimate_max_stretch=float(reest.get("max_stretch", 30.0)),
        shared_slices=shared_slices, verbose=lvl)
    if reuse_kernels and reestimate is None:
        # keyed by the preconditioners actually used (built ones included),
        # which continue_from passes on to the next call
        key, objs = _target_key(observations, model, sps, priors_arg,
                                extras["preconditioners"], settings)
        _TARGET_CACHE.insert(0, {"key": key, "target": target, "extras": extras,
                                 "refs": objs + (slice_moves, regions)})
        del _TARGET_CACHE[_TARGET_CACHE_SIZE:]
    return target, extras


def run_replica_exchange(observations, model, sps, spatial_priors=None,
                         preconditioners=None, precondition_betas=(1.0, 0.1, 0.01, 0.001),
                         reference="auto", slice_moves="auto", slice_patterns_per_sweep=5,
                         slice_width=0.1, slice_max_steps=8, regions=None,
                         reestimate=None, continue_from=None, reuse_kernels=True,
                         shared_slices=False, verbose=None, **kwargs):
    """Adaptive non-reversible replica exchange for a scene model.

    The same rules on every image: the reference, ladder, replica count,
    step sizes and per-temperature preconditioners are chosen by the
    procedure (:func:`replica_exchange`). Set ``model.emulator`` first (the
    photometry emulator makes batched replicas cheap); ``model.theta`` is the
    centring reference (e.g. the Jacobian-adjusted optimum from
    ``prepare_sampling``) and the start of every replica above ``beta = 0``.

    Parameters
    ----------
    observations, model, sps, spatial_priors :
        As for :func:`run_jax_nuts`.
    preconditioners : list of dict, "identity" or None
        ``{"beta", "mass_chol", "shared_coupling", "coarse_correction"}`` per
        band (missing keys: none), e.g. from
        :func:`build_tempered_preconditioners` (built at ``model.theta``).
        None builds them at ``precondition_betas``; ``"identity"``: one band,
        no preconditioning.
    reference : "auto", "prior" or dict
        ``"auto"``: exact joint prior draws when they apply, otherwise the
        prior without the spatial priors that block exact draws, with those
        tempered as part of ``V``; raises ``NotImplementedError`` if no such
        reference exists. ``"prior"``: exact prior draws or an error.
        Experimental (a single-leg pilot of the variational reference,
        ``todo/v0_variational_reference.md``): ``{"gaussian_u": (mu, var)}``,
        a diagonal Gaussian in the sampler coordinates of the band with the
        largest beta (or ``"band_beta"``), exactly sampleable; the ladder
        then runs from it to the posterior with ``V = ln p + ln L - ln q``
        (the coordinate Jacobian of that band included). Pass only the
        bands the posterior-like path should use (e.g. the beta = 1 band).
    slice_moves : "auto", None, True, dict or ndarray
        Collective slice moves after the local kernel's transitions
        (:func:`~spased.fitting.jax_sampling.make_slice_patterns`; ``"auto"``:
        on whenever the model has free spatial parameters).
    regions : dict, optional
        Regions for the regional-mean summaries.
    shared_slices : bool
        Experimental (A3b's +S arm): after the spatial slice moves, slice
        moves along every free shared parameter (one unit pattern each, prior
        scale; up to ``slice_patterns_per_sweep`` per sweep without
        replacement, the spatial patterns' rule). Exact; each trial evaluates
        the full ``V`` (a shared change invalidates the emulator's conditional
        tables), so it costs more per line than a spatial pattern.
    reestimate : dict, optional
        Experimental per-band preconditioner re-estimation from warmup states
        (:func:`reestimate_preconditioners`): ``after_rounds`` (warmup round
        indices, default ``(1, 2)``), ``n_states`` (default 3),
        ``max_stretch`` (default 30). Off by default.
    continue_from : dict, optional
        A previous result or checkpoint (warmup or production): continue
        where it stopped (preconditioners, possibly re-estimated, and the
        reference point are taken from it and checked against the model).
    reuse_kernels : bool
        Keep the target and its compiled kernels for later calls in this
        session (the last two targets): a call with the same observations,
        model, sps, spatial priors, preconditioners (e.g. through
        ``continue_from``) and emulator objects, the same ``model.params`` /
        ``model.theta`` and settings skips building and recompiling
        (~4 min per band kernel otherwise). Not with ``reestimate``.
        :func:`clear_kernel_cache` forgets them (needed after editing model
        code in a running session or changing those objects in place).
    **kwargs :
        Passed to :func:`replica_exchange` (``num_sweeps``, ``batch_size``,
        ``time_budget`` (whole call, including building preconditioners),
        ``checkpoint_path``, ``independence``, ...).

    Returns
    -------
    dict
        As :func:`replica_exchange`, plus ``reference`` (description),
        ``preconditioners`` and ``theta_ref``.
    """
    from ..fitting.prior_draws import _as_prior_set
    call_start = time.time()
    lvl = verbosity(verbose, model)
    priors_arg = spatial_priors
    spatial_priors = _as_prior_set(spatial_priors)
    reest = dict(reestimate or {})
    if reestimate is not None:
        kwargs.setdefault("reestimate_after", tuple(reest.get("after_rounds", (1, 2))))
        kwargs.setdefault("n_reestimate_states", int(reest.get("n_states", 3)))
    theta_ref = np.asarray(model.theta, dtype=float)
    if continue_from is not None:
        if not np.allclose(np.asarray(continue_from["theta_ref"]), theta_ref,
                           rtol=0, atol=1e-6):
            raise ValueError("continue_from: model.theta is not the reference this run "
                             "was centred on (model.set_parameters(result['theta_ref']))")
        if preconditioners is None:
            preconditioners = continue_from["preconditioners"]
    if lvl >= 1 and getattr(model, "emulator", None) is None:
        print("[replica exchange] note: no photometry emulator (model.emulator); "
              "every replica runs the exact spectral model")

    target, extras = _cached_scene_target(
        observations, model, sps, priors_arg, spatial_priors, preconditioners,
        precondition_betas, reference, slice_moves, slice_patterns_per_sweep, slice_width,
        slice_max_steps, regions, reestimate, reuse_kernels, lvl, shared_slices=shared_slices)
    kwargs.setdefault("call_start", call_start)
    return replica_exchange(target, init_theta=theta_ref, continue_from=continue_from,
                            result_extras=extras, verbose=lvl, **kwargs)


def tempered_transition_log_ratio(betas, V_down, V_up):
    """Log acceptance ratio of a tempered transition (Neal 1996).

    For tempered densities ``p_i ∝ q exp(beta_i V)`` along an excursion
    ``betas[0]`` (the current temperature) ... ``betas[n]`` (the turning
    point): ``x̂_0 = x``, ``x̂_i = T_i(x̂_{i-1})`` for ``i = 1..n``,
    ``x̌_n = x̂_n``, ``x̌_{i-1} = T_i(x̌_i)`` for ``i = n..1``, proposal
    ``x̌_0``; each ``T_i`` reversible with respect to ``p_i`` (the same
    kernel on both legs; for a composition, the reverse order on the way
    back). The ratio is
    ``prod_{i=0}^{n-1} p_{i+1}(x̂_i)/p_i(x̂_i) * prod_{i=1}^{n} p_{i-1}(x̌_i)/p_i(x̌_i)``;
    the normalizing constants cancel.

    Parameters
    ----------
    betas : (n + 1,)
    V_down : (n, ...)
        ``V(x̂_0) .. V(x̂_{n-1})``: each state before its downward kernel.
    V_up : (n, ...)
        ``V(x̌_n) .. V(x̌_1)``: each state before its upward kernel, in the
        order applied.

    Returns
    -------
    log ratio, shape ``(...)``: accept ``x̌_0`` with ``min(1, exp(.))``.
    """
    b = np.asarray(betas, dtype=float)
    db = np.diff(b)                                   # beta_i - beta_{i-1}, i = 1..n
    V_down = np.asarray(V_down, dtype=float)
    V_up = np.asarray(V_up, dtype=float)
    if V_down.shape[0] != db.size or V_up.shape[0] != db.size:
        raise ValueError("V_down and V_up need one entry per step of the excursion")
    return (np.tensordot(db, V_down, axes=(0, 0))
            + np.tensordot(-db[::-1], V_up, axes=(0, 0)))


# per-sweep production records and statistics derived from them (not carried
# into a fixed-temperature start)
_PRODUCTION_RECORDS = (
    "V", "identity", "acceptance", "n_leapfrog", "divergent", "swap_prob", "move_local",
    "move_swap", "independence_p", "hmc_steps", "local_change", "kernel_change",
    "swap_prob_plain", "swap_prob_transport", "swap_transport", "transport_seconds",
    "extra_seconds", "slice_evals", "extra_info", "groups", "top_summaries", "lockstep_efficiency",
    "seconds", "summaries",
    "summary_sweeps", "samples", "sample_sweeps", "ladder_samples", "ladder_sweeps",
    "rejection", "Lambda", "round_trips", "tours", "tour_sweeps", "exploration_unresolved",
    "unresolved_reasons", "stopped_early", "budget_overrun", "band_of_slot")


def fixed_temperature_start(result, slots, theta, match_steps=True, burn_in=0,
                            phase="production", keep_adaptation=False):
    """Fixed-temperature chains from a production result (diagnostic).

    Returns a ``continue_from`` whose replicas are chains at the
    temperatures of ``slots`` of ``result`` (repeats allowed; slot 0, the
    reference, is kept as slot 0), started from ``theta`` (one row per
    chain). Continue it with ``exchange=False`` (no swaps, no independence
    proposals).

    ``phase="production"``: each chain takes its slot's step size, adapted
    metric and integration time; per-sweep records start empty, the frozen
    ladder and rounds are kept. Measures local relaxation in the result's
    own coordinates.

    ``phase="warmup"``: the chains start a fresh warmup on the fixed ladder
    (round 0; no metric, no integration times, no earlier rounds; step sizes
    as a starting guess), for coordinates the result's adaptation does not
    apply to (e.g. new ``preconditioners=`` passed to the continuing call).
    Run it with ``exchange=False``, ``warmup_rounds`` (metric fits at their
    ends), ``step_adapt_sweeps`` and ``hmc_calibration_fraction > 0`` (NUTS
    sweeps calibrate the integration times), then start measurement chains
    from its production-phase result with ``phase="production"``.

    ``phase="warmup", keep_adaptation=True``: the same fresh warmup, but
    starting from each slot's step size, adapted metric and integration time
    (dual averaging centred on the inherited step, ``mu = ln eps``), for
    targets in the result's own coordinates that differ a little from the
    slot's (e.g. CV restraints, :mod:`spased.dev.jax_umbrella`): the rounds re-fit the
    metric and integration times instead of finding them from the band
    coordinates, which at hot slots needs long NUTS trajectories.

    Parameters
    ----------
    result : dict
        A production result or checkpoint of :func:`run_replica_exchange`.
    slots : array of int
        Source slot of each chain (>= 1, non-decreasing in beta).
    theta : array (n_chains, ndim)
        Starting states (e.g. rows of ``result["ladder_samples"]``).
    match_steps : bool
        Set each chain's integration time so that ``hmc_length_scale`` as in
        ``result`` reproduces the median leapfrog count its slot used in
        ``result``'s production (batches there mix temperatures, so a
        per-slot batch would otherwise use a different count). A different
        ``hmc_length_scale`` then scales that count.
    burn_in : int
        Production sweeps of ``result`` skipped for ``match_steps``.
    """
    st = result["state"]
    if st.get("phase") != "production":
        raise ValueError("fixed_temperature_start: needs a production result")
    if phase not in ("production", "warmup"):
        raise ValueError("phase must be 'production' or 'warmup'")
    slots = np.asarray(slots, dtype=int).ravel()
    theta = np.atleast_2d(np.asarray(theta))
    betas = np.asarray(result["betas"], dtype=float)
    if slots.size == 0 or slots.min() < 1 or slots.max() >= len(betas):
        raise ValueError("fixed_temperature_start: slots must lie in 1 .. n_replicas - 1")
    if np.any(np.diff(betas[slots]) < 0):
        raise ValueError("fixed_temperature_start: slots must be ordered by beta")
    if theta.shape[0] != slots.size:
        raise ValueError("fixed_temperature_start: one theta row per slot")
    if st.get("T_hmc") is None and (phase == "production" or keep_adaptation):
        raise ValueError("fixed_temperature_start: the result has no HMC integration times")
    keep = phase == "production" or bool(keep_adaptation)
    sel = np.concatenate([[0], slots])
    eps = np.asarray(result["step_size"], dtype=float)[sel]
    T = (None if st.get("T_hmc") is None
         else np.asarray(st["T_hmc"], dtype=float)[sel].copy())
    if keep and match_steps and len(result.get("hmc_steps", [])):
        L = np.asarray(result["hmc_steps"], dtype=float)[int(burn_in):]
        scale = float(result["settings"]["hmc_length_scale"])
        T[1:] = np.median(L[:, slots], axis=0) * eps[1:] / scale
    met = dict(st.get("metric") or {})
    if not keep:
        met, T = {"version": met.get("version", 0), "sig": None}, None
    elif met.get("sig") is not None:
        met = {"version": met.get("version", 0),
               **{k: np.asarray(met[k])[sel] for k in ("sig", "U", "s")}}
    th_all = np.asarray(st["theta"])
    n = len(sel)
    state = {"phase": phase,
             "theta": np.concatenate([th_all[:1], theta.astype(th_all.dtype)]),
             "V": None, "S": None, "sd_ref": np.asarray(st["sd_ref"]),
             "identity": np.arange(n), "last_end": np.full(n, -1),
             "independence_mask": np.zeros(n, bool), "T_hmc": T, "metric": met,
             "key": st["key"], "rng_state": st["rng_state"], "sweep": 0,
             "warm": ({"round": 0, "fresh": True, "inherit_adaptation": bool(keep_adaptation)}
                      if phase == "warmup" else None)}
    out = {k: v for k, v in result.items()
           if k not in _PRODUCTION_RECORDS and k not in ("state", "betas", "step_size",
                                                          "n_replicas", "timing",
                                                          "warmup_end", "bias")}
    out.update(betas=betas[sel], step_size=eps, n_replicas=n, timing={}, state=state,
               source_slots=slots)
    if phase == "warmup":
        out["rounds"] = []
    return out


# ---------------------------------------------------------------------------
# diagnostics
# ---------------------------------------------------------------------------

def _sweep_records(result):
    """Every recorded sweep in order (finished warmup phases, the unfinished
    round of a stopped warmup, production): dicts with ``groups``, ``nl``
    (leapfrog per slot), ``hmc`` (HMC sweep), ``seconds``, ``betas`` (the
    ladder it ran on) and ``source`` (index of the phase)."""
    srcs = [(rd["trace"], rd["betas"]) for rd in result.get("rounds", []) if rd.get("trace")]
    warm = (result.get("state") or {}).get("warm") or {}
    if warm.get("trace"):
        srcs.append((warm["trace"], result["betas"]))
    if len(result.get("groups", [])):
        srcs.append(({k: result.get(k) for k in ("groups", "n_leapfrog", "hmc_steps",
                                                  "seconds")}, result["betas"]))
    out = []
    for s, (tr, b) in enumerate(srcs):
        g, nl, sec = tr.get("groups"), tr.get("n_leapfrog"), tr.get("seconds")
        if g is None or nl is None or sec is None or not len(g):
            continue
        hs = tr.get("hmc_steps")
        hs = hs if hs is not None and len(hs) == len(nl) else None
        b = np.asarray(b, dtype=float)
        for i in range(min(len(g), len(nl), len(sec))):
            out.append({"groups": g[i], "nl": np.asarray(nl[i], dtype=float),
                        "hmc": bool(hs is not None and np.any(np.asarray(hs[i])[1:] > 0)),
                        "seconds": float(sec[i]), "betas": b, "source": s})
    return out


def _batch_cost_model(L, y):
    """Fixed and per-step cost ``(c0, c1)`` of a batch call, ``y = c0 + c1 L``
    (seconds per padded replica against its leapfrog steps), least squares
    with both non-negative. Without a usable spread in ``L`` all of the time
    counts as per-step (conservative when trajectories get longer)."""
    L, y = np.asarray(L, float), np.asarray(y, float)
    if len(L) < 4 or np.std(np.log(L)) < 0.1:
        return 0.0, float(np.median(y / L))
    c0, c1 = np.linalg.lstsq(np.stack([np.ones_like(L), L], axis=1), y, rcond=None)[0]
    if c1 <= 0:
        return float(np.mean(y)), 0.0
    if c0 < 0:
        return 0.0, float(np.sum(L * y) / np.sum(L * L))
    return float(c0), float(c1)


def project_pt_cost(result, target_rejection=0.3, warmup_sweeps=(16, 32, 64, 128, 64),
                    round_trips=10, n_recent=32, verbose=True):
    """Projected cost of a full run from the warmup rounds of a short one.

    From the last ladder round: the communication barrier ``Lambda`` (a
    lower bound if a pair rejects almost always: the ladder was too sparse
    to resolve it) and the replica count the rule asks for. With equal
    rejection ``r = Lambda / (N - 1)`` per pair, the aggregate non-reversible
    round-trip rate is ``1 / (2 + 2 (N - 1) r / (1 - r))`` per sweep (Syed et
    al. 2022; idealized: local moves fully relax between swaps, so real runs
    are slower, and round trips alone do not imply adequate precision).

    ``Lambda`` comes from finished ladder rounds only (partial-round swap
    rates are biased early in a round). Seconds per sweep come from the
    ``n_recent`` latest recorded sweeps (unfinished round and production
    included) without compiling that ran the active configuration: the
    result's ``local_kernel`` with the metric mode and slice moves of its
    latest such sweep (records from before revision 2026-10-05h carry the
    kernel kind only). From them: the ladder respaced to the projected
    ``N``, its band assignment and batch groups (padded sizes), the seconds
    per padded replica of each batch call fitted as fixed + per-step cost
    against its leapfrog steps (:func:`_batch_cost_model`; per band, or
    pooled with the shared kernel: slice moves and the potential do not
    scale with the trajectory length), the leapfrog steps per slot of the latest
    of those sweeps interpolated in ``ln beta`` (NUTS: 90th percentile, a
    batch waits for its longest; HMC: mean, a batch runs the
    ``hmc_length_quantile`` of its slots), the per-sweep overhead outside
    the group calls (scaled with ``N``), and compilation time for batch
    shapes not compiled yet. Older results: seconds per replica per sweep of
    the last round, scaled.

    Returns
    -------
    dict
        ``Lambda`` per round, ``saturated``, ``n_replicas``, ``sec_per_sweep``,
        ``round_trip_rate``, ``sweeps_per_round_trip``, ``hours_compile``,
        ``hours_warmup``, ``hours_per_round_trip``, ``hours_total`` (warmup
        + ``round_trips``), ``method``, ``cost_from``.
    """
    rounds = [r for r in result["rounds"] if r.get("respaced")]
    if not rounds:
        raise ValueError("project_pt_cost: the result has no ladder rounds")
    last = rounds[-1]
    lam = float(last["Lambda"])
    rej = np.asarray(last["rejection"])
    betas_last = np.asarray(last["betas"])
    N_rounds = len(betas_last)
    N = max(3, int(np.ceil(lam / float(target_rejection))) + 1)
    r = lam / max(N - 1, 1)
    rate = 1.0 / (2.0 + 2.0 * (N - 1) * r / (1.0 - r)) if r < 1 else 0.0
    settings = result.get("settings", {})
    kernel = settings.get("local_kernel", "nuts")
    recs = _sweep_records(result)
    hours_compile = 0.0
    cost_from = None
    if recs:
        method = "groups"
        batch = int(settings["batch_size"])
        band_betas = np.asarray(result["band_betas"])
        clean = [s for s in recs if not any(g[5] for g in s["groups"])] or recs
        shared = bool(settings.get("shared_kernel", False))
        # the active configuration (kernel, metric mode, slice moves): that of
        # the latest sweep run with the result's kernel; older records carry
        # only whether a sweep used the fixed-length kernel
        conf = lambda s: (s["groups"][0][7] if s["groups"] and len(s["groups"][0]) > 7
                          else None)
        latest = [conf(s) for s in clean
                  if conf(s) is not None and s["groups"][0][6] == kernel]
        if latest:
            sel, kind = [s for s in clean if conf(s) == latest[-1]], kernel
            k_, m_, s_ = latest[-1].split("|")
            label = f"{k_}, metric {m_}, {s_}"
        else:
            sel = [s for s in clean if s["hmc"] == (kernel != "nuts")]
            kind, label = kernel, f"{kernel} (older records: configuration not recorded)"
            if not sel:               # e.g. switched to HMC, no HMC sweep yet
                sel, kind = [s for s in clean if not s["hmc"]] or clean, "nuts"
                label = f"nuts (no {kernel} sweeps yet)"
        sel = sel[-int(n_recent):]
        cost_from = f"{len(sel)} recent sweeps of {label}"
        exe = [g for s in sel for g in s["groups"]]
        # seconds per padded replica = fixed + per_step * leapfrog: slice
        # moves, the potential and the metric map do not scale with the
        # trajectory length (fitted over the batches' length spread)
        key = (lambda g: -1) if shared else (lambda g: int(g[0]))
        cost = {}
        for b in set(key(g) for g in exe):
            gs = [g for g in exe if key(g) == b]
            cost[b] = _batch_cost_model([max(g[3], 1) for g in gs], [g[4] / g[1] for g in gs])
        c_default = tuple(np.median(np.array(list(cost.values())), axis=0))
        # leapfrog per slot on the ladder of the latest sweeps, in ln beta
        src = [s for s in sel if s["source"] == sel[-1]["source"]]
        b_src = src[-1]["betas"]
        NL = np.stack([s["nl"] for s in src])
        prof = NL.mean(axis=0) if kind != "nuts" else np.percentile(NL, 90, axis=0)
        new = _respace_ladder(betas_last, rej, N)
        L_new = np.exp(np.interp(np.log(new[1:]), np.log(b_src[1:]),
                                 np.log(np.maximum(prof[1:], 1.0))))
        q_hmc = float(settings.get("hmc_length_quantile", 0.75))
        band_new = _assign_bands(new, band_betas)
        sec_groups, shapes = 0.0, set()
        for band, idx, P in _batches(band_new, batch, shared):
            shapes.add((int(band) if not shared else -1, int(P)))
            L_g = (np.quantile(L_new[idx - 1], q_hmc) if kind != "nuts"
                   else np.max(L_new[idx - 1]))
            c0, c1 = cost.get(-1 if shared else int(band), c_default)
            sec_groups += P * (c0 + c1 * float(L_g))
        over = [(s["seconds"] - sum(g[4] for g in s["groups"])) / len(s["betas"]) for s in sel]
        overhead = float(np.median(over)) * N
        all_groups = [g for s in recs for g in s["groups"]]
        comp = [g[4] for g in all_groups if g[5]]
        seen = set((int(g[0]) if not shared else -1, int(g[1])) for g in all_groups)
        hours_compile = len(shapes - seen) * (float(np.median(comp)) if comp else 0.0) / 3600
        sec_sweep = sec_groups + overhead
    else:
        method = "seconds per replica (older result)"
        sec_rep = float(last["seconds"]) / (int(last["n_sweeps"]) * (N_rounds - 1))
        sec_sweep = sec_rep * (N - 1)
    out = {"Lambda": [float(x["Lambda"]) for x in rounds],
           "saturated": bool(np.any(rej > 0.95)), "n_replicas": N,
           "sec_per_sweep": sec_sweep, "round_trip_rate": rate,
           "sweeps_per_round_trip": (1.0 / rate) if rate > 0 else np.inf,
           "hours_compile": hours_compile,
           "hours_warmup": sec_sweep * sum(warmup_sweeps) / 3600 + hours_compile,
           "hours_per_round_trip": (sec_sweep / rate / 3600) if rate > 0 else np.inf,
           "method": method, "cost_from": cost_from, "timing": result.get("timing")}
    out["hours_total"] = out["hours_warmup"] + int(round_trips) * out["hours_per_round_trip"]
    if verbose:
        acc = np.asarray(last["acceptance"])[1:]
        nl = np.asarray(last["n_leapfrog"])[1:]
        print(f"[feasibility] Lambda per round (second halves): "
              + ", ".join(f"{x:.1f}" for x in out["Lambda"])
              + (" (some pair rejects > 95%: Lambda is a lower bound)"
                 if out["saturated"] else ""))
        print(f"   last round ({N_rounds} replicas): leapfrog per replica "
              f"{nl.min():.0f}-{nl.max():.0f}, acceptance "
              f"{np.nanmin(acc):.2f}-{np.nanmax(acc):.2f}, frozen "
              f"{100 * last.get('frozen_fraction', np.nan):.0f}%")
        if out["timing"]:
            t = out["timing"]
            print("   measured: " + ", ".join(f"{k} {v / 60:.1f} min" for k, v in t.items()))
        print(f"   projected ({method}" + (f", cost from {cost_from}" if cost_from else "")
              + f"): {N} replicas, {sec_sweep:.1f} s per sweep; "
              f"idealized aggregate round trip every {out['sweeps_per_round_trip']:.0f} "
              f"sweeps -> {out['hours_per_round_trip']:.2f} h per round trip; warmup "
              f"{out['hours_warmup']:.1f} h (compilation {hours_compile:.2f} h); warmup + "
              f"{int(round_trips)} round trips {out['hours_total']:.1f} h")
    return out


def pt_feasibility(observations, model, sps, spatial_priors=None, preconditioners=None,
                   rounds=(8, 16, 32), max_replicas=64, verbose=None, **kwargs):
    """Short replica-exchange run that projects the cost of a full one.

    Runs only the ladder-adaptation rounds (``rounds`` sweeps; replicas capped
    at ``max_replicas`` so the test stays short) with the same rules as
    :func:`run_replica_exchange`, then :func:`project_pt_cost`. Each round
    prints its time as it finishes; stop early if the first round is already
    too slow (or pass ``time_budget``). Lambda across rounds shows whether
    the estimate has settled (cold replicas start at ``model.theta`` and
    relax during these rounds; rejection uses each round's second half).

    Returns
    -------
    (result, projection)
    """
    kwargs.setdefault("num_sweeps", 0)
    res = run_replica_exchange(observations, model, sps, spatial_priors=spatial_priors,
                               preconditioners=preconditioners, warmup_rounds=rounds,
                               step_adapt_sweeps=0, max_replicas=max_replicas,
                               verbose=verbose, **kwargs)
    if not any(r.get("respaced") for r in res["rounds"]):
        if verbosity(verbose, model) >= 1:
            print("[feasibility] no ladder round finished (time budget?): no projection; "
                  "continue with pt_feasibility(..., continue_from=result)")
        return res, None
    return res, project_pt_cost(res, target_rejection=kwargs.get("target_rejection", 0.3),
                                verbose=verbosity(verbose, model) >= 1)


def pt_report(result, verbose=True):
    """Communication, local mixing and exploration of a replica-exchange run.

    Reports the ladder and its communication (``Lambda``, per-pair rejection,
    round trips and tours per hour), local mixing at ``beta = 1``
    (acceptance, leapfrog steps, divergences, bulk ESS of every regional
    summary over the production stream) and whether excursions change the
    physical state: for each tour (a replica arriving at ``beta = 1`` from
    the reference), the largest standardized change of any summary at
    ``beta = 1``, against the same for ordinary sweeps. Tours that leave the
    summaries where they were are round trips without exploration.

    Returns
    -------
    dict
        ``Lambda``, ``rejection``, ``round_trips``, ``tours``, ``hours``,
        ``ess`` (per summary), ``min_ess``, ``tour_jump`` and ``sweep_jump``
        (medians of the largest standardized change), ``exploration_unresolved``,
        ``unresolved_reasons``.
    """
    from ..fitting.diagnostics import _ess
    betas = np.asarray(result["betas"])
    rej = np.asarray(result.get("rejection", np.full(len(betas) - 1, np.nan)))
    S1 = np.asarray(result.get("top_summaries", np.zeros((0, 0))), dtype=float)
    hours = float(np.sum(result.get("seconds", []))) / 3600
    names = list(result["summary_names"])
    out = {"Lambda": result.get("Lambda", np.nan), "rejection": rej,
           "round_trips": result.get("round_trips", 0), "tours": result.get("tours", 0),
           "hours": hours, "exploration_unresolved": result.get("exploration_unresolved"),
           "unresolved_reasons": result.get("unresolved_reasons", [])}
    n = S1.shape[0]
    ml = np.asarray(result.get("move_local", np.zeros((0, len(betas)))), dtype=float)
    ms = np.asarray(result.get("move_swap", np.zeros((0, len(betas)))), dtype=float)
    if ml.size:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            out["move_local"] = np.nanmedian(ml, axis=0)
            out["move_swap"] = np.nanmedian(ms, axis=0)
            sp = np.asarray(result["swap_prob"], dtype=float)
            around = np.fmax(np.nan_to_num(np.nanmean(np.concatenate(
                [np.full((len(sp), 1), np.nan), sp], axis=1), axis=0), nan=0.0),
                np.nan_to_num(np.nanmean(np.concatenate(
                    [sp, np.full((len(sp), 1), np.nan)], axis=1), axis=0), nan=0.0))
        frozen = (np.nan_to_num(out["move_local"], nan=np.inf) < 1e-3) & (around > 0.05)
        out["frozen_fraction"] = float(frozen[1:].mean()) if len(frozen) > 1 else 0.0
    if n >= 8:
        ess = np.array([_ess(S1[None, :, k]) for k in range(S1.shape[1])])
        sd = np.maximum(S1.std(axis=0), 1e-12)
        jumps = np.max(np.abs(np.diff(S1, axis=0)) / sd, axis=1)      # (n - 1,)
        ts = np.asarray(result.get("tour_sweeps", []), dtype=int)
        ts = ts[(ts >= 1) & (ts < n)]
        out.update({"ess": ess, "min_ess": float(np.nanmin(ess)),
                    "worst_summary": names[int(np.nanargmin(ess))],
                    "tour_jump": float(np.median(jumps[ts - 1])) if ts.size else np.nan,
                    "sweep_jump": float(np.median(jumps))})
    if verbose:
        N = len(betas)
        print(f"[replica exchange] {N} replicas, beta_1 = {betas[1]:.3g}; production "
              f"{n} sweeps in {hours:.2f} h"
              + (" (stopped early: continue with continue_from)"
                 if result.get("stopped_early") else ""))
        t = result.get("timing")
        if t:
            print("   time: " + ", ".join(f"{k} {v / 60:.1f} min" for k, v in t.items()))
        for i, rd in enumerate(result.get("rounds", [])):
            if "attempts" not in rd:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                mlr = np.nanmedian(np.asarray(rd["move_local"])[1:])
                msr = np.nanmedian(np.asarray(rd["move_swap"])[1:])
            print(f"   warmup {'round ' + str(i) if rd['respaced'] else 'step sizes'}: "
                  f"{len(rd['betas'])} replicas, Lambda {rd['Lambda']:.2f} "
                  f"(>= {int(np.min(rd['attempts']))} attempts per pair), movement local "
                  f"{mlr:.2g} / swap {msr:.2g} (reference sd), frozen "
                  f"{100 * rd['frozen_fraction']:.0f}%, independence in "
                  f"{rd['independence_slots']} replicas"
                  + (", preconditioners re-estimated" if rd.get("reestimated_bands") else ""))
        if np.any(np.isfinite(rej)):
            k = int(np.nanargmax(rej))
            print(f"   communication: Lambda = {out['Lambda']:.2f}; pair rejection mean "
                  f"{np.nanmean(rej):.2f}, max {rej[k]:.2f} (beta {betas[k]:.3g} -> "
                  f"{betas[k + 1]:.3g}); {out['round_trips']} round trips, "
                  f"{out['tours']} tours" + (f" ({out['round_trips'] / hours:.1f} round "
                                             f"trips per hour)" if hours > 0 else ""))
        if n:
            acc = np.asarray(result["acceptance"], dtype=float)
            nl = np.asarray(result["n_leapfrog"], dtype=float)
            print(f"   beta = 1: acceptance {np.nanmean(acc[:, -1]):.2f}, step size "
                  f"{result['step_size'][-1]:.3g}, leapfrog {nl[:, -1].mean():.0f}; all "
                  f"replicas: {int(np.sum(result['divergent']))} divergences, lockstep "
                  f"efficiency {np.mean(result['lockstep_efficiency']):.2f}, "
                  f"{np.mean(result['seconds']):.2f} s per sweep")
        if "move_local" in out:
            print(f"   movement per sweep (median, reference sd): local at beta = 1 "
                  f"{out['move_local'][-1]:.2g}, over replicas "
                  f"{np.nanmedian(out['move_local'][1:]):.2g}; by swaps "
                  f"{np.nanmedian(out['move_swap'][1:]):.2g}; frozen replicas (local "
                  f"movement ~0 while swapping) {100 * out['frozen_fraction']:.0f}%")
        if "ess" in out:
            print(f"   beta = 1 bulk ESS: min {out['min_ess']:.0f} ({out['worst_summary']}), "
                  f"median {np.nanmedian(out['ess']):.0f} of {n} sweeps"
                  + (f" ({out['min_ess'] / hours:.1f} per hour)" if hours > 0 else ""))
            print(f"   excursions: largest standardized summary change at a tour arrival "
                  f"(median) {out['tour_jump']:.2f}, at an ordinary sweep "
                  f"{out['sweep_jump']:.2f}")
        if out["exploration_unresolved"]:
            print("   EXPLORATION UNRESOLVED: " + "; ".join(out["unresolved_reasons"]))
        elif out["exploration_unresolved"] is not None:
            print("   single-run criteria met; compare independent runs "
                  "(compare_pt_runs) before trusting region probabilities")
    return out


def compare_pt_runs(results, burn=0, rhat_threshold=1.01, n_show=8, verbose=True):
    """Do independent replica-exchange runs agree at ``beta = 1``?

    Rank-normalized split R-hat across runs (each run one chain, trimmed to a
    common length) of every regional summary of the ``beta = 1`` stream, and
    the per-run means of the worst summaries.

    Returns
    -------
    dict
        ``rhat`` (n_summ,), ``names``, ``run_means`` (n_runs, n_summ),
        ``max_rhat`` and ``agree`` (``max_rhat <= rhat_threshold``).
    """
    from ..fitting.diagnostics import split_rhat
    S = [np.asarray(r["top_summaries"], dtype=float)[int(burn):] for r in results]
    n = min(len(s) for s in S)
    S = np.stack([s[:n] for s in S])                    # (runs, n, n_summ)
    names = list(results[0]["summary_names"])
    rh = np.array([split_rhat(S[:, :, k]) for k in range(S.shape[2])])
    out = {"rhat": rh, "names": names, "run_means": S.mean(axis=1),
           "max_rhat": float(np.nanmax(rh)),
           "agree": bool(np.nanmax(rh) <= rhat_threshold)}
    if verbose:
        print(f"[compare runs] {len(results)} runs x {n} sweeps: max R-hat "
              f"{out['max_rhat']:.3f} ({'agree' if out['agree'] else 'DISAGREE'} at "
              f"{rhat_threshold}); worst summaries, per-run means:")
        for k in np.argsort(-np.nan_to_num(rh, nan=np.inf))[:n_show]:
            print(f"   {names[k]:>18s}  R-hat {rh[k]:6.3f}  "
                  + "  ".join(f"{v:8.3g}" for v in out["run_means"][:, k]))
    return out


def pt_emulator_check(result, model, observations, sm, emu, batch_size=8, verbose=True):
    """Emulator error on the configurations a run visited, per temperature.

    For every stored ladder snapshot (``keep_ladder_every``) the difference
    ``Delta = ln L_exact - ln L_emu``; replica ``k`` targets ``beta_k Delta``
    too far from a constant if ``sd(beta_k Delta)`` over its snapshots is not
    small. Also the importance weights of the ``beta = 1`` draws
    (:func:`emulator_log_weights`).

    Returns
    -------
    dict
        ``sd_tempered`` (N,) (NaN without snapshots), ``beta1`` (the
        ``emulator_log_weights`` result for the ``beta = 1`` draws).
    """
    from ..models.photometry_emulator import emulator_log_weights
    betas = np.asarray(result["betas"])
    out = {"sd_tempered": np.full(len(betas), np.nan)}
    snaps = np.asarray(result.get("ladder_samples", np.zeros((0,))))
    if snaps.ndim == 3 and len(snaps) >= 2:
        d = emulator_log_weights(snaps.reshape(-1, snaps.shape[-1]), model, observations,
                                 sm, emu, batch_size=batch_size, verbose=False)["log_ratio"]
        d = d.reshape(snaps.shape[0], snaps.shape[1])
        out["sd_tempered"] = np.std(betas[None] * d, axis=0)
    out["beta1"] = emulator_log_weights(result["samples"], model, observations, sm, emu,
                                        batch_size=batch_size, verbose=False)
    if verbose:
        if np.any(np.isfinite(out["sd_tempered"])):
            k = int(np.nanargmax(out["sd_tempered"]))
            print(f"[emulator] sd(beta x (lnL_exact - lnL_emu)) over ladder snapshots: max "
                  f"{out['sd_tempered'][k]:.3f} at beta {betas[k]:.3g}, median "
                  f"{np.nanmedian(out['sd_tempered']):.3f}")
        w = out["beta1"]
        print(f"[emulator] beta = 1 draws: sd(log w) = {w['sd']:.3f}, importance ESS "
              f"{100 * w['ess_fraction']:.0f}%")
    return out
