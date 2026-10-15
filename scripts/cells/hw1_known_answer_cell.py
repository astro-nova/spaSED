# === HW1 (CPU minutes, numpy + scipy only, no JAX): known-answer test of the hierarchical weight estimator ===
# Milestone step 1 (todo/hierarchical_weights_design.md; reviewers 1 and 2). Exercises the whole estimator on a target
# with known answers before it touches the scene:
#   target pi_beta(x) ∝ prior(x) L(x)^beta in D_T dimensions; prior N(0, S_P^2 I); L a two-component Gaussian mixture,
#   A narrow (SIG_A) and B wide (SIG_B), weights A_W / 1 - A_W, centres DELTA apart. Tempering favours the wide basin,
#   so A is RARE at the anchors (~(SIG_A/SIG_B)^(D_T (1 - beta))) but substantial at beta = 1: the persistence case.
#   FROZEN regions: nearest centre (disjoint, covering), the same at every rung and anchor.
#   anchors: unrestricted random-walk Metropolis chains at BETA_A1 and BETA_A2 (where A and B exchange); membership
#   occupancies, with the membership-indicator ESS (integrated autocorrelation by batch means) and the counted visits to A;
#   restricted chains per child on a geometric ladder from the hotter anchor to beta = 1 (proposals outside the child are
#   rejected: exact for the restricted target); edge-wise BAR along each child's ladder (the hierarchy formula
#   ln Z_A(1) - ln Z_B(1) = ln p(A|beta_a) - ln p(B|beta_a) + sum BAR_A - sum BAR_B; equivalent to joint MBAR with
#   nearest-neighbour overlap), once from each anchor;
#   errors: bootstrap over whole chains in every ensemble (the full calculation resampled; chains are independent),
#   checked against the spread over N_REP independent replicates; energy overlap per edge reported.
#   truth: the masses of the FROZEN regions at beta = 1 (not the mixture weights: the components overlap the cut), by
#   Monte Carlo from the exact components; anchor occupancies by importance sampling from the prior.
# Pass (pre-stated): the true ln(m_A / m_B) inside the reported 2 sigma in >= 90% of replicates FOR EACH anchor, and the
# two anchors agree within 2 sigma (combined) in >= 90% of replicates. Also reported: calibration (bootstrap sigma vs the
# replicate spread), visits to A at each anchor, and the occupancy of A along the ladder (persistence made visible).
# Pre-stated for CASE "rare" as well: the same pass rule; also report whether A is rare (occupancy < 5%) at the colder
# anchor, and the counted entries into A there (the visit budget the scene anchors will need). Saves
# hw1_known_answer_<CASE>.pkl.
# Memory: the truth Monte Carlo runs in chunks of 2e5 (peak ~0.2 GB), so the cell can run beside a GPU job.
import pickle, time, numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logsumexp
from tqdm.auto import tqdm

# CASE "mild" (first run, 2026-10-15: PASS; A 0.54 / 0.29 at the anchors against 0.63 at beta = 1, persistence only ~2x);
# CASE "rare": the mild case's anchor occupancy of A was dominated by SPILL (B's wide tempered tail crossing the
# nearest-centre cut into A's region), so "rare" keeps B's tempered tail off the cut (centres 8 apart, prior sd 4) and
# raises the dimension: A ~1-4% of the colder anchor's occupancy (estimate), ~85% of the mass at beta = 1.
CASE = "rare"
D_T, S_P, SIG_A, SIG_B, A_W, DELTA = {"mild": (6, 3.0, 0.25, 0.5, 0.5, 3.0),
                                      "rare": (10, 4.0, 0.25, 0.5, 0.5, 8.0)}[CASE]
BETA_A1, BETA_A2, N_RUNG = 0.02, 0.1, 16
N_ANC_CH, N_ANC_STEP, N_RES_CH, N_RES_STEP, BURN, THIN = 16, 20000, 12, 3000, 0.25, 10
# v2 (after the rare case FAILED 2026-10-15 with coverage 0.80 / 0.80, calibration 1.20 / 1.31, anchor occupancy of A at
# beta 0.1 0.0428 vs 0.0338): anchor chains start from PRIOR draws (v1 started half at A's centre, and the rare child kept
# that start allocation), 12 instead of 4 chains per restricted ensemble (the chain bootstrap was too coarse), and the
# estimate is split into its anchor and ladder parts per replicate, so a residual bias can be localized.
# v3 (after v2 FAILED: coverage 0.70 / 0.75, calibration 1.38 / 1.54; the hot anchor exact, the cold anchor +0.27 and the
# 0.02 -> 0.1 ladder segment ~+0.23): a WITHIN-REGION mixing failure (gate 2). At beta ~0.05-0.1 region A holds A's own
# tempered component and B's tempered spill across the cut, and isolated fixed-beta chains do not move between them.
# Now: each child's restricted ensembles are ONE restricted parallel-tempering ladder from the hotter anchor to beta = 1
# (adjacent swaps inside the region), the anchors are read from an unrestricted PT ladder (0.002 -> 0.1), and gate 2 is
# reported (centre-start vs prior-start ladders, max |t| over rungs). Bootstrap blocks = whole ladders.
# v4 (after v3 FAILED: coverage 0.80 / 0.85; both anchors +1.88 / +1.89 against +2.027, so a COMMON -0.14; the "+0.20 cold
# anchor bias" disagreed with two independent routes, the PT anchor and the hot anchor + restricted 0.02 -> 0.1 segment,
# which agree with each other at ln odds -3.15): the anchor truths were prior importance sampling, whose ESS for A's
# tempered core at beta 0.1 is a handful of the 2e6 draws (typically low). Now every truth is EXACT to ~1e-3: per region
# and rung, ln Z_c(beta) = ln int_{R_c} prior L^beta by importance sampling from a mixture of the two exactly tempered
# components prior (a_c N_c)^beta (Gaussian) plus 5% prior; (sum_c a_c N_c)^beta <= sum_c (a_c N_c)^beta for beta <= 1,
# so the weights are BOUNDED. MODE "localize" compares every BAR edge of each restricted ladder with the exact edge
# truth (mean +- se over N_LOC replicates; cumulative from each anchor), and the sampled share of the OTHER component's
# spill in each region per rung (by start group) with its exact share; the anchor occupancies against the exact ones.
# MODE "run" is v3's estimator unchanged, read against the exact truths.
# v5 (after v4's localization, 2026-10-15: anchors exact (beta 0.1: 0.0414 vs exact 0.0414; v3's truth was the
# artefact); child B's ladder unbiased; child A's ladder -0.25 +- 0.05, accumulated over the edges 0.057 -> 0.35, where
# B's tail pressed against the cut (spill share in A: 0.97 at 0.02, 0.10 at 0.16, ~0 by 0.35) drains away. The
# centre-start ladders track the exact spill share; the PRIOR-start ladders keep too much (0.149 vs 0.097 at 0.16,
# 0.025 vs 0.0014 at 0.27): not equilibrated, and the mean-ln L gate did not see it). Now the restricted ladders are
# run IN CHUNKS until an automatic equilibration gate passes:
#   gate 2' = the quantity being estimated, the child's ladder sum (sum of BAR edges, 0.02 -> 1), computed separately
#     from the centre-start and the prior-start ladders, |difference| / combined bootstrap se (over ladders) <= T_GATE,
#     at two consecutive chunks (guards against optional stopping), and every ladder >= RT_MIN round trips
#     (hot -> cold -> hot of one replica, tracked through the swaps);
#   the first half of all kept samples is discarded at every check; at most MAX_CHUNK chunks of N_RES_STEP steps, else
#     the child is UNRESOLVED (an allowed outcome, reported, not scored).
# Pre-stated: "localize" reports the per-edge bias with the gate (expect |A bias| within 2 se of 0), the gate at the
# first chunk (expect it to fire for A: v4's setting) and the chunks / round trips needed. "run": coverage >= 0.9 at
# each anchor over the resolved replicates, anchors agree >= 0.9, and <= 10% unresolved -> PASS.
# v5 result (2026-10-15): PASS (coverage 0.925 / 0.925, calibration 1.05 / 1.13, 0 unresolved, chunks median 2).
# v6 (reviews 1 and 2): the final protocol, one run.
#   (a) round trips counted without half trips: a replica's count starts at its first visit to the hot end;
#   (b) gate 2' as a PRECISION rule (agreement within 2 se passes most easily when the se is large): settling stops
#     when |group difference| + 2 se < D_GATE, after >= MIN_CHUNK chunks, with >= RT_MIN round trips per ladder;
#   (c) SETTLING and PRODUCTION separated: after the gate passes, a fresh predetermined production window of
#     N_PROD_CHUNK chunks with the frozen settings (continuing the chains); the estimate and its bootstrap use the
#     production window only (the gate's stopping data are not reused);
#   (d) the two anchors' agreement by a PAIRED bootstrap of their difference (same resampled anchor ladders and
#     restricted ladders: they share samples), not hypot of the two sds.
# Pre-stated: coverage >= 0.9 at each anchor, paired agreement >= 0.9, <= 10% unresolved -> PASS.
MODE = "run"                      # "run" (the pre-stated pass/fail + gate report, ~20-30 min) or "localize" (per-edge bias)
N_LOC, N_EXACT = 8, 1_000_000
T_GATE, RT_MIN, MAX_CHUNK, N_GB = 2.0, 3, 10, 20
D_GATE, MIN_CHUNK, N_PROD_CHUNK = 0.25, 2, 3
ANCHOR_START = "prior"
N_REP, N_BOOT, SEED18, N_TRUTH = 40, 40, 61, 2_000_000         # 40 replicates (coverage se ~0.05; review)
OUT18 = f"hw1_known_answer_{CASE}_v6.pkl"
rng = np.random.default_rng(SEED18)
mu = np.zeros((2, D_T))
mu[1, 0] = DELTA
sig = np.array([SIG_A, SIG_B])
lw = np.log([A_W, 1 - A_W])


def logLc(x):
    """log a_c N_c(x) per component, (2, ...)."""
    return np.stack([lw[c] - 0.5 * np.sum((x - mu[c]) ** 2, -1) / sig[c] ** 2 - D_T * np.log(sig[c] * np.sqrt(2 * np.pi))
                     for c in range(2)])


def logL(x):
    """log of the normalized two-component mixture likelihood, x (..., D_T)."""
    lc = logLc(x)
    return np.logaddexp(lc[0], lc[1])


logprior = lambda x: -0.5 * np.sum(x ** 2, -1) / S_P ** 2
region = lambda x: (np.sum((x - mu[1]) ** 2, -1) < np.sum((x - mu[0]) ** 2, -1)).astype(int)   # 0 = A, 1 = B


# ---- truth: frozen-region masses at beta = 1 and anchor occupancies ----
def truth(chunk=200_000):
    """Frozen-region masses at beta = 1 and anchor occupancies, by Monte Carlo in chunks (bounded memory)."""
    m = np.zeros(2)
    for c in range(2):                       # int_R prior L = sum_c' a_c' E_{N_c'}[prior 1_R]
        acc = np.zeros(2)
        for i in range(0, N_TRUTH, chunk):
            k = min(chunk, N_TRUTH - i)
            x = mu[c] + sig[c] * rng.standard_normal((k, D_T))
            r = region(x)
            pv = np.exp(logprior(x))
            for q in range(2):
                acc[q] += np.sum(pv * (r == q))
        m += np.exp(lw[c]) * acc / N_TRUTH
    return np.log(m[0] / m[1]), m / m.sum()


def tempered_gauss(b, c):
    """prior(x) (a_c N_c(x))^b = K_c g_c(x), g_c = N(m, s^2 I): returns m, s, ln K_c."""
    p = 1 / S_P ** 2 + b / sig[c] ** 2
    m = (b / sig[c] ** 2) * mu[c] / p
    lnK = (b * lw[c] - D_T * b * np.log(sig[c] * np.sqrt(2 * np.pi))
           - 0.5 * (b * np.sum(mu[c] ** 2) / sig[c] ** 2 - p * np.sum(m ** 2)) + 0.5 * D_T * np.log(2 * np.pi / p))
    return m, 1 / np.sqrt(p), lnK


def lognorm(x, m, s):
    return -0.5 * np.sum((x - m) ** 2, -1) / s ** 2 - D_T * np.log(s * np.sqrt(2 * np.pi))


def exact_lnZ(b, reg, n=N_EXACT, chunk=200_000):
    """ln int_{R_reg} prior L^b (bounded-weight IS), its standard error, and the share of that mass where the OTHER
    component dominates L (spill across the cut)."""
    comps = [tempered_gauss(b, c) for c in range(2)]
    lnK = np.array([k_ for _, _, k_ in comps])
    eps = np.append(0.95 * np.exp(lnK - logsumexp(lnK)), 0.05)
    ms = [(comps[0][0], comps[0][1]), (comps[1][0], comps[1][1]), (np.zeros(D_T), S_P)]
    s1, s2, so = [], [], []
    for i in range(0, n, chunk):
        k = min(chunk, n - i)
        j = rng.choice(3, size=k, p=eps)
        x = np.empty((k, D_T))
        for q, (m_, s_) in enumerate(ms):
            x[j == q] = m_ + s_ * rng.standard_normal((np.sum(j == q), D_T))
        lq = logsumexp(np.stack([np.log(eps[q]) + lognorm(x, m_, s_) for q, (m_, s_) in enumerate(ms)]), 0)
        lc = logLc(x)
        lwt = logprior(x) + b * np.logaddexp(lc[0], lc[1]) - lq
        inn = region(x) == reg
        oth = inn & (np.argmax(lc, 0) != reg)
        s1.append(logsumexp(lwt[inn]) if inn.any() else -np.inf)
        s2.append(logsumexp(2 * lwt[inn]) if inn.any() else -np.inf)
        so.append(logsumexp(lwt[oth]) if oth.any() else -np.inf)
    l1, l2, lo_ = logsumexp(s1), logsumexp(s2), logsumexp(so)
    lnZ = l1 - np.log(n)
    rel = np.exp(l2 - np.log(n) - 2 * lnZ) - 1
    return float(lnZ), float(np.sqrt(max(rel, 0) / n)), float(np.exp(lo_ - l1))


D_true, w_true = truth()
betas_all = np.unique(np.concatenate([np.geomspace(BETA_A1, 1.0, N_RUNG), [BETA_A2]]))
for b_exact in (BETA_A1, BETA_A2, 1.0):                  # exact keys for the anchors and beta = 1
    betas_all[int(np.argmin(np.abs(betas_all - b_exact)))] = b_exact
EX = {}
for b in tqdm(betas_all, desc="exact truths per rung"):
    for c in range(2):
        EX[(c, float(b))] = exact_lnZ(b, c)
occ_true = {b: float(expit(EX[(0, b)][0] - EX[(1, b)][0])) for b in (BETA_A1, BETA_A2)}
D_exact = EX[(0, 1.0)][0] - EX[(1, 1.0)][0]
print(f"truth: frozen-region weights at beta = 1: A {w_true[0]:.3f}, B {w_true[1]:.3f} (ln ratio {D_true:+.3f}; exact IS "
      f"check {D_exact:+.3f} +- {np.hypot(EX[(0, 1.0)][1], EX[(1, 1.0)][1]):.3f}); exact occupancy of A at the anchors: "
      f"beta {BETA_A1} {occ_true[BETA_A1]:.4f}, beta {BETA_A2} {occ_true[BETA_A2]:.4f} (v3's prior IS: 0.4299, 0.0338); "
      f"max IS se of ln Z over rungs {max(v[1] for v in EX.values()):.4f}")


# ---- samplers (vectorized random-walk Metropolis; step adapted in burn-in, then frozen) ----
def rwm(logp, x0, n_step, reg=None, target_acc=0.3):
    """Chains x0 (n, D_T); optional restriction to region `reg` (reject outside). Returns kept samples (n, k, D_T)."""
    x = x0.copy()
    lp = logp(x)
    step = np.full(len(x), 0.5)
    n_burn = int(BURN * n_step)
    kept = []
    acc_n = np.zeros(len(x))
    for t in range(n_step):
        prop = x + step[:, None] * rng.standard_normal(x.shape)
        lpp = logp(prop)
        if reg is not None:
            lpp = np.where(region(prop) == reg, lpp, -np.inf)
        acc = np.log(rng.random(len(x))) < lpp - lp
        x[acc], lp[acc] = prop[acc], lpp[acc]
        if t < n_burn:
            step *= np.exp(0.02 * (acc - target_acc))
        else:
            acc_n += acc
            if (t - n_burn) % THIN == 0:
                kept.append(x.copy())
    return np.stack(kept, 1), acc_n / max(n_step - n_burn, 1)


def bar(l0_0, l1_0, l0_1, l1_1):
    """BAR estimate of ln Z1/Z0 from samples of state 0 (log densities l0_0, l1_0) and state 1 (l0_1, l1_1)."""
    n0, n1 = len(l0_0), len(l0_1)
    wF, wR = l1_0 - l0_0, l0_1 - l1_1
    M = np.log(n0 / n1)

    def g(Cv):
        return np.sum(expit(wF - Cv - M)) - np.sum(expit(wR + Cv + M))

    c0 = 0.5 * (np.median(wF) - np.median(wR))
    lo, hi = c0 - 50, c0 + 50
    return brentq(g, lo, hi)


def tau_batch(series):
    """Integrated autocorrelation time of a (n_chain, n) series by batch means (in kept samples)."""
    n = series.shape[1]
    nb = max(10, int(np.sqrt(n)))
    L = n // nb
    if L < 2:
        return np.nan
    bm = series[:, :nb * L].reshape(series.shape[0], nb, L).mean(-1)
    v = series[:, :nb * L].var()
    return float(L * bm.var() / max(v, 1e-30))


betas = betas_all


def pt_ladder(bl, n_lad, n_step, reg=None, start="mixed", state=None):
    """Parallel tempering over the rungs bl (geometric), n_lad independent ladders, adjacent swaps every step
    (alternating even / odd pairs), optionally restricted to region `reg` (both swap partners are in it, so the
    restriction is kept). Returns kept samples per rung (n_rung, n_lad, k, D_T), the start group of each ladder and the
    state (resume with state=: no adaptation, all steps kept). Replicas are tracked through the swaps: state["trips"]
    counts round trips (hot -> cold -> hot) per ladder.
    start: "mixed" = half the ladders start every rung at the region's centre, half from prior draws inside the region
    (the gate-2 start-agreement check); for an unrestricted ladder, prior draws throughout."""
    nr = len(bl)
    cols = np.arange(n_lad)
    if state is None:
        grp = np.zeros(n_lad, int)
        x = np.empty((nr, n_lad, D_T))
        for j in range(n_lad):
            if reg is None or (start == "mixed" and j % 2 == 1):
                grp[j] = 1
                for k in range(nr):
                    while True:
                        y = S_P * rng.standard_normal(D_T)
                        if reg is None or region(y[None])[0] == reg:
                            break
                    x[k, j] = y
            else:
                x[:, j] = mu[reg] + 0.05 * rng.standard_normal((nr, D_T))
        state = dict(x=x, lpr=logprior(x), lL=logL(x), step=np.full((nr, n_lad), 0.5), grp=grp,
                     rid=np.repeat(np.arange(nr)[:, None], n_lad, 1), last=np.full((nr, n_lad), -1),
                     trips=np.zeros(n_lad, int))
        n_burn = int(BURN * n_step)
    else:
        n_burn = 0
    x, lpr, lL, step, rid, last = (state[k] for k in ("x", "lpr", "lL", "step", "rid", "last"))
    bb = np.asarray(bl)[:, None]
    kept = []
    for t_ in range(n_step):
        prop = x + step[..., None] * rng.standard_normal(x.shape)
        ppr, pL = logprior(prop), logL(prop)
        if reg is not None:
            pL = np.where(region(prop) == reg, pL, -np.inf)
        acc = np.log(rng.random((nr, n_lad))) < (ppr + bb * pL) - (lpr + bb * lL)
        x[acc], lpr[acc], lL[acc] = prop[acc], ppr[acc], pL[acc]
        if t_ < n_burn:
            step *= np.exp(0.02 * (acc - 0.3))
        for k in range(t_ % 2, nr - 1, 2):                              # adjacent swaps
            la_ = (bl[k] - bl[k + 1]) * (lL[k + 1] - lL[k])
            sw = np.log(rng.random(n_lad)) < la_
            if np.any(sw):
                x[k, sw], x[k + 1, sw] = x[k + 1, sw].copy(), x[k, sw].copy()
                lpr[k, sw], lpr[k + 1, sw] = lpr[k + 1, sw].copy(), lpr[k, sw].copy()
                lL[k, sw], lL[k + 1, sw] = lL[k + 1, sw].copy(), lL[k, sw].copy()
                rid[k, sw], rid[k + 1, sw] = rid[k + 1, sw].copy(), rid[k, sw].copy()
        r0, rN = rid[0], rid[-1]                                        # round trips: hot -> cold -> hot
        state["trips"] += last[r0, cols] == 1
        last[r0, cols] = 0
        last[rN, cols] = np.where(last[rN, cols] == 0, 1, last[rN, cols])   # v6: no half trips
        if t_ >= n_burn and (t_ - n_burn) % THIN == 0:
            kept.append(x.copy())
    return np.stack(kept, 2), state["grp"], state                       # (nr, n_lad, k, D_T)


def ladder_sum_split(K_, grp):
    """Gate 2': the child's ladder sum (BAR edges over all rungs) from each start group, with bootstrap se over that
    group's ladders; returns t = (group 0 - group 1) / combined se and the per-group (estimate, se)."""
    Lk = logL(K_)                                                       # (nr, n_lad, k); the prior cancels in BAR
    nr = K_.shape[0]

    def lsum(idx):
        s = 0.0
        for i in range(nr - 1):
            L0, L1 = Lk[i, idx].ravel(), Lk[i + 1, idx].ravel()
            s += bar(betas[i] * L0, betas[i + 1] * L0, betas[i] * L1, betas[i + 1] * L1)
        return s

    out = []
    for g in (0, 1):
        ids = np.flatnonzero(grp == g)
        out.append((lsum(ids), float(np.std([lsum(rng.choice(ids, len(ids))) for _ in range(N_GB)]))))
    return float((out[0][0] - out[1][0]) / max(np.hypot(out[0][1], out[1][1]), 1e-12)), out


def restricted(c):
    """Child c's restricted PT ladder (v6). SETTLING: chunks until gate 2' (precision form) passes: >= MIN_CHUNK
    chunks, |ladder sum difference between start groups| + 2 se < D_GATE on the second half of the settling samples,
    >= RT_MIN round trips per ladder; else UNRESOLVED after MAX_CHUNK. PRODUCTION: a fresh window of N_PROD_CHUNK
    chunks (frozen settings, continuing the chains); returned samples = the production window only."""
    xs, grp, st = pt_ladder(betas, N_RES_CH, N_RES_STEP, reg=c)
    chunks, t_first, ok = [xs], None, False
    for ch in range(MAX_CHUNK):
        if ch:
            xs, _, st = pt_ladder(betas, N_RES_CH, N_RES_STEP, reg=c, state=st)
            chunks.append(xs)
        K_ = np.concatenate(chunks, 2)
        K_ = K_[:, :, K_.shape[2] // 2:]
        t_g, prt = ladder_sum_split(K_, grp)
        diff, se_d = prt[0][0] - prt[1][0], float(np.hypot(prt[0][1], prt[1][1]))
        t_first = t_g if ch == 0 else t_first
        ok = (ch + 1 >= MIN_CHUNK and abs(diff) + 2 * se_d < D_GATE and st["trips"].min() >= RT_MIN)
        if ok:
            break
    n_settle = ch + 1
    trips_settle = st["trips"].copy()
    info = dict(chunks=n_settle, t_first=t_first, t=t_g, diff=float(diff), se_diff=se_d,
                trips_min=int(trips_settle.min()), trips_med=float(np.median(trips_settle)), resolved=bool(ok))
    if not ok:
        return K_, grp, info
    prod = []
    for _ in range(N_PROD_CHUNK):
        xs, _, st = pt_ladder(betas, N_RES_CH, N_RES_STEP, reg=c, state=st)
        prod.append(xs)
    K_p = np.concatenate(prod, 2)
    t_p, prt_p = ladder_sum_split(K_p, grp)
    info.update(t_prod=t_p, diff_prod=float(prt_p[0][0] - prt_p[1][0]),
                se_diff_prod=float(np.hypot(prt_p[0][1], prt_p[1][1])),
                trips_prod_min=int((st["trips"] - trips_settle).min()))
    return K_p, grp, info


ANC_LADDER = np.unique(np.concatenate([np.geomspace(0.002, BETA_A2, 12), [BETA_A1, BETA_A2]]))


def run_rep():
    """One replicate (v5): anchors read from an unrestricted PT ladder; each child's restricted ensembles are one
    restricted PT ladder from the hotter anchor to beta = 1, extended until gate 2' passes."""
    xs, _, _ = pt_ladder(ANC_LADDER, N_ANC_CH, N_ANC_STEP // 2)
    anc = {b: xs[int(np.argmin(np.abs(ANC_LADDER - b)))] for b in (BETA_A1, BETA_A2)}
    res, grp_of, info = {}, {}, {}
    for c in range(2):
        xs_c, grp, info[c] = restricted(c)
        for k, b in enumerate(betas):
            res[(c, b)] = xs_c[k]
        grp_of[c] = grp
    return anc, res, grp_of, info


def gate_report(infos):
    """infos: list over replicates of {c: info}."""
    for c in range(2):
        g = [r[c] for r in infos]
        print(f"   child {'AB'[c]}: resolved {np.mean([x['resolved'] for x in g]):.2f}; chunks median "
              f"{np.median([x['chunks'] for x in g]):.0f} (max {max(x['chunks'] for x in g)}); |t| at the first chunk "
              f"median {np.median([abs(x['t_first']) for x in g]):.1f} (max {max(abs(x['t_first']) for x in g):.1f}); final "
              f"|t| median {np.median([abs(x['t']) for x in g]):.1f}; round trips per ladder min {min(x['trips_min'] for x in g)}"
              f", median {np.median([x['trips_med'] for x in g]):.0f}")
        gp = [x for x in g if "t_prod" in x]
        if gp:
            print(f"      production window: group difference |d| median {np.median([abs(x['diff_prod']) for x in gp]):.3f}"
                  f" (se median {np.median([x['se_diff_prod'] for x in gp]):.3f}), |t| median "
                  f"{np.median([abs(x['t_prod']) for x in gp]):.1f}, max {max(abs(x['t_prod']) for x in gp):.1f}; "
                  f"round trips per ladder in production min {min(x['trips_prod_min'] for x in gp)}")


def estimate(anc, res, b_anchor, pick_anc=None, pick_res=None, want_parts=False):
    """ln Z_A(1) - ln Z_B(1) through anchor b_anchor; optional chain resampling indices (bootstrap)."""
    xa = anc[b_anchor] if pick_anc is None else anc[b_anchor][pick_anc]
    r = region(xa.reshape(-1, D_T))
    pA = np.mean(r == 0)
    if pA <= 0 or pA >= 1:
        return np.nan
    d = np.log(pA) - np.log(1 - pA)
    parts = {"anchor": d}
    lad = betas[betas >= b_anchor - 1e-12]
    for c, sgn in ((0, 1.0), (1, -1.0)):
        parts[c] = 0.0
        for b0, b1 in zip(lad[:-1], lad[1:]):
            s0 = res[(c, b0)] if pick_res is None else res[(c, b0)][pick_res[(c, b0)]]
            s1 = res[(c, b1)] if pick_res is None else res[(c, b1)][pick_res[(c, b1)]]
            x0, x1 = s0.reshape(-1, D_T), s1.reshape(-1, D_T)
            L0, L1 = logL(x0), logL(x1)
            lp0, lp1 = logprior(x0), logprior(x1)
            e = bar(lp0 + b0 * L0, lp0 + b1 * L0, lp1 + b0 * L1, lp1 + b1 * L1)
            d += sgn * e
            parts[c] += e
    return (d, parts) if want_parts else d


if MODE == "localize":
    edges = list(zip(betas[:-1], betas[1:]))
    bias = np.zeros((2, N_LOC, len(edges)))
    share = np.full((2, N_LOC, len(betas), 2), np.nan)          # sampled spill share per region, rung, start group
    occ_s = {b: [] for b in (BETA_A1, BETA_A2)}
    infos = []
    for rep in tqdm(range(N_LOC), desc="localize replicates"):
        anc, res, grp_of, info = run_rep()
        infos.append(info)
        for b in (BETA_A1, BETA_A2):
            occ_s[b].append(np.mean(region(anc[b].reshape(-1, D_T)) == 0))
        for c in range(2):
            for e_, (b0, b1) in enumerate(edges):
                x0, x1 = res[(c, b0)].reshape(-1, D_T), res[(c, b1)].reshape(-1, D_T)
                L0, L1, lp0, lp1 = logL(x0), logL(x1), logprior(x0), logprior(x1)
                est_e = bar(lp0 + b0 * L0, lp0 + b1 * L0, lp1 + b0 * L1, lp1 + b1 * L1)
                bias[c, rep, e_] = est_e - (EX[(c, float(b1))][0] - EX[(c, float(b0))][0])
            for k, b in enumerate(betas):
                oth = (np.argmax(logLc(res[(c, b)]), 0) != c)             # (n_lad, k)
                for gq in (0, 1):
                    if np.any(grp_of[c] == gq):
                        share[c, rep, k, gq] = oth[grp_of[c] == gq].mean()
    print("\n=== localization: BAR edge bias against the exact edge truth (mean +- se over replicates) ===")
    print("   edge beta0 -> beta1 | A: bias, cumulative from 0.02 | B: bias, cumulative | A - B cumulative")
    cA, cB = np.cumsum(bias[0], 1), np.cumsum(bias[1], 1)
    se = lambda v: v.std(0, ddof=1) / np.sqrt(v.shape[0])
    for e_, (b0, b1) in enumerate(edges):
        dd = cA[:, e_] - cB[:, e_]
        print(f"   {b0:.4f} -> {b1:.4f} | {bias[0, :, e_].mean():+.4f} +- {se(bias[0, :, e_]):.4f}, "
              f"{cA[:, e_].mean():+.3f} | {bias[1, :, e_].mean():+.4f} +- {se(bias[1, :, e_]):.4f}, {cB[:, e_].mean():+.3f}"
              f" | {dd.mean():+.3f} +- {dd.std(ddof=1) / np.sqrt(N_LOC):.3f}")
    k2 = int(np.argmin(np.abs(betas - BETA_A2)))
    for b_lo, lo in ((BETA_A1, 0), (BETA_A2, k2)):
        dd = (bias[0, :, lo:] - bias[1, :, lo:]).sum(1)
        print(f"   ladder (A - B) bias from beta {b_lo}: {dd.mean():+.3f} +- {dd.std(ddof=1) / np.sqrt(N_LOC):.3f}")
    print("\n=== gate 2' (ladder sum by start group) and round trips ===")
    gate_report(infos)
    print("\n=== spill share (the other component dominates L) inside each restricted region, per rung ===")
    print("   beta | A: exact, centre-start, prior-start | B: exact, centre-start, prior-start")
    for k, b in enumerate(betas):
        print(f"   {b:.4f} | {EX[(0, float(b))][2]:.4f}, {np.nanmean(share[0, :, k, 0]):.4f}, "
              f"{np.nanmean(share[0, :, k, 1]):.4f} | {EX[(1, float(b))][2]:.4f}, {np.nanmean(share[1, :, k, 0]):.4f}, "
              f"{np.nanmean(share[1, :, k, 1]):.4f}")
    print("\n=== anchors (unrestricted PT ladder) against the exact occupancy of A ===")
    for b in (BETA_A1, BETA_A2):
        o = np.array(occ_s[b])
        lo_ = np.log(o / (1 - o))
        tr = np.log(occ_true[b] / (1 - occ_true[b]))
        print(f"   beta {b}: occupancy {o.mean():.4f} (exact {occ_true[b]:.4f}); ln odds bias {lo_.mean() - tr:+.3f} +- "
              f"{lo_.std(ddof=1) / np.sqrt(N_LOC):.3f}")
    with open(f"hw1_localize_{CASE}_v5.pkl", "wb") as f:
        pickle.dump(dict(betas=betas, edges=edges, bias=bias, share=share, occ=occ_s, exact=EX, D_true=D_true,
                         gate=infos), f)
    print(f"saved hw1_localize_{CASE}_v5.pkl")
else:
    out = {"settings": dict(CASE=CASE, D_T=D_T, S_P=S_P, SIG_A=SIG_A, SIG_B=SIG_B, A_W=A_W, DELTA=DELTA, BETA_A1=BETA_A1,
                            BETA_A2=BETA_A2, N_RUNG=N_RUNG, N_REP=N_REP, N_BOOT=N_BOOT),
           "truth": dict(D=D_true, w=w_true, occ=occ_true, exact=EX), "reps": []}
    t0 = time.time()
    for rep in tqdm(range(N_REP), desc="replicates"):
        anc, res, grp_of, info = run_rep()
        row = {"gate": info, "resolved": all(info[c]["resolved"] for c in range(2))}
        picks = []                            # v6: the same resampling for both anchors (paired bootstrap)
        for _ in range(N_BOOT):
            pa = rng.integers(0, N_ANC_CH, N_ANC_CH)
            pick_c = {c: rng.integers(0, N_RES_CH, N_RES_CH) for c in range(2)}         # whole ladders (v3)
            picks.append((pa, {k: pick_c[k[0]] for k in res}))
        boot_of = {b: np.array([estimate(anc, res, b, pa, pr) for pa, pr in picks]) for b in (BETA_A1, BETA_A2)}
        row["sd_diff"] = float(np.nanstd(boot_of[BETA_A1] - boot_of[BETA_A2]))
        for b in (BETA_A1, BETA_A2):
            est, parts = estimate(anc, res, b, want_parts=True)
            boots = boot_of[b]
            ind = (region(anc[b].reshape(-1, D_T)) == 0).reshape(anc[b].shape[:2]).astype(float)
            tau_i = tau_batch(ind)
            visits = int(np.sum(np.abs(np.diff(ind, axis=1)) > 0) / 2)
            row[b] = dict(est=float(est), parts={k: float(v) for k, v in parts.items()}, sd=float(np.nanstd(boots)),
                          occA=float(ind.mean()), tau_ind=tau_i,
                          ess_ind=float(ind.size / max(tau_i, 1.0)) if np.isfinite(tau_i) else np.nan, entries_A=visits)
        out["reps"].append(row)
    print(f"{N_REP} replicates, {(time.time() - t0) / 60:.1f} min")

    # ---- pass / fail ----
    print(f"\n=== estimates of ln(m_A / m_B); truth {D_true:+.3f} ===")
    print("   gate 2' and round trips:")
    gate_report([r["gate"] for r in out["reps"]])
    good = [r for r in out["reps"] if r["resolved"]]
    unres = 1 - len(good) / len(out["reps"])
    print(f"   unresolved replicates: {unres:.2f} (scored: {len(good)})")
    cov, agree = {}, []
    for b in (BETA_A1, BETA_A2):
        e = np.array([r[b]["est"] for r in good])
        s = np.array([r[b]["sd"] for r in good])
        z = (e - D_true) / s
        cov[b] = float(np.mean(np.abs(z) <= 2)) if len(good) else np.nan
        occ = np.array([r[b]["occA"] for r in good])
        ent = np.array([r[b]["entries_A"] for r in good])
        ess = np.array([r[b]["ess_ind"] for r in good])
        print(f"   anchor beta {b}: mean {np.nanmean(e):+.3f}, replicate sd {np.nanstd(e):.3f}, mean bootstrap sd "
              f"{np.nanmean(s):.3f} (calibration {np.nanstd(e) / np.nanmean(s):.2f}); coverage |z| <= 2: {cov[b]:.2f}; "
              f"occupancy of A {np.mean(occ):.4f} (truth {occ_true[b]:.4f}); entries into A per run {np.median(ent):.0f}; "
              f"membership ESS {np.nanmedian(ess):.0f}")
    print("   parts (mean over resolved replicates): anchor ln odds of A | ladder sum A | ladder sum B")
    for b in (BETA_A1, BETA_A2):
        pa = np.array([r[b]["parts"]["anchor"] for r in good])
        la_, lb_ = (np.array([r[b]["parts"][c] for r in good]) for c in (0, 1))
        tr_anc = np.log(occ_true[b]) - np.log(1 - occ_true[b])
        print(f"      beta {b}: anchor {pa.mean():+.3f} (exact {tr_anc:+.3f}, bias {pa.mean() - tr_anc:+.3f} +- "
              f"{pa.std() / np.sqrt(len(pa)):.3f}); ladder A {la_.mean():+.3f} +- {la_.std() / np.sqrt(len(la_)):.3f}; "
              f"ladder B {lb_.mean():+.3f} +- {lb_.std() / np.sqrt(len(lb_)):.3f}; implied ladder truth (A - B) "
              f"{D_true - tr_anc:+.3f} vs estimate {(la_ - lb_).mean():+.3f}")
    for r in good:
        e1, e2 = r[BETA_A1]["est"], r[BETA_A2]["est"]
        agree.append(abs(e1 - e2) <= 2 * r["sd_diff"])
    agree_frac = float(np.mean(agree)) if agree else np.nan
    print(f"   anchors agree within 2 sigma (paired bootstrap of the difference; median sd "
          f"{np.median([r['sd_diff'] for r in good]):.3f}): {agree_frac:.2f}")
    passed = bool(len(good) and all(v >= 0.9 for v in cov.values()) and agree_frac >= 0.9 and unres <= 0.1)
    print(f"\n=== reading (pre-stated) ===\n   coverage {cov}; anchors agree {agree_frac:.2f}; unresolved {unres:.2f} -> "
          f"{'PASS' if passed else 'FAIL'}")
    out.update(coverage=cov, agree=agree_frac, unresolved=unres, passed=passed)
    with open(OUT18, "wb") as f:
        pickle.dump(out, f)
    print(f"saved {OUT18}")
