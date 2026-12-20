# === SMCW-C (CPU minutes, no model, no GPU): the scene's crossing rate per beta, and an offline tilted-reference check ===
# Runs in a second kernel beside a GPU job (JAX_PLATFORMS=cpu; import scipy before spased). Reads P2's exploration
# ladder (WD/explore.pkl, trace_every = 1), P2's frozen region labels (WD/pipeline_state.pkl; evaluation only, as in
# W1) and, for [C2], NS1's integrated draws (ns1_agn_integrated.pkl). Region labels never enter a method here.
#
# [C1] Crossing rate of the local kernel per beta band. The ladder's local step at a slot is the kernel the SMC
# mutation borrows (same frozen slot settings, independence proposals at the hot slots). Per replica: its label at the
# end of consecutive sweeps; a change is a crossing made by the local step at the slot it held after the earlier
# sweep (swaps move states between slots without changing them). Translated into expected entries into each region
# per SMC stage: particle-sweeps per stage x crossings into the region per replica-sweep (S1 256 x 20, W1 128 x 19).
# Ladder occupancy is not SMC's population (lineage memory at hot slots), so these are conditional rates.
# Pre-stated reading (front window beta 0.01-0.06, S1-sized stages):
#   >= 1 expected entry per stage into each region -> crossing regime: rediscovery plausible; selection (systematic,
#     Z-combined populations) is the lever, crossing moves secondary;
#   <= 0.1 (or a zero count with 3/n upper bound <= 0.1) into some region -> the toy's EPS = 0 regime: a crossing move
#     is the lever (next: tempered transitions on the SMCW-T toy, CPU);
#   in between -> intermediate; reported, no lever chosen from it alone.
#
# [C2] Tilted reference, offline (todo/ideas.md, generic form). Path pi_b ~ prior * f^(1-b) * L^b with f a density over
# all free shared parameters, fitted to NS1's integrated posterior (Gaussian mixture, BIC k <= 4, covariances
# broadened by B_TILT^2, floored at e^-4 of its peak). Same target at b = 1; a bad f costs efficiency only. Map levels
# are not tilted here (the one-zone -> level mapping needs the lift; scope). The ladder's slot states at b are
# reweighted by f^(1-b) (self-normalized) to estimate the tilted path; offline reweighting only redistributes states
# the ladder holds and inherits its non-equilibrium memory, so it compares paths on the same states, nothing more.
# Generic metric: adaptive-SMC stage count ~ integral sd_b(increment) db / sqrt(-ln CESS), increment V (untilted) or
# V - ln f (tilted). Evaluation (labels): each region's share along the path.
# Pre-stated reading:
#   calibration: the untilted stage-count estimate within x1.5 of S1's 85, else the slot states are too far from
#     equilibrium for this check -> unresolved;
#   unresolved also if the reweighting ESS < 10% at any front-window slot;
#   promising: tilted stage count <= 1.2 x untilted, the beta = 1 dominant region's minimum share over beta >= 0.005
#     rises >= 3x, and no region with >= 1% at beta = 1 falls below 1/3 of its untilted minimum -> design exact draws
#     from prior * f and the tilted target in the driver (a code change; then a bounded scene screen, user's go);
#   otherwise neutral: a shared-parameter tilt does not help this image (levels via the lift are a separate test).

import scipy.special  # noqa: F401  (before spased / JAX)
import os, pickle
import numpy as np
from scipy.special import logsumexp
try:
    from spased.fitting import pipeline as pl
except ImportError:
    from spased.dev import p2_pipeline_frozen as pl

WD = WD if "WD" in globals() else "../data/manda-agn/obj800993163492677125/pipeline_test"
NS1_FILE = NS1_FILE if "NS1_FILE" in globals() else "ns1_agn_integrated.pkl"
PS_STAGE = {"S1 256 x 20": 256 * 20, "W1 128 x 19": 128 * 19}
BANDS = (0.0, 0.002, 0.005, 0.01, 0.02, 0.04, 0.06, 0.1, 0.2, 0.3, 0.5, 1.0 + 1e-9)
FRONT = (0.01, 0.06)
C_COMMIT = 5
B_TILT, FLOOR, BURN, CESS = 2.0, 4.0, 200, 0.8
S1_STAGES = 85


def load(name):
    with open(os.path.join(WD, name), "rb") as f:
        return pickle.load(f)


ST = load("pipeline_state.pkl")
P = ST["partition"].get("p2b", {}).get("original") or ST["partition"]
LEAVES = list(P["leaves"])


def labeler(S, V):
    lab = np.full(len(V), -1)
    for l in LEAVES:
        lab[pl._inside(P["regions"][l], np.asarray(S, float), np.asarray(V, float))] = l
    return lab


ex = load("explore.pkl")
betas = np.asarray(ex["betas"], float)
names_w = list(ex["summary_names"])
sw = np.asarray(ex["summary_sweeps"])
assert len(sw) > 1 and np.all(np.diff(sw) == 1), "needs every sweep traced (trace_every = 1)"
S_all = np.asarray(ex["summaries"], np.float32)                     # (T, N, J): slot order, end of each sweep
V_rec, ID_rec = np.asarray(ex["V"], float), np.asarray(ex["identity"])
assert len(V_rec) > sw.max() and len(ID_rec) > sw.max(), "V / identity records shorter than the summaries"
V_all, ident = V_rec[sw], ID_rec[sw]                                # ident[t, k] = replica at slot k
T, N, J = S_all.shape
lab = labeler(S_all.reshape(-1, J), V_all.reshape(-1)).reshape(T, N)
REG = sorted(set(LEAVES) | {-1})
print(f"explore.pkl: {N} slots, {T} traced production sweeps; regions {LEAVES} (+ -1 outside all); "
      f"slot occupancy at beta = 1: " + ", ".join(f"{l}: {np.mean(lab[:, -1] == l):.3f}" for l in REG))

# %% [C1] crossing rate per beta band, per labeling
# Run 1 (2026-10-29) used P2's frozen leaves only; they do not separate the dust1 basins (W1 reading: 88% of WA's
# high-dust1 terminal states labelled region 0), so its "crossing regime" is about those leaves, not the lost basin.
# Run 2 adds K2's diagnostic dust1 split (two-means on log dust1, threshold 0.686; evaluation only, benchmark rule).
# Reading (stated before run 2; replaces run 1's occupancy-weighted entries): the REDISCOVERY rate of a group, i.e. the
# expected committed entries per S1-sized stage into the group when it holds no particles, the other groups at their
# ladder shares: PS x sum_{a != l} occ_a / (1 - occ_l) x rate(a -> l), pooled over the front window. >= 1 crossing
# regime; <= 0.1 (or a zero count with 3/n upper bound <= 0.1) EPS = 0 regime; in between intermediate.
D1_THR = 0.686
J_D1 = names_w.index("dust1")
LABELINGS = {"P2 leaves": (lab, REG, LEAVES),
             "dust1 split (0 low, 1 high)": ((S_all[..., J_D1] >= D1_THR).astype(int), [0, 1], [0, 1])}
slot_r = np.argsort(ident, axis=1)                                  # slot_r[t, r] = slot of replica r
beta_step = betas[slot_r[:-1]]                                      # the local step of sweep t + 1 runs at slot_r[t]


def c1_report(lab_x, groups, read_groups, title):
    lab_r = np.take_along_axis(lab_x, slot_r, 1)
    a_, b_ = lab_r[:-1], lab_r[1:]
    persist = np.ones_like(b_, bool)                                # committed: the new label holds C_COMMIT sweeps
    for c in range(1, C_COMMIT):
        persist &= np.vstack([lab_r[1 + c:], np.full((c, N), -99)])[: len(b_)] == b_
    print(f"\n[C1] {title}: committed label changes by the local step (new label held {C_COMMIT} sweeps); "
          "rate(a -> l) per replica-sweep in a; rediscovery = PS x sum_a occ_a / (1 - occ_l) x rate(a -> l)")
    front = {"n": {l: 0 for l in groups}, "k": {(x, l): 0 for x in groups for l in groups}}
    for lo, hi in zip(BANDS[:-1], BANDS[1:]):
        m = (beta_step >= lo) & (beta_step < hi)
        n = int(m.sum())
        if n == 0:
            continue
        n_a = {l: int(np.sum(m & (a_ == l))) for l in groups}
        k_al = {(x, l): int(np.sum(m & persist & (a_ == x) & (b_ == l))) for x in groups for l in groups if x != l}
        raw = int(np.sum(m & (a_ != b_)))
        in_front = lo >= FRONT[0] - 1e-12 and hi <= FRONT[1] + 1e-9
        if in_front:
            for l in groups:
                front["n"][l] += n_a[l]
            for key, v in k_al.items():
                front["k"][key] += v
        print(f"  beta [{lo:.3g}, {hi:.3g}){' (front)' if in_front else ''}: {n} replica-sweeps; occupancy "
              + ", ".join(f"{l}: {n_a[l] / n:.3f}" for l in groups) + f"; raw changes {raw}, committed "
              + ", ".join(f"{x}->{l} {v}" for (x, l), v in k_al.items() if v))
        for l in read_groups:
            src = [x for x in groups if x != l and n_a[x]]
            tot = sum(n_a[x] for x in src)
            if not tot:
                continue
            k_in = sum(k_al[(x, l)] for x in src)
            ps = PS_STAGE["S1 256 x 20"]
            red = ps * (k_in if k_in else 3) / tot
            print(f"      into {l:2d}: rate from " + ", ".join(f"{x} {k_al[(x, l)] / n_a[x]:.3g}" for x in src)
                  + f"; rediscovery per S1 stage {'<' if not k_in else ''}{red:.3g}")
    print(f"  reading (front window beta {FRONT[0]}-{FRONT[1]}, S1-sized stages, rediscovery):")
    for l in read_groups:
        src = [x for x in groups if x != l]
        tot = sum(front["n"][x] for x in src)
        k_in = sum(front["k"][(x, l)] for x in src)
        if not tot:
            print(f"    group {l}: no source replica-sweeps in the front window")
            continue
        e = PS_STAGE["S1 256 x 20"] * (k_in if k_in else 3) / tot
        verdict = "crossing regime" if k_in and e >= 1 else "EPS = 0 regime" if e <= 0.1 else "intermediate"
        print(f"    group {l}: {k_in} committed entries from {tot} source replica-sweeps -> "
              f"{'<' if not k_in else ''}{e:.3g} per S1 stage: {verdict}")


for title, (lab_x, groups, read_groups) in LABELINGS.items():
    c1_report(lab_x, groups, read_groups, title)

# %% [C1b] entries into low dust1 by the replica's memory (run 2 found 7-26 entries per S1 stage over beta 0.01-0.3,
# yet WA never regained the low basin: are the ladder's entries return trips of recently-low replicas?)
# Per replica: sweeps since its last low-dust1 state at ANY temperature (censored at the record start: a replica never
# low in the record counts for memory L only from sweep L on). An entry = high at t, low at t + 1 .. t + C_COMMIT;
# deep = dust1 < DEEP at t + C_COMMIT (the beta = 1 basin sits at dust1 ~0.09, near its bound).
# Reading (stated before the run), windows front 0.01-0.06 and 0.06-0.3 (WA's deficit grew over both):
#   fresh (L = 200) rediscovery <= 0.1 per S1 stage -> memory regime: the ladder's crossings are return trips; a
#     population that lost the basin does not regain it -> a crossing move is the lever (tempered transitions, toy);
#   >= 1 -> genuine crossings from long-high states; WA's non-recovery needs another explanation (deep entries,
#     source states); in between -> intermediate.
DEEP, MEMORY = 0.2, (0, 50, 200, 1000)
d1_r = np.take_along_axis(S_all[..., J_D1].astype(float), slot_r, 1)          # (T, R) dust1 of each replica
low_r = d1_r < D1_THR
since = np.empty(low_r.shape)
last = np.full(low_r.shape[1], -np.inf)
for t in range(T):
    last = np.where(low_r[t], t, last)
    since[t] = t - last
ent = ~low_r[:-1] & low_r[1:]
for c in range(1, C_COMMIT):
    ent &= np.vstack([low_r[1 + c:], np.zeros((c, N), bool)])[: T - 1]
deep = np.vstack([d1_r[C_COMMIT:], np.full((C_COMMIT - 1, N), np.inf)])[: T - 1] < DEEP
tt = np.arange(T - 1)[:, None]
J_M = next((names_w.index(n_) for n_ in ("logmass[core]",) if n_ in names_w), None)
lm_r = None if J_M is None else np.take_along_axis(S_all[..., J_M].astype(float), slot_r, 1)
print(f"\n[C1b] entries into low dust1 (< {D1_THR}) by memory: L = sweeps since the replica's last low state; "
      f"deep = dust1 < {DEEP} after {C_COMMIT} sweeps; rediscovery = S1 particle-sweeps per stage x rate")
for lo, hi in ((0.0, 0.01), FRONT, (0.06, 0.3), (0.3, 1.0 + 1e-9)):
    m = (beta_step >= lo) & (beta_step < hi) & ~low_r[:-1]
    for L in MEMORY:
        cond = m & (since[:-1] >= L) & (tt >= L) if L else m
        n_src, k, k_deep = int(cond.sum()), int((cond & ent).sum()), int((cond & ent & deep).sum())
        if not n_src:
            continue
        ps = PS_STAGE["S1 256 x 20"]
        red = ps * (k if k else 3) / n_src
        lm = ("" if lm_r is None or not k else
              f"; logmass[core] median of entering sources {np.median(lm_r[:-1][cond & ent]):.2f} vs all sources "
              f"{np.median(lm_r[:-1][cond]):.2f}")
        print(f"  beta [{lo:.3g}, {hi:.3g}) L >= {L:4d}: {n_src} high replica-sweeps, entries {k} (deep {k_deep}) -> "
              f"{'<' if not k else ''}{red:.3g} per S1 stage" + lm)
    never = m & np.isinf(since[:-1]) & (tt >= 200)
    if never.sum():
        k = int((never & ent).sum())
        print(f"  beta [{lo:.3g}, {hi:.3g}) never low in the record (from sweep 200): {int(never.sum())} replica-sweeps, "
              f"entries {k} (deep {int((never & ent & deep).sum())})")
print("  reading: fresh = L >= 200 in the front and 0.06-0.3 windows (thresholds above)")

# %% [C1c] where the crossing high states sit in dust1 (after SMCW-T3, 2026-10-29: at the scene's measured rates, W1's
# selection regains the toy basin, yet WA never regained low dust1; WA's population sat deep in the high basin, dust1
# median 5.7 at beta = 1). Fresh entries (L >= 200) by the source state's dust1, the high population's dust1 spread,
# and how many replicas the entries come from. Run in the SMCW-C kernel after [C1b].
# Reading (stated before the run), windows front 0.01-0.06 and 0.06-0.3:
#   fresh entries from sources with dust1 >= 2 give <= 0.1 per S1 stage (or a zero count with 3/n bound <= 0.1) while
#     the boundary bins carry the entries -> the ladder's crossings come from states near the split; a population deep
#     in the high basin does not cross: a crossing move is the lever (tempered transitions on the toy next), and the
#     logged screen should record the population's dust1 profile at the front;
#   >= 1 per stage from dust1 >= 2 -> depth in dust1 is not the explanation; the logged scene screen is next;
#   in between -> intermediate; reported.
D1_BINS = (D1_THR, 1.0, 2.0, 4.0, np.inf)
print(f"\n[C1c] fresh (L >= 200) entries into low dust1 by the source's dust1; rediscovery per S1 stage")
for lo, hi in (FRONT, (0.06, 0.3)):
    m = (beta_step >= lo) & (beta_step < hi) & ~low_r[:-1] & (since[:-1] >= 200) & (tt >= 200)
    d_src = d1_r[:-1]
    q = np.percentile(d_src[m], [10, 50, 90]) if m.any() else [np.nan] * 3
    print(f"  beta [{lo:.3g}, {hi:.3g}): {int(m.sum())} fresh high replica-sweeps, source dust1 10/50/90% "
          + "/".join(f"{v:.3g}" for v in q))
    deep_bins_k, deep_bins_n = 0, 0
    for b0, b1 in zip(D1_BINS[:-1], D1_BINS[1:]):
        mb = m & (d_src >= b0) & (d_src < b1)
        n_src, k = int(mb.sum()), int((mb & ent).sum())
        if b0 >= 2.0:
            deep_bins_k += k
            deep_bins_n += n_src
        if n_src:
            print(f"    dust1 [{b0:.3g}, {b1:.3g}): {n_src} replica-sweeps, entries {k} (deep {int((mb & ent & deep).sum())})"
                  f" -> {'<' if not k else ''}{PS_STAGE['S1 256 x 20'] * (k if k else 3) / n_src:.3g} per S1 stage")
    reps = np.nonzero(m & ent)[1]
    if len(reps):
        u, c = np.unique(reps, return_counts=True)
        print(f"    entries from {len(u)} distinct replicas (largest {c.max()} of {len(reps)})")
    if deep_bins_n:
        e = PS_STAGE["S1 256 x 20"] * (deep_bins_k if deep_bins_k else 3) / deep_bins_n
        v = ("deep-high sources do not cross" if e <= 0.1 else "deep-high sources cross" if deep_bins_k and e >= 1
             else "intermediate")
        print(f"    reading: dust1 >= 2 sources {deep_bins_k} entries in {deep_bins_n} -> {'<' if not deep_bins_k else ''}"
              f"{e:.3g} per S1 stage: {v}")

# %% [C2] tilted reference, offline
with open(NS1_FILE, "rb") as f:
    ns = pickle.load(f)
post, nnames = np.asarray(ns["post"], float), list(ns["names"])
cols, seen = [], {}
for n_ in nnames:
    c = seen.get(n_, 0)
    seen[n_] = c + 1
    cols.append(n_ if nnames.count(n_) == 1 else f"{n_}_{c}")
shared_w = [n_ for n_ in names_w if "[" not in n_]
G = [n_ for n_ in shared_w if n_ in cols]
print(f"\n[C2] tilt over the free shared parameters found in both: {G}"
      + (f"; not in NS1: {[n_ for n_ in shared_w if n_ not in cols]}" if len(G) < len(shared_w) else ""))
assert G, "no shared summaries matched NS1's parameters"
X = post[:, [cols.index(n_) for n_ in G]]
mu_x, sd_x = X.mean(0), X.std(0) + 1e-12
Z = (X - mu_x) / sd_x


def gmm(Z, k, it=300, seed=0):
    """Full-covariance Gaussian mixture by EM (as NS1); weights, means, covariances, log likelihood."""
    r = np.random.default_rng(seed)
    n, p = Z.shape
    mu = Z[r.choice(n, k, replace=False)]
    cov = np.array([np.cov(Z.T).reshape(p, p) + 1e-3 * np.eye(p)] * k)
    wt = np.full(k, 1.0 / k)
    for _ in range(it):
        lg = np.stack([np.log(wt[c]) + gauss_ll(Z, mu[c], cov[c]) for c in range(k)], 1)
        ll = float(np.sum(logsumexp(lg, 1)))
        resp = np.exp(lg - logsumexp(lg, 1, keepdims=True))
        nk = resp.sum(0) + 1e-12
        wt, mu = nk / n, (resp.T @ Z) / nk[:, None]
        for c in range(k):
            dz = Z - mu[c]
            cov[c] = (resp[:, c, None] * dz).T @ dz / nk[c] + 1e-6 * np.eye(p)
    return wt, mu, cov, ll


def gauss_ll(Z, mu, cov):
    L = np.linalg.cholesky(cov)
    y = np.linalg.solve(L, (Z - mu).T)
    return -0.5 * np.sum(y ** 2, 0) - np.sum(np.log(np.diag(L))) - 0.5 * len(mu) * np.log(2 * np.pi)


best = None
for k in (1, 2, 3, 4):
    wt, mu_c, cov_c, ll = max((gmm(Z, k, seed=s) for s in range(3)), key=lambda x: x[3])
    p_ = Z.shape[1]
    bic = -2 * ll + (k - 1 + k * p_ + k * p_ * (p_ + 1) / 2) * np.log(len(Z))
    if best is None or bic < best[0]:
        best = (bic, k, wt, mu_c, cov_c)
_, kb, wt, mu_c, cov_c = best
print(f"  f: {kb}-component mixture (BIC), covariances x {B_TILT}^2, floor e^-{FLOOR:g} of the peak; components: "
      + "; ".join(f"w {wt[c]:.2f} at " + ", ".join(f"{n_} {v:+.3g}" for n_, v in zip(G, mu_c[c] * sd_x + mu_x))
                  for c in np.argsort(-wt)))


def ln_f_raw(Xs):
    Zs = (np.asarray(Xs, float) - mu_x) / sd_x
    return logsumexp(np.stack([np.log(wt[c]) + gauss_ll(Zs, mu_c[c], B_TILT ** 2 * cov_c[c]) for c in range(kb)], 1), 1)


LF_PEAK = float(np.max(ln_f_raw(X)))


def ln_f(Xs):
    return np.maximum(ln_f_raw(Xs), LF_PEAK - FLOOR)


jG = [names_w.index(n_) for n_ in G]
rows = []
for k in range(N):
    b = betas[k]
    Sk, Vk, lk = S_all[BURN:, k], V_all[BURN:, k], lab[BURN:, k]
    lf = ln_f(Sk[:, jG])
    lw = (1 - b) * lf
    w = np.exp(lw - logsumexp(lw))
    rows.append(dict(beta=b, n=len(Vk), ess=float(1 / np.sum(w ** 2) / len(Vk)),
                     sd_u=float(Vk.std()), sd_t=float(np.sqrt(w @ (Vk - lf - w @ (Vk - lf)) ** 2)),
                     share_u={l: float(np.mean(lk == l)) for l in REG},
                     share_t={l: float(w[lk == l].sum()) for l in REG},
                     count={l: int(np.sum(lk == l)) for l in REG}))
bs = np.array([r["beta"] for r in rows])
o = np.argsort(bs)
rows = [rows[i] for i in o]
bs = bs[o]
c_step = np.sqrt(-np.log(CESS))
stages = {key: float(np.trapz([r[key] for r in rows], bs) / c_step) for key in ("sd_u", "sd_t")}
print(f"  stage-count estimate (integral sd db / {c_step:.3f}): untilted {stages['sd_u']:.0f} (S1 took {S1_STAGES}), "
      f"tilted {stages['sd_t']:.0f}; sweeps >= {BURN}, {rows[0]['n']} states per slot (autocorrelated)")
show = sorted(set(range(0, len(rows), max(1, len(rows) // 12))) |
              {i for i, r in enumerate(rows) if FRONT[0] <= r["beta"] <= FRONT[1]} | {len(rows) - 1})
for i in show:
    r = rows[i]
    print(f"   beta {r['beta']:.4g}: ESS {r['ess']:.2f}; shares untilted / tilted "
          + ", ".join(f"{l}: {r['share_u'][l]:.3f}/{r['share_t'][l]:.3f} (n {r['count'][l]})" for l in REG))

calib = 1 / 1.5 <= stages["sd_u"] / S1_STAGES <= 1.5
front_ess = min([r["ess"] for r in rows if FRONT[0] <= r["beta"] <= FRONT[1]] or [np.nan])
top = rows[-1]["share_u"]
dom = max(LEAVES, key=lambda l: top[l])
path = [r for r in rows if 0.005 <= r["beta"] < 1]
min_u = {l: min(r["share_u"][l] for r in path) for l in REG}
min_t = {l: min(r["share_t"][l] for r in path) for l in REG}
gain = min_t[dom] / min_u[dom] if min_u[dom] > 0 else np.inf
harmed = [l for l in LEAVES if top[l] >= 0.01 and min_t[l] < min_u[l] / 3]
print(f"  minimum share over beta >= 0.005, untilted -> tilted: "
      + ", ".join(f"{l}: {min_u[l]:.3g} -> {min_t[l]:.3g}" for l in REG)
      + f"; beta = 1 dominant region {dom} (share {top[dom]:.3f}), gain x{gain:.3g}; harmed {harmed or 'none'}")
if not calib or not front_ess >= 0.10:
    verdict = (f"unresolved ({'calibration: untilted estimate vs S1 out of x1.5' if not calib else ''}"
               f"{'; ' if not calib and not front_ess >= 0.10 else ''}"
               f"{f'front-window ESS {front_ess:.2f} < 0.10' if not front_ess >= 0.10 else ''})")
elif stages["sd_t"] <= 1.2 * stages["sd_u"] and gain >= 3 and not harmed:
    verdict = "promising (design exact prior * f draws and the tilted driver target; then a bounded screen, user's go)"
else:
    verdict = "neutral: the shared-parameter tilt does not help this image (levels via the lift are a separate test)"
print(f"  reading (pre-stated): {verdict}")
