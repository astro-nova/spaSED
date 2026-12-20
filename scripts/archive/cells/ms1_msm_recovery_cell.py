# === MS1 (AGN host, beta = 1; CPU minutes, no JAX): does an unsupervised MSM recover the known structure? ===
# Design todo/hierarchical_weights_design.md (user, 2026-10-15): basins defined kinetically (TICA -> k-means
# microstates -> reversible MSM -> spectral gap -> PCCA+). Cheapest first test (user): run it on fixed-beta data that
# already exists and see whether it finds, unsupervised, the structure found the hard way.
# Data: C2c's 64 lanes (beta = 1, 600 sweeps, per-sweep summaries and V) and A3b's cold_real chains (beta = 1, per-sweep
# summaries and V). Features: the summaries + V, standardized (near-constant columns dropped). Limitation: per-sweep
# STATES were not kept (C2c: endpoints only; A3b: every 25 sweeps), so the energy decomposition (prior terms, log-
# Jacobian, chi2 per band) cannot enter at per-sweep resolution; the residual-branch question needs states and waits
# for the merge screen. Labels used ONLY to evaluate: A3b chains' majority L/M/H, C2c lanes' L/H/M' (G0).
# Steps: TICA (lag LAG_TICA, kinetic map, kinetic-variance cutoff); k-means N_MICRO microstates; per lag in LAGS: sliding counts,
# connected components, reversible MLE MSM on the largest set, implied timescales; at LAG_MSM: m = the spectral gap among
# the leading timescales (+1), PCCA (inner simplex) on the largest component; every frame gets (component, PCCA set). Chapman-Kolmogorov
# on the crisp sets (empirical set transitions at k x LAG_MSM against the k-th power, k = 2, 4). T/100 rule reported with
# T = the trajectory length (sweeps).
# Reading (pre-stated): RECOVERED if every known population (L, M incl. M', H) has >= 80% of its frames in one
# unsupervised basin, those basins differ between L, M and H with purity >= 0.8, the leading m-1 timescales change < 30%
# from LAG_MSM to 2 LAG_MSM, and the CK deviation <= 0.1; PARTIAL if some populations satisfy it; otherwise NOT. Also
# reported: whether A3b M and C2c M' fall in one basin, and the share of chains whose frames stay >= 90% in one basin.
# numpy + scipy only (deeptime 0.4.5 crashed the kernel in the pinned python 3.10 / numpy 1.24.3 environment): TICA,
# k-means (scipy kmeans2), strongly connected sets (csgraph), reversible MLE (Prinz et al. 2011 fixed point), implied
# timescales, PCCA by the inner-simplex algorithm (PCCA+'s initial guess). c2c_agn_relax.pkl, a3b_agn.pkl,
# g0_agn_diag.pkl, u4_agn_plan.pkl. Saves ms1_agn_msm.pkl.
import pickle, numpy as np
from scipy.cluster.vq import kmeans2
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

assert TAG == "agn"
BURN, LAG_TICA, VAR_CUT, N_MICRO, LAGS, LAG_MSM, SEED14 = 0.1, 10, 0.95, 150, (1, 2, 5, 10, 25, 50, 100), 25, 13
OUT14 = "ms1_agn_msm.pkl"
rng14 = np.random.default_rng(SEED14)


# ---- standard MSM pieces in numpy / scipy (deeptime crashed the kernel in the pinned environment) ----
def tica_fit(trajs, lag, var_cut):
    """TICA: symmetrized time-lagged covariance against the instantaneous one; kinetic-map coordinates."""
    X0 = np.concatenate([x[:-lag] for x in trajs if len(x) > lag])
    X1 = np.concatenate([x[lag:] for x in trajs if len(x) > lag])
    mu = 0.5 * (X0.mean(0) + X1.mean(0))
    X0, X1 = X0 - mu, X1 - mu
    C0 = 0.5 * (X0.T @ X0 + X1.T @ X1) / len(X0)
    Ct = 0.5 * (X0.T @ X1 + X1.T @ X0) / len(X0)
    w, V = np.linalg.eigh(C0)
    keep = w > 1e-10 * w.max()
    Wh = V[:, keep] / np.sqrt(w[keep])                                   # whitening
    lam, U = np.linalg.eigh(Wh.T @ Ct @ Wh)
    order = np.argsort(-lam)
    lam, U = lam[order], U[:, order]
    k = int(np.searchsorted(np.cumsum(lam ** 2) / np.sum(lam ** 2), var_cut) + 1)
    k = max(1, min(k, len(lam)))
    proj = Wh @ U[:, :k] * lam[:k]                                       # kinetic map
    ts = -lag / np.log(np.clip(np.abs(lam[:k]), 1e-12, 1 - 1e-12))
    return mu, proj, ts


def count_matrix(dtrajs, lag, n):
    C = np.zeros((n, n))
    for d in dtrajs:
        if len(d) > lag:
            np.add.at(C, (d[:-lag], d[lag:]), 1.0)
    return C


def strong_sets(C):
    nc, lab = connected_components(csr_matrix(C > 0), directed=True, connection="strong")
    sets = [np.flatnonzero(lab == k) for k in range(nc)]
    return sorted([s for s in sets if C[np.ix_(s, s)].sum() > 0], key=len, reverse=True)


def reversible_mle(C, tol=1e-10, maxit=100000):
    """Reversible maximum-likelihood transition matrix (fixed-point iteration, Prinz et al. 2011)."""
    Cs = C + C.T
    ci = C.sum(1)
    X = Cs / Cs.sum()
    for _ in range(maxit):
        xi = X.sum(1)
        Xn = Cs / (ci[:, None] / xi[:, None] + ci[None, :] / xi[None, :])
        Xn /= Xn.sum()
        if np.max(np.abs(Xn - X)) < tol:
            X = Xn
            break
        X = Xn
    pi = X.sum(1)
    return X / pi[:, None], pi


def spectrum(T, pi, k):
    """Leading eigenvalues and right eigenvectors of a reversible T (via the symmetrized matrix)."""
    d = np.sqrt(pi)
    S = d[:, None] * T / d[None, :]
    S = 0.5 * (S + S.T)
    w, U = np.linalg.eigh(S)
    order = np.argsort(-w)[:k]
    R = U[:, order] / d[:, None]
    R /= R[:, :1]                                                        # first right eigenvector = 1
    return w[order], R


def pcca_isa(R, m):
    """PCCA by the inner-simplex algorithm (the PCCA+ initial guess): memberships and crisp sets."""
    Y = R[:, :m]
    idx = [int(np.argmax(np.linalg.norm(Y, axis=1)))]
    for _ in range(1, m):
        B = Y[idx]
        Q, _ = np.linalg.qr(B.T)
        res = Y - (Y @ Q) @ Q.T
        idx.append(int(np.argmax(np.linalg.norm(res, axis=1))))
    chi = Y @ np.linalg.inv(Y[idx])
    chi = np.clip(chi, 0, None)
    chi /= np.maximum(chi.sum(1, keepdims=True), 1e-300)
    return chi, chi.argmax(1)


# ---- trajectories and evaluation labels ----
with open("c2c_agn_relax.pkl", "rb") as f:
    C = pickle.load(f)
with open("g0_agn_diag.pkl", "rb") as f:
    G0 = pickle.load(f)
with open("u4_agn_plan.pkl", "rb") as f:
    P4 = pickle.load(f)
with open("a3b_agn.pkl", "rb") as f:
    A3 = pickle.load(f)["out"]["cold_real"]
Wcv, cen, route = np.stack([P4["w1"], P4["w2"]], axis=1), np.asarray(P4["clusters"]), list(P4["route"])
CN = {c: "LMHPQRS"[i] for i, c in enumerate(route)}
Sc, Vc = np.asarray(C["summaries"], float)[:, 1:], np.asarray(C["V"], float)[:, 1:]       # (n, 64, J), (n, 64)
Sa, Va = np.asarray(A3["S"], float), np.asarray(A3["V"], float)                             # (n, M, J), (n, M)
pops = dict(G0["pops"])
lane = np.full(Sc.shape[1], "?", dtype=object)
for p in ("L", "H", "M'"):
    if p in pops:
        lane[np.asarray(pops[p])] = p
la = np.argmin((((Sa[len(Sa) // 2:] @ Wcv)[..., None, :] - cen) ** 2).sum(-1), axis=-1)
maj = np.array([CN.get(np.bincount(la[:, j], minlength=len(cen)).argmax(), "?") for j in range(Sa.shape[1])])
trajs, tlab, tsrc = [], [], []
for src, S, V, labs in (("C2c", Sc, Vc, lane), ("A3b", Sa, Va, maj)):
    b0 = int(BURN * len(S))
    for j in range(S.shape[1]):
        X = np.concatenate([S[b0:, j], V[b0:, j, None]], axis=1)
        if np.all(np.isfinite(X)):
            trajs.append(X)
            tlab.append(str(labs[j]))
            tsrc.append(src)
allX = np.concatenate(trajs)
keep = allX.std(0) > 1e-8 * (np.abs(allX).mean(0) + 1e-30)
mu, sd = allX[:, keep].mean(0), allX[:, keep].std(0)
trajs = [((x[:, keep] - mu) / sd) for x in trajs]
conf_of = lambda l: {"M'": "M"}.get(l, l)
print(f"{len(trajs)} trajectories (C2c {tsrc.count('C2c')}, A3b {tsrc.count('A3b')}), lengths "
      f"{sorted(set(len(x) for x in trajs))}, {int(keep.sum())} features; labels " +
      ", ".join(f"{l} {tlab.count(l)}" for l in sorted(set(tlab))))

# ---- TICA, microstates, MSMs across lags ----
mu_t, proj, tica_ts = tica_fit(trajs, LAG_TICA, VAR_CUT)
Y = [(x - mu_t) @ proj for x in trajs]
print(f"TICA: {proj.shape[1]} coordinates kept (kinetic variance {VAR_CUT}); leading timescales "
      f"{np.round(tica_ts[:6], 1).tolist()} sweeps")
Yall = np.concatenate(Y)
sub = Yall[rng14.choice(len(Yall), min(len(Yall), 20000), replace=False)]
centres, _ = kmeans2(sub, N_MICRO, iter=50, minit="++", seed=SEED14)
assign = lambda y: np.argmin(((y[:, None, :] - centres[None]) ** 2).sum(-1), axis=1)
dtrajs = [np.concatenate([assign(y[i:i + 2000]) for i in range(0, len(y), 2000)]) for y in Y]
its, models = {}, {}
for lag in LAGS:
    C = count_matrix(dtrajs, lag, N_MICRO)
    comps = strong_sets(C)
    big = comps[0]
    T, pi = reversible_mle(C[np.ix_(big, big)])
    w, R = spectrum(T, pi, min(9, len(big)))
    ts = -lag / np.log(np.clip(np.abs(w[1:]), 1e-12, 1 - 1e-12))
    its[lag], models[lag] = ts, (comps, big, T, pi, R)
    print(f"   lag {lag:3d}: {len(comps)} connected sets (sizes {[len(c) for c in comps][:6]}); "
          f"implied timescales {np.round(ts[:6], 1).tolist()}")

# ---- metastable sets at LAG_MSM ----
comps, big, T, pi, R = models[LAG_MSM]
ts = its[LAG_MSM]
ratios = ts[:-1] / np.maximum(ts[1:], 1e-12)
m = int(np.argmax(ratios[:6])) + 2 if len(ratios) else 1
chi, crisp = pcca_isa(R, m)
comp_of = np.full(N_MICRO, -1)
for c_i, c in enumerate(comps):
    comp_of[np.asarray(c, int)] = c_i
pcca_of = np.full(N_MICRO, -1)
pcca_of[big] = crisp
basin_of = lambda s: (f"P{pcca_of[s]}" if comp_of[s] == 0 else (f"C{comp_of[s]}" if comp_of[s] > 0 else "unvisited"))
T_len = min(len(x) for x in trajs)
print(f"\nat lag {LAG_MSM}: gap after timescale {m - 1} (ratio {ratios[m - 2] if m >= 2 else float('nan'):.2f}) -> {m} "
      f"metastable sets in the largest component, + {len(comps) - 1} other components; T/100 = {T_len / 100:.0f} sweeps "
      f"(timescales above it: {int(np.sum(ts > T_len / 100))})")

# ---- evaluation against the known labels ----
fr_b = np.concatenate([[basin_of(s) for s in d] for d in dtrajs])
fr_l = np.concatenate([[conf_of(l)] * len(d) for l, d in zip(tlab, dtrajs)])
fr_src = np.concatenate([[s] * len(d) for s, d in zip(tsrc, dtrajs)])
fr_raw = np.concatenate([[l] * len(d) for l, d in zip(tlab, dtrajs)])
basins = sorted(set(fr_b))
print("\n=== frames: known population x unsupervised basin ===")
print("   " + " " * 10 + "".join(f"{b:>8s}" for b in basins))
main = {}
for l in sorted(set(fr_raw)):
    msk = fr_raw == l
    row = [int(np.sum(msk & (fr_b == b))) for b in basins]
    print(f"   {l:10s}" + "".join(f"{x:8d}" for x in row))
for l in ("L", "M", "H"):
    msk = fr_l == l
    if msk.sum() == 0:
        continue
    cnt = {b: int(np.sum(msk & (fr_b == b))) for b in basins}
    b_main = max(cnt, key=cnt.get)
    share = cnt[b_main] / msk.sum()
    purity = cnt[b_main] / max(int(np.sum(fr_b == b_main)), 1)
    main[l] = dict(basin=b_main, share=float(share), purity=float(purity))
    print(f"   {l}: main basin {b_main}, share {share:.2f}, purity {purity:.2f}")
mm = {s: max(basins, key=lambda b: np.sum((fr_raw == lab) & (fr_b == b)))
      for s, lab in (("A3b M", "M"), ("C2c M'", "M'")) if np.sum(fr_raw == lab)}
print(f"   A3b M and C2c M' main basins: {mm}")
stuck = []
for d in dtrajs:
    bb = np.array([basin_of(s) for s in d])
    vals, cnts = np.unique(bb, return_counts=True)
    stuck.append(cnts.max() / len(bb) >= 0.9)
print(f"   chains with >= 90% of frames in one basin: {np.mean(stuck):.2f}")

# ---- Chapman-Kolmogorov on the crisp sets ----
set_ids = {b: k for k, b in enumerate(basins)}
dset = [np.array([set_ids[basin_of(s)] for s in d]) for d in dtrajs]


def set_T(lag):
    Cn = np.zeros((len(basins), len(basins)))
    for d in dset:
        if len(d) > lag:
            np.add.at(Cn, (d[:-lag], d[lag:]), 1)
    return Cn / np.maximum(Cn.sum(1, keepdims=True), 1)


T1 = set_T(LAG_MSM)
ck = {k: float(np.max(np.abs(set_T(k * LAG_MSM) - np.linalg.matrix_power(T1, k)))) for k in (2, 4)
      if k * LAG_MSM < T_len}
print(f"   CK max |T(k lag) - T(lag)^k|: {ck}")
flat = (bool(np.all(np.abs(its[2 * LAG_MSM][:m - 1] / its[LAG_MSM][:m - 1] - 1) < 0.3))
        if 2 * LAG_MSM in its and m >= 2 else None)
print(f"   leading {m - 1} timescales flat from lag {LAG_MSM} to {2 * LAG_MSM} (< 30% change): {flat}")

# ---- reading (pre-stated) ----
ok = {l: (r["share"] >= 0.8 and r["purity"] >= 0.8) for l, r in main.items()}
distinct = len(set(r["basin"] for r in main.values())) == len(main)
ck_ok = all(v <= 0.1 for v in ck.values()) if ck else False
verdict = ("RECOVERED" if all(ok.values()) and distinct and flat and ck_ok else
           "PARTIAL" if any(ok.values()) else "NOT RECOVERED")
print(f"\n=== reading (pre-stated) ===\n   per population (share and purity >= 0.8): {ok}; distinct basins {distinct}; timescales "
      f"flat {flat}; CK <= 0.1 {ck_ok} -> {verdict}")
with open(OUT14, "wb") as f:
    pickle.dump(dict(its=its, m=m, main=main, mm=mm, stuck=float(np.mean(stuck)), ck=ck, flat=flat, verdict=verdict,
                     tlab=tlab, tsrc=tsrc, dtrajs=dtrajs, basins=basins), f)
print(f"saved {OUT14}")
