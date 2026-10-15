# === G2a' (AGN host, beta = 1; one short GPU job, ~600 full-posterior gradients, then CPU minutes) ===
# Curvature against extent along the slow modes (plan G2a', 2026-10-15, after G2a failed). G2a's pooled
# draw+gradient metric left the two G1'b slow modes at within-chain R 42/51 (implied variance ~1.1). The question:
# can a linear metric fitted from draws and gradients represent these modes at all?
# Run AFTER the G2a cell in the same session: it reuses that cell's states, chain split and band (TH, grp, tr_m,
# ev_m, na, ka, band, C, A_sum, w, lo_b, hi_b). Old (pilot) metric coordinates z throughout.
# Identities used (any smooth density, at stationarity; x = z, g = grad log p in z, v a unit direction):
#   Stein: Cov(g.v, x.v) = -1, so the regression slope of g.v on x.v is always -1/Var(x.v) (no geometry in it);
#     the measured -Cov is the validity control (gradients and states consistent, states near stationary).
#   Information: Var(g.v) = E[v^T H v], the mean local curvature along v.
#   kappa = Var(x.v) Var(g.v) >= 1 (Cauchy-Schwarz with Stein), = 1 iff g.v is linear in x.v along a principal
#     axis. The draw+gradient scale^2 sqrt(Var x.v / Var g.v) = Var(x.v) / sqrt(kappa): the shortfall is sqrt(kappa).
#   kappa >> 1 has two readings: (C) v leaks into a few very stiff directions (Gaussian, linear: removable by
#     projecting those out) or (A) non-quadratic geometry (locally stiff, globally extended; not removable).
# Measurements (evaluation states, chain-centred; all and A3b-only):
#   1. per direction (v1, v3, s, configuration axis, within-fit v2-v6, random controls): Var(x.v), Var(g.v),
#      kappa, Stein -Cov;
#   2. cleaning: v minus its projection on the top-k chain-centred gradient principal directions of the TRAINING
#      states (k in KS), renormalized: Var(x.v), kappa and the removed overlap per k;
#   3. the estimator itself (_fit_metric_pooled, chain-centred, held-out rank <= RANK2) on the TRAINING stored
#      states (spaced 25 sweeps, long windows) instead of 64 consecutive warmup sweeps: implied variance along each
#      direction against the held-out actual.
# Reading (pre-stated):
#   validity: median Stein -Cov over the random directions in [0.7, 1.3] (within-chain); else stop, fix measurement.
#   R1: refit R = held-out actual / implied <= 4 along v1 AND v3 (all states and A3b-only; G2a's gate scale) -> the
#       estimator works on spaced states; the warmup collection (64 consecutive sweeps, tau ~ 100) is the problem
#       -> a G2a variant with spaced collection (settings).
#   else R2 on v1 and v3 (all states; A3b-only must give the same category, else ambiguous):
#       kappa after removing k = 128 gradient directions <= 4 with Var(x.v) still >= 10 -> C (stiff leakage
#         beyond the estimator's candidates: estimator redesign);
#       kappa(128) >= 10 -> A (no linear metric of this kind captures them: linear adaptation closed for these
#         modes; next a collective / nonlinear move or the parked G1 analysis);
#       otherwise ambiguous -> G1.
# POST-RUN NOTE (2026-10-15): valid (Stein 1.01); refit R 7-20 (not R1); kappa(128) 26-45 -> the rule printed "A".
#   That reading is NOT established: the rule's alternative C (a few stiff directions) missed C', sample-PC noise
#   of the fixed directions in D ~ 2.4e4 with ~260 dof (Gaussian-consistent: a^2 ~ 0.3-0.5, bulk-curvature noise
#   gives Var g ~ 0.7). Resolved by the cross-fit cell g2app_crossfit_kappa_cell.py.
# Thresholds set after the G2a rerun (A3b-only slow-mode variance 23-31 against 47-58 with the C2c endpoint pairs),
# before this cell ran. Saves g2ap_agn_curvature.pkl.
import pickle, numpy as np, jax, jax.numpy as jnp
from tqdm.auto import tqdm
import spased.fitting.jax_pt as jpt

assert TAG == "agn"
for _v in ("TH", "grp", "tr_m", "ev_m", "na", "ka", "band", "C", "A_sum", "w", "lo_b", "hi_b"):
    assert _v in globals(), f"run the G2a cell first in this session ({_v} missing)"
KS, N_RAND2, BATCH2, RANK2, SEED2 = (0, 8, 32, 128), 32, 16, 128, 17
OUT2 = "g2ap_agn_curvature.pkl"
rng2 = np.random.default_rng(SEED2)

sg0, U0, s0 = (np.asarray(C["state"]["metric"][k], np.float32)[1] for k in ("sig", "U", "s"))
fwd0, inv0 = jpt._metric_maps(jnp.asarray(sg0), jnp.asarray(U0), jnp.asarray(s0))
aw2 = jnp.asarray(A_sum @ w, jnp.float32)
f_z2 = jax.jit(jax.vmap(lambda th: inv0(band["to_u"](th))))
f_lp2 = jax.jit(jax.vmap(jax.grad(lambda z: band["tempered"](fwd0(z), 1.0))))     # the HMC density in old z
f_ds2 = jax.jit(jax.vmap(jax.grad(lambda z: band["to_theta"](fwd0(z)) @ aw2)))


def run_batched(f, X, desc):
    out = []
    for i in tqdm(range(0, len(X), BATCH2), desc=desc):
        blk = X[i:i + BATCH2]
        k = len(blk)
        if k < BATCH2:
            blk = np.concatenate([blk, np.repeat(blk[-1:], BATCH2 - k, axis=0)])
        out.append(np.asarray(f(jnp.asarray(blk, jnp.float32)))[:k])
    return np.concatenate(out)


def centre2(X, g, how):
    if how == "pooled":
        return X - X.mean(0), len(X) - 1
    Xc = np.array(X, dtype=float)
    for c in np.unique(g):
        m = g == c
        Xc[m] -= Xc[m].mean(0)
    return Xc, len(X) - len(np.unique(g))


def fwd_T2(m_, v):
    x = m_["sig"] * v
    return x + m_["U"] @ (m_["s"] * (m_["U"].T @ x))


Z2 = run_batched(f_z2, TH, "theta -> z (old)").astype(np.float64)
G2 = run_batched(f_lp2, Z2, "grad log p, beta = 1").astype(np.float64)
DS2 = run_batched(f_ds2, Z2[tr_m], "ds/dz").astype(np.float64)
assert np.all(np.isfinite(G2)), "non-finite gradients"
D2z = Z2.shape[1]
is_a2 = np.arange(len(TH)) < na * ka
subsets = {"all": ev_m, "A3b-only": ev_m & is_a2}

# directions: as G2a (training states, old z)
Vw = np.linalg.svd(centre2(Z2[tr_m], grp[tr_m], "within")[0], full_matrices=False)[2]
Vp = np.linalg.svd(centre2(Z2[tr_m], grp[tr_m], "pooled")[0], full_matrices=False)[2]
gh2 = DS2.mean(0)
gh2 /= np.linalg.norm(gh2)
dirs = {"within-fit v1": Vw[0], "pooled-fit v3": Vp[2], "s (mean ds/dz)": gh2, "configuration axis": Vp[0]}
for j in range(1, 6):
    dirs[f"within-fit v{j + 1}"] = Vw[j]
Rr = rng2.standard_normal((N_RAND2, D2z))
Rr /= np.linalg.norm(Rr, axis=1, keepdims=True)
SLOW = ("within-fit v1", "pooled-fit v3")

# stiff gradient directions of the training states (chain-centred)
Wg = np.linalg.svd(centre2(G2[tr_m], grp[tr_m], "within")[0], full_matrices=False)[2]
kmax = min(max(KS), len(Wg))


def measures(v, m):
    Xc, dof = centre2(Z2[m], grp[m], "within")
    Gc, _ = centre2(G2[m], grp[m], "within")
    x, g = Xc @ v, Gc @ v
    vx, vg = float(x @ x / dof), float(g @ g / dof)
    return dict(var_x=vx, var_g=vg, kappa=vx * vg, stein=float(-(g @ x) / dof))


def cleaned(v, k):
    if k == 0:
        return v, 0.0
    P = Wg[:min(k, kmax)]
    pv = P @ v
    u = v - P.T @ pv
    return u / np.linalg.norm(u), float(pv @ pv)


res2 = {"settings": dict(KS=KS, RANK2=RANK2, N_RAND2=N_RAND2), "dirs": {}, "random": {}, "refit": {}}
for sn, msk in subsets.items():
    print(f"\n=== {sn}: {int(msk.sum())} evaluation states in {len(np.unique(grp[msk]))} chains (within-chain) ===")
    rnd = [measures(r, msk) for r in Rr]
    st = np.array([d["stein"] for d in rnd])
    kp = np.array([d["kappa"] for d in rnd])
    res2["random"][sn] = rnd
    print(f"   random controls: Stein -Cov median {np.median(st):.2f} (10-90% {np.percentile(st, 10):.2f}-"
          f"{np.percentile(st, 90):.2f}); Var x median {np.median([d['var_x'] for d in rnd]):.2f}; kappa median "
          f"{np.median(kp):.2f}")
    res2["dirs"][sn] = {}
    for dn, v in dirs.items():
        row = {}
        for k in KS:
            u, ov = cleaned(v, k)
            row[k] = dict(measures(u, msk), removed=ov)
        res2["dirs"][sn][dn] = row
        print(f"   {dn:22s} Var x {row[0]['var_x']:7.1f}  Var g {row[0]['var_g']:.3g}  kappa {row[0]['kappa']:8.1f}  "
              f"Stein {row[0]['stein']:.2f} | cleaned k=" + ", ".join(
                  f"{k}: Var x {row[k]['var_x']:.1f} kappa {row[k]['kappa']:.1f} (removed {row[k]['removed']:.3f})"
                  for k in KS[1:]))

# the estimator on the training stored states (spaced), implied variance along each direction vs held-out actual
tr_groups = np.unique(grp[tr_m])
sg_f, U_f, s_f, info_f = jpt._fit_metric_pooled([Z2[grp == c] for c in tr_groups],
                                                [G2[grp == c] for c in tr_groups], RANK2)
mf = dict(sig=np.asarray(sg_f, float), U=np.asarray(U_f, float), s=np.asarray(s_f, float))
lam_f = np.asarray(info_f["eigenvalues"], float)
print(f"\n=== estimator on the training stored states: {info_f['n_chains']} chains, {int(tr_m.sum())} states; rank "
      f"{info_f['rank_used']} (held-out counts {info_f.get('holdout_counts')}); eigenvalues "
      + (f"{lam_f.min():.3g}-{lam_f.max():.3g}" if lam_f.size else "none")
      + f"; diagonal {info_f['sig_min']:.3g}-{info_f['sig_max']:.3g} ===")
for dn, v in list(dirs.items()) + [("random (median)", None)]:
    if v is None:
        imp = np.median([float(np.sum(fwd_T2(mf, r) ** 2)) for r in Rr])
        act = {sn: np.median([d["var_x"] for d in res2["random"][sn]]) for sn in subsets}
    else:
        imp = float(np.sum(fwd_T2(mf, v) ** 2))
        act = {sn: res2["dirs"][sn][dn][0]["var_x"] for sn in subsets}
    res2["refit"][dn] = dict(implied=imp, actual=act, R={sn: a / imp for sn, a in act.items()})
    print(f"   {dn:22s} implied {imp:7.2f}  held-out actual " + ", ".join(
        f"{sn} {a:.1f} (R {a / imp:.2f})" for sn, a in act.items()))

# ---- reading (pre-stated) ----
st_med = float(np.median([d["stein"] for d in res2["random"]["all"]]))
valid = 0.7 <= st_med <= 1.3


def category(sn):
    k = KS[-1]
    c = []
    for dn in SLOW:
        r = res2["dirs"][sn][dn][k]
        if r["kappa"] <= 4 and r["var_x"] >= 10:
            c.append("C")
        elif r["kappa"] >= 10:
            c.append("A")
        else:
            c.append("ambiguous")
    return c[0] if c[0] == c[1] else "ambiguous"


r1 = all(R_ <= 4 for dn in SLOW for R_ in res2["refit"][dn]["R"].values())
cat = {sn: category(sn) for sn in subsets}
if not valid:
    verdict = "INVALID: Stein control failed -> fix the measurement first"
elif r1:
    verdict = "R1: the estimator works on spaced states -> G2a variant with spaced collection (settings)"
elif cat["all"] == cat["A3b-only"] and cat["all"] != "ambiguous":
    verdict = {"C": "C: stiff-direction leakage -> estimator redesign",
               "A": "A: non-quadratic -> linear metric adaptation closed for these modes"}[cat["all"]]
else:
    verdict = f"ambiguous (all {cat['all']}, A3b-only {cat['A3b-only']}) -> parked G1 analysis"
print(f"\n=== reading (pre-stated) ===\n   Stein control median {st_med:.2f} -> valid {valid}; refit R <= 4 "
      f"along v1 and v3 (both subsets): {r1}; kappa category after k = {KS[-1]}: {cat}\n   -> {verdict}")
res2.update(verdict=verdict, stein_median=st_med, category=cat, refit_info={k: v for k, v in info_f.items()
                                                                             if k != "holdout"})
with open(OUT2, "wb") as f:
    pickle.dump(res2, f)
print(f"saved {OUT2}")
