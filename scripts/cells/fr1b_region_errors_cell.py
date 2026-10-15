# === FR1b (AGN host; CPU minutes, no GPU, no sampling): why the FR1 regions did not freeze, and a corrected freeze ===
# Run AFTER FR1 in the same kernel (uses its globals: S, V, lab_all, names_c, slots, n_lane, betas_p, tica_coords, msm,
# lda_fit, lda_pred, LAG_MSM, BURN_SW, N_MICRO, SEED19, SHRINK, slot_of_beta).
# FR1 (2026-10-15): NONE. Root (H vs {L, M}): F_A held-out accuracy [1.0, 0.98] (meets the threshold), but its pre-stated
# agreement check at beta 0.0612 was UNDEFINED (H has no kinetic set there; its frames are "out") - a defect of the
# rule, not a result. Node (L vs M): held-out [0.994, 0.907], agreement 0.923; the energy terms (F_B) added nothing.
# A frozen region need not equal the kinetic set (any fixed partition gives a valid ratio); what matters is that its
# boundary lies where little probability sits, or the restricted target holds a slice of the other basin (HW1's spill).
# So this cell separates the causes:
#   frames: EVERY sweep after burn-in (S and V are stored per sweep: ~10x FR1's kept-state frames), F_A only;
#   PCCA fuzzy memberships per microstate (same MSM, code and seeds as MS2 / FR1): "core" frames = membership >= 0.8
#     and >= LAG_MSM sweeps from a change of kinetic set in that lane; the rest are boundary frames;
#   classifiers, held-out by lane (FR1's two folds): shrinkage LDA, shrinkage QDA, k-NN (k = 15, standardized);
#   per task and classifier: accuracy on all and on core frames; the share of errors in boundary frames; errors by lane;
#     agreement at the check rung (all, core); the label switch rate along lanes (held-out predictions) over the kinetic
#     switch rate (a boundary through a basin flickers);
#   check rungs: root at beta 0.0254 (H is its own set there; revised after FR1, stated before this cell ran) plus the
#     share of beta 0.0612's "out" frames classified H; node at 0.0612 (as FR1).
# Reading (pre-stated): per task, the first of LDA, QDA, k-NN with core held-out accuracy >= 0.98 in both folds, core
# agreement at the check rung >= 0.95 and switch ratio <= 2 is FROZEN (fitted on all frames of the training rung). If
# none: NOT FREEZABLE, read as "discovery coverage" when >= 50% of core errors come from <= 2 lanes (more lanes needed:
# a GPU run, ask first), else "features insufficient". Core passes but all-frame accuracy does not: boundary placement
# only (harmless for frozen-region weights if gate 2 holds). Saves fr1b_agn_regions.pkl.
import pickle, numpy as np
from scipy.cluster.vq import kmeans2

for _g in ("S", "V", "lab_all", "names_c", "slots", "n_lane", "betas_p", "tica_coords", "msm", "lda_fit", "lda_pred",
           "slot_of_beta"):
    assert _g in globals(), f"run FR1 first in this kernel ({_g} missing)"
CONF_MIN, K_NN, ACC_MIN, AGREE_MIN, SWITCH_MAX = 0.8, 15, 0.98, 0.95, 2.0
B_TRAIN, B_ROOT_CHECK, B_NODE_CHECK = 0.0389, 0.0254, 0.0612
OUT21 = "fr1b_agn_regions.pkl"


def kinetic_full(slot):
    """As FR1's kinetic_sets, plus the PCCA fuzzy membership of each frame's microstate."""
    r_i = slots.index(slot)
    cols = np.arange(r_i * n_lane, (r_i + 1) * n_lane)
    lab = lab_all[BURN_SW:, cols]
    trajs = [np.concatenate([S[BURN_SW:, c], V[BURN_SW:, c, None]], axis=1) for c in cols]
    allx = np.concatenate(trajs)
    keepf = allx.std(0) > 1e-8 * (np.abs(allx).mean(0) + 1e-30)
    trajs = [(x[:, keepf] - allx[:, keepf].mean(0)) / allx[:, keepf].std(0) for x in trajs]
    Y = tica_coords(trajs, LAG_MSM)
    cent, _ = kmeans2(np.concatenate(Y), N_MICRO, iter=50, minit="++", seed=SEED19)
    dtr = [np.argmin(((y[:, None, :] - cent[None]) ** 2).sum(-1), axis=1) for y in Y]
    ts, big, R_ = msm(dtr, LAG_MSM, N_MICRO)
    ratios_ = ts[:-1] / np.maximum(ts[1:], 1e-12)
    m_sets = int(np.argmax(ratios_)) + 2
    Y_ = R_[:, :m_sets]
    idx = [int(np.argmax(np.linalg.norm(Y_, axis=1)))]
    for _ in range(1, m_sets):
        Q, _ = np.linalg.qr(Y_[idx].T)
        idx.append(int(np.argmax(np.linalg.norm(Y_ - (Y_ @ Q) @ Q.T, axis=1))))
    chi = np.clip(Y_ @ np.linalg.inv(Y_[idx]), 0, None)
    chi /= np.maximum(chi.sum(1, keepdims=True), 1e-30)
    set_of, conf_of = np.full(N_MICRO, -1), np.full(N_MICRO, np.nan)
    set_of[big], conf_of[big] = chi.argmax(1), chi.max(1)
    sets_lane = np.stack([set_of[d] for d in dtr], 1)
    conf_lane = np.stack([conf_of[d] for d in dtr], 1)
    name = {}
    for q in range(m_sets):
        mm = sets_lane == q
        name[q] = names_c[int(np.bincount(lab[mm], minlength=len(names_c)).argmax())] if mm.any() else f"S{q}"
    named = np.where(sets_lane >= 0, np.vectorize(lambda q: name.get(q, "out"))(np.maximum(sets_lane, 0)), "out")
    near = np.zeros(named.shape, bool)                      # within LAG_MSM sweeps of a change of set in that lane
    for li in range(named.shape[1]):
        cp = np.flatnonzero(named[1:, li] != named[:-1, li]) + 1
        for t in cp:
            near[max(0, t - LAG_MSM):t + LAG_MSM, li] = True
    X = np.concatenate([S[BURN_SW:, cols], V[BURN_SW:, cols, None]], axis=2)    # (n_after, lanes, F_A)
    return dict(X=X, named=named, core=(conf_lane >= CONF_MIN) & ~near, lane=np.broadcast_to(np.arange(len(cols)),
                named.shape))


K = {b: kinetic_full(slot_of_beta[b]) for b in (B_TRAIN, B_ROOT_CHECK, B_NODE_CHECK)}
for b, d in K.items():
    q, n_ = np.unique(d["named"], return_counts=True)
    print(f"   beta {b}: {d['named'].size} frames; " + ", ".join(f"{a} {c}" for a, c in zip(q, n_))
          + f"; core {d['core'].mean():.2f}")


def qda_fit(X, y):
    mu_, sd_ = X.mean(0), X.std(0) + 1e-12
    Z = (X - mu_) / sd_
    cl = []
    for k in (0, 1):
        Zk = Z[y == k]
        Ck = np.cov(Zk.T) + SHRINK * np.eye(Z.shape[1])
        cl.append((Zk.mean(0), np.linalg.inv(Ck), np.linalg.slogdet(Ck)[1], np.log(len(Zk) / len(Z))))
    return dict(mu=mu_, sd=sd_, cl=cl)


def qda_pred(m, X):
    Z = (X - m["mu"]) / m["sd"]
    s = [lp_ - 0.5 * ld - 0.5 * np.einsum("ij,jk,ik->i", Z - c, P, Z - c) for c, P, ld, lp_ in m["cl"]]
    return (s[1] > s[0]).astype(int)


def knn_fit(X, y):
    mu_, sd_ = X.mean(0), X.std(0) + 1e-12
    return dict(mu=mu_, sd=sd_, Z=(X - mu_) / sd_, y=y)


def knn_pred(m, X, chunk=2000):
    Z = (X - m["mu"]) / m["sd"]
    out = []
    n2 = np.sum(m["Z"] ** 2, 1)
    for i in range(0, len(Z), chunk):
        z = Z[i:i + chunk]
        d2 = np.sum(z ** 2, 1)[:, None] + n2[None] - 2 * z @ m["Z"].T
        nn = np.argpartition(d2, K_NN, axis=1)[:, :K_NN]
        out.append((m["y"][nn].mean(1) > 0.5).astype(int))
    return np.concatenate(out)


CLF = {"LDA": (lda_fit, lda_pred), "QDA": (qda_fit, qda_pred), "kNN": (knn_fit, knn_pred)}
tasks = {"root: H vs {L, M}": (["L", "M", "H"], "H", B_ROOT_CHECK),
         "node {L, M}: L vs M": (["L", "M"], "M", B_NODE_CHECK)}


def flat(d, members, pos):
    use = np.isin(d["named"], members)
    return (d["X"][use], (d["named"][use] == pos).astype(int), d["core"][use], d["lane"][use], use)


def switches(pred_grid, use_grid):
    """label switches per lane-sweep over the in-task frames, consecutive in-task frames only."""
    n = 0
    m = 0
    for li in range(pred_grid.shape[1]):
        p, u = pred_grid[:, li], use_grid[:, li]
        ok = u[1:] & u[:-1]
        n += int(np.sum((p[1:] != p[:-1]) & ok))
        m += int(ok.sum())
    return n / max(m, 1)


res21 = {"tasks": {}}
for tname, (members, pos, b_chk) in tasks.items():
    print(f"\n=== {tname} (class 1 = {pos}; check rung {b_chk}) ===")
    d = K[B_TRAIN]
    X, y, core, lane, use = flat(d, members, pos)
    res21["tasks"][tname] = {}
    for cname, (fit, pred) in CLF.items():
        acc, acc_c, bshare, err_lane = [], [], [], np.zeros(n_lane)
        p_grid = np.zeros(d["named"].shape, int)
        for fold in (0, 1):
            tr, te = (lane % 2) != fold, (lane % 2) == fold
            m = fit(X[tr], y[tr])
            p = pred(m, X[te])
            e = p != y[te]
            acc.append(float(1 - e.mean()))
            acc_c.append(float(1 - e[core[te]].mean()) if core[te].any() else np.nan)
            bshare.append(float(np.mean(~core[te][e])) if e.any() else 0.0)
            np.add.at(err_lane, lane[te][e], 1)
            gi = np.flatnonzero(use.ravel())[te]
            p_grid.ravel()[gi] = p
        y_grid = (d["named"] == pos).astype(int)
        sw_ratio = switches(p_grid, use) / max(switches(y_grid, use), 1e-12)
        top2 = np.sort(err_lane)[::-1][:2].sum() / max(err_lane.sum(), 1)
        m_all = fit(X, y)
        d2 = K[b_chk]
        X2, y2, core2, _, _ = flat(d2, members, pos)
        if len(set(y2)) > 1:
            p2 = pred(m_all, X2)
            ag, ag_c = float(np.mean(p2 == y2)), float(np.mean(p2[core2] == y2[core2])) if core2.any() else np.nan
        else:
            ag = ag_c = np.nan
        extra = ""
        if tname.startswith("root"):
            d3 = K[B_NODE_CHECK]
            o = d3["named"] == "out"
            if o.any():
                extra = f"; beta {B_NODE_CHECK} 'out' frames classified H: {np.mean(pred(m_all, d3['X'][o])):.2f}"
        ok = (min(acc_c) >= ACC_MIN and np.isfinite(ag_c) and ag_c >= AGREE_MIN and sw_ratio <= SWITCH_MAX)
        res21["tasks"][tname][cname] = dict(acc=acc, acc_core=acc_c, boundary_share_of_errors=bshare,
                                            err_by_lane=err_lane, top2_lane_share=float(top2), agree=ag,
                                            agree_core=ag_c, switch_ratio=float(sw_ratio), model=m_all, ok=bool(ok))
        print(f"   {cname}: held-out acc {np.round(acc, 3).tolist()}, core {np.round(acc_c, 3).tolist()}; errors in "
              f"boundary frames {np.round(bshare, 2).tolist()}; top-2 lanes hold {top2:.2f} of errors (lanes "
              f"{np.argsort(err_lane)[::-1][:2].tolist()}); agreement at {b_chk} {ag:.3f}, core {ag_c:.3f}; switch "
              f"ratio {sw_ratio:.2f}{extra} -> {'OK' if ok else 'no'}")

print("\n=== reading (pre-stated) ===")
for tname, r in res21["tasks"].items():
    chosen = next((c for c in CLF if r[c]["ok"]), None)
    r["chosen"] = chosen
    if chosen:
        rc = r[chosen]
        note = " (boundary placement only)" if min(rc["acc"]) < ACC_MIN else ""
        print(f"   {tname}: FROZEN with {chosen}{note}")
    else:
        best = max(CLF, key=lambda c: min(r[c]["acc_core"]))
        why = ("discovery coverage (errors concentrated in <= 2 lanes: more lanes needed, GPU - ask first)"
               if r[best]["top2_lane_share"] >= 0.5 else "features insufficient")
        print(f"   {tname}: NOT FREEZABLE; best {best} (core {np.round(r[best]['acc_core'], 3).tolist()}); {why}")
res21.update(features="F_A: summaries (summary_matrix order) + V", core_rule=f"PCCA membership >= {CONF_MIN} and >= "
             f"LAG_MSM sweeps from a set change", k_nn=K_NN)
with open(OUT21, "wb") as f:
    pickle.dump(res21, f)
print(f"saved {OUT21}")
