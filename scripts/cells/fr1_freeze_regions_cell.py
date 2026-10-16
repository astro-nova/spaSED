# === FR1 (AGN host; CPU minutes + ~1-2 min GPU for energy terms; no sampling): freeze the regions of the first nodes ===
# Milestone step 3 (todo/hierarchical_weights_design.md). From MS2's discovery data (checkpoint ms2_agn_screen_ck.pkl):
# the provisional tree is root -> H | {L, M} (split between beta 0.015 and 0.025) -> L | M (split between 0.025 and
# 0.039). This cell trains the FROZEN membership functions the weights will use, on the KINETIC sets (not beta = 1
# labels: A3b's H chain joins M and lane 36 ends in L when heated):
#   classifier 1 (root): H vs {L, M};   classifier 2 (node {L, M}): L vs M.
# Training labels: MS2's PCCA sets at beta 0.0389 (three metastable sets, gap 12), recomputed with MS2's code and seeds,
# named by their majority summary label; frames outside the largest connected set are excluded. Frames after MS2's
# 150-sweep burn-in, at the kept-state sweeps (every 10).
# Features: F_A = the summaries + V (linear in theta / computed by the kernel anyway: cheap inside the driver's lane
# density); F_B = F_A + the energy decomposition (GMRF per field, 1-D priors, radial AGN prior, log-Jacobian, chi2 per
# band; evaluated on the kept states). Shrinkage linear discriminant on standardized features.
# Validation: held-out by lane (two folds: alternate lanes), then the classifier applied unchanged at beta 0.0612 against
# that rung's own PCCA sets (L, M; H disconnected) and at 0.0254 (where L and M are one set: reported only).
# Reading (pre-stated): freeze F_A if, for both classifiers, held-out accuracy >= 0.98 at 0.0389 and agreement >= 0.95
# with the 0.0612 sets; else F_B if it passes; else report (the node is not yet freezable with these data). The frozen
# function still needs the driver's region restriction (lane density -inf outside) before step 4.
# Needs the notebook setup; pt_pilot_agn.pkl, c2c_agn_relax.pkl, u4_agn_plan.pkl, ms2_agn_screen.pkl,
# ms2_agn_screen_ck.pkl. Saves fr1_agn_regions.pkl.
import pickle, numpy as np, jax, jax.numpy as jnp
from scipy.cluster.vq import kmeans2
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from tqdm.auto import tqdm
import spased.dev.jax_pt_dev as jpt
from spased.fitting.prior_draws import _as_prior_set
from spased.fitting.diagnostics import summary_matrix
from spased.likelihood.image_noise import image_noise

assert TAG == "agn"
BURN_SW, LAG_MSM, N_MICRO, SEED19, KEEP = 150, 10, 60, 71, 10        # as MS2
BETA_TRAIN, BETA_CHECK, BETA_MERGED = 0.0389, 0.0612, 0.0254
ACC_MIN, AGREE_MIN, SHRINK = 0.98, 0.95, 0.1
OUT20 = "fr1_agn_regions.pkl"

with open(f"pt_pilot_{TAG}.pkl", "rb") as f:
    pt = pickle.load(f)
with open("c2c_agn_relax.pkl", "rb") as f:
    C = pickle.load(f)
with open("u4_agn_plan.pkl", "rb") as f:
    P4 = pickle.load(f)
with open("ms2_agn_screen.pkl", "rb") as f:
    M2 = pickle.load(f)
with open("ms2_agn_screen_ck.pkl", "rb") as f:
    R2 = pickle.load(f)
assert getattr(model, "emulator", None) is not None, "set model.emulator (the pilot's emulator) first"
model.set_parameters(pt["theta_ref"])
lay = model.layout
Wcv, cen, route = np.stack([P4["w1"], P4["w2"]], axis=1), np.asarray(P4["clusters"]), list(P4["route"])
CN = {c: "LMHPQRS"[i] for i, c in enumerate(route)}
names_c = [CN.get(c, str(c)) for c in range(len(cen))]
label_of = lambda S: np.argmin((((S @ Wcv)[..., None, :] - cen) ** 2).sum(-1), axis=-1)
slots, start_lab = list(M2["slots"]), list(M2["start_lab"])
n_lane = len(start_lab)
betas_p = np.asarray(pt["betas"], float)
S = np.asarray(R2["summaries"], float)[:, 1:]
V = np.asarray(R2["V"], float)[:, 1:]
LS = np.asarray(R2["ladder_samples"], np.float32)[:, 1:]                # (n_keep, slots x lanes, ndim)
LSW = np.asarray(R2["ladder_sweeps"], int)
lab_all = label_of(S)
print(f"MS2 checkpoint: {len(V)} sweeps, {len(LSW)} kept-state sweeps; rungs {[round(float(betas_p[s]), 4) for s in slots]}")


# ---- MS2's MSM + PCCA per rung (same code and seeds) ----
def tica_coords(trajs, lag, k=6):
    X0 = np.concatenate([x[:-lag] for x in trajs])
    X1_ = np.concatenate([x[lag:] for x in trajs])
    mu_ = 0.5 * (X0.mean(0) + X1_.mean(0))
    X0, X1_ = X0 - mu_, X1_ - mu_
    C0 = 0.5 * (X0.T @ X0 + X1_.T @ X1_) / len(X0)
    Ct = 0.5 * (X0.T @ X1_ + X1_.T @ X0) / len(X0)
    w, U = np.linalg.eigh(C0)
    keep = w > 1e-10 * w.max()
    Wh = U[:, keep] / np.sqrt(w[keep])
    lam, R = np.linalg.eigh(Wh.T @ Ct @ Wh)
    o = np.argsort(-lam)[:k]
    return [(x - mu_) @ (Wh @ R[:, o] * lam[o]) for x in trajs]


def msm(dtr, lag, nmic, k=6):
    Cm = np.zeros((nmic, nmic))
    for d in dtr:
        np.add.at(Cm, (d[:-lag], d[lag:]), 1.0)
    nc_, lab_ = connected_components(csr_matrix(Cm > 0), directed=True, connection="strong")
    sets = sorted([np.flatnonzero(lab_ == q) for q in range(nc_)], key=len, reverse=True)
    big = sets[0]
    Cb = Cm[np.ix_(big, big)]
    Cs, ci = Cb + Cb.T, Cb.sum(1)
    X = Cs / Cs.sum()
    for _ in range(20000):
        xi = X.sum(1)
        Xn = Cs / (ci[:, None] / xi[:, None] + ci[None, :] / xi[None, :])
        Xn /= Xn.sum()
        if np.max(np.abs(Xn - X)) < 1e-11:
            X = Xn
            break
        X = Xn
    pi = X.sum(1)
    T = X / pi[:, None]
    d_ = np.sqrt(pi)
    Sm = d_[:, None] * T / d_[None, :]
    w_, U_ = np.linalg.eigh(0.5 * (Sm + Sm.T))
    o_ = np.argsort(-w_)
    wv, R = w_[o_], U_[:, o_] / d_[:, None]
    R = R / R[:, :1]
    ts = -lag / np.log(np.clip(np.abs(wv[1:k + 1]), 1e-12, 1 - 1e-12))
    return ts, big, R


def pcca_isa(R, m):
    Y_ = R[:, :m]
    idx = [int(np.argmax(np.linalg.norm(Y_, axis=1)))]
    for _ in range(1, m):
        Q, _ = np.linalg.qr(Y_[idx].T)
        idx.append(int(np.argmax(np.linalg.norm(Y_ - (Y_ @ Q) @ Q.T, axis=1))))
    return np.clip(Y_ @ np.linalg.inv(Y_[idx]), 0, None).argmax(1)


def kinetic_sets(slot):
    """Per lane (after burn-in): the PCCA set name per sweep ('out' outside the largest set), as MS2."""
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
    set_of = np.full(N_MICRO, -1)
    set_of[big] = pcca_isa(R_, m_sets)
    sets_lane = np.stack([set_of[d] for d in dtr], 1)                   # (n_after, lanes)
    name = {}
    for q in range(m_sets):
        mm = sets_lane == q
        name[q] = names_c[int(np.bincount(lab[mm], minlength=len(cen)).argmax())] if mm.any() else f"S{q}"
    named = np.where(sets_lane >= 0, np.vectorize(lambda q: name.get(q, "out"))(np.maximum(sets_lane, 0)), "out")
    return named, cols


# ---- frames at the kept-state sweeps, with features ----
pc = pt["preconditioners"][int(np.asarray(C["band_of_slot"])[1])]
pset = _as_prior_set(spatial_priors)
lp, con, uncon = model.build_log_posterior_fn(
    obs_list, sm, spatial_priors=pset, mass_chol=pc.get("mass_chol"),
    shared_coupling=pc.get("shared_coupling"), coarse_correction=pc.get("coarse_correction"),
    amplitude_map=pc.get("amplitude_map"), u_ref="init")
lnp_1d = jax.jit(lay.build_log_prior())
priors = list(pset.priors) if pset is not None else []
obs_swd = [jnp.asarray((np.sqrt(np.asarray(image_noise(o, lay).weight_image(o), float))
                        * np.asarray(image_noise(o, lay).flux_image(o), float)).reshape(-1), jnp.float32) for o in obs_list]
wp_th = jax.jit(lambda th: [x.reshape(-1) for x in lp.weighted_predictions(uncon(th))])
parts_th = jax.jit(lambda th: lp.log_prior_and_likelihood(uncon(th)))


def energy(th):
    th_j = jnp.asarray(th, jnp.float32)
    a, _ = parts_th(th_j)
    params = lay.unpack(th_j)
    f = [float(lnp_1d(th_j)), float(a) - float(lp.physical.log_prior(th_j))]
    for P in priors:
        smooth = getattr(P, "smoothing", None)
        if "GMRF" in type(P).__name__ and smooth:
            names = [nm for nm in lay.spatial_names if smooth.get(nm, 0.0) != 0.0 and lay.is_free(nm)]
            for nm in names:
                only = {k: (val if k == nm or k not in names else jnp.zeros_like(val)) for k, val in params.items()}
                f.append(float(P.log_prior(only, lay)))
        else:
            f.append(float(P.log_prior(params, lay)))
    f += [float(jnp.sum((x - d) ** 2)) for x, d in zip(wp_th(th_j), obs_swd)]
    return f


def frames(slot):
    named, cols = kinetic_sets(slot)
    rows = []
    for ki, sw in enumerate(LSW):
        if sw < BURN_SW or sw >= len(V):
            continue
        for li, c in enumerate(cols):
            rows.append((sw, li, c, ki, named[sw - BURN_SW, li]))
    X_A = np.array([np.concatenate([S[sw, c], [V[sw, c]]]) for sw, li, c, ki, _ in rows])
    X_E = np.array([energy(LS[ki, c]) for sw, li, c, ki, _ in tqdm(rows, desc=f"energy terms, beta {betas_p[slot]:.4f}")])
    lab_k = np.array([r[4] for r in rows])
    lane = np.array([r[1] for r in rows])
    return X_A, np.concatenate([X_A, X_E], 1), lab_k, lane


slot_of_beta = {b: slots[int(np.argmin([abs(betas_p[s] - b) for s in slots]))] for b in (BETA_TRAIN, BETA_CHECK, BETA_MERGED)}
data = {b: frames(slot_of_beta[b]) for b in (BETA_TRAIN, BETA_CHECK, BETA_MERGED)}
for b, (XA, XB, lk, ln_) in data.items():
    print(f"   beta {b}: {len(lk)} kept frames; kinetic sets " + ", ".join(f"{q} {int(np.sum(lk == q))}" for q in sorted(set(lk))))


# ---- classifiers ----
def lda_fit(X, y):
    mu_, sd_ = X.mean(0), X.std(0) + 1e-12
    Z = (X - mu_) / sd_
    m0, m1 = Z[y == 0].mean(0), Z[y == 1].mean(0)
    Sw = np.cov(Z[y == 0].T) + np.cov(Z[y == 1].T) + SHRINK * np.eye(Z.shape[1])
    w = np.linalg.solve(Sw, m1 - m0)
    return dict(mu=mu_, sd=sd_, w=w, thr=float(0.5 * (m0 + m1) @ w))


lda_pred = lambda m, X: (((X - m["mu"]) / m["sd"]) @ m["w"] > m["thr"]).astype(int)
tasks = {"root: H vs {L, M}": (lambda q: np.isin(q, ["L", "M", "H"]), lambda q: (q == "H").astype(int)),
         "node {L, M}: L vs M": (lambda q: np.isin(q, ["L", "M"]), lambda q: (q == "M").astype(int))}
res20 = {"tasks": {}}
for tname, (use_f, y_f) in tasks.items():
    res20["tasks"][tname] = {}
    print(f"\n=== {tname} ===")
    for fname, fi in (("F_A summaries + V", 0), ("F_B + energy terms", 1)):
        XA, XB, lk, ln_ = data[BETA_TRAIN]
        X = (XA, XB)[fi]
        use = use_f(lk)
        y, lane = y_f(lk[use]), ln_[use]
        if len(set(y)) < 2:
            print(f"   {fname}: only one class at beta {BETA_TRAIN}; skipped")
            continue
        acc = []
        for fold in (0, 1):
            tr, te = (lane % 2) != fold, (lane % 2) == fold
            if len(set(y[tr])) < 2 or te.sum() == 0:
                continue
            m = lda_fit(X[use][tr], y[tr])
            acc.append(float(np.mean(lda_pred(m, X[use][te]) == y[te])))
        m_all = lda_fit(X[use], y)
        XA2, XB2, lk2, _ = data[BETA_CHECK]
        X2 = (XA2, XB2)[fi]
        use2 = use_f(lk2)
        agree = float(np.mean(lda_pred(m_all, X2[use2]) == y_f(lk2[use2]))) if use2.any() and len(set(y_f(lk2[use2]))) > 1 \
            else np.nan
        XA3, XB3, lk3, _ = data[BETA_MERGED]
        pm = lda_pred(m_all, (XA3, XB3)[fi])
        res20["tasks"][tname][fname] = dict(acc=acc, agree=agree, model=m_all, merged_share=float(pm.mean()),
                                            n_train=int(use.sum()))
        print(f"   {fname}: held-out accuracy (by lane) {np.round(acc, 3).tolist()}; agreement with the beta "
              f"{BETA_CHECK} sets {agree:.3f}; share classified as class 1 at beta {BETA_MERGED} (merged rung) "
              f"{pm.mean():.2f}")

# ---- reading (pre-stated) ----
def passes(fname):
    ok = []
    for tname in tasks:
        r = res20["tasks"][tname].get(fname)
        ok.append(r is not None and r["acc"] and min(r["acc"]) >= ACC_MIN and np.isfinite(r["agree"]) and r["agree"] >= AGREE_MIN)
    return all(ok)


chosen = "F_A summaries + V" if passes("F_A summaries + V") else ("F_B + energy terms" if passes("F_B + energy terms") else None)
print(f"\n=== reading (pre-stated) ===\n   frozen feature set: {chosen if chosen else 'NONE (not yet freezable with these data)'}")
res20.update(chosen=chosen, features_A="summaries (summary_matrix order) + V", features_B="F_A + 1-D priors, log-Jacobian, "
             "spatial priors (GMRF per field, radial AGN), chi2 per band", A_sum_names=list(summary_matrix(model)[1]))
with open(OUT20, "wb") as f:
    pickle.dump(res20, f)
print(f"saved {OUT20}")
