# === DE1 (AGN host, beta = 1; offline, ~1-2 min GPU for density values): population DE jumps in the collective block ===
# Plan (user decision 2026-10-15): the L/H branches and L/M/M'/H configurations are a BENCHMARK; methods must be general
# and may not use inputs computed from these branches. Population differential-evolution jumps qualify: the jump vector
# comes from whatever other chains currently hold.
# Move under test: b' = b_i + gamma (b_j - b_k), residual fixed (no residual map: epsilon = r), j and k two different
# chains of the OTHER half of the population (half-population split). In bare u: u' = u_i + H (b_j - b_k) gamma, i.e.
# z' = z_i + gamma B_z^T (b_j - b_k) with B_z the block directions mapped into the metric's z (as CB1). Translation in b at
# fixed r: unit Jacobian; the proposal is symmetric given the other half's states, so log alpha = ln pi(z') - ln pi(z_i).
# Offline screen on the stored states (A3b late states, C2c lane starts and ends), labels used ONLY to stratify the
# report (evaluation): configurations L = {A3b L, C2c L}, M = {A3b M, C2c M'}, H = {A3b H, C2c H}.
#   classes: "random" (j, k uniform over the other half: the move as it would run); and per ordered pair A -> B:
#   i in A, j in B, k in A (a difference vector that points from A towards B).
#   reported per class and gamma: log alpha quantiles, mean min(1, alpha), and the size of the jump |gamma (b_j - b_k)|.
# Reading (pre-stated): a cross-configuration class (A != B) with median log alpha > -5 -> promising (candidate for an
# online benchmark run); all cross-configuration classes below -50 -> this form (fixed residuals) is closed; otherwise
# intermediate (mean acceptance reported: occasional jumps may still matter). Accepted jumps still have to show branch
# traversal online (branch labels by the fixed-b basin, crossing counts, start dependence); not judged here.
# Needs model (with the pilot's emulator), obs_list, sm, spatial_priors; pt_pilot_agn.pkl, c2c_agn_relax.pkl,
# g0_agn_diag.pkl, u4_agn_plan.pkl, a3b_agn.pkl, g2ap_agn_zg.npz. Saves de1_agn_screen.pkl.
import pickle, numpy as np, jax, jax.numpy as jnp
from tqdm.auto import tqdm
import spased.fitting.jax_pt as jpt
from spased.fitting.prior_draws import _as_prior_set
from spased.fitting.jax_sampling import radial_pattern_fields

assert TAG == "agn"
GAMMAS, N_PROP, BATCH9, SEED9 = (1.0, 0.5), 400, 16, 37
OUT9 = "de1_agn_screen.pkl"
rng9 = np.random.default_rng(SEED9)

with open(f"pt_pilot_{TAG}.pkl", "rb") as f:
    pt = pickle.load(f)
with open("c2c_agn_relax.pkl", "rb") as f:
    C = pickle.load(f)
with open("g0_agn_diag.pkl", "rb") as f:
    G0 = pickle.load(f)
zg = np.load("g2ap_agn_zg.npz")
Z, grp, is_a = zg["Z"].astype(np.float64), zg["grp"], zg["is_a"].astype(bool)
D9 = Z.shape[1]
assert getattr(model, "emulator", None) is not None, "set model.emulator (the pilot's emulator) first"
model.set_parameters(pt["theta_ref"])
lay, tix = model.layout, model.theta_index

# ---- labels (evaluation only), as CB1 ----
with open("u4_agn_plan.pkl", "rb") as f:
    P4 = pickle.load(f)
Wcv, cen, route = np.stack([P4["w1"], P4["w2"]], axis=1), np.asarray(P4["clusters"]), list(P4["route"])
CN = {c: "LMHPQRS"[i] for i, c in enumerate(route)}
with open("a3b_agn.pkl", "rb") as f:
    Sa = np.asarray(pickle.load(f)["out"]["cold_real"]["S"], float)
la = np.argmin((((Sa[len(Sa) // 2:] @ Wcv)[..., None, :] - cen) ** 2).sum(-1), axis=-1)
maj = np.array([np.bincount(la[:, j], minlength=len(cen)).argmax() for j in range(la.shape[1])])
na = len(maj)
ka = int(is_a.sum()) // na
nc = len(np.asarray(C["state"]["theta"])) - 1
pops = dict(G0["pops"])
lane = np.full(nc, "?", dtype=object)
for p in ("L", "H", "M'"):
    if p in pops:
        lane[np.asarray(pops[p])] = p
lab = np.concatenate([np.repeat([CN.get(c, c) for c in maj], ka), lane, lane])
assert len(lab) == len(Z), "stored-state ordering differs from G2a"
conf = np.array([{"M'": "M"}.get(x, x) for x in lab])

# ---- band, metric, block directions in z, b of every state ----
pc = pt["preconditioners"][int(np.asarray(C["band_of_slot"])[1])]
lp, con, uncon = model.build_log_posterior_fn(
    obs_list, sm, spatial_priors=_as_prior_set(spatial_priors), mass_chol=pc.get("mass_chol"),
    shared_coupling=pc.get("shared_coupling"), coarse_correction=pc.get("coarse_correction"),
    amplitude_map=pc.get("amplitude_map"), u_ref="init")
sg0, U0, s0 = (np.asarray(C["state"]["metric"][k], np.float32)[1] for k in ("sig", "U", "s"))
fwd0, inv0 = jpt._metric_maps(jnp.asarray(sg0), jnp.asarray(U0), jnp.asarray(s0))
u_ref = jnp.asarray(np.asarray(lp.u_ref), jnp.float32)
hats = [h for tag, h in radial_pattern_fields(model) if tag != "const"]
cols = []
for name in lay.shared_names:
    if name in tix:
        for j in range(tix[name].start, tix[name].stop):
            d = np.zeros(D9)
            d[j] = 1.0
            cols.append(d)
for name in lay.spatial_names:
    if name in tix:
        shape = lay.field_shape(name)
        n_comp = shape[2] if len(shape) == 3 else 1
        for c in range(n_comp):
            for h in hats:
                field = np.zeros(tuple(shape[:2]) + (n_comp,))
                field[..., c] = h
                d = np.zeros(D9)
                d[tix[name]] = field.reshape(-1)
                cols.append(d)
H = np.asarray(cols).T
A = np.linalg.solve(H.T @ H, H.T)
lin = jax.jit(lambda d: inv0(jax.jvp(uncon.u_to_z, (u_ref,), (d,))[1]))
Bz = np.stack([np.asarray(lin(jnp.asarray(H[:, k], jnp.float32)), float) for k in range(H.shape[1])])   # (n_b, D)
z_to_ub = jax.jit(jax.vmap(lambda z: uncon.z_to_u(fwd0(z))))
lnp_v = jax.jit(jax.vmap(lambda z: sum(lp.log_prior_and_likelihood(fwd0(z)))))


def batched(f, X):
    out = []
    for i in range(0, len(X), BATCH9):
        blk = X[i:i + BATCH9]
        k = len(blk)
        if k < BATCH9:
            blk = np.concatenate([blk, np.repeat(blk[-1:], BATCH9 - k, axis=0)])
        out.append(np.asarray(f(jnp.asarray(blk, jnp.float32)), float)[:k])
    return np.concatenate(out)


Bst = batched(z_to_ub, Z) @ A.T                                         # (n_states, n_b)
lnp0 = batched(lnp_v, Z)
# check: moving along B_z changes b by exactly the step and leaves the residual unchanged
chk = batched(z_to_ub, Z[:2] + Bz[:1]) @ A.T - Bst[:2]
print(f"block {H.shape[1]} dims; check db along the first direction {np.round(chk[:, :3], 4).tolist()} (expect [1, 0, 0])")

# ---- proposals ----
chains = np.unique(grp)
half = np.isin(grp, chains[1::2])                                       # the two halves by chain
classes = {"random": None}
for a_ in ("L", "M", "H"):
    for b_ in ("L", "M", "H"):
        if a_ != b_:
            classes[f"{a_} -> {b_}"] = (a_, b_)
res9 = {"settings": dict(GAMMAS=GAMMAS, N_PROP=N_PROP), "classes": {}}
for cname, spec in tqdm(classes.items(), desc="classes"):
    I, J, K = [], [], []
    for _ in range(N_PROP):
        h = rng9.integers(2)
        own, other = (half == bool(h)), (half != bool(h))
        if spec is None:
            ii = rng9.choice(np.flatnonzero(own))
            jj, kk = rng9.choice(np.flatnonzero(other), 2, replace=False)
            while grp[jj] == grp[kk]:
                jj, kk = rng9.choice(np.flatnonzero(other), 2, replace=False)
        else:
            a_, b_ = spec
            pool_i = np.flatnonzero(own & (conf == a_))
            pool_j, pool_k = np.flatnonzero(other & (conf == b_)), np.flatnonzero(other & (conf == a_))
            if not (len(pool_i) and len(pool_j) and len(pool_k)):
                pool_i = np.flatnonzero(conf == a_)
                pool_j, pool_k = np.flatnonzero(conf == b_), np.flatnonzero(conf == a_)
            ii, jj, kk = rng9.choice(pool_i), rng9.choice(pool_j), rng9.choice(pool_k)
        I.append(ii), J.append(jj), K.append(kk)
    I, J, K = map(np.asarray, (I, J, K))
    res9["classes"][cname] = {}
    for g in GAMMAS:
        db = g * (Bst[J] - Bst[K])
        Zp = Z[I] + db @ Bz
        la_ = batched(lnp_v, Zp) - lnp0[I]
        acc = np.minimum(1.0, np.exp(np.minimum(la_, 0.0)))
        res9["classes"][cname][g] = dict(log_alpha=la_, mean_acc=float(acc.mean()),
                                         q=np.percentile(la_, [10, 50, 90]).tolist(),
                                         jump=float(np.median(np.linalg.norm(db, axis=1))))
print("\n=== log alpha of population DE jumps in the block, residual fixed (median; 10-90%; mean acceptance) ===")
for cname, rows in res9["classes"].items():
    print(f"   {cname:7s} " + "; ".join(
        f"gamma {g}: {r['q'][1]:+.1f} ({r['q'][0]:+.1f}..{r['q'][2]:+.1f}), acc {r['mean_acc']:.3f}, |db| {r['jump']:.2f}"
        for g, r in rows.items()))
cross = [r[g]["q"][1] for c, r in res9["classes"].items() if c != "random" for g in GAMMAS]
verdict = ("promising (a cross-configuration median log alpha > -5)" if max(cross) > -5 else
           "closed in this form (every cross-configuration median < -50)" if max(cross) < -50 else
           "intermediate (see mean acceptances)")
print(f"\n=== reading (pre-stated) ===\n   best cross-configuration median log alpha {max(cross):+.1f} -> {verdict}")
res9["verdict"] = verdict
with open(OUT9, "wb") as f:
    pickle.dump(res9, f)
print(f"saved {OUT9}")
