# === CB1 (AGN host, beta = 1; CPU-scale, minutes; small JAX evaluations only): collective-block coverage ===
# Plan CB1 (2026-10-15; design todo/collective_block_design.md, user-authorized). Information, not a gate: what share of
# the two cross-fitted slow axes (v1, v3), the configuration axis and s lies in the span of the collective block?
# Block b, in the bare sampler coordinates (bijection + amplitude map), built from the layout with no named parameters:
#   every free shared parameter (unit vectors), and every free spatial field's (and component's) levels on the radial
#   hats of make_slice_patterns (radial_pattern_fields at the pilot reference). The hats are a partition of unity, so
#   the constant pattern (their sum) is left out: the block is nonredundant.
# Map into the frozen kernel's z: bare u -> band coordinate through the band's affine u_to_z (u_ref shift, mass_chol,
# coarse correction; its linear part via jvp, exact), then the pilot metric's inverse map. Constant, so the span is
# the same at every state. P_b = Q Q^T with Q orthonormal (QR) in z.
# Coverage, cross-fitted (direction noise drops out): c = (vA . P_b vB) / (vA . vB), vA/vB fitted on the two halves of
# the training chains (PCs matched to the full-training direction, as G2a''); reported for G2a''s alternate split and
# over N_SPLIT random chain splits (median, 10-90%), with o = vA . vB. For s (mean ds/dz) the halves' means. Attribution:
# the coverage by the shared block alone and by each field's levels alone. Null: a random direction covers 27/D.
# Also (user, 2026-10-15): where the pixel logzsol values of each population sit relative to the SSP metallicity nodes
# (fraction within +-0.005 dex of a node against its uniform expectation; position histogram within the node interval;
# all pixels and the brighter half by logmass), the population levels in dex against the ~0.045 dex conditional width
# along the pure level (G1a v2), and local maxima / derivative jumps in G1a v2's saved profiles.
# A smoother metallicity interpolation would be a numerical model change for the USER to decide; this cell only reports.
# Needs model (with the pilot's emulator), obs_list, sm, spatial_priors; pt_pilot_agn.pkl, c2c_agn_relax.pkl,
# g0_agn_diag.pkl, c2_agn_roundtrip.pkl, u4_agn_plan.pkl, a3b_agn.pkl, a3b_agn_states_cold_real.npy, g2ap_agn_zg.npz,
# optionally g1a_agn_model_audit.pkl. Saves cb1_agn_coverage.pkl.
import os, pickle, numpy as np, jax, jax.numpy as jnp
from tqdm.auto import tqdm
import spased.dev.jax_pt_dev as jpt
from spased.fitting.prior_draws import _as_prior_set
from spased.fitting.diagnostics import summary_matrix
from spased.fitting.jax_sampling import radial_pattern_fields

assert TAG == "agn"
N_SPLIT, TOP_MATCH, BATCH5, SEED5, NEAR = 20, 10, 16, 29, 0.005
OUT5 = "cb1_agn_coverage.pkl"
rng5 = np.random.default_rng(SEED5)

with open(f"pt_pilot_{TAG}.pkl", "rb") as f:
    pt = pickle.load(f)
with open("c2c_agn_relax.pkl", "rb") as f:
    C = pickle.load(f)
with open("g0_agn_diag.pkl", "rb") as f:
    G0 = pickle.load(f)
zg = np.load("g2ap_agn_zg.npz")
Z = zg["Z"].astype(np.float64)
grp, tr_m, is_a = zg["grp"], zg["tr"].astype(bool), zg["is_a"].astype(bool)
D5 = Z.shape[1]
emu = getattr(model, "emulator", None)
assert emu is not None, "set model.emulator (the pilot's emulator) first"
model.set_parameters(pt["theta_ref"])
lay = model.layout
tix = model.theta_index

# ---- the band (emulator build, as the pilot) and the metric ----
pc = pt["preconditioners"][int(np.asarray(C["band_of_slot"])[1])]
lp, con, uncon = model.build_log_posterior_fn(
    obs_list, sm, spatial_priors=_as_prior_set(spatial_priors), mass_chol=pc.get("mass_chol"),
    shared_coupling=pc.get("shared_coupling"), coarse_correction=pc.get("coarse_correction"),
    amplitude_map=pc.get("amplitude_map"), u_ref="init")
assert hasattr(uncon, "u_to_z"), "band without the affine u_to_z map"
sg0, U0, s0 = (np.asarray(C["state"]["metric"][k], np.float32)[1] for k in ("sig", "U", "s"))
fwd0, inv0 = jpt._metric_maps(jnp.asarray(sg0), jnp.asarray(U0), jnp.asarray(s0))
u_ref = jnp.asarray(np.asarray(lp.u_ref), jnp.float32)

# ---- block directions in bare u, mapped into z ----
hats = [(tag, h) for tag, h in radial_pattern_fields(model) if tag != "const"]
dirs_u, labels, group = [], [], []
for name in lay.shared_names:
    if name in tix:
        for j in range(tix[name].start, tix[name].stop):
            d = np.zeros(D5)
            d[j] = 1.0
            dirs_u.append(d), labels.append(f"{name}[{j - tix[name].start}]"), group.append("shared")
for name in lay.spatial_names:
    if name not in tix:
        continue
    shape = lay.field_shape(name)
    n_comp = shape[2] if len(shape) == 3 else 1
    for c in range(n_comp):
        for tag, h in hats:
            field = np.zeros(tuple(shape[:2]) + (n_comp,))
            field[..., c] = h
            d = np.zeros(D5)
            d[tix[name]] = field.reshape(-1)
            dirs_u.append(d), labels.append(f"{name}{'' if n_comp == 1 else f'_{c}'}:{tag}"), group.append(name)
dirs_u = np.asarray(dirs_u)
lin = jax.jit(lambda d: inv0(jax.jvp(uncon.u_to_z, (u_ref,), (d,))[1]))
Bz = np.stack([np.asarray(lin(jnp.asarray(d, jnp.float32)), float) for d in tqdm(dirs_u, desc="block directions -> z")])
lin_err = float(np.max(np.abs(np.asarray(lin(jnp.asarray(2 * dirs_u[-1], jnp.float32))) - 2 * Bz[-1]))
             / np.max(np.abs(Bz[-1])))
Q, Rq = np.linalg.qr(Bz.T)
sv = np.abs(np.diag(Rq))
n_b = len(labels)
print(f"block: {n_b} directions ({sum(g == 'shared' for g in group)} shared, "
      + ", ".join(f"{g} {group.count(g)}" for g in dict.fromkeys(group) if g != "shared")
      + f"); conditioning of the z-span max/min |R_ii| {sv.max() / sv.min():.3g}; linearity check {lin_err:.1e}; "
        f"random-direction null {n_b / D5:.4f}")
Qg = {g: np.linalg.qr(Bz[np.array(group) == g].T)[0] for g in dict.fromkeys(group)}


# ---- cross-fitted coverage ----
def centre(X, g):
    Xc = np.array(X, dtype=float)
    for c in np.unique(g):
        m = g == c
        Xc[m] -= Xc[m].mean(0)
    return Xc


def top_pcs(m, how):
    X = centre(Z[m], grp[m]) if how == "within" else Z[m] - Z[m].mean(0)
    return np.linalg.svd(X, full_matrices=False)[2][:TOP_MATCH]


full_w, full_p = top_pcs(tr_m, "within"), top_pcs(tr_m, "pooled")
targets = {"within-fit v1": ("within", full_w[0]), "pooled-fit v3": ("pooled", full_p[2]),
           "configuration axis": ("pooled", full_p[0])}
aw = jnp.asarray(summary_matrix(model)[0] @ np.asarray(G0["w"], float), jnp.float32)
f_ds = jax.jit(jax.vmap(jax.grad(lambda z: con(fwd0(z)) @ aw)))
DS = np.concatenate([np.asarray(f_ds(jnp.asarray(Z[np.flatnonzero(tr_m)][i:i + BATCH5], jnp.float32)))
                     for i in tqdm(range(0, int(tr_m.sum()), BATCH5), desc="ds/dz")]).astype(float)
tr_rows = np.flatnonzero(tr_m)


def cover(vA, vB, Qm):
    o = float(vA @ vB)
    return float((Qm.T @ vA) @ (Qm.T @ vB) / o), o


tr_ch = np.unique(grp[tr_m])
splits = [[tr_ch[0::2], tr_ch[1::2]]]
for _ in range(N_SPLIT):
    p = rng5.permutation(tr_ch)
    splits.append([p[:len(p) // 2], p[len(p) // 2:]])
res5 = {"settings": dict(N_SPLIT=N_SPLIT, n_block=n_b, labels=labels, D=D5, lin_err=lin_err), "coverage": {}}
cov = {k: [] for k in list(targets) + ["s (mean ds/dz)"]}
for si, (hA, hB) in enumerate(tqdm(splits, desc="chain splits")):
    mA, mB = np.isin(grp, hA) & tr_m, np.isin(grp, hB) & tr_m
    P = {h: {how: top_pcs(m, how) for how in ("within", "pooled")} for h, m in (("A", mA), ("B", mB))}
    for dn, (how, v) in targets.items():
        vv = []
        for h in ("A", "B"):
            ov = P[h][how] @ v
            j = int(np.argmax(np.abs(ov)))
            vv.append(P[h][how][j] * np.sign(ov[j]))
        c, o = cover(vv[0], vv[1], Q)
        cov[dn].append(dict(c=c, o=o, by_group={g: cover(vv[0], vv[1], Qg[g])[0] for g in Qg}))
    sA = DS[np.isin(grp[tr_rows], hA)].mean(0)
    sB = DS[np.isin(grp[tr_rows], hB)].mean(0)
    sA, sB = sA / np.linalg.norm(sA), sB / np.linalg.norm(sB)
    c, o = cover(sA, sB, Q)
    cov["s (mean ds/dz)"].append(dict(c=c, o=o, by_group={g: cover(sA, sB, Qg[g])[0] for g in Qg}))
print("\n=== cross-fitted coverage by the block span (alternate split; random splits median, 10-90%) ===")
for dn, rows in cov.items():
    cs = np.array([r["c"] for r in rows[1:]])
    os_ = np.array([r["o"] for r in rows[1:]])
    a0 = rows[0]
    raw_v = targets[dn][1] if dn in targets else DS.mean(0) / np.linalg.norm(DS.mean(0))
    raw = float(np.sum((Q.T @ raw_v) ** 2))
    res5["coverage"][dn] = dict(alternate=a0, random=rows[1:], raw=raw)
    print(f"   {dn:20s} c {a0['c']:.3f} (o {a0['o']:.2f}); random splits c {np.median(cs):.3f} "
          f"({np.percentile(cs, 10):.3f}-{np.percentile(cs, 90):.3f}), o {np.median(os_):.2f}; raw |P v|^2 {raw:.3f}")
    bg = {g: np.median([r["by_group"][g] for r in rows[1:]]) for g in Qg}
    print("      alone: " + ", ".join(f"{g} {x:.3f}" for g, x in bg.items()))

# ---- metallicity: pixel logzsol relative to the SSP nodes, by population ----
nodes = None
for t_ in getattr(emu, "terms", []):
    for a_ in t_.get("axes", []):
        if a_.get("name") == "logzsol" and a_.get("kind") == "linear":
            nodes = np.asarray(a_["nodes"], float)
with open("c2_agn_roundtrip.pkl", "rb") as f:
    D2 = pickle.load(f)
with open("u4_agn_plan.pkl", "rb") as f:
    P4 = pickle.load(f)
Wcv, cen, route = np.stack([P4["w1"], P4["w2"]], axis=1), np.asarray(P4["clusters"]), list(P4["route"])
CN = {c: "LMHPQRS"[i] for i, c in enumerate(route)}
with open("a3b_agn.pkl", "rb") as f:
    Sa = np.asarray(pickle.load(f)["out"]["cold_real"]["S"], float)
la = np.argmin((((Sa[len(Sa) // 2:] @ Wcv)[..., None, :] - cen) ** 2).sum(-1), axis=-1)
maj = np.array([np.bincount(la[:, j], minlength=len(cen)).argmax() for j in range(la.shape[1])])
Xa = np.load("a3b_agn_states_cold_real.npy")[:, 1:].astype(float)
Xa = Xa[len(Xa) // 2:]
ka, na = Xa.shape[0], Xa.shape[1]
X0, X1 = np.asarray(C["ladder_samples"], float)[0, 1:], np.asarray(C["state"]["theta"], float)[1:]
pops = dict(G0["pops"])
lane_lab = np.full(len(X0), "?", dtype=object)
for p in ("L", "H", "M'"):
    if p in pops:
        lane_lab[np.asarray(pops[p])] = p
TH5 = np.concatenate([Xa.transpose(1, 0, 2).reshape(-1, Xa.shape[-1]), X0, X1])
lab5 = np.concatenate([np.repeat([f"A3b {CN.get(c, c)}" for c in maj], ka),
                       [f"C2c {l}" for l in lane_lab], [f"C2c {l}" for l in lane_lab]])
assert len(TH5) == len(Z), "stored-state ordering differs from G2a"
zs_all = TH5[:, tix["logzsol"]]
lm_all = TH5[:, tix["logmass"]] if "logmass" in tix else None
res5["metallicity"] = {"nodes": nodes, "pops": {}}
print(f"\n=== logzsol relative to the metallicity nodes ({len(nodes) if nodes is not None else 0} nodes) ===")
if nodes is not None:
    sp = np.diff(nodes)
    for p in sorted(set(lab5)):
        m = lab5 == p
        x = zs_all[m]
        level = x.mean(1)
        row = {"level_mean": float(level.mean()), "level_sd": float(level.std())}
        for sub, msk in (("all pixels", np.ones_like(x, bool)),
                         ("bright half", (lm_all[m] >= np.median(lm_all[m], axis=1, keepdims=True))
                          if lm_all is not None else np.ones_like(x, bool))):
            v = x[msk]
            i = np.clip(np.searchsorted(nodes, v, side="right") - 1, 0, len(nodes) - 2)
            t = (v - nodes[i]) / sp[i]
            dist = np.minimum(np.abs(v - nodes[i]), np.abs(nodes[i + 1] - v))
            near = float(np.mean(dist <= NEAR))
            expect = float(np.mean(np.minimum(1.0, 2 * NEAR / sp[i])))
            hist = np.histogram(t, bins=10, range=(0, 1))[0] / max(len(t), 1) * 10
            row[sub] = dict(near=near, expected=expect, hist=hist)
        res5["metallicity"]["pops"][p] = row
    ref = "A3b L" if "A3b L" in res5["metallicity"]["pops"] else sorted(res5["metallicity"]["pops"])[0]
    lv0 = res5["metallicity"]["pops"][ref]["level_mean"]
    for p, row in res5["metallicity"]["pops"].items():
        print(f"   {p:8s} level {row['level_mean']:+.3f} dex (sd over states {row['level_sd']:.3f}); vs {ref} "
              f"{row['level_mean'] - lv0:+.3f} dex = {(row['level_mean'] - lv0) / 0.045:+.1f} conditional widths")
        for sub in ("all pixels", "bright half"):
            r = row[sub]
            print(f"      {sub:11s} within +-{NEAR} dex of a node {r['near']:.3f} (uniform {r['expected']:.3f}); "
                  f"position in interval (density, 1 = uniform) {np.round(r['hist'], 2).tolist()}")

# ---- G1a v2 profiles: local maxima and derivative jumps ----
if os.path.exists("g1a_agn_model_audit.pkl"):
    with open("g1a_agn_model_audit.pkl", "rb") as f:
        A1 = pickle.load(f)
    print("\n=== G1a v2 profiles along the galaxy-wide level ===")
    res5["profiles"] = []
    for row in A1["profiles"]:
        out = {"pop": row["pop"]}
        for mn in ("emulator", "exact"):
            dL = np.asarray(row[mn]["dlnL"], float)
            n_max = int(np.sum((dL[:-1] > 0) & (dL[1:] <= 0)))
            d2 = np.diff(dL)
            mad = np.median(np.abs(d2 - np.median(d2))) + 1e-30
            jumps = int(np.sum(np.abs(np.diff(d2)) > 6 * mad))
            out[mn] = dict(local_maxima=n_max, jumps=jumps)
        res5["profiles"].append(out)
        print(f"   {row['pop']:8s} local maxima of ln L: emulator {out['emulator']['local_maxima']}, exact "
              f"{out['exact']['local_maxima']}; derivative jumps (> 6 MAD of the second difference): emulator "
              f"{out['emulator']['jumps']}, exact {out['exact']['jumps']} (of {len(row['d']) - 3})")
with open(OUT5, "wb") as f:
    pickle.dump(res5, f)
print(f"\nsaved {OUT5}")
