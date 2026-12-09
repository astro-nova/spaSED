# === W1b (AGN host, beta = 1; GPU minutes: fixed-b solves only, no sampling): which stored states lie on which branch, ===
# === and do general energy features separate the branches on TYPICAL states?                                          ===
# W1 (2026-10-15): the summary-CV regions do not separate the benchmark branches (forward and backward modes get the same
# L/M/H label at all 9 checkpoints, CVs 0.1-0.3 apart): L/M/H are positions in b, and the residual branches cut across
# them. User (2026-10-15, 4a): if summaries do not separate them, add the energy decomposition as general features (each
# prior term: GMRF per field, 1-D priors, radial AGN prior; the log-Jacobian; chi2 per band); the region must be a fixed
# partition within which restricted chains mix at every rung. Mode differences (CB3b) do not answer this: at typical
# states these sums over 16k coordinates fluctuate, so separability has to be measured on typical states.
# Steps (evaluation diagnostics only; nothing here becomes a method input):
#   1. branch label of each sampled stored state (N_PER per population, distinct chains): its own fixed-b mode (L-BFGS
#      from the state, as CB3a), and both reference branch modes at the state's b (continued from the nearest route
#      checkpoint's forward and backward modes); basin identity by BARRIER, as CB3a-2: same basin as a reference if
#      the straight segment from the own mode (same b) has no dip > DIP_NAT below its lower end. Labels F (L-branch),
#      B (H-branch), both, merged (the references themselves without a dip), other (a dip to both);
#      v1 (2026-10-15) used distance < 3 x floor and labelled 47/48 "other" (own modes 12-28 sd from both references):
#      distance cannot establish basin identity (solves from typical states stop at float32 noise along flat
#      directions whose conditional sd is 7-10 bulk sd), so v2 tests barriers and reports the dip sizes;
#   2. cross-table of the summary label (L/M/H) and the branch label;
#   3. energy features at the TYPICAL states (and at their own modes): GMRF per field, 1-D priors, AGN prior,
#      log-Jacobian, chi2 per band; per feature the standardized branch difference (pooled within-branch sd), and a
#      held-out (two-fold by chain) linear discriminant on the standardized features (+ the two summary CVs).
# Reading (pre-stated): held-out accuracy >= 0.95 with both branches present -> a fixed partition from general features
# is feasible (an automatic region rule on these features is the next design step); < 0.8 -> these features do not give
# a usable partition; between -> partial. Also reported: whether any summary label holds both branches (it must not, for
# the old regions). GPU: ~3 solves per state (~1-1.5 s each) + compile.
# Needs model (with the pilot's emulator), obs_list, sm, spatial_priors; pt_pilot_agn.pkl, c2c_agn_relax.pkl,
# g0_agn_diag.pkl, u4_agn_plan.pkl, a3b_agn.pkl, g2ap_agn_zg.npz, cb3a_agn_route.pkl. Saves w1b_agn_branches.pkl.
import pickle, time, numpy as np, jax, jax.numpy as jnp
from scipy.optimize import minimize
from tqdm.auto import tqdm
import spased.dev.jax_pt_dev as jpt
from spased.fitting.prior_draws import _as_prior_set
from spased.fitting.diagnostics import summary_matrix
from spased.fitting.jax_sampling import radial_pattern_fields
from spased.likelihood.image_noise import image_noise

assert TAG == "agn"
N_PER, MAXITER, GTOL, FLOOR_SD, SEED13, N_SEG, DIP_NAT = 8, 2000, 1e-2, 0.5, 43, 41, 1.0
SD_Z = np.sqrt(1.85)
OUT13, MODES13 = "w1b_agn_branches.pkl", "w1b_agn_modes.npz"
rng13 = np.random.default_rng(SEED13)

with open(f"pt_pilot_{TAG}.pkl", "rb") as f:
    pt = pickle.load(f)
with open("c2c_agn_relax.pkl", "rb") as f:
    C = pickle.load(f)
with open("g0_agn_diag.pkl", "rb") as f:
    G0 = pickle.load(f)
with open("cb3a_agn_route.pkl", "rb") as f:
    R6 = pickle.load(f)
zg = np.load("g2ap_agn_zg.npz")
Z, grp, is_a = zg["Z"].astype(np.float64), zg["grp"], zg["is_a"].astype(bool)
D13 = Z.shape[1]
assert getattr(model, "emulator", None) is not None, "set model.emulator (the pilot's emulator) first"
model.set_parameters(pt["theta_ref"])
lay, tix = model.layout, model.theta_index

# ---- population and summary labels of the stored states (as CB1) ----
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
popl = np.concatenate([np.repeat([f"A3b {CN.get(c, c)}" for c in maj], ka), [f"C2c {x}" for x in lane],
                       [f"C2c {x}" for x in lane]])
assert len(popl) == len(Z), "stored-state ordering differs from G2a"
A_sum, _ = summary_matrix(model)

# ---- band, metric, block and the fixed-b solver (as CB3a) ----
pc = pt["preconditioners"][int(np.asarray(C["band_of_slot"])[1])]
pset = _as_prior_set(spatial_priors)
lp, con, uncon = model.build_log_posterior_fn(
    obs_list, sm, spatial_priors=pset, mass_chol=pc.get("mass_chol"),
    shared_coupling=pc.get("shared_coupling"), coarse_correction=pc.get("coarse_correction"),
    amplitude_map=pc.get("amplitude_map"), u_ref="init")
sg0, U0, s0 = (np.asarray(C["state"]["metric"][k], np.float32)[1] for k in ("sig", "U", "s"))
fwd0, _ = jpt._metric_maps(jnp.asarray(sg0), jnp.asarray(U0), jnp.asarray(s0))
hats = [h for tag, h in radial_pattern_fields(model) if tag != "const"]
cols = []
for name in lay.shared_names:
    if name in tix:
        for j in range(tix[name].start, tix[name].stop):
            d = np.zeros(D13)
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
                d = np.zeros(D13)
                d[tix[name]] = field.reshape(-1)
                cols.append(d)
H = np.asarray(cols).T
A = np.linalg.solve(H.T @ H, H.T)
z_to_ub = lambda z: uncon.z_to_u(fwd0(z))
_, vjp_fn = jax.vjp(z_to_ub, jnp.zeros(D13, jnp.float32))
Ap = np.stack([np.asarray(vjp_fn(jnp.asarray(a, jnp.float32))[0], float) for a in A])
Gi = np.linalg.inv(Ap @ Ap.T)
P_N = lambda v: v - Ap.T @ (Gi @ (Ap @ v))
b_of = jax.jit(z_to_ub)
b_fn = lambda z: A @ np.asarray(b_of(jnp.asarray(z, jnp.float32)), float)
vg = jax.jit(jax.value_and_grad(lambda z: sum(lp.log_prior_and_likelihood(fwd0(z)))))
shift_to = lambda z, b_old, b_new: z + Ap.T @ (Gi @ (b_new - b_old))
lnp_v = jax.jit(jax.vmap(lambda z: sum(lp.log_prior_and_likelihood(fwd0(z)))))
s_seg = np.linspace(0.0, 1.0, N_SEG)


def dip(za, zb):
    """Largest dip of ln pi below the lower endpoint along the straight segment (same b: stays in the fixed-b set)."""
    seg = (1 - s_seg)[:, None] * za[None] + s_seg[:, None] * zb[None]
    f = np.concatenate([np.asarray(lnp_v(jnp.asarray(seg[i:i + 8], jnp.float32)), float) for i in range(0, N_SEG, 8)])
    return float(min(f[0], f[-1]) - f.min()), float(f[-1] - f[0])


def solve(z_start, desc):
    f0 = float(vg(jnp.asarray(z_start, jnp.float32))[0])

    def obj(rho):
        v, g = vg(jnp.asarray(z_start + P_N(rho), jnp.float32))
        return -(float(v) - f0), -P_N(np.asarray(g, float))

    r = minimize(obj, np.zeros(D13), jac=True, method="L-BFGS-B",
                 options=dict(maxiter=MAXITER, gtol=GTOL, ftol=1e-10, maxcor=20))
    return z_start + P_N(r.x), float(f0 - r.fun), int(r.nit)


# ---- energy features (general: defined by the model on any image) ----
lnp_1d = jax.jit(lay.build_log_prior())
priors = list(pset.priors) if pset is not None else []
obs_sw, obs_swd = [], []
for obs in obs_list:
    noise = image_noise(obs, lay)
    w = np.asarray(noise.weight_image(obs), float)
    obs_sw.append(np.sqrt(w))
    obs_swd.append(jnp.asarray((np.sqrt(w) * np.asarray(noise.flux_image(obs), float)).reshape(-1), jnp.float32))
wp_fn = jax.jit(lambda z: [x.reshape(-1) for x in lp.weighted_predictions(fwd0(z))])
th_of = jax.jit(lambda z: con(fwd0(z)))
fnames = None


def features(z):
    global fnames
    zj = jnp.asarray(z, jnp.float32)
    a, _ = lp.log_prior_and_likelihood(fwd0(zj))
    th = th_of(zj)
    params = lay.unpack(th)
    f = {"1-D priors": float(lnp_1d(th)), "log-Jacobian": float(a) - float(lp.physical.log_prior(th))}
    for k, P in enumerate(priors):
        smooth = getattr(P, "smoothing", None)
        if "GMRF" in type(P).__name__ and smooth:
            names = [n for n in lay.spatial_names if smooth.get(n, 0.0) != 0.0 and lay.is_free(n)]
            for n in names:
                only = {key: (val if key == n or key not in names else jnp.zeros_like(val)) for key, val in params.items()}
                f[f"GMRF {n}"] = float(P.log_prior(only, lay))
        else:
            f[f"{type(P).__name__}"] = float(P.log_prior(params, lay))
    wp = wp_fn(zj)
    for o_, x in enumerate(wp):
        f[f"chi2 band {o_}"] = float(jnp.sum((x - obs_swd[o_]) ** 2))
    S = np.asarray(th, float) @ A_sum
    cv = S @ Wcv
    f["CV1"], f["CV2"] = float(cv[0]), float(cv[1])
    fnames = list(f)
    return np.array([f[k] for k in fnames]), int(np.argmin(((cv - cen) ** 2).sum(-1)))


# ---- 1. branch labels ----
MZ = R6["modes_z"]
CHECK = [c for c in R6["settings"]["CHECK"] if round(c, 6) in MZ["forward"] and round(c, 6) in MZ["backward"]]
b_check = {c: b_fn(np.asarray(MZ["forward"][round(c, 6)], float)) for c in CHECK}
vg(jnp.asarray(Z[0], jnp.float32))[0].block_until_ready()
z0f = np.asarray(MZ["forward"][round(CHECK[0], 6)], float)
zp, _, _ = solve(z0f + P_N(FLOOR_SD * rng13.standard_normal(D13)), "floor")
floor = float(np.linalg.norm(zp - z0f) / SD_Z)
print(f"convergence floor {floor:.2f} sd; branch threshold {3 * floor:.2f} sd")
pick = []
for p in sorted(set(popl)):
    rows_p = np.flatnonzero(popl == p)
    chains = rng13.permutation(np.unique(grp[rows_p]))
    for c in chains[:N_PER]:
        pick.append(int(rng13.choice(rows_p[grp[rows_p] == c])))
    while sum(popl[i] == p for i in pick) < min(N_PER, len(rows_p)):
        pick.append(int(rng13.choice(rows_p)))
t0 = time.time()
recs, modes_keep = [], []
for i in tqdm(pick, desc="states"):
    z0 = Z[i]
    b0 = b_fn(z0)
    c_near = min(CHECK, key=lambda c: np.linalg.norm(b_check[c] - b0))
    z_own, _, it_o = solve(z0, "own")
    zf = np.asarray(MZ["forward"][round(c_near, 6)], float)
    zb = np.asarray(MZ["backward"][round(c_near, 6)], float)
    rF, _, _ = solve(shift_to(zf, b_check[c_near], b0), "ref F")
    rB, _, _ = solve(shift_to(zb, b_check[c_near], b0), "ref B")
    dF, dB, dFB = (float(np.linalg.norm(x - y) / SD_Z) for x, y in ((z_own, rF), (z_own, rB), (rF, rB)))
    # basin identity by barrier (as CB3a-2), not distance: same basin as a reference if the segment from the own mode
    # has no dip > DIP_NAT below its lower end (v1 used distance < 3 x floor: 47/48 "other", see the header note)
    dipF, gF = dip(z_own, rF)
    dipB, gB = dip(z_own, rB)
    dipFB, _ = dip(rF, rB)
    sF, sB = dipF <= DIP_NAT, dipB <= DIP_NAT
    lab_b = ("merged" if dipFB <= DIP_NAT else "F" if sF and not sB else "B" if sB and not sF else
             "both" if sF and sB else "other")
    modes_keep.append(np.stack([z_own, rF, rB]).astype(np.float32))
    f_typ, cv_lab = features(z0)
    f_mode, _ = features(z_own)
    recs.append(dict(i=i, pop=popl[i], chain=int(grp[i]), cv_label=CN.get(cv_lab, str(cv_lab)), branch=lab_b,
                     dF=dF, dB=dB, dFB=dFB, dipF=dipF, dipB=dipB, dipFB=dipFB, gainF=gF, gainB=gB, check=c_near,
                     f_typ=f_typ, f_mode=f_mode))
print(f"{len(pick)} states, {(time.time() - t0) / 60:.1f} min")
np.savez(MODES13, modes=np.stack(modes_keep), idx=np.asarray(pick))
print(f"saved {MODES13} (own mode, F reference, B reference per state)")

# ---- 2. cross-table ----
print("\n=== branch label by population and summary label (F = L-branch, B = H-branch) ===")
for p in sorted(set(r["pop"] for r in recs)):
    rs = [r for r in recs if r["pop"] == p]
    print(f"   {p:8s} " + ", ".join(f"{b} {sum(r['branch'] == b for r in rs)}" for b in ("F", "B", "both", "merged", "other"))
          + f"; summary labels {sorted(set(r['cv_label'] for r in rs))}; median dF {np.median([r['dF'] for r in rs]):.1f}, "
            f"dB {np.median([r['dB'] for r in rs]):.1f}, dFB {np.median([r['dFB'] for r in rs]):.1f} sd; dips to F "
            f"{np.round(np.percentile([r['dipF'] for r in rs], [0, 50, 100]), 1).tolist()}, to B "
            f"{np.round(np.percentile([r['dipB'] for r in rs], [0, 50, 100]), 1).tolist()}, F-B "
            f"{np.round(np.median([r['dipFB'] for r in rs]), 1)} nat; ln pi ref - own F "
            f"{np.median([r['gainF'] for r in rs]):+.1f}, B {np.median([r['gainB'] for r in rs]):+.1f}")
both = {cl: sorted(set(r["branch"] for r in recs if r["cv_label"] == cl) & {"F", "B"}) for cl in set(r["cv_label"] for r in recs)}
print("   summary labels holding both branches: " + (", ".join(k for k, v in both.items() if len(v) == 2) or "none"))

# ---- 3. separability by general features ----
lab_fb = np.array([r["branch"] for r in recs])
use = np.isin(lab_fb, ["F", "B"])
res13 = {"floor": floor, "records": recs, "fnames": fnames, "both": both}
if use.sum() >= 6 and len(set(lab_fb[use])) == 2:
    for kind in ("f_typ", "f_mode"):
        X = np.array([r[kind] for r in recs])[use]
        y = (lab_fb[use] == "B").astype(float)
        ch = np.array([r["chain"] for r in recs])[use]
        mu, sd = X.mean(0), X.std(0) + 1e-12
        Xs = (X - mu) / sd
        d = []
        for j, n in enumerate(fnames):
            a_, b_ = Xs[y == 0, j], Xs[y == 1, j]
            pooled = np.sqrt(0.5 * (a_.var(ddof=1) + b_.var(ddof=1))) + 1e-12
            d.append((n, float((b_.mean() - a_.mean()) / pooled)))
        uch = np.unique(ch)
        fold = np.isin(ch, uch[::2])
        acc = []
        for tr, te in ((fold, ~fold), (~fold, fold)):
            if len(set(y[tr])) < 2 or te.sum() == 0:
                continue
            m0, m1 = Xs[tr][y[tr] == 0].mean(0), Xs[tr][y[tr] == 1].mean(0)
            Sw = np.cov(Xs[tr][y[tr] == 0].T) + np.cov(Xs[tr][y[tr] == 1].T) + 0.1 * np.eye(Xs.shape[1])
            wv = np.linalg.solve(Sw, m1 - m0)
            thr_ = 0.5 * (m0 + m1) @ wv
            acc.append(float(np.mean((Xs[te] @ wv > thr_) == (y[te] == 1))))
        res13[kind] = dict(d=d, acc=acc)
        print(f"\n=== separability on {'TYPICAL states' if kind == 'f_typ' else 'their own modes'} "
              f"({int((y == 0).sum())} F, {int((y == 1).sum())} B) ===")
        print("   standardized branch difference (B - F) / pooled within sd: "
              + ", ".join(f"{n} {v:+.1f}" for n, v in sorted(d, key=lambda x: -abs(x[1]))[:10]))
        print(f"   held-out (two-fold by chain) linear discriminant accuracy: {np.round(acc, 2).tolist()}")
    acc_t = res13.get("f_typ", {}).get("acc", [])
    verdict = ("separable: a fixed partition from general features is feasible" if acc_t and min(acc_t) >= 0.95 else
               "not separable by these features" if acc_t and max(acc_t) < 0.8 else "partial")
else:
    verdict = "undetermined: both branches not present among the labelled states"
print(f"\n=== reading (pre-stated) ===\n   {verdict}")
res13["verdict"] = verdict
with open(OUT13, "wb") as f:
    pickle.dump(res13, f)
print(f"saved {OUT13}")
