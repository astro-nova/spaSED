# === G1a (AGN host, beta = 1; GPU: benchmark subset first, then ~304 + profile evaluations): paired model-error audit ===
# Plan G1a (2026-10-15, after G2a'' and its review). Not a diagnosis rule: it measures whether the emulator supplies
# the gradient variation along the two cross-fitted slow axes, and whether it changes relative densities, at
# identical physical states; and it looks for interpolation kinks where they matter.
# Note (code read before writing): logzsol is NOT a limited-Hermite (C1) emulator axis. The emulator's logzsol axis is
# linear at the SSP's own metallicity nodes, and the exact SSPStars uses the same FSPS zcontinuous=1 rule (linear in
# flux between nodes). So the exact likelihood has the same derivative jumps at the nodes: kinks along logzsol are
# part of the target, and only the profiles (3) can show whether they matter. Measurements 1-2 test the emulator.
# Construction: the beta = 1 band rebuilt from the pilot's slot-1 preconditioner at the pilot's reference, once with
# the emulator and once with model.emulator = None (a new build_log_posterior_fn closure and new jit; the emulator
# is bound at build time, so an existing closure would not change). The amplitude map's coordinate depends on the
# photometry model, so both models use the emulator build's map and prior + Jacobian part and differ only in the
# physical log likelihood (identical theta). Checks: the emulator side reproduces G2a''s saved gradients, and
# exact != emulator (the exact likelihood really is a different function).
# The two builds centre ln L on different reference constants (delta-chi2 form), so ln L differences are reported
# relative to their mean over all audited states (relative densities are what matter).
# Measurements (evaluation states of G2a; old-metric z; same cross-fit directions vA, vB as G2a''):
#   1. dlnL = lnL_exact - lnL_emulator per state: per population mean (relative) and within-chain sd.
#   2. dg = g_exact - g_emulator projected on vA, vB (and random directions): pointwise RMS of dg.v over RMS of the
#      within-chain-centred g_emu.v; and (full set only) the cross-fitted share of the troublesome gradient variance,
#      f = Cov_w(dg.vA, dg.vB) / Cov_w(g_emu.vA, g_emu.vB). No equilibrium sampling needed for these.
#   3. profiles: from a few states (one per population), a galaxy-wide logzsol shift theta + d e (e = 1 on every
#      pixel's logzsol), fine grid crossing several metallicity nodes, both models: lnL(d) and d lnL / d d; roughness
#      = RMS residual of the derivative about a smooth (degree-5 polynomial) fit, relative to the derivative's range;
#      the number of pixel node crossings in the window.
# Reading guide (pre-stated; screening heuristics, not a diagnosis):
#   gradients: f (and the RMS ratio) >= 0.5 on v1 or v3 -> large: investigate emulator accuracy / derivative code
#     before further sampler work; <= 0.1 on both -> close: interpolation error by the emulator is unlikely to
#     explain the slow axes at these states (physical curvature, prior coupling, coordinate geometry and incomplete
#     exploration remain candidates); between -> partial.
#   density: any population's relative mean dlnL beyond +-2 nats, or within-chain sd > 1 nat -> material: the
#     emulator may change the posterior; exact-model quantities at these states are descriptive only.
#   profiles: descriptive. Emulator roughness >> exact -> emulator-specific; both rough -> target kinks (a
#     scientific-model question, e.g. the metallicity rule; never changed to suit the sampler).
# RUN_ALL: all evaluation states (default; the first version of this cell timed them: exact model ~35 s for 304,
#   about the emulator's cost); False: the population-balanced benchmark subset only (BENCH_PER_POP per population).
# First version (same day, superseded): kappa_e emulator / exact 1.00 on both axes and subsets, within-chain sd of
#   dlnp 0.02 nat; its "P" rule is withdrawn (review): equal kappa at emulator states shows the emulator does not
#   supply the variation, not that the axes are physical; shared target kinks (logzsol) were not examined.
# Needs model (its emulator is switched off temporarily, restored), obs_list, sm, spatial_priors; pt_pilot_agn.pkl,
# c2c_agn_relax.pkl, g0_agn_diag.pkl, c2_agn_roundtrip.pkl, u4_agn_plan.pkl, a3b_agn.pkl, g2ap_agn_zg.npz.
# Saves g1a_agn_model_audit.pkl.
import pickle, time, numpy as np, jax, jax.numpy as jnp
from tqdm.auto import tqdm
import spased.dev.jax_pt_dev as jpt
from spased.fitting.prior_draws import _as_prior_set

assert TAG == "agn"
RUN_ALL = True                     # the first G1a run timed all 304 states (exact ~35 s); False: subset only
BENCH_PER_POP, BATCH_EMU, BATCH_EXACT = 3, 16, 4      # lower BATCH_EXACT if the exact model runs out of memory
N_PROF, PROF_HALF, TOP_MATCH, N_RAND4, SEED4 = 161, 0.3, 10, 32, 23     # profile points, half-width (dex)
OUT4 = "g1a_agn_model_audit.pkl"
rng4 = np.random.default_rng(SEED4)

with open(f"pt_pilot_{TAG}.pkl", "rb") as f:
    pt = pickle.load(f)
with open("c2c_agn_relax.pkl", "rb") as f:
    C = pickle.load(f)
zg = np.load("g2ap_agn_zg.npz")
Z, G_saved = zg["Z"].astype(np.float64), zg["G"].astype(np.float64)
grp, tr_m, ev_m, is_a = zg["grp"], zg["tr"].astype(bool), zg["ev"].astype(bool), zg["is_a"].astype(bool)
D4 = Z.shape[1]

# ---- population labels of the stored states, rebuilt exactly as the G2a cell orders them ----
with open("g0_agn_diag.pkl", "rb") as f:
    pops = dict(pickle.load(f)["pops"])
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
na = len(maj)
ka = int(is_a.sum()) // na
nc = len(np.asarray(C["state"]["theta"])) - 1
lane_lab = np.full(nc, "?", dtype=object)
for p in ("L", "H", "M'"):
    if p in pops:
        lane_lab[np.asarray(pops[p])] = p
lab = np.concatenate([np.repeat([f"A3b {CN.get(c, c)}" for c in maj], ka),
                      [f"C2c {l}" for l in lane_lab], [f"C2c {l}" for l in lane_lab]])
assert len(lab) == len(Z), f"labels {len(lab)} vs stored states {len(Z)}: ordering differs from G2a"

# ---- the beta = 1 band, rebuilt with and without the emulator ----
bi = int(np.asarray(C["band_of_slot"])[1])
pc = pt["preconditioners"][bi]
print(f"band {bi} (preconditioner beta {float(pc['beta']):g}) of slot 1")
sg0, U0, s0 = (np.asarray(C["state"]["metric"][k], np.float32)[1] for k in ("sig", "U", "s"))
fwd0, _ = jpt._metric_maps(jnp.asarray(sg0), jnp.asarray(U0), jnp.asarray(s0))
emu = getattr(model, "emulator", None)
assert emu is not None, "set model.emulator (the pilot's emulator) first"
model.set_parameters(pt["theta_ref"])
iz = model.theta_index["logzsol"]


def build(with_emulator):
    model.emulator = emu if with_emulator else None
    try:
        lp, con, _ = model.build_log_posterior_fn(
            obs_list, sm, spatial_priors=_as_prior_set(spatial_priors), mass_chol=pc.get("mass_chol"),
            shared_coupling=pc.get("shared_coupling"), coarse_correction=pc.get("coarse_correction"),
            amplitude_map=pc.get("amplitude_map"), u_ref="init")
    finally:
        model.emulator = emu
    return lp, con


# The amplitude map's coordinate is built from the photometry model (S(phi) from the model fluxes, emulator tables
# included), so the two builds define slightly different coordinates (v2 run: physical states up to 5e-4 apart,
# prior + Jacobian part up to 0.037 nat). Both models therefore use the EMULATOR build's coordinate map and prior +
# Jacobian part; only the physical log likelihood differs (identical theta by construction).
lp_e, con_e = build(True)
lp_x, con_x = build(False)
prior_e = lambda z: lp_e.log_prior(fwd0(z))                                   # prior + Jacobian, emulator map
th_of = lambda z: con_e(fwd0(z))
e_z = jnp.zeros(model.ndim, jnp.float32).at[iz].set(1.0)


def model_fns(phys_L):
    dens = lambda z: prior_e(z) + phys_L(th_of(z))
    vg = jax.jit(jax.vmap(lambda z: ((prior_e(z), phys_L(th_of(z))), jax.grad(dens)(z))))
    prof = jax.jit(jax.vmap(lambda th: jax.jvp(lambda x: phys_L(x), (th,), (e_z,))))      # (lnL, d lnL / d shift)
    return dict(vg=vg, prof=prof)


def run_vg(f, X, bs, desc):
    A, V, Gr = [], [], []
    for i in tqdm(range(0, len(X), bs), desc=desc):
        blk = X[i:i + bs]
        k = len(blk)
        if k < bs:
            blk = np.concatenate([blk, np.repeat(blk[-1:], bs - k, axis=0)])
        (a, v), g = f(jnp.asarray(blk, jnp.float32))
        A.append(np.asarray(a)[:k]), V.append(np.asarray(v)[:k]), Gr.append(np.asarray(g)[:k])
    return tuple(np.concatenate(x).astype(np.float64) for x in (A, V, Gr))


B = {"emulator": model_fns(lp_e.physical.log_likelihood), "exact": model_fns(lp_x.physical.log_likelihood)}
to_th = jax.jit(jax.vmap(th_of))
lo_p, hi_p = (np.asarray(x, float) for x in lp_e.physical.bounds)
ev_idx = np.flatnonzero(ev_m)
pops_ev = sorted(set(lab[ev_idx]))
bench = np.concatenate([rng4.choice(ev_idx[lab[ev_idx] == p], min(BENCH_PER_POP, int(np.sum(lab[ev_idx] == p))),
                                    replace=False) for p in pops_ev])
idx = ev_idx if RUN_ALL else np.sort(bench)
print(f"{'all evaluation' if RUN_ALL else 'benchmark'} states: {len(idx)} ("
      + ", ".join(f"{p} {int(np.sum(lab[idx] == p))}" for p in pops_ev) + ")")
out = {}
for mn, bs in (("emulator", BATCH_EMU), ("exact", BATCH_EXACT)):
    run_vg(B[mn]["vg"], Z[idx[:bs]], bs, f"{mn}: compile")                      # compile outside the timing
    t0 = time.time()
    out[mn] = run_vg(B[mn]["vg"], Z[idx], bs, f"{mn}: value and gradient")
    dt = time.time() - t0
    print(f"   {mn}: {dt / len(idx):.2f} s per state -> all {len(ev_idx)} evaluation states ~{dt / len(idx) * len(ev_idx) / 60:.1f} min")
(a_e, v_e, G_e), (a_x, v_x, G_x) = out["emulator"], out["exact"]
assert np.all(np.isfinite(v_x)) and np.all(np.isfinite(G_x)), "non-finite exact-model values"

# ---- construction checks ----
rel = np.linalg.norm(G_e - G_saved[idx], axis=1) / np.linalg.norm(G_saved[idx], axis=1)
th_own = np.asarray(jax.vmap(lambda z: con_x(fwd0(z)))(jnp.asarray(Z[idx[:4]], jnp.float32)))
th_e8 = np.asarray(to_th(jnp.asarray(Z[idx[:4]], jnp.float32)))
dl = (v_x - v_e) - np.mean(v_x - v_e)
checks = dict(grad_reproduced=float(np.median(rel)), lnL_differs=float(np.std(v_x - v_e)),
              grad_differs=float(np.median(np.linalg.norm(G_x - G_e, axis=1) / np.linalg.norm(G_e, axis=1))),
              exact_own_map_theta_diff=float(np.max(np.abs(th_own - th_e8))))
print(f"checks: emulator gradients (physical lnL through the emulator map) vs G2a'' {checks['grad_reproduced']:.1e} "
      f"(median rel.); prior + Jacobian and theta identical by construction; exact differs: sd(dlnL) "
      f"{checks['lnL_differs']:.3g}, median rel. |dg| {checks['grad_differs']:.3g} (the exact build's own map would "
      f"move theta by up to {checks['exact_own_map_theta_diff']:.1e}; not used)")
valid = checks["grad_reproduced"] <= 1e-3 and checks["lnL_differs"] > 0
print(f"   construction valid: {valid}")


# ---- 1. density discrepancy by population ----
def centre(X, g):
    Xc = np.array(X, dtype=float)
    for c in np.unique(g):
        m = g == c
        Xc[m] -= Xc[m].mean(0)
    return Xc, len(X) - len(np.unique(g))


res4 = {"settings": dict(RUN_ALL=RUN_ALL, n=len(idx), N_PROF=N_PROF, PROF_HALF=PROF_HALF), "checks": checks,
        "valid": valid, "density": {}, "grad": {}, "profiles": []}
print("\n=== 1. ln L exact - emulator (relative to the mean over audited states) ===")
dl_w, dof_w = centre(dl[:, None], grp[idx])
sd_w = float(np.sqrt(dl_w[:, 0] @ dl_w[:, 0] / dof_w)) if dof_w > 0 else np.nan
for p in pops_ev:
    m = lab[idx] == p
    res4["density"][p] = (float(dl[m].mean()), float(dl[m].std()), int(m.sum()))
    print(f"   {p:8s} mean {dl[m].mean():+7.2f}  sd {dl[m].std():6.2f}  ({int(m.sum())} states)")
print(f"   within-chain sd {sd_w:.2f}" + ("" if RUN_ALL else " (benchmark: few states per chain)"))
res4["density"]["within_sd"] = sd_w

# ---- 2. gradient discrepancy along the cross-fitted slow axes (same vA, vB as G2a'') ----
Vw = np.linalg.svd(centre(Z[tr_m], grp[tr_m])[0], full_matrices=False)[2]
Zp = Z[tr_m] - Z[tr_m].mean(0)
Vp = np.linalg.svd(Zp, full_matrices=False)[2]
full = {"within-fit v1": ("within", Vw[0]), "pooled-fit v3": ("pooled", Vp[2])}
tr_ch = np.unique(grp[tr_m])
halves = [np.isin(grp, tr_ch[h::2]) & tr_m for h in (0, 1)]


def half_pcs(m, how):
    X = centre(Z[m], grp[m])[0] if how == "within" else Z[m] - Z[m].mean(0)
    return np.linalg.svd(X, full_matrices=False)[2][:TOP_MATCH]


pairs = {}
for dn, (how, v) in full.items():
    vv = []
    for m in halves:
        P = half_pcs(m, how)
        ov = P @ v
        j = int(np.argmax(np.abs(ov)))
        vv.append(P[j] * np.sign(ov[j]))
    pairs[dn] = vv
Rr = rng4.standard_normal((N_RAND4, D4))
Rr /= np.linalg.norm(Rr, axis=1, keepdims=True)
dG = G_x - G_e
Gc_e, dof_g = centre(G_e, grp[idx])
dGc, _ = centre(dG, grp[idx])
print("\n=== 2. gradient discrepancy (exact - emulator) projected on the cross-fit directions ===")
rr = [np.sqrt(np.mean((dG @ r) ** 2) / max(np.mean((Gc_e @ r) ** 2), 1e-30)) for r in Rr]
print(f"   random directions: RMS(dg.v) / RMS_w(g_emu.v) median {np.median(rr):.3f} (max {np.max(rr):.3f})")
res4["grad"]["random_ratio"] = rr
for dn, (vA, vB) in pairs.items():
    row = {}
    for h, v in (("vA", vA), ("vB", vB)):
        row[h] = float(np.sqrt(np.mean((dG @ v) ** 2) / max(np.mean((Gc_e @ v) ** 2), 1e-30)))
    if RUN_ALL and dof_g > 0:
        row["f_cross"] = float(((dGc @ vA) @ (dGc @ vB)) / ((Gc_e @ vA) @ (Gc_e @ vB)))
        row["corr"] = float(np.corrcoef(dGc @ vA, Gc_e @ vA)[0, 1])
    res4["grad"][dn] = row
    print(f"   {dn:14s} RMS ratio vA {row['vA']:.3f}, vB {row['vB']:.3f}"
          + (f"; cross-fitted share f {row['f_cross']:.3f}; corr(dg, g_emu) along vA {row['corr']:+.2f}"
             if "f_cross" in row else ""))

# ---- 3. galaxy-wide logzsol profiles across metallicity nodes, one state per population ----
nodes = None
for t in getattr(emu, "terms", []):
    for a_ in t.get("axes", []):
        if a_.get("name") == "logzsol" and a_.get("kind") == "linear":
            nodes = np.asarray(a_["nodes"], float)
print(f"\n=== 3. logzsol profiles (metallicity nodes {None if nodes is None else np.round(nodes, 3).tolist()}) ===")
# one start state per population, mapped one at a time (mapping all states at once ran out of GPU memory: the
# amplitude map evaluates the photometry per state)
k_of = {p: int(np.flatnonzero(lab[idx] == p)[0]) for p in pops_ev}
TH0 = {p: np.asarray(to_th(jnp.asarray(Z[idx[k]][None], jnp.float32))[0], float) for p, k in k_of.items()}
for p in tqdm(pops_ev, desc="profiles"):
    th0 = TH0[p]
    zs = th0[iz]
    d_lo = max(-PROF_HALF, float(np.max(lo_p[iz] - zs)) + 1e-4)
    d_hi = min(PROF_HALF, float(np.min(hi_p[iz] - zs)) - 1e-4)
    d = np.linspace(d_lo, d_hi, N_PROF)
    TH_line = np.repeat(th0[None], N_PROF, axis=0)
    TH_line[:, iz] += d[:, None]
    n_cross = int(sum(np.sum((zs + d_lo < nd) & (zs + d_hi > nd)) for nd in (nodes if nodes is not None else [])))
    row = {"pop": p, "d": d, "n_node_crossings": n_cross}
    for mn in ("emulator", "exact"):
        L, dL = [], []
        for i in range(0, N_PROF, BATCH_EXACT):
            blk = TH_line[i:i + BATCH_EXACT]
            kk = len(blk)
            if kk < BATCH_EXACT:
                blk = np.concatenate([blk, np.repeat(blk[-1:], BATCH_EXACT - kk, axis=0)])
            l_, dl_ = B[mn]["prof"](jnp.asarray(blk, jnp.float32))
            L.append(np.asarray(l_)[:kk]), dL.append(np.asarray(dl_)[:kk])
        L, dL = np.concatenate(L).astype(float), np.concatenate(dL).astype(float)
        fit = np.polyval(np.polyfit(d, dL, 5), d)
        rough = float(np.sqrt(np.mean((dL - fit) ** 2)) / max(np.ptp(dL), 1e-30))
        row[mn] = dict(lnL=L - L[N_PROF // 2], dlnL=dL, roughness=rough)
    res4["profiles"].append(row)
    print(f"   {p:8s} shift {d_lo:+.3f}..{d_hi:+.3f} dex, {n_cross} pixel node crossings; derivative roughness emulator "
          f"{row['emulator']['roughness']:.2e}, exact {row['exact']['roughness']:.2e}; lnL range emulator "
          f"{np.ptp(row['emulator']['lnL']):.1f}, exact {np.ptp(row['exact']['lnL']):.1f}")
try:
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, len(res4["profiles"]), figsize=(3.2 * len(res4["profiles"]), 5), squeeze=False)
    for j, row in enumerate(res4["profiles"]):
        for mn, ls in (("emulator", "-"), ("exact", "--")):
            ax[0, j].plot(row["d"], row[mn]["lnL"], ls, label=mn)
            ax[1, j].plot(row["d"], row[mn]["dlnL"], ls)
        ax[0, j].set_title(row["pop"])
        ax[1, j].set_xlabel("galaxy-wide logzsol shift (dex)")
    ax[0, 0].set_ylabel("ln L - ln L(0)")
    ax[1, 0].set_ylabel("d ln L / d shift")
    ax[0, 0].legend()
    plt.tight_layout()
    plt.show()
except Exception as e:                       # plotting is optional
    print(f"(no plot: {e})")

# ---- reading guide (pre-stated heuristics, not a diagnosis) ----
dens_material = (any(abs(res4["density"][p][0]) > 2 for p in pops_ev)
                 or (RUN_ALL and np.isfinite(sd_w) and sd_w > 1))
gvals = [res4["grad"][dn]["f_cross"] if RUN_ALL else max(res4["grad"][dn]["vA"], res4["grad"][dn]["vB"])
         for dn in pairs]
gclass = "large" if max(np.abs(gvals)) >= 0.5 else "close" if max(np.abs(gvals)) <= 0.1 else "partial"
print(f"\n=== reading guide ===\n   construction valid {valid}; density discrepancy material: {dens_material}; gradient "
      f"discrepancy along the slow axes: {gclass} ({'cross-fitted share' if RUN_ALL else 'RMS ratio, benchmark'} "
      f"{np.round(gvals, 3).tolist()})")
if not RUN_ALL:
    print("   benchmark only: check the timing projection, then set RUN_ALL = True for the cross-fitted share")
res4.update(density_material=dens_material, grad_class=gclass)
with open(OUT4, "wb") as f:
    pickle.dump(res4, f)
print(f"saved {OUT4}")
