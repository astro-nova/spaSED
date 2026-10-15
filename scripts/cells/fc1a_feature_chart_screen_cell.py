# === FC1a (AGN host, beta = 1; no sampling; minutes on GPU, ~1 h on CPU): feature-chart feasibility screen ===
# todo/feature_chart_tests.md, gate FC1a. CONDITIONAL ON G2: run only once G2b's reading shows that configuration /
# start dependence survives the pooled metric (or the user decides otherwise). No solver, no transformed density.
#
# Candidate chart (handoff): y = (sigma, a, phi(c; sigma, a)), phi_p = P_p log f_p + Lambda_p c_p per pixel, built
# with map B's construction (jax_compensated._pixel_settings: prior-whitened follower bases U_p in edge-damped
# coordinates, feature rows P_p, isotropic "level" damping, stability screen), fitted on design states and frozen.
# What differs from map B: HMC would evolve (sigma, a, phi) jointly as ONE global chart (no per-link rejection;
# the GMRF cost becomes part of the potential), which needs D_c phi = A_p = P_p J_p U_p + Lambda_p invertible for
# every sigma, a and every c in R^k (a global bijection), and an inverse solve per gradient. This screen asks
# whether such a guarantee is compatible with useful compensation, before anything is built.
#
# Two charts (one consistent (a, c) split each): (i) complement a empty: every follower-eligible spatial parameter
# is a follower; (ii) complement = the spatial field leading G1'b's top between-chain (configuration) direction,
# chosen automatically from g1pb_agn_followup.pkl, its level a driver.
#
# Three kinds of output, kept separate:
#   [observed]   on held-out states and a documented probe design: per pixel min eigenvalue of sym(A0) and max
#                singular value of A0 (A0 = P J U, no damping), ||J U||, ||(J - Jbar) U||, min log flux, non-finite
#                values; which probe kind attains the extremes. A probe design is not coverage.
#   [candidate bound, NOT certified]  for a target mu (MU_TARGET, prior-whitened units: 1 = map B's prior-level damping):
#                obs : Lambda_p = max(0, mu - min_probes lam_min(sym A0_p)) -- the damping the observed points
#                      already need; a lower bound on what ANY whole-domain guarantee of this form needs;
#                B2  : sym(A0 + Lambda) >= Lambda - ||P_p|| G_p, G_p = sup ||J_p U_p||  ->  Lambda_p = mu + ||P_p|| G_p;
#                B1  : sym(A0 + Lambda) >= lam_min(sym(P Jbar U)) + Lambda - ||P_p|| D_p, D_p = sup ||(J_p - Jbar_p) U_p||
#                      ->  Lambda_p = max(0, mu - lam_min(sym(P Jbar U)) + ||P_p|| D_p)   (Jbar: mean design Jacobian).
#                B1/B2 are valid implications given the true sups; here G and D are probe maxima (assumption A1), so
#                they are LOWER estimates of what a certified B1/B2 would require. Certified bounds computed: NONE.
#                Upper bound L_p <= ||P_p|| G_p + Lambda_p (B2 form), observed L = max sigma_max(A0) + Lambda.
#   [assumptions, untested]  listed at the end of the output.
#
# Usefulness at each damping level (held-out base states, beta = 1): drivers = each free shared parameter (bijection
# coordinate u) and, for chart (ii), the complement level. Induced response dc = -(A0 + Lambda)^-1 P J_drv;
# compensated log-flux sensitivity J_drv + J U dc; data curvature (noise-weighted, pre-PSF, sum over pixels and
# bands) before and after; FULL prior curvature along the induced theta tangent (HVP of the complete log prior,
# GMRF and radial AGN prior included); usefulness = 1 - (data + prior)_compensated / (data + prior)_uncompensated.
# Core pixels (the summary region "[core]") reported separately. Projected fixed-point inverse iterations
# (c <- c - alpha (phi(c) - b), alpha = mu / L^2, q = sqrt(1 - mu^2 / L^2)) to error TOL_C from the residual of a unit
# driver step, per pixel.
#
# Pre-stated thresholds (screening heuristics, fixed before the held-out reading):
#   data-informed drivers: shared drivers with uncompensated data curvature above their median (plus the level);
#   USEFUL = 0.5 and NEGLIGIBLE = 0.2: median usefulness over data-informed drivers and base states;
#   COST_MAX = 100: 99th-percentile projected iterations; AFFECTED_MAX = 0.10: fraction of active pixels whose
#   bound damping exceeds 10x map B's default.
#   Reading per chart, at Lambda_bound = min(B1, B2) per pixel:
#     reject this construction   if usefulness < NEGLIGIBLE already at the OBSERVED requirement;
#     B1/B2 route insufficient   if < NEGLIGIBLE at Lambda_bound but >= NEGLIGIBLE at obs (unresolved: needs a
#                                sharper certificate, not a rejection of feature charts);
#     promising -> FC1b          if >= USEFUL at Lambda_bound and the cost and affected-pixel thresholds hold;
#     unresolved                 otherwise.
# Needs model (with the pilot's emulator), obs_list, sm, spatial_priors; pt_pilot_agn.pkl, g0_agn_diag.pkl,
# g1pb_agn_followup.pkl, u4_agn_plan.pkl, a3b_agn.pkl, a3b_agn_states_cold_real.npy, c2_agn_roundtrip.pkl,
# c2c_agn_relax.pkl. Saves fc1a_agn_screen.pkl.
# NOTES AFTER THE RUN (2026-10-15): (1) assumption A6 is false: usefulness peaks near map B's prior-level damping
# (larger follower responses at small damping cost more prior curvature than they save); the one-sided reading
# holds only for dampings above the peak (true for most bound dampings, not for the observed requirement).
# (2) "negative in N of N active pixels" counts roundoff around 0: deep follower tails give A0 -> 0; use the
# quantiles. (3) The "[core]" summary region is broad (1365 pixels), not only the AGN core pixel.
import pickle, time, numpy as np, jax, jax.numpy as jnp
from tqdm.auto import tqdm
import spased.fitting.jax_compensated as jc
from spased.fitting.jax_smc import summary_matrix

assert TAG == "agn"
N_FIT, N_PER_GROUP = 12, 2                     # design states (training chains); held-out base states per label
LAM_CUT, UNION_CUT, DAMPING, SCREEN_COND = 1.0, 0.5, 1.0, 100.0     # map B defaults (A1 / A3b)
MU_TARGET, TOL_C = 0.1, 1e-3
U_MAX, N_GRID, N_RS, TAILS = 6.0, 7, 16, (-30.0, -10.0, -3.0, -1.0, 1.0, 3.0, 10.0, 30.0)
USEFUL, NEGLIGIBLE, COST_MAX, AFFECTED_MAX = 0.5, 0.2, 100, 0.10
SEED, OUT = 17, "fc1a_agn_screen.pkl"
rng = np.random.default_rng(SEED)

with open(f"pt_pilot_{TAG}.pkl", "rb") as f:
    pt = pickle.load(f)
with open("g0_agn_diag.pkl", "rb") as f:
    pops = dict(pickle.load(f)["pops"])
with open("c2c_agn_relax.pkl", "rb") as f:
    C = pickle.load(f)
with open("c2_agn_roundtrip.pkl", "rb") as f:
    D2 = pickle.load(f)
rep_of = np.concatenate([[r] * (2 * D2["settings"]["N_LANE"]) for r in range(len(D2["reps"]))])
assert getattr(model, "emulator", None) is not None, "set model.emulator (the pilot's emulator)"
model.set_parameters(pt["theta_ref"])
A_sum, names = summary_matrix(model)

# ---- map B context and kernels (as A3b's b_entries) ----
lp = model.build_log_posterior_fn(obs_list, sm, spatial_priors=spatial_priors, u_ref="init")[0]
amap = pt["preconditioners"][0].get("amplitude_map")
if amap is not None:
    sqrt_w, amp_names = np.asarray(amap["sqrt_w"], float), list(amap["names"])
else:
    from spased.models.amplitude_map import spatial_response
    sqrt_w, amp_names = np.sqrt(spatial_response(obs_list, model, sm)), []
ctx = jc.scene_context(model, sm, lp.physical, sqrt_w, amplitude_names=amp_names)
kern = jc.make_kernels(ctx)
n_pix, n_fol, n_sh, K, M, dt = ctx["n_pix"], ctx["n_fol"], ctx["n_sh"], kern.K, kern.M, kern.dtype
pbi = ctx["pbi"]
ny, nx = ctx["grid_shape"]
zp, zs = jnp.zeros((n_pix, K), dt), jnp.zeros((M,), dt)
zs0 = jnp.zeros((0,), dt)                      # unbordered specs carry no shared followers
print(f"map B context: {n_pix} pixels, {n_fol} per-pixel coordinates ({ctx['fol_names']}), {n_sh} free shared "
      f"({ctx['sh_names']}), {ctx['n_band']} bands")

# core pixels: the summary region '[core]' of a follower field
core = np.zeros(n_pix, bool)
for j, sn in enumerate(names):
    if sn.endswith("[core]") and sn[:-6] in ctx["fol_fields"]:
        col = ctx["fol_fields"].index(sn[:-6])
        core |= np.asarray(A_sum[pbi[:, col], j]) > 0
        break
print(f"core pixels (summary region): {int(core.sum())}")

# ---- states: design (training chains) and held-out base states (evaluation chains), as G1'b / G2a ----
with open("u4_agn_plan.pkl", "rb") as f:
    P4 = pickle.load(f)
Wcv, cen, route = np.stack([P4["w1"], P4["w2"]], axis=1), np.asarray(P4["clusters"]), list(P4["route"])
CN = {c: "LMHPQRS"[i] for i, c in enumerate(route)}
nearest = lambda Zs: np.argmin(((Zs[..., None, :] - cen) ** 2).sum(-1), axis=-1)
with open("a3b_agn.pkl", "rb") as f:
    Sa = np.asarray(pickle.load(f)["out"]["cold_real"]["S"], float)
la = nearest(Sa[len(Sa) // 2:] @ Wcv)
maj = np.array([np.bincount(la[:, j], minlength=len(cen)).argmax() for j in range(la.shape[1])])
Xa = np.load("a3b_agn_states_cold_real.npy")[:, 1:].astype(float)
Xa = Xa[len(Xa) // 2:]
na = Xa.shape[1]
X1 = np.asarray(C["state"]["theta"], float)[1:]
lane_lab = np.full(len(X1), "?", dtype=object)
for p in ("L", "H", "M'"):
    if p in pops:
        lane_lab[np.asarray(pops[p])] = p
lo_t, hi_t = ctx["lo"], ctx["hi"]
clip = lambda X: np.clip(X, np.where(np.isfinite(lo_t), lo_t + 1e-6 * (hi_t - lo_t), -np.inf),
                         np.where(np.isfinite(hi_t), hi_t - 1e-6 * (hi_t - lo_t), np.inf))
a_tr, a_ev = np.flatnonzero(np.arange(na) % 2 == 0), np.flatnonzero(np.arange(na) % 2 == 1)
l_tr, l_ev = np.flatnonzero(rep_of == 0), np.flatnonzero(rep_of == 1)
design = np.concatenate([Xa[np.linspace(0, len(Xa) - 1, 2).astype(int)][:, a_tr].reshape(-1, Xa.shape[-1])
                         [rng.choice(2 * len(a_tr), N_FIT - 4, replace=False)],
                         X1[rng.choice(l_tr, 4, replace=False)]])
base, base_lab = [], []
for g, rows in ([(f"A3b {CN.get(c, c)}", [(Xa[-1, j]) for j in a_ev if maj[j] == c]) for c in sorted(set(maj))]
                + [(f"C2c {p}", [X1[l] for l in l_ev if lane_lab[l] == p]) for p in ("L", "M'", "H")]):
    pick = rng.permutation(len(rows))[:N_PER_GROUP]
    base += [rows[i] for i in pick]
    base_lab += [g] * len(pick)
design, base = clip(np.asarray(design)), clip(np.asarray(base))
print(f"design states {len(design)} (training split); held-out base states {len(base)}: "
      + ", ".join(f"{g} {base_lab.count(g)}" for g in dict.fromkeys(base_lab))
      + "  [ancestry: C2 lanes started from A3b states, so the split separates chains, not ancestry]")

# ---- chart (ii): the complement field, chosen from G1'b (top pooled between-chain direction) ----
charts = [("i: no complement", None)]
try:
    with open("g1pb_agn_followup.pkl", "rb") as f:
        dirs = pickle.load(f)["dirs"]
    tag = next(t for t in dirs if t.endswith("pooled"))
    lead = dirs[tag]["rows"][0]["blocks"][0][0].split("[")[0]
    if ctx["fol_fields"].count(lead) == 1:
        charts.append((f"ii: complement {lead} (G1'b top configuration direction)", lead))
    else:
        print(f"chart (ii) skipped: {lead!r} is not a single-component follower field")
except (FileNotFoundError, StopIteration, KeyError, IndexError) as err:
    print(f"chart (ii) skipped ({err!r})")

t_call = []


def timed(f, *a):
    t0 = time.time()
    out = jax.tree_util.tree_map(np.asarray, f(*a))
    t_call.append(time.time() - t0)
    return out


def act_blocks(A, act, fill):
    """Pixel blocks with inactive rows/columns neutralised (diagonal = fill, off-diagonal 0)."""
    m = (act[:, :, None] > 0) & (act[:, None, :] > 0)
    return np.where(m, A, np.where(np.eye(K, dtype=bool)[None], fill, 0.0))


res = {"settings": dict(N_FIT=N_FIT, MU_TARGET=MU_TARGET, DAMPING=DAMPING, SCREEN_COND=SCREEN_COND, U_MAX=U_MAX,
                        N_GRID=N_GRID, N_RS=N_RS, TAILS=TAILS, thresholds=(USEFUL, NEGLIGIBLE, COST_MAX, AFFECTED_MAX)),
       "charts": {}}
for cname, comp_field in charts:
    print(f"\n==================== chart {cname} ====================")
    ccol = None if comp_field is None else ctx["fol_fields"].index(comp_field)
    drv = [] if ccol is None else [ccol]
    t0 = time.time()
    pix = jc._pixel_settings(kern, design, 1.0, drv, LAM_CUT, UNION_CUT, DAMPING, SCREEN_COND, "level")
    act = pix["act"]
    print(f"map B settings from {len(design)} design states ({time.time() - t0:.0f} s): followers per pixel k_p "
          f"histogram {np.bincount(pix['n_act'], minlength=n_fol + 1).tolist()}; {pix['n_screened']} directions removed "
          f"by the stability screen (cond > {SCREEN_COND:g}); damping {DAMPING:g} (prior level); core pixels k_p "
          f"{np.bincount(pix['n_act'][core], minlength=n_fol + 1).tolist()}")
    drv_col = np.zeros(n_fol)
    pattern = np.zeros(n_pix)
    if ccol is not None:
        drv_col[ccol], pattern[:] = 1.0, 1.0
    common = dict(U=pix["U"], P=pix["P"], act=act, damp=np.zeros_like(pix["damp"]), drv_col=drv_col, pattern=pattern)
    sp0 = jc._spec(kern, bordered=False, **common)
    spB = jc._spec(kern, Us=np.eye(n_sh, M), **common)
    Pn = np.linalg.norm(pix["P"], ord=2, axis=(1, 2))                      # ||P_p||_2
    # mean design Jacobian Jbar (in the frozen U)
    Jbar = np.mean([timed(kern.factors_at, jnp.asarray(th, dt), sp0)["Jp"] for th in design], axis=0)
    A_ref = np.einsum("pkb,pbj->pkj", pix["P"], Jbar)
    lam_ref = np.linalg.eigvalsh(act_blocks(0.5 * (A_ref + np.swapaxes(A_ref, 1, 2)), act, 1e30)).min(1)

    # ---- [observed] probes on the held-out base states ----
    obs_min = np.full(n_pix, np.inf)
    obs_min_kind = np.full(n_pix, "", dtype=object)
    obs_L, G, Dv = np.zeros(n_pix), np.zeros(n_pix), np.zeros(n_pix)
    minlog, n_nonfinite, n_probe = np.full(n_pix, np.inf), 0, {}

    def probe(th, kind):
        global n_nonfinite
        fac = timed(kern.factors_at, jnp.asarray(th, dt), sp0)
        A0 = fac["A"] - np.eye(K)[None] * (1.0 - act)[:, :, None]          # remove the inactive identity
        if not (np.all(np.isfinite(A0)) and np.all(np.isfinite(fac["Jp"]))):
            n_nonfinite += 1
            return
        lm = np.linalg.eigvalsh(act_blocks(0.5 * (A0 + np.swapaxes(A0, 1, 2)), act, 1e30)).min(1)
        better = lm < obs_min
        obs_min[better], obs_min_kind[better] = lm[better], kind
        obs_L[:] = np.maximum(obs_L, np.linalg.norm(act_blocks(A0, act, 0.0), ord=2, axis=(1, 2)))
        JU = fac["Jp"] * act[:, None, :]
        G[:] = np.maximum(G, np.linalg.norm(JU, ord=2, axis=(1, 2)))
        Dv[:] = np.maximum(Dv, np.linalg.norm((fac["Jp"] - Jbar) * act[:, None, :], ord=2, axis=(1, 2)))
        minlog[:] = np.minimum(minlog, fac["l"].min(1))
        n_probe[kind] = n_probe.get(kind, 0) + 1

    shi = ctx["shi"]
    n0 = len(t_call)
    for b, th in enumerate(tqdm(base, desc=f"probes ({cname[:2]})")):
        probe(th, "base")
        for i in range(n_sh):                                              # one-at-a-time shared sweeps (u)
            for u in np.linspace(-U_MAX, U_MAX, N_GRID):
                t2 = th.copy()
                t2[shi[i]] = (float(jc._bij_x(u, ctx["sh_lo"][i], ctx["sh_hi"][i], ctx["sh_fin"][i]))
                              if ctx["sh_fin"][i] else th[shi[i]] + u * ctx["sh_scale"][i])
                probe(clip(t2[None])[0], "shared grid")
        for _ in range(N_RS):                                              # joint random shared draws (u)
            uu = rng.uniform(-U_MAX, U_MAX, n_sh)
            t2 = th.copy()
            t2[shi] = np.where(ctx["sh_fin"], np.asarray(jc._bij_x(uu, ctx["sh_lo"], ctx["sh_hi"], ctx["sh_fin"])),
                               th[shi] + uu * ctx["sh_scale"])
            probe(clip(t2[None])[0], "shared random")
        for k in range(K):                                                 # follower tails, all pixels at once
            for t in TAILS:
                cp = np.zeros((n_pix, K))
                cp[:, k] = t
                probe(np.asarray(kern.theta_of(jnp.asarray(th, dt), 0.0, jnp.asarray(cp, dt), zs0, sp0), float),
                      "follower tail")
        if ccol is not None:                                               # complement level sweep
            for h in np.linspace(-U_MAX, U_MAX, N_GRID):
                probe(np.asarray(kern.theta_of(jnp.asarray(th, dt), float(h), zp, zs0, sp0), float), "complement level")
        if b == 0:
            per = len(t_call) - n0
            print(f"   {per} probes per base state, {np.median(t_call[n0:]):.2f} s each; projected "
                  f"{np.median(t_call[n0:]) * per * len(base) / 60:.1f} min of probes for this chart")
    on = act.sum(1) > 0
    print(f"[observed] {sum(n_probe.values())} probes ({n_probe}); non-finite factor evaluations {n_nonfinite}; "
          f"shared u in [-{U_MAX:g}, {U_MAX:g}] (one-at-a-time grid of {N_GRID}, {N_RS} joint draws), follower tails "
          f"{TAILS} (z units, prior-whitened), {len(base)} base states")
    q_ = lambda x: np.round(np.percentile(x[on], [1, 10, 50, 90, 99]), 3).tolist()
    print(f"   min lam(sym A0) per active pixel, quantiles 1/10/50/90/99%: {q_(obs_min)}; negative in "
          f"{int(np.sum(obs_min[on] < 0))} of {int(on.sum())} active pixels (core {int(np.sum(obs_min[on & core] < 0))})")
    kinds = {k_: int(np.sum(obs_min_kind[on] == k_)) for k_ in n_probe}
    print(f"   probe kind attaining each pixel's minimum: {kinds}")
    print(f"   max sigma(A0): {q_(obs_L)}; ||J U|| sup over probes G: {q_(G)}; ||(J - Jbar) U|| sup D: {q_(Dv)}; "
          f"||P||: {q_(Pn)}; min log flux over probes: {np.min(minlog):.1f} (pixel quantile 1% "
          f"{np.percentile(minlog[on], 1):.1f})")
    worst = np.argsort(np.where(on, obs_min, np.inf))[:5]
    print("   worst pixels (row, col, k_p, core, min lam, kind): "
          + "; ".join(f"({p // nx}, {p % nx}, {int(pix['n_act'][p])}, {bool(core[p])}, {obs_min[p]:.3g}, "
                      f"{obs_min_kind[p]})" for p in worst))

    # ---- damping levels: observed requirement and the two candidate bounds (probe sups: NOT certified) ----
    lam_default = np.full(n_pix, DAMPING)
    lam_obs = np.maximum(0.0, MU_TARGET - obs_min)
    lam_B2 = MU_TARGET + Pn * G
    lam_B1 = np.maximum(0.0, MU_TARGET - lam_ref + Pn * Dv)
    lam_bound = np.minimum(lam_B1, lam_B2)
    levels = {"Lambda->0 (1e-6)": np.full(n_pix, 1e-6), f"map B default ({DAMPING:g})": lam_default,
              "observed requirement": lam_obs, "B1 (probe sup)": lam_B1, "B2 (probe sup)": lam_B2,
              "bound = min(B1, B2)": lam_bound}
    print(f"[candidate bound, NOT certified] required damping per active pixel (mu = {MU_TARGET:g}), quantiles "
          f"1/10/50/90/99%:")
    for ln in ("observed requirement", "B1 (probe sup)", "B2 (probe sup)", "bound = min(B1, B2)"):
        print(f"   {ln:22s}: {q_(levels[ln])}; > 10x map B default in {np.mean(levels[ln][on] > 10 * DAMPING):.0%} "
              f"of active pixels (core {np.mean(levels[ln][on & core] > 10 * DAMPING) if (on & core).any() else 0:.0%})")

    # ---- usefulness and projected iterations at each level (held-out base states) ----
    use = {ln: [] for ln in levels}
    D_uncs = []
    use_core = {ln: [] for ln in levels}
    iters = {ln: [] for ln in levels}
    for th in tqdm(base, desc=f"compensation ({cname[:2]})"):
        thj = jnp.asarray(th, dt)
        fac = timed(kern.factors_at, thj, spB)
        A0 = fac["A"] - np.eye(K)[None] * (1.0 - act)[:, :, None]
        Jp, fh = fac["Jp"], fac["fh"]
        Js = fac["Js"][..., :n_sh]                                         # d log f / d u_shared
        Jd = [Js[..., i] for i in range(n_sh)]
        dnames = list(ctx["sh_names"])
        if ccol is not None:
            f_l = lambda h: jnp.log(jnp.maximum(kern.flux(kern.theta_of(thj, h, zp, zs0, sp0)), 1e-37))
            Jd.append(np.asarray(jax.jvp(f_l, (jnp.asarray(0.0, dt),), (jnp.asarray(1.0, dt),))[1], float))
            dnames.append(f"{comp_field} level")
        Jd = np.stack(Jd)                                                  # (n_drv, n_pix, n_band)
        PJd = np.einsum("pkb,dpb->dpk", pix["P"], Jd)
        D_unc = np.sum((fh[None] * Jd) ** 2, axis=(1, 2))
        D_unc_core = np.sum((fh[None, core] * Jd[:, core]) ** 2, axis=(1, 2))
        D_uncs.append(D_unc)

        def tangents(dc):
            """theta tangents of each driver with its follower response dc (n_drv, n_pix, K)."""
            T = []
            for d in range(len(dnames)):
                if d < n_sh:
                    es = np.zeros((1, M))
                    es[0, d] = 1.0
                    T.append(np.asarray(kern.theta_tangents(thj, spB, jnp.asarray(dc[d:d + 1], dt),
                                                            jnp.asarray(es, dt)), float)[0])
                else:
                    g = lambda h, d=d: kern.theta_of(thj, h, h * jnp.asarray(dc[d], dt), zs0, sp0)
                    T.append(np.asarray(jax.jvp(g, (jnp.asarray(0.0, dt),), (jnp.asarray(1.0, dt),))[1], float))
            return np.stack(T)

        Hp_unc = np.diag(np.asarray(kern.prior_curv_along(thj, jnp.asarray(tangents(np.zeros((len(dnames), n_pix, K))), dt)), float))
        tot_unc = D_unc + Hp_unc
        for ln, lam in levels.items():
            Al = A0 + np.eye(K)[None] * (lam[:, None] * act + (1.0 - act))[:, :, None]
            dc = -np.einsum("pkj,dpj->dpk", np.linalg.inv(Al), PJd) * act[None]
            comp = Jd + np.einsum("pbk,dpk->dpb", Jp, dc)
            D_c = np.sum((fh[None] * comp) ** 2, axis=(1, 2))
            D_c_core = np.sum((fh[None, core] * comp[:, core]) ** 2, axis=(1, 2))
            Hp_c = np.diag(np.asarray(kern.prior_curv_along(thj, jnp.asarray(tangents(dc), dt)), float))
            use[ln].append(1.0 - (D_c + Hp_c) / np.maximum(tot_unc, 1e-30))
            use_core[ln].append(1.0 - D_c_core / np.maximum(D_unc_core, 1e-30) if core.any()
                                else np.full(len(dnames), np.nan))
            # projected fixed-point iterations: mu, L per pixel at this level (observed min/max for obs-type
            # levels; the bound's own mu and L for B1 / B2 / bound), residual of a unit driver step
            if ln in ("B1 (probe sup)", "B2 (probe sup)", "bound = min(B1, B2)"):
                mu, L = np.full(n_pix, MU_TARGET), Pn * G + lam
            else:
                mu, L = obs_min + lam, obs_L + lam
            r0 = np.max(np.linalg.norm(PJd, axis=2), axis=0)
            ok = on & (mu > 0) & (L > 0)
            qf = np.sqrt(np.clip(1.0 - (mu / np.where(L > 0, L, 1.0)) ** 2, 0.0, 1.0 - 1e-16))
            n_it = np.where(ok, np.ceil(np.log(np.maximum(TOL_C * mu / np.maximum(r0, 1e-30), 1e-300))
                                        / np.log(np.where(qf > 0, qf, 1e-300))), np.nan)
            n_it = np.where(ok & (r0 <= TOL_C * mu), 0.0, n_it)
            n_it = np.where(on & ~ok, np.inf, n_it)                         # no strong monotonicity: no contraction
            iters[ln].append(n_it[on])
    U_med = {ln: np.median(np.stack(v), axis=0) for ln, v in use.items()}  # (n_drv,) median over base states
    informed = np.zeros(len(dnames), bool)
    D_med = np.median(np.stack(D_uncs), axis=0)
    informed[:n_sh] = D_med[:n_sh] >= np.median(D_med[:n_sh])
    informed[n_sh:] = True
    print("usefulness 1 - (data + prior)_comp / (data + prior)_uncomp per driver (median over base states); "
          "data-informed drivers marked *:")
    print("   " + " | ".join(f"{'*' if informed[d] else ' '}{dnames[d]}" for d in range(len(dnames))))
    summary = {}
    for ln in levels:
        it = np.concatenate(iters[ln])
        p99 = np.nanpercentile(np.where(np.isfinite(it), it, 1e300), 99)
        summary[ln] = dict(useful=float(np.median(U_med[ln][informed])),
                           core_data=float(np.median(np.stack(use_core[ln])[:, informed])), iters_p99=float(p99),
                           iters_median=float(np.nanmedian(np.where(np.isfinite(it), it, np.nan))),
                           no_contraction=float(np.mean(~np.isfinite(it))))
        print(f"   {ln:22s}: " + " | ".join(f"{U_med[ln][d]:+.2f}" for d in range(len(dnames)))
              + f"  -> median informed {summary[ln]['useful']:+.2f}; core data-only {summary[ln]['core_data']:+.2f}; "
              f"projected iterations median {summary[ln]['iters_median']:.0f}, 99% "
              + (f"{p99:.3g}" if p99 < 1e299 else "inf") + f", no contraction in {summary[ln]['no_contraction']:.0%} "
              "of active pixel-states")

    # ---- reading (pre-stated) ----
    u_obs, u_bnd = summary["observed requirement"]["useful"], summary["bound = min(B1, B2)"]["useful"]
    aff = float(np.mean(lam_bound[on] > 10 * DAMPING))
    cost_ok = summary["bound = min(B1, B2)"]["iters_p99"] <= COST_MAX
    if u_obs < NEGLIGIBLE:
        verdict = "REJECT this construction (useful compensation negligible at the observed requirement)"
    elif u_bnd < NEGLIGIBLE:
        verdict = "B1/B2 route insufficient: UNRESOLVED (needs a sharper certificate; not a rejection of feature charts)"
    elif u_bnd >= USEFUL and cost_ok and aff <= AFFECTED_MAX:
        verdict = "PROMISING -> FC1b (a genuine whole-domain certificate is still required)"
    else:
        verdict = "UNRESOLVED (between thresholds)"
    print(f"reading: usefulness at observed requirement {u_obs:+.2f}, at bound {u_bnd:+.2f}; affected pixels {aff:.0%} "
          f"(max {AFFECTED_MAX:.0%}); 99% iterations at bound {summary['bound = min(B1, B2)']['iters_p99']:.3g} "
          f"(max {COST_MAX}) -> {verdict}")
    res["charts"][cname] = dict(complement=comp_field, k_hist=np.bincount(pix["n_act"], minlength=n_fol + 1),
                                n_screened=pix["n_screened"], obs_min=obs_min, obs_min_kind=obs_min_kind, obs_L=obs_L,
                                G=G, D=Dv, Pn=Pn, lam_ref=lam_ref, levels=levels, usefulness=U_med, informed=informed,
                                drivers=dnames, summary=summary, n_probe=n_probe, n_nonfinite=n_nonfinite,
                                verdict=verdict)

print("""
[certificates] none computed: B1 / B2 use probe maxima; FC1b needs genuine derivative enclosures.
[assumptions, untested]
  A1 probe maxima stand in for whole-domain sups (G, D): lower estimates; a certified bound needs >= this damping.
  A2 the likelihood emulator's fluxes stand in for the chart's separate smooth surrogate (not yet defined).
  A3 coverage: one-at-a-time shared grids, joint random shared draws, single-follower tails at all pixels; no joint
     follower x shared grid; shared u beyond +-U_MAX and table extrapolation behaviour only as far as probed.
  A4 design and held-out states are separated by chain, not by ancestry (C2 lanes started from A3b states).
  A5 isotropic damping per pixel in the prior-whitened follower coordinates (map B "level"); other forms untested.
  A6 usefulness decreasing in the damping (so lower-estimated damping gives an upper estimate of usefulness).
  A7 float32 throughout; projected iterations ignore roundoff accumulation.
  A8 pixel blocks independent given (sigma, a): the PSF acts after the features, so D_c phi is block diagonal.""")
with open(OUT, "wb") as f:
    pickle.dump(res, f)
print(f"saved {OUT}; {len(t_call)} factor calls, {np.sum(t_call) / 60:.1f} min in them")
