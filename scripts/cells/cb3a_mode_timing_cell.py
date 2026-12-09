# === CB3a (AGN host, beta = 1; bounded GPU jobs): conditional-mode timing, then the route continuation / fold check ===
# Plan CB (design todo/collective_block_design.md; user order: CB1, then the timing of one conditional-mode solve, then
# the fold check; reviewer notes 2026-10-15 folded in). r*(b) = argmax_r log pi(b, r), a ~16k-dimensional solve, b fixed.
# Construction (same block as CB1): b = A u_bare, A = (H^T H)^-1 H^T, H = (D, 27) block patterns in bare u (shared unit
# vectors + radial hats per field); r = u_bare - H b (fixed linear decomposition, constant Jacobian). Density: the pilot's
# beta = 1 HMC density in the frozen metric's z (sampler coordinates, log-Jacobian included; the mode at fixed b is the
# same point in any linear coordinates). In z, b(z) = A' z + const (A' = A M, M the linear part of z -> u_bare, by vjp);
# the fixed-b set is z0 + null(A'), so each solve is L-BFGS (scipy, as run_jax_optimize) on z = z0 + P_N rho.
# Route (reviewer): piecewise linear in b, L -> M -> H, t in [0, 2]: t = 0 the b of a stored A3b L state, t = 1 the A3b M
# mean b, t = 2 the b of a stored A3b H state. The 1.6 dex level jump sits in the M -> H segment.
# TIMING_ONLY = True: a warm solve at the L state's own b and N_TIME continuation steps; per-solve cost and projections.
# TIMING_ONLY = False: the full route in BOTH directions (forward from the L state, backward from the H state), each warm-
#   started at its state and continued step by step from the previous mode; adaptive steps in t (grow x1.5 after a smooth
#   step, halve and retry where the residual jump |P_N dz*| / SD_Z exceeds JUMP; stop below DT_MIN and record a jump);
#   solves land exactly on the CHECK points, where forward and backward modes are compared.
# Recorded per step: t, conditional ln pi with its prior and likelihood parts, |dr*| in conditional sds (SD_Z = the bulk
# z sd, sqrt 1.85, G1'b/G2a), L-BFGS iterations and evaluations, the final projected gradient (max component; in z one
# unit of gradient ~ one conditional sd of offset; float32 limits it), the constraint drift, seconds.
# Reading (descriptive; pre-stated): at a checkpoint, forward and backward modes more than max(FOLD_SD, 3 x the measured
# convergence-noise floor) conditional sds apart (both runs stopped normally) = two conditional modes at the same b =
# the fold signature; a stop below DT_MIN = a jump in r*(b). The floor: a re-solve at each start from the mode perturbed
# by FLOOR_SD sd in the null space (float32 L-BFGS stops at max |proj grad| ~0.06-0.2, which over 16k dims adds up).
# Timing (first version of this cell, 2026-10-15): warm solve 1.5 s (102 it, 11 ms per gradient); continuation steps of
# 5% of L -> H 0.5-0.7 s; L state -> its mode: ln pi +7974 and |dz| 170, i.e. D/2 = 8198 and sqrt(D) sd = 174 for
# Gaussian residuals (consistent).
# Neither a fold nor its absence is a posterior statement; folds mean m cannot carry chains across (design, step 3a).
# Needs model (with the pilot's emulator), obs_list, sm, spatial_priors; pt_pilot_agn.pkl, c2c_agn_relax.pkl,
# u4_agn_plan.pkl, a3b_agn.pkl, g2ap_agn_zg.npz. Saves cb3a_agn_modes.pkl (timing) / cb3a_agn_route.pkl (route).
import pickle, time, numpy as np, jax, jax.numpy as jnp
from scipy.optimize import minimize
from tqdm.auto import tqdm
import spased.dev.jax_pt_dev as jpt
from spased.fitting.prior_draws import _as_prior_set
from spased.fitting.jax_sampling import radial_pattern_fields

assert TAG == "agn"
TIMING_ONLY = False                # the timing ran (first version, 2026-10-15): ~0.5-0.7 s per continuation step
MAXITER, GTOL, N_TIME, SEED6 = 2000, 1e-2, 2, 31
DT0, DT_MAX, DT_MIN, JUMP, FOLD_SD, FLOOR_SD = 0.05, 0.2, 0.005, 5.0, 3.0, 0.5
CHECK = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0)
SD_Z, BUDGET_MIN = np.sqrt(1.85), 90
OUT6 = "cb3a_agn_modes.pkl" if TIMING_ONLY else "cb3a_agn_route.pkl"
rng6 = np.random.default_rng(SEED6)

with open(f"pt_pilot_{TAG}.pkl", "rb") as f:
    pt = pickle.load(f)
with open("c2c_agn_relax.pkl", "rb") as f:
    C = pickle.load(f)
zg = np.load("g2ap_agn_zg.npz")
Z = zg["Z"].astype(np.float64)
is_a = zg["is_a"].astype(bool)
D6 = Z.shape[1]
assert getattr(model, "emulator", None) is not None, "set model.emulator (the pilot's emulator) first"
model.set_parameters(pt["theta_ref"])
lay, tix = model.layout, model.theta_index

# ---- A3b labels of the stored states (as CB1) ----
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
lab_a = np.repeat([CN.get(c, c) for c in maj], ka)                     # rows 0 .. na*ka-1 of Z

# ---- band, metric and the block ----
pc = pt["preconditioners"][int(np.asarray(C["band_of_slot"])[1])]
lp, con, uncon = model.build_log_posterior_fn(
    obs_list, sm, spatial_priors=_as_prior_set(spatial_priors), mass_chol=pc.get("mass_chol"),
    shared_coupling=pc.get("shared_coupling"), coarse_correction=pc.get("coarse_correction"),
    amplitude_map=pc.get("amplitude_map"), u_ref="init")
sg0, U0, s0 = (np.asarray(C["state"]["metric"][k], np.float32)[1] for k in ("sig", "U", "s"))
fwd0, inv0 = jpt._metric_maps(jnp.asarray(sg0), jnp.asarray(U0), jnp.asarray(s0))
hats = [h for tag, h in radial_pattern_fields(model) if tag != "const"]
cols = []
for name in lay.shared_names:
    if name in tix:
        for j in range(tix[name].start, tix[name].stop):
            d = np.zeros(D6)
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
                d = np.zeros(D6)
                d[tix[name]] = field.reshape(-1)
                cols.append(d)
H = np.asarray(cols).T                                                  # (D, n_b)
A = np.linalg.solve(H.T @ H, H.T)                                       # (n_b, D): b = A u_bare
n_b = H.shape[1]
z_to_ub = lambda z: uncon.z_to_u(fwd0(z))                               # metric z -> bare u (affine)
_, vjp_fn = jax.vjp(z_to_ub, jnp.zeros(D6, jnp.float32))
Ap = np.stack([np.asarray(vjp_fn(jnp.asarray(a, jnp.float32))[0], float) for a in tqdm(A, desc="A' rows")])
Gi = np.linalg.inv(Ap @ Ap.T)
P_N = lambda v: v - Ap.T @ (Gi @ (Ap @ v))
b_of = jax.jit(z_to_ub)
b_fn = lambda z: A @ np.asarray(b_of(jnp.asarray(z, jnp.float32)), float)
vg = jax.jit(jax.value_and_grad(lambda z: sum(lp.log_prior_and_likelihood(fwd0(z)))))
parts = jax.jit(lambda z: lp.log_prior_and_likelihood(fwd0(z)))
print(f"block {n_b} dims; cond(A' A'^T) {np.linalg.cond(Ap @ Ap.T):.3g}")


def solve(z_start, b_target, desc):
    """Conditional mode with b fixed: L-BFGS over rho, z = z_start + P_N rho."""
    f0 = float(vg(jnp.asarray(z_start, jnp.float32))[0])
    n_eval = [0]

    def obj(rho):
        v, g = vg(jnp.asarray(z_start + P_N(rho), jnp.float32))
        n_eval[0] += 1
        return -(float(v) - f0), -P_N(np.asarray(g, float))

    t0 = time.time()
    with tqdm(total=MAXITER, desc=desc, leave=False) as bar:
        r = minimize(obj, np.zeros(D6), jac=True, method="L-BFGS-B", callback=lambda x: bar.update(1),
                     options=dict(maxiter=MAXITER, gtol=GTOL, ftol=1e-10, maxcor=20))
    dt = time.time() - t0
    z_star = z_start + P_N(r.x)
    _, g = vg(jnp.asarray(z_star, jnp.float32))
    a, v = (float(x) for x in parts(jnp.asarray(z_star, jnp.float32)))
    return dict(seconds=dt, iterations=int(r.nit), evals=n_eval[0], gain=float(-r.fun), lnp=a + v, prior=a, lnl=v,
                grad_max=float(np.max(np.abs(P_N(np.asarray(g, float))))), drift=float(np.max(np.abs(b_fn(z_star) - b_target))),
                converged=bool(r.success), message=str(r.message), z=z_star)


def show(desc, o, extra=""):
    print(f"   {desc}: {o['iterations']} it, {o['evals']} evals, {o['seconds']:.1f} s "
          f"({o['seconds'] / max(o['evals'], 1) * 1e3:.0f} ms each); ln pi {o['lnp']:.2f} (prior {o['prior']:.2f}, "
          f"lnL {o['lnl']:.2f}); gain {o['gain']:.2f}; max |proj grad| {o['grad_max']:.1e}; b drift {o['drift']:.1e}"
          f"{extra}; {o['message']}")


vg(jnp.asarray(Z[0], jnp.float32))[0].block_until_ready()             # compile before any clock
parts(jnp.asarray(Z[0], jnp.float32))[0].block_until_ready()
iL = int(rng6.choice(np.flatnonzero(lab_a == "L")))
iH = int(rng6.choice(np.flatnonzero(lab_a == "H")))
bL, bH = b_fn(Z[iL]), b_fn(Z[iH])
bM = np.mean([b_fn(Z[i]) for i in np.flatnonzero(lab_a == "M")], axis=0)
b_at = lambda t: (bL + t * (bM - bL)) if t <= 1 else (bM + (t - 1) * (bH - bM))
print(f"route: A3b L state {iL} -> A3b M mean -> A3b H state {iH}; |b_M - b_L| {np.linalg.norm(bM - bL):.2f}, "
      f"|b_H - b_M| {np.linalg.norm(bH - bM):.2f} (bare-u units)")


def shift_to(z, b_old, b_new):
    """Minimum-norm z shift onto the new b (the residual is carried over)."""
    return z + Ap.T @ (Gi @ (b_new - b_old))


if TIMING_ONLY:
    res6 = {"settings": dict(MAXITER=MAXITER, GTOL=GTOL, N_TIME=N_TIME, DT0=DT0), "solves": []}
    o = solve(Z[iL], bL, "solve 0 (A3b L state, warm)")
    show("solve 0 (A3b L state, warm)", o)
    res6["solves"].append({k: v for k, v in o.items() if k != "z"})
    z_prev, t_prev = o["z"], 0.0
    for k in range(1, N_TIME + 1):
        t = k * DT0
        ok = solve(shift_to(z_prev, b_at(t_prev), b_at(t)), b_at(t), f"continuation t = {t:.2f}")
        jump = float(np.linalg.norm(P_N(ok["z"] - z_prev)) / SD_Z)
        show(f"continuation t = {t:.2f}", ok, f"; |dr*| {jump:.2f} sd")
        res6["solves"].append(dict({k_: v for k_, v in ok.items() if k_ != "z"}, jump=jump))
        z_prev, t_prev = ok["z"], t
    t_step = float(np.mean([s["seconds"] for s in res6["solves"][1:]]))
    n_steps = 2 * (2.0 / DT0)                                          # both directions at the base step
    res6["projection"] = dict(step_seconds=t_step, route_both_minutes=n_steps * t_step / 60)
    print(f"\nprojected: one continuation step {t_step:.1f} s; the full route in both directions at the base step "
          f"(~{int(n_steps)} steps) ~{n_steps * t_step / 60:.1f} min (adaptive steps change this); budget {BUDGET_MIN} min")
else:
    t_call = time.time()

    def run(direction):
        """Continuation along the route from one end; returns the step log and the modes at the checkpoints."""
        if direction == "forward":
            z0, t0, t_end, sgn = Z[iL], 0.0, 2.0, 1.0
        else:
            z0, t0, t_end, sgn = Z[iH], 2.0, 0.0, -1.0
        o = solve(z0, b_at(t0), f"{direction}: start t = {t0:.2f}")
        show(f"{direction}: start t = {t0:.2f}", o)
        # convergence-noise floor: re-solve at the same b from the mode perturbed by FLOOR_SD in the null space
        o2 = solve(o["z"] + P_N(FLOOR_SD * rng6.standard_normal(D6)), b_at(t0), f"{direction}: floor re-solve")
        floor[direction] = float(np.linalg.norm(o2["z"] - o["z"]) / SD_Z)
        print(f"   {direction}: convergence-noise floor {floor[direction]:.2f} sd (ln pi difference "
              f"{o2['lnp'] - o['lnp']:+.3f})")
        log, at_check = [dict({k: v for k, v in o.items() if k != "z"}, t=t0, jump=0.0)], {t0: o}
        z_prev, t_prev, dt = o["z"], t0, DT0
        checks = sorted([c for c in CHECK if sgn * (c - t0) > 0], key=lambda c: sgn * c)
        while sgn * (t_end - t_prev) > 1e-9:
            if (time.time() - t_call) / 60 > BUDGET_MIN:
                print(f"   {direction}: stopped by the {BUDGET_MIN}-min budget at t = {t_prev:.3f}")
                break
            t = t_prev + sgn * dt
            nxt = next((c for c in checks if sgn * (c - t_prev) > 1e-9), t_end)
            if sgn * (t - nxt) > 0:
                t = nxt                                                  # land exactly on the next checkpoint
            ok = solve(shift_to(z_prev, b_at(t_prev), b_at(t)), b_at(t), f"{direction} t = {t:.3f}")
            jump = float(np.linalg.norm(P_N(ok["z"] - z_prev)) / SD_Z)
            if jump > JUMP and dt > DT_MIN:
                dt /= 2
                print(f"   {direction}: |dr*| {jump:.1f} sd at t = {t:.3f}; step halved to {dt:.4f}")
                continue
            if jump > JUMP:
                print(f"   {direction}: JUMP in r*(b) at t = {t:.3f} (|dr*| {jump:.1f} sd at the minimum step)")
            show(f"{direction} t = {t:.3f}", ok, f"; |dr*| {jump:.2f} sd")
            log.append(dict({k: v for k, v in ok.items() if k != "z"}, t=t, jump=jump, forced=jump > JUMP))
            if any(abs(t - c) < 1e-9 for c in CHECK):
                at_check[round(t, 6)] = ok
            z_prev, t_prev = ok["z"], t
            dt = min(DT_MAX, dt * 1.5) if jump < JUMP / 2 else dt
        return log, at_check

    res6 = {"settings": dict(MAXITER=MAXITER, GTOL=GTOL, DT0=DT0, DT_MAX=DT_MAX, DT_MIN=DT_MIN, JUMP=JUMP,
                             FOLD_SD=FOLD_SD, FLOOR_SD=FLOOR_SD, CHECK=CHECK, iL=iL, iH=iH), "runs": {}}
    modes, floor = {}, {}
    for direction in ("forward", "backward"):
        log, at_check = run(direction)
        res6["runs"][direction] = log
        modes[direction] = at_check
    fold_thr = max(FOLD_SD, 3 * max(floor.values()))
    res6["floor"], res6["fold_threshold"] = floor, fold_thr
    print(f"\n=== forward vs backward modes at the checkpoints (fold signature: > {fold_thr:.2f} sd apart = max(FOLD_SD, "
          f"3 x the convergence floor), both runs stopped normally) ===")
    res6["compare"] = []
    for c in CHECK:
        f_, b_ = modes["forward"].get(round(c, 6)), modes["backward"].get(round(c, 6))
        if f_ is None or b_ is None:
            continue
        sep = float(np.linalg.norm(f_["z"] - b_["z"]) / SD_Z)
        fold = sep > fold_thr and f_["converged"] and b_["converged"]
        res6["compare"].append(dict(t=c, sep=sep, dlnp=f_["lnp"] - b_["lnp"], dprior=f_["prior"] - b_["prior"],
                                    dlnl=f_["lnl"] - b_["lnl"], fold=fold))
        print(f"   t = {c:.2f}: separation {sep:.2f} sd; ln pi forward - backward {f_['lnp'] - b_['lnp']:+.2f} "
              f"(prior {f_['prior'] - b_['prior']:+.2f}, lnL {f_['lnl'] - b_['lnl']:+.2f}){'  <- FOLD SIGNATURE' if fold else ''}")
    jumps = [(d, s["t"]) for d, lg in res6["runs"].items() for s in lg if s.get("forced")]
    n_fold = sum(r["fold"] for r in res6["compare"])
    print(f"\n=== reading (descriptive) ===\n   checkpoints with a fold signature: {n_fold} of {len(res6['compare'])}; "
          f"forced jumps in r*(b): {jumps if jumps else 'none'}; total {(time.time() - t_call) / 60:.1f} min")
    res6["modes_z"] = {d: {t: m["z"].astype(np.float32) for t, m in mm.items()} for d, mm in modes.items()}
with open(OUT6, "wb") as f:
    pickle.dump(res6, f)
print(f"saved {OUT6}")
