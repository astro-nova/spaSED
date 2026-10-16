# === G2a (AGN host, beta = 1; GPU ~30-45 min warmup, resumable; then CPU minutes): pooled within-chain metric ===
# Plan G2a (2026-10-15, after G1'b and its review). The procedure under test is the one production can run:
# dispersed chains at a band's temperature (here the beta = 1 band), run without exchange, fit ONE metric from
# their pooled draws and gradients with each chain's own mean removed (metric_pool=True, _fit_metric_pooled), the
# low-rank count chosen on held-out chains (at most RANK_MAX), then frozen. Step-size rule unchanged (its averaging
# bias is a separate fix); the integration time is recalibrated by NUTS after the metric change, as the driver does.
#   Training / evaluation split by whole chain, as G1'b: training = A3b cold chains with even index + C2
#   repetition 1's lanes (G1'b's split A); evaluation = A3b odd chains + repetition 2's lanes. The warmup starts
#   from one state per training chain (A3b: last kept state; C2c: end state).
#   Verification (held out, no timing), old pilot metric against the new one, on the evaluation chains' stored
#   states (as G1'b):
#     bulk: held-out variance along random z directions and tr Cov(z) / D;
#     spectrum: top K_TOP directions fitted on the training states, within-chain variance on the evaluation states;
#     the two G1'b slow modes as fixed linear functionals of u, l(u) = v_old . inv_old(u) (v_old: G1'b's within-fit
#       v1 and pooled-fit v3 on the training states): actual variance on the evaluation states over the variance
#       each metric implies (|v_old|^2 = 1 for the old one, |fwd_new^T inv_old^T v_old|^2 for the new one);
#     s: R_lin with g_hat = mean ds/dz over the training states.
# Reading (pre-stated in the plan; screening heuristics):
#   PASS: new bulk held-out variance in [0.7, 1.4] (both centrings) AND both slow-mode functionals' new within-chain
#     R <= 4 -> G2b (arm 1 vs arm 2 at matched time). FAIL: back to the estimator / settings; no timing.
#   Report alongside: rank used and held-out counts per fit, new step size, acceptance, T and leapfrog count, and
#   the count of held-out within-chain variances >= 4 among K_TOP for both metrics (where the old spectrum ends).
#   A PASS is a metric-screen result, not proof of equilibrium calibration; G2b must still show useful sampling.
# Added after a review (2026-10-15, while the warmup ran; analysis only, the warmup is unchanged), beside the gate:
#   - A3b-late-only sensitivity: each C2c lane contributes its start AND end state, so its "within-chain" variance
#     is half the squared 600-sweep endpoint displacement (relaxation drift included). Bulk and slow-mode R on the
#     A3b evaluation states alone, same fixed functionals and thresholds.
#   - Warmup drift, no detrending: per-chain block means over each round's fitting window (V for every chain; s,
#     slow modes and the configuration axis where warmup states were kept), and the mean start -> end displacement
#     over chains with its SE (a transient shared by many chains; chain-mean removal and held-out chains miss it).
#   Either flag is resolved before G2b is authorized; neither changes the pre-stated verdict.
# Needs model (with the pilot's emulator), obs_list, sm, spatial_priors; pt_pilot_agn.pkl, g0_agn_diag.pkl,
# u4_agn_plan.pkl, a3b_agn.pkl, a3b_agn_states_cold_real.npy, c2_agn_roundtrip.pkl, c2c_agn_relax.pkl.
# Checkpoint g2a_agn_warm.pkl (rerun to resume); saves g2a_agn_metric.pkl. Run the G2a unit tests first.
import inspect, os, pickle, time, numpy as np, jax, jax.numpy as jnp
from tqdm.auto import tqdm
import spased.fitting.jax_pt as jpt
from spased.fitting.prior_draws import _as_prior_set
from spased.fitting.diagnostics import summary_matrix

assert TAG == "agn"
DRY_RUN = True                     # True: setup + counts only, no GPU warmup; set False to run
RANK_MAX, WINDOW, ROUNDS, STEP_SWEEPS = 128, 64, (64, 128), 32
BUDGET_MIN, KEEP, BATCH_RUN = 60, 25, 32
K_TOP, N_RAND, BATCH, SEED = 128, 32, 16, 13
CK, OUT, KEEP_A3B = "g2a_agn_warm.pkl", "g2a_agn_metric.pkl", 25
rng = np.random.default_rng(SEED)

with open(f"pt_pilot_{TAG}.pkl", "rb") as f:
    pt = pickle.load(f)
with open("g0_agn_diag.pkl", "rb") as f:
    G0 = pickle.load(f)
w, names, pops = np.asarray(G0["w"], float), list(G0["names"]), dict(G0["pops"])
with open("c2c_agn_relax.pkl", "rb") as f:
    C = pickle.load(f)
with open("c2_agn_roundtrip.pkl", "rb") as f:
    D2 = pickle.load(f)
rep_of = np.concatenate([[r] * (2 * D2["settings"]["N_LANE"]) for r in range(len(D2["reps"]))])
assert getattr(model, "emulator", None) is not None, "set model.emulator (the pilot's emulator)"
model.set_parameters(pt["theta_ref"])
A_sum, names_m = summary_matrix(model)
assert list(names_m) == names, "summary names differ from G0's"
lay = model.layout
target, _ = jpt._cached_scene_target(
    obs_list, model, sm, spatial_priors, _as_prior_set(spatial_priors), pt["preconditioners"],
    tuple(float(b) for b in pt["band_betas"]), "auto", "auto", 5, 0.1, 8, None, None, True, 1)
band = target["bands"][int(np.asarray(C["band_of_slot"])[1])]
lo_b, hi_b = np.asarray(target["slice"]["lo"], float), np.asarray(target["slice"]["hi"], float)

# ---- stored states, labels and the chain split (as G1'b) ----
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
ka, na = Xa.shape[0], Xa.shape[1]
X0, X1 = np.asarray(C["ladder_samples"], float)[0, 1:], np.asarray(C["state"]["theta"], float)[1:]
nc = len(X0)
lane_lab = np.full(nc, "?", dtype=object)
for p in ("L", "H", "M'"):
    if p in pops:
        lane_lab[np.asarray(pops[p])] = p
TH = np.clip(np.concatenate([Xa.transpose(1, 0, 2).reshape(-1, Xa.shape[-1]), X0, X1]), lo_b, hi_b)
grp = np.concatenate([np.repeat(np.arange(na), ka), na + np.arange(nc), na + np.arange(nc)])
splt = np.concatenate([np.repeat(np.arange(na) % 2, ka), rep_of, rep_of])      # 0 = training, 1 = evaluation
lab = np.concatenate([np.repeat([f"A3b {CN.get(c, c)}" for c in maj], ka),
                      [f"C2c {l}" for l in lane_lab], [f"C2c {l}" for l in lane_lab]])
tr_m, ev_m = splt == 0, splt == 1
# warmup starts: one state per training chain
a_tr = np.flatnonzero(np.arange(na) % 2 == 0)
l_tr = np.flatnonzero(rep_of == 0)
TH_start = np.clip(np.concatenate([Xa[-1, a_tr], X1[l_tr]]), lo_b, hi_b)
lab_start = [f"A3b {CN.get(maj[c], maj[c])}" for c in a_tr] + [f"C2c {lane_lab[l]}" for l in l_tr]
n_ch = len(TH_start)
print(f"training chains {n_ch}: " + ", ".join(f"{g} {lab_start.count(g)}" for g in sorted(set(lab_start)))
      + f"; evaluation states {ev_m.sum()} ({len(np.unique(grp[ev_m]))} chains)")
n_cal = sum(max(int(pt["settings"].get("hmc_calibration_min", 4)),
                int(np.ceil(float(pt["settings"].get("hmc_calibration_fraction", 0.25)) * r)))
            for r in tuple(ROUNDS) + (STEP_SWEEPS,))
print(f"warmup: rounds {ROUNDS} + step phase {STEP_SWEEPS} = {sum(ROUNDS) + STEP_SWEEPS} sweeps (~{n_cal} of them "
      f"NUTS); metric_pool, rank <= {RANK_MAX}, window {WINDOW}; budget {BUDGET_MIN} min per call, resumable")

# ---- the fixed-temperature warmup with the pooled metric ----
warm = None
if os.path.exists(CK):
    with open(CK, "rb") as f:
        warm = pickle.load(f)
    print(f"checkpoint {CK}: phase {warm['state']['phase']}")
done = warm is not None and warm["state"]["phase"] == "production"
if not DRY_RUN and not done:                     # a finished checkpoint goes straight to the analysis
    sig_ = inspect.signature(jpt.replica_exchange).parameters
    kw = {k: v for k, v in pt["settings"].items()
          if k in sig_ and k not in ("transport", "reestimate_after", "exchange", "metric_pool")}
    kw.update(batch_size=BATCH_RUN, trace_every=1, keep_every=10 ** 6, keep_ladder_every=KEEP,
              exchange=False, independence=False, metric_pool=True, metric_rank=RANK_MAX,
              metric_window=WINDOW, checkpoint_path=CK)
    top = len(pt["betas"]) - 1
    start = warm if warm is not None else jpt.fixed_temperature_start(
        pt, np.full(n_ch, top), TH_start, phase="warmup", keep_adaptation=True)
    t0 = time.time()
    warm = jpt.run_replica_exchange(obs_list, model, sm, spatial_priors, continue_from=start, num_sweeps=0,
                                    warmup_rounds=ROUNDS, step_adapt_sweeps=STEP_SWEEPS,
                                    time_budget=60 * BUDGET_MIN, **kw)
    print(f"warmup call {(time.time() - t0) / 60:.1f} min; phase {warm['state']['phase']}")


def analyse(warm):
    """Adaptation report and held-out verification of a finished warmup (a production-phase result)."""
    # ---- what the adaptation did ----
    res = {"settings": dict(RANK_MAX=RANK_MAX, WINDOW=WINDOW, ROUNDS=ROUNDS, STEP_SWEEPS=STEP_SWEEPS)}
    for r, rd in enumerate(warm["rounds"]):
        fits = rd.get("metric_fits") or {}
        if fits:
            f0 = next(iter(fits.values()))
            lam = np.asarray(f0["eigenvalues"])
            print(f"round {r}: pooled fit over {f0.get('n_chains', 1)} chains, rank {f0.get('rank_used', len(lam))}"
                  f" (held-out counts {f0.get('holdout_counts')}), eigenvalues "
                  + (f"{lam.min():.3g}-{lam.max():.3g}" if lam.size else "none")
                  + f"; diagonal {f0['sig_min']:.3g}-{f0['sig_max']:.3g}")
    met_new = warm["state"]["metric"]
    spread = max(float(np.max(np.abs(np.asarray(met_new[k])[1:] - np.asarray(met_new[k])[1:2]))) for k in ("sig", "U", "s"))
    eps_new = np.asarray(warm["step_size"], float)[1:]
    T_new = np.asarray(warm["state"]["T_hmc"], float)[1:]
    last = warm["rounds"][-1]["trace"]
    acc_last = np.asarray(last["acceptance"], float)[:, 1:]
    print(f"new metric identical on every chain up to {spread:.1e}; step {np.median(eps_new):.4g} (pilot "
          f"{float(np.asarray(C['step_size'])[1]):.4g}); T {np.median(T_new):.3g}, recorded step-phase leapfrog "
          f"~{np.mean(np.asarray(last['n_leapfrog'], float)[:, 1:]):.0f} "
          f"(pilot ~{np.mean(np.asarray(C['n_leapfrog'], float)[:, 1:]):.0f}); step-phase acceptance "
          f"{np.nanmean(acc_last[len(acc_last) // 2:]):.3f}")
    res["adapt"] = {"eps": eps_new, "T": T_new, "spread": spread}

    # ---- verification: old (pilot) and new metric on the held-out evaluation chains ----
    met_old = C["state"]["metric"]
    maps = {}
    for nm, m_ in (("old", met_old), ("new", met_new)):
        sg, Um, sv = (np.asarray(m_[k], np.float32)[1] for k in ("sig", "U", "s"))
        fwd, inv = jpt._metric_maps(jnp.asarray(sg), jnp.asarray(Um), jnp.asarray(sv))
        maps[nm] = dict(sig=sg.astype(float), U=Um.astype(float), s=sv.astype(float), fwd=fwd, inv=inv)


    def fwd_T(m_, v):
        """F^T v for the linear map u = F z = diag(sig) (I + U diag(s) U^T) z."""
        x = m_["sig"] * v
        return x + m_["U"] @ (m_["s"] * (m_["U"].T @ x))


    def inv_T(m_, v):
        """(F^-1)^T v, F^-1 = (I + U diag(1/(1+s) - 1) U^T) diag(1/sig)."""
        si = 1.0 / (1.0 + m_["s"]) - 1.0
        return (v + m_["U"] @ (si * (m_["U"].T @ v))) / m_["sig"]


    def batched(f, X, desc):
        out = []
        for i in tqdm(range(0, len(X), BATCH), desc=desc, leave=False):
            blk = X[i:i + BATCH]
            k = len(blk)
            if k < BATCH:
                blk = np.concatenate([blk, np.repeat(blk[-1:], BATCH - k, axis=0)])
            out.append(np.asarray(f(jnp.asarray(blk, jnp.float32)))[:k])
        return np.concatenate(out)


    def centre(X, g, how):
        if how == "pooled":
            return X - X.mean(0), len(X) - 1
        Xc = np.array(X, dtype=float)
        for c in np.unique(g):
            m = g == c
            Xc[m] -= Xc[m].mean(0)
        return Xc, len(X) - len(np.unique(g))


    aw = jnp.asarray(A_sum @ w, jnp.float32)
    Z, Gs, fz = {}, {}, {}
    for nm, m_ in maps.items():
        f_z = fz[nm] = jax.jit(jax.vmap(lambda th, m_=m_: m_["inv"](band["to_u"](th))))
        f_g = jax.jit(jax.vmap(jax.grad(lambda z, m_=m_: band["to_theta"](m_["fwd"](z)) @ aw)))
        Z[nm] = batched(f_z, TH, f"theta -> z ({nm})").astype(np.float64)
        Gs[nm] = batched(f_g, Z[nm], f"ds/dz ({nm})").astype(np.float64)
    Dz = Z["old"].shape[1]
    R = rng.standard_normal((N_RAND, Dz))
    R /= np.linalg.norm(R, axis=1, keepdims=True)

    # the two G1'b slow modes, refitted exactly as G1'b (old z, training split): within-fit v1, pooled-fit v3
    slow = {}
    for how, k in (("within", 0), ("pooled", 2)):
        ZA, _ = centre(Z["old"][tr_m], grp[tr_m], how)
        slow[f"{how}-fit v{k + 1}"] = np.linalg.svd(ZA, full_matrices=False)[2][k]

    res["verify"] = {}
    for nm in ("old", "new"):
        out = {}
        print(f"\n=== {nm} metric ===")
        for how in ("pooled", "within"):
            ZB, dB = centre(Z[nm][ev_m], grp[ev_m], how)
            rv = np.sum((ZB @ R.T) ** 2, axis=0) / dB
            bulk = float(np.sum(ZB ** 2) / dB / Dz)
            ZA, _ = centre(Z[nm][tr_m], grp[tr_m], how)
            Vt = np.linalg.svd(ZA, full_matrices=False)[2][:K_TOP]
            ZBw, dBw = centre(Z[nm][ev_m], grp[ev_m], "within")
            lam_w = np.sum((ZBw @ Vt.T) ** 2, axis=0) / dBw
            gh = Gs[nm][tr_m].mean(0)
            gh /= np.linalg.norm(gh)
            R_s = float(np.sum((ZB @ gh) ** 2) / dB)
            out[how] = dict(rand=rv, bulk=bulk, lam_within=lam_w, R_s=R_s)
            print(f"   {how:6s}: random directions held out median {np.median(rv):.2f} (10-90% {np.percentile(rv, 10):.2f}-"
                  f"{np.percentile(rv, 90):.2f}); tr Cov / D {bulk:.2f}; R_lin(s) {R_s:.2f}")
            print(f"           within-chain variance along the top {len(lam_w)} training directions: "
                  f"{np.round(lam_w[:12], 1).tolist()} ...; >= 4: {int(np.sum(lam_w >= 4))}, >= 2x bulk: "
                  f"{int(np.sum(lam_w >= 2 * bulk))}")
        # slow-mode functionals l(u) = v_old . inv_old(u): actual variance (evaluation states) / implied variance
        out["slow"] = {}
        for sn, v in slow.items():
            a = v if nm == "old" else fwd_T(maps["new"], inv_T(maps["old"], v))
            implied = float(a @ a)
            for how in ("within", "pooled"):
                ZB_old, dB = centre(Z["old"][ev_m], grp[ev_m], how)
                actual = float(np.sum((ZB_old @ v) ** 2) / dB)
                out["slow"][(sn, how)] = actual / implied
            print(f"   slow mode {sn}: R within-chain {out['slow'][(sn, 'within')]:.2f}, pooled "
                  f"{out['slow'][(sn, 'pooled')]:.2f} (implied variance {implied:.3g})")
        res["verify"][nm] = out

    # ---- sensitivity (review 2026-10-15; reported beside the gate, not part of it): A3b late states only ----
    # Each C2c lane contributes its start and end state, so its "within-chain" variance is half the squared
    # 600-sweep endpoint displacement, relaxation drift included. Same quantities, same fixed functionals, on A3b's
    # late kept states alone (chain-mean removal over a finite window biases slow-mode variances low there).
    is_a = np.arange(len(TH)) < na * ka
    ev_a = ev_m & is_a
    res["sensitivity_a3b"] = {}
    print(f"\n=== sensitivity (not the gate): A3b late states only, {int(ev_a.sum())} states in "
          f"{len(np.unique(grp[ev_a]))} evaluation chains ({ka} kept states each) ===")
    for nm in ("old", "new"):
        out = {}
        for how in ("pooled", "within"):
            ZB, dB = centre(Z[nm][ev_a], grp[ev_a], how)
            out[how] = float(np.sum(ZB ** 2) / dB / Dz)
        ZB_old, dB = centre(Z["old"][ev_a], grp[ev_a], "within")
        for sn, v in slow.items():
            a = v if nm == "old" else fwd_T(maps["new"], inv_T(maps["old"], v))
            out[sn] = float(np.sum((ZB_old @ v) ** 2) / dB) / float(a @ a)
        res["sensitivity_a3b"][nm] = out
        print(f"   {nm}: tr Cov / D pooled {out['pooled']:.2f}, within {out['within']:.2f}; slow-mode within-chain R "
              + ", ".join(f"{sn} {out[sn]:.2f}" for sn in slow))
    sa = res["sensitivity_a3b"]["new"]
    sens_ok = all(0.7 <= sa[h] <= 1.4 for h in ("pooled", "within")) and all(sa[sn] <= 4 for sn in slow)

    # ---- warmup drift (review 2026-10-15; no detrending): block means over each round's fitting window ----
    # Mean over chains of (block mean - first block mean) and its SE across chains (chains are independent, so the
    # SE needs no autocorrelation model). V for every chain; s and the slow modes where warmup states were kept;
    # start -> end displacement of every chain (a transient shared by many chains shows as a non-zero mean).
    def block_trend(Y, nb=4):
        bm = np.stack([b.mean(0) for b in np.array_split(Y, min(nb, len(Y)))])
        d = bm - bm[0]
        return d.mean(1), d.std(1, ddof=1) / np.sqrt(d.shape[1])

    def show(name, Y):
        m, se = block_trend(Y)
        t = m[1:] / np.maximum(se[1:], 1e-12)
        print(f"      {name:22s} block means - first: {np.round(m[1:], 2).tolist()} (t {np.round(t, 1).tolist()})")
        return float(t[-1]) if len(t) else 0.0

    v_cfg = np.linalg.svd(centre(Z["old"][tr_m], grp[tr_m], "pooled")[0], full_matrices=False)[2][0]
    funcs = {"s": None, **slow, "configuration axis": v_cfg}

    def project(THs):
        """(n, ndim) physical states -> {functional: (n,)}: s linear in theta, the rest in old-metric z."""
        THs = np.clip(THs, lo_b, hi_b)
        Zo = batched(fz["old"], THs, "theta -> z (old)").astype(np.float64)
        return {k: (THs @ np.asarray(aw, float) if v is None else Zo @ v) for k, v in funcs.items()}

    print("\n=== warmup drift (no detrending; flag if |t| > 3 in the last block of the last fitting round) ===")
    res["drift"], t_last = {}, {}
    fit_rounds = [r for r, rd in enumerate(warm["rounds"]) if rd.get("metric_fits")]
    for r, rd in enumerate(warm["rounds"]):
        Vr = np.asarray(rd["trace"]["V"], float)[:, 1:]
        h = Vr[len(Vr) // 2:]
        print(f"   round {r} ({len(Vr)} sweeps; window {len(h)}; per-sweep V sd within chains "
              f"{np.mean(h.std(0)):.2f}):")
        tl = {"V": show("V", h)}
        ss = rd.get("slot_states")
        if ss is not None and len(ss) >= 2:
            ss = np.asarray(ss, float)[:, 1:]
            P = project(ss.reshape(-1, ss.shape[-1]))
            for k, y in P.items():
                tl[k] = show(k, y.reshape(ss.shape[0], ss.shape[1]))
        if fit_rounds and r == fit_rounds[-1]:
            t_last = tl
    TH_end = np.asarray(warm["state"]["theta"], float)[1:]
    P0, P1 = project(TH_start), project(TH_end)
    res["drift"]["start_end"] = {}
    print(f"   start -> end of warmup, mean over {len(TH_end)} chains (SE); by start group:")
    for k in funcs:
        d = P1[k] - P0[k]
        m, se = float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))
        res["drift"]["start_end"][k] = (m, se)
        grp_m = {g: float(np.mean(d[np.array(lab_start) == g])) for g in sorted(set(lab_start))}
        print(f"      {k:22s} {m:+.2f} ({se:.2f}); " + ", ".join(f"{g} {x:+.2f}" for g, x in grp_m.items()))
    res["drift"]["t_last"] = t_last
    drift_flag = any(abs(t) > 3 for t in t_last.values())

    nv = res["verify"]["new"]
    bulk_ok = all(0.7 <= nv[h]["bulk"] <= 1.4 for h in ("pooled", "within"))
    slow_ok = all(nv["slow"][(sn, "within")] <= 4 for sn in slow)
    verdict = ("PASS -> G2b (metric screen, not proof of equilibrium calibration)" if bulk_ok and slow_ok
               else "FAIL -> estimator / settings, no timing")
    print(f"\n=== reading (pre-stated) ===\n   new bulk in [0.7, 1.4]: {bulk_ok}; both slow modes' within-chain R <= 4: "
          f"{slow_ok} -> {verdict}")
    print(f"   beside the gate: A3b-only sensitivity meets the same thresholds: {sens_ok}; warmup drift flag: "
          f"{drift_flag} (either one is resolved before G2b is authorized; neither changes the verdict)")
    res.update(verdict=verdict, sensitivity_ok=sens_ok, drift_flag=drift_flag)
    with open(OUT, "wb") as f:
        pickle.dump(res, f)
    print(f"saved {OUT} (the new metric itself is in {CK})")
    return res


if warm is not None and warm["state"]["phase"] == "production":
    res = analyse(warm)
elif DRY_RUN:
    print("DRY_RUN: setup checked, no warmup run. Set DRY_RUN = False to run the GPU warmup.")
else:
    print(f"warmup not finished within the {BUDGET_MIN}-min budget: rerun the cell to resume from {CK}")
