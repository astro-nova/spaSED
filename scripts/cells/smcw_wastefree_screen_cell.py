# === SMCW (GPU, gated): waste-free tempered SMC, stage W0 (design and review: todo/waste_free_smc_design.md) ===
# Runs after `python -m pytest tests/dev/test_smc2.py` passes on the server, when the GPU is free (one GPU job at a
# time). Needs only the notebook setup (obs_list, sm, spatial_priors, model with its emulator); [0] loads the rest from
# the P2 work directory WD: S1's frozen pilot (P2's exploration ladder), preconditioners, the reference point and the
# frozen region labels, so the target, kernel and labels are S1's.
# W0 (proposed cap 0.5 GPU h wall in total, logged): [1] a smoke run at M = 8, P = 5, three fixed stages and a short
# terminal phase (shapes, finite V, alignment, labels, checkpoint/resume); [2] bounded timing and peak memory of the
# chain move at the candidate shapes (64 lanes x 39 sweeps' storage; 128 lanes) at hot / front / cold beta, from the
# pilot's stored slot states (timing inputs only), plus the cost of evaluating prior draws; [3] the projection for W1.
# Small-shape timing is not a whole-run projection; unmeasured costs are reported as such. W1 needs its own go.

import contextlib, io, json, os, pickle, resource, time
import numpy as np
import jax
from spased.dev import jax_smc2 as smc
from spased.dev.regional.production import run_production_ladder
try:                                            # reading P2's frozen regions (labels only)
    from spased.fitting import pipeline as pl
except ImportError:
    from spased.dev import p2_pipeline_frozen as pl

WD = WD if "WD" in globals() else "../data/manda-agn/obj800993163492677125/pipeline_test"
W0_CAP_H = 0.5
W0_WALL = os.path.join(WD, "smcw_w0_wall.json")


def load(name):
    with open(os.path.join(WD, name), "rb") as f:
        return pickle.load(f)


def w0_left():
    used = sum(w["seconds"] for w in json.load(open(W0_WALL))) if os.path.exists(W0_WALL) else 0.0
    return 3600 * W0_CAP_H - used


def w0_log(seconds, what):
    walls = json.load(open(W0_WALL)) if os.path.exists(W0_WALL) else []
    walls.append({"seconds": seconds, "what": what, "ended": time.strftime("%Y-%m-%d %H:%M")})
    json.dump(walls, open(W0_WALL, "w"))


def peak_gb():
    try:
        return (jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", -1) / 1e9
    except Exception:
        return float("nan")


# %% [0] setup (CPU): S1's pilot, preconditioners, reference point and labels; the chain move; exact prior draws
pilot = load("explore.pkl")
PCS = load("preconditioners.pkl")
ST = load("pipeline_state.pkl")
assert "q = prior" in str(pilot.get("reference", "")), f"pilot reference {pilot.get('reference')!r}: not the full prior"
model.set_parameters(np.asarray(ST["init"]["theta_ref"], float))      # the pilot's centring reference
P = ST["partition"].get("p2b", {}).get("original") or ST["partition"]
LEAVES = list(P["leaves"])


def labeler(S, V):
    lab = np.full(len(V), -1)
    for l in LEAVES:
        lab[pl._inside(P["regions"][l], np.asarray(S, float), np.asarray(V, float))] = l
    return lab


def run_lanes_all(start, n, deadline):
    """S1's lane runner, keeping every sweep's state (keep_ladder_every=1) and summaries (trace_every=1)."""
    tb = None if deadline is None else max(deadline - time.time(), 30.0)
    with contextlib.redirect_stdout(io.StringIO()):
        return run_production_ladder(obs_list, model, sm, spatial_priors, preconditioners=PCS, continue_from=start,
                                     num_sweeps=int(n), exchange=False, region=None, trace_every=1,
                                     keep_every=10 ** 9, keep_ladder_every=1, independence=False, time_budget=tb,
                                     batch_size=16, verbose=1, progress="transient", final_report=False)


move = smc.lane_chain_mutator(pilot, run_lanes_all)
init = smc.exact_prior_init(model, spatial_priors, smc.lane_evaluator(pilot, run_lanes_all))
print(f"pilot: {len(pilot['betas'])} slots; chain move independence-eligible for beta <= {move.beta_independence:.3g}; "
      f"regions {LEAVES}; W0 cap {W0_CAP_H} h, {w0_left() / 60:.0f} min left")

# %% [1] W0a smoke (GPU, minutes): M = 8, P = 5, three fixed stages, terminal 4 seeds x 4 sweeps (burn 2), chunk 2.
# Checks: status done; N = 40 states; finite V; label stats present; terminal sample 4 x 2 states; a rerun on the same
# checkpoint returns the stored result unchanged (resume path).
W0A = os.path.join(WD, "smcw_w0a.pkl")
t_call = time.time()
try:
    wa = smc.smc_run_wastefree(init, move, 8, 5, betas=[1e-9, 1e-8, 1e-7], beta_end=1e-7, seed=20261026,
                               terminal={"n_seeds": 4, "n_sweeps": 4, "burn": 2}, terminal_chunk=2,
                               checkpoint_path=W0A, time_budget=max(w0_left(), 60), labeler=labeler, verbose=1)
finally:
    w0_log(time.time() - t_call, "W0a smoke")
ts = smc.wastefree_terminal_samples(wa, W0A)
again = smc.smc_run_wastefree(init, move, 8, 5, betas=[1e-9, 1e-8, 1e-7], beta_end=1e-7, seed=20261026,
                              terminal={"n_seeds": 4, "n_sweeps": 4, "burn": 2}, terminal_chunk=2,
                              checkpoint_path=W0A, labeler=labeler, verbose=0)
checks = {"done": wa["status"] == "done", "N = 40": wa["theta"].shape[0] == 40,
          "finite V": bool(np.all(np.isfinite(wa["V"]))), "labels": wa["records"][-1]["labels"] is not None,
          "terminal 8 states": ts["theta"].shape[0] == 8 and ts["complete"],
          "resume returns the stored run": again["log_Z"] == wa["log_Z"] and np.array_equal(again["theta"], wa["theta"])}
for r in wa["records"]:
    dg = r["diag"] or {}
    print(f"  step {r['step']}: beta {r['beta_new']:.3g}, log Z {r['log_Z']:.4f}, distinct seeds {r['n_distinct_seeds']}, "
          f"acc {dg.get('acceptance', np.nan):.2f}, leapfrog {dg.get('n_leapfrog', np.nan):.1f}, {r['seconds']:.1f} s")
print("W0a checks: " + ", ".join(f"{k} {'PASS' if v else 'FAIL'}" for k, v in checks.items()))
model.set_parameters(np.asarray(ST["init"]["theta_ref"], float))

# %% [2] W0b timing and memory at the candidate shapes (GPU, ~10 min): one move per (lanes, beta) with K_T sweeps, from
# the pilot's slot states nearest each beta (repeated over lanes; timing inputs only, not a population), plus the
# evaluation of 64 prior draws. Includes compilation on the first call of each shape (reported separately: the first
# beta per shape is run twice).
K_T = 10
SHAPES = (64, 128)
BETAS_T = {"hot": 1e-4, "front": 0.02, "cold": 1.0}
TH_P = np.asarray(pilot["state"]["theta"], np.float32)
b_p = np.asarray(pilot["betas"], float)
timing = []
for n_l in SHAPES:
    first = True
    for name, b in BETAS_T.items():
        if w0_left() < 120:
            print("W0 cap reached: timing incomplete")
            break
        s = int(np.argmin(np.abs(np.log(np.maximum(b_p[1:], 1e-300)) - np.log(b)))) + 1
        th = np.repeat(TH_P[s:s + 1], n_l, axis=0)
        for rep in ((0, 1) if first else (1,)):
            t0 = time.time()
            out = move(th, float(np.float32(b)), K_T, seed=1000 + rep, deadline=time.time() + w0_left())
            sec = time.time() - t0
            w0_log(sec, f"W0b {n_l} lanes {name}{' (compile)' if rep == 0 else ''}")
            if out is None:
                print("stopped on the W0 cap")
                break
            if rep == 1:
                timing.append({"lanes": n_l, "beta": name, "sec_per_particle_sweep": sec / (n_l * K_T),
                               "acc": out["diag"]["acceptance"], "leapfrog": out["diag"]["n_leapfrog"]})
            print(f"  {n_l:4d} lanes, {name:5s} beta {b:.0e}: {sec:6.1f} s{' incl. compilation' if rep == 0 else ''}, "
                  f"{1e3 * sec / (n_l * K_T):.1f} ms per particle-sweep, acc {out['diag']['acceptance']:.2f}, "
                  f"leapfrog {out['diag']['n_leapfrog']:.1f}, device peak {peak_gb():.2f} GB")
        first = False
t0 = time.time()
_ = init(64, np.random.default_rng(7))
sec_init = (time.time() - t0) / 64
w0_log(time.time() - t0, "W0b prior draws")
print(f"  prior draws + evaluation: {1e3 * sec_init:.0f} ms per state; host max RSS "
      f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.2f} GB")
model.set_parameters(np.asarray(ST["init"]["theta_ref"], float))

# %% [3] W0 projection for W1 (CPU): per candidate (M, P) at the measured rate of its lane count, S1's 85 stages
# (an assumption: the stage count is not measured for waste-free SMC), N prior evaluations and the terminal phase
# (M_end 128, P_end 200). Plus host memory of one population (float32 coordinates).
NDIM = TH_P.shape[1]
rate = {n_l: np.median([t["sec_per_particle_sweep"] for t in timing if t["lanes"] == n_l]) for n_l in SHAPES
        if any(t["lanes"] == n_l for t in timing)}
for (M_, P_) in ((64, 40), (128, 20)):
    if M_ not in rate:
        print(f"M = {M_}: not timed")
        continue
    N_ = M_ * P_
    h_temp = 85 * M_ * (P_ - 1) * rate[M_] / 3600
    h_term = 128 * 200 * rate.get(128, rate[M_]) / 3600
    h_init = N_ * sec_init / 3600
    print(f"M = {M_}, P = {P_} (N = {N_}): {1e3 * rate[M_]:.1f} ms per particle-sweep -> tempering ~{h_temp:.2f} h "
          f"(85 stages assumed) + terminal ~{h_term:.2f} h + prior evaluation ~{h_init:.2f} h = "
          f"~{h_temp + h_term + h_init:.2f} GPU h per population (W1 cap 5 h; S1 + extension ~8.3 h); one population "
          f"{N_ * NDIM * 4 / 1e9:.2f} GB float32 on the host")
print(f"W0 wall used: {(3600 * W0_CAP_H - w0_left()) / 3600:.2f} h of {W0_CAP_H} h. Not measured: checkpoint I/O at "
      "N states per stage, the stage count, terminal file writes.")

# %% [4] W1 (GPU; needs the user's go): two independent populations WA then WB (WB only after WA is done), frozen
# settings W1 (chosen from W0, 2026-10-26: 128 seeds x 20 states; W0 rate 58-72 ms per particle-sweep at 64 and 128
# lanes, one compilation for all lane counts), own prior draws and seeds, cap W1_CAP_H wall per population including
# setup, replays and the terminal phase (logged per call). Rerun to continue after an interruption.
W1 = dict(n_seeds=128, chain_length=20, cess_target=0.8, beta_end=1.0,
          terminal={"n_seeds": 128, "n_sweeps": 200, "burn": 100}, terminal_chunk=10)
W1_SEEDS = {"WA": 20261101, "WB": 20261102}
W1_CAP_H = 5.0
W1_CKPT = {p: os.path.join(WD, f"smcw_w1_{p}.pkl") for p in W1_SEEDS}
W1_WALL = {p: os.path.join(WD, f"smcw_w1_{p}_wall.json") for p in W1_SEEDS}


def w1_walls(p):
    return json.load(open(W1_WALL[p])) if os.path.exists(W1_WALL[p]) else []


def w1_status(p):
    return smc.load_smc_checkpoint(W1_CKPT[p])["status"] if os.path.exists(W1_CKPT[p]) else "not started"


for p in W1_SEEDS:
    if p == "WB" and w1_status("WA") != "done":
        print(f"WB not started: WA status {w1_status('WA')!r}")
        break
    if w1_status(p) == "done":
        print(f"{p}: done")
        continue
    walls = w1_walls(p)
    left = 3600 * W1_CAP_H - sum(w["seconds"] for w in walls)
    if left <= 60:
        print(f"{p}: cap used ({sum(w['seconds'] for w in walls) / 3600:.2f} h wall), status {w1_status(p)!r}: W1 ends")
        break
    t_call = time.time()
    try:
        w1 = smc.smc_run_wastefree(init, move, seed=W1_SEEDS[p], checkpoint_path=W1_CKPT[p], time_budget=left,
                                   labeler=labeler, verbose=1, **W1)
    finally:
        walls.append({"seconds": time.time() - t_call, "ended": time.strftime("%Y-%m-%d %H:%M")})
        json.dump(walls, open(W1_WALL[p], "w"))
    print(f"{p}: status {w1['status']}, phase {w1['phase']}; beta {w1['beta']:.4g}; stages {w1['step']}; log Z "
          f"{w1['log_Z']:.3f}; wall {sum(w['seconds'] for w in walls) / 3600:.2f} h over {len(walls)} call(s)")
    if w1["status"] != "done":
        break
model.set_parameters(np.asarray(ST["init"]["theta_ref"], float))

# %% [5] W1 reading (CPU; after [4]). Gates pre-stated in todo/waste_free_smc_design.md (screen W1), frozen before W1:
#   1. both populations done (tempering + terminal) within the cap;
#   2. log Z: |WA - WB| <= 1 nat and each within 1 nat of S1's mean (2685.54);
#   3. posterior: WA vs S1, WB vs S1, WA vs WB: |d mean| <= 0.3 S1-reference sd on every summary, median <= 0.1; sd
#      ratios and 5/50/95% quantiles shown; FeII quantile differences <= 0.3 x (reference IQR / 1.349); regional masses
#      of the terminal samples shown (appreciable mass outside region 0 cannot pass on region-0 summaries alone).
#      S1 reference: the beta = 1 extensions of A and B, sweeps >= S1_FROM, particle weights, equal total per population;
#   4. ln(m1/m0) within 0.5 nat of S1's A/B average at matched beta where every input has regional weight ESS >= 20
#      (WF: weighted pre-resampling masses; S1: interpolated between consecutive supported steps only);
#   speed: wall per population <= 0.6 x 8.3 h (4.98 h).
# Diagnostics, not gates: terminal time blocks (sweeps 101-150 vs 151-200), conditional SE (chain means / sqrt(M_end),
# conditional on the incoming population, not a total error), WA - WB in combined conditional-SE units, seed counts,
# stage count. Outcomes: promising for TNG (gates 1-4 + speed, no unresolved mixing signal); accuracy promising, speed
# missed; unresolved; failed (naming the gate).
S1_FROM, ESS_TRAJ = 100, 20.0
names_w = list(pilot["summary_names"])
WFP = {p: smc.load_smc_checkpoint(W1_CKPT[p]) for p in W1_SEEDS if os.path.exists(W1_CKPT[p])}
h_w1 = {p: sum(w["seconds"] for w in w1_walls(p)) / 3600 for p in W1_SEEDS}
g1 = all(p in WFP and WFP[p]["status"] == "done" and h_w1[p] <= W1_CAP_H for p in W1_SEEDS)
for p in W1_SEEDS:
    s_ = WFP.get(p)
    print(f"{p}: " + (f"status {s_['status']}, stages {s_['step']}, log Z {s_['log_Z']:.3f}, " if s_ else "not started, ")
          + f"wall {h_w1[p]:.2f} h")
print(f"1. both done within the cap -> {'PASS' if g1 else 'FAIL'}")


def wquant_w(x, w, qs):
    o = np.argsort(x)
    c = (np.cumsum(w[o]) - 0.5 * w[o]) / w.sum()
    return np.interp(qs, c, x[o])


def wstats(X, w):
    w = w / w.sum()
    mu = w @ X
    sd = np.sqrt(w @ (X - mu) ** 2)
    q = np.array([wquant_w(X[:, j], w, (0.05, 0.25, 0.5, 0.75, 0.95)) for j in range(X.shape[1])])
    return mu, sd, q


if g1:
    lz = {p: WFP[p]["log_Z"] for p in W1_SEEDS}
    g2 = abs(lz["WA"] - lz["WB"]) <= 1 and all(abs(v - 2685.54) <= 1 for v in lz.values())
    print(f"2. log Z WA {lz['WA']:.2f}, WB {lz['WB']:.2f} (S1 mean 2685.54): |WA - WB| {abs(lz['WA'] - lz['WB']):.2f} "
          f"-> {'PASS' if g2 else 'FAIL'}")
    # posterior samples: S1 reference and WF terminal samples (summaries + V)
    ref_X, ref_w = [], []
    for p1 in ("A", "B"):
        with open(os.path.join(WD, f"smc_s1_{p1}_beta1.pkl"), "rb") as f:
            e1 = pickle.load(f)
        w1p = np.exp(e1["logW"] - np.logaddexp.reduce(e1["logW"]))
        keep = np.asarray(e1["summary_sweeps"]) >= S1_FROM
        S_ = np.asarray(e1["S"], float)[keep]
        ref_X.append(S_.reshape(-1, S_.shape[-1]))
        ref_w.append(np.tile(w1p, keep.sum()) / keep.sum() / 2)
    ref_X, ref_w = np.concatenate(ref_X), np.concatenate(ref_w)
    mu_r, sd_r, q_r = wstats(ref_X, ref_w)
    TS = {p: smc.wastefree_terminal_samples(WFP[p], W1_CKPT[p]) for p in W1_SEEDS}
    for p in W1_SEEDS:
        labs = np.asarray(labeler(TS[p]["S"], TS[p]["V"]))
        print(f"   {p} terminal sample: {len(labs)} states; regional occupancy "
              + ", ".join(f"{l}: {np.mean(labs == l):.4f}" for l in LEAVES))
    ST_W = {p: wstats(TS[p]["S"], TS[p]["weights"]) for p in W1_SEEDS}
    ST_W["S1"] = (mu_r, sd_r, q_r)
    g3 = True
    j_fe = names_w.index("log_lfeii_to_l5500") if "log_lfeii_to_l5500" in names_w else None
    for a_, b_ in (("WA", "S1"), ("WB", "S1"), ("WA", "WB")):
        d = np.abs(ST_W[a_][0] - ST_W[b_][0]) / sd_r
        ok = bool(np.all(d <= 0.3) and np.median(d) <= 0.1)
        if j_fe is not None:
            scale = (q_r[j_fe, 3] - q_r[j_fe, 1]) / 1.349
            dq = np.abs(ST_W[a_][2][j_fe, [0, 2, 4]] - ST_W[b_][2][j_fe, [0, 2, 4]])
            ok_fe = bool(scale > 0 and np.all(dq <= 0.3 * scale))
            ok = ok and ok_fe
        g3 &= ok
        worst = np.argsort(-d)[:4]
        print(f"3. {a_} vs {b_}: |d mean| / S1 sd max {d.max():.2f}, median {np.median(d):.2f}; worst "
              + ", ".join(f"{names_w[j]} {d[j]:.2f}" for j in worst)
              + (f"; FeII 5/50/95% quantile diffs / robust scale "
                 + "/".join(f"{x / scale:.2f}" for x in dq) if j_fe is not None else "")
              + f" -> {'PASS' if ok else 'FAIL'}")
    print("   sd ratio WA/S1, WB/S1 (min..max): "
          f"{np.min(ST_W['WA'][1] / sd_r):.2f}..{np.max(ST_W['WA'][1] / sd_r):.2f}, "
          f"{np.min(ST_W['WB'][1] / sd_r):.2f}..{np.max(ST_W['WB'][1] / sd_r):.2f}")
    for n_ in ("dust1", "logmass[core]", "dust2[core]", "logzsol[core]", "tage", "dust4", "log_lfeii_to_l5500"):
        if n_ in names_w:
            j = names_w.index(n_)
            print(f"   {n_:24s} 5/50/95%  S1 " + "/".join(f"{v:.4g}" for v in q_r[j, [0, 2, 4]]) + "  WA "
                  + "/".join(f"{v:.4g}" for v in ST_W["WA"][2][j, [0, 2, 4]]) + "  WB "
                  + "/".join(f"{v:.4g}" for v in ST_W["WB"][2][j, [0, 2, 4]]))
    print(f"   gate 3 -> {'PASS' if g3 else 'FAIL'}")

    # 4. regional trajectories ln(m1/m0)
    SP1 = {p1: smc.load_smc_checkpoint(os.path.join(WD, f"smc_s1_{p1}.pkl")) for p1 in ("A", "B")}
    L0w = max(LEAVES, key=lambda l: np.mean(np.asarray(labeler(TS["WA"]["S"], TS["WA"]["V"])) == l))

    def track(recs, key, l1):
        out = []
        for r in recs:
            lab = r.get(key) or {}
            a, z = lab.get(l1), lab.get(L0w)
            ok = a is not None and z is not None and min(a["ess"], z["ess"]) >= ESS_TRAJ and a["mass"] > 0 and z["mass"] > 0
            out.append((r["beta_new"], np.log(a["mass"] / z["mass"]) if ok else np.nan, ok))
        return out

    def at(trk, b):
        for (b1, l1, o1), (b2, l2, o2) in zip(trk[:-1], trk[1:]):
            if o1 and o2 and b1 <= b <= b2:
                return l1 + (l2 - l1) * (b - b1) / (b2 - b1)
        return None

    g4, n_cmp = True, 0
    for l1 in [l for l in LEAVES if l != L0w]:
        s1t = [track(SP1[p1]["records"], "labels", l1) for p1 in ("A", "B")]
        for p in W1_SEEDS:
            diffs = []
            for b, lw, ok in track(WFP[p]["records"], "labels_weighted", l1):
                if not ok:
                    continue
                ref = [at(t, b) for t in s1t]
                if None in ref:
                    continue
                diffs.append((b, lw - np.mean(ref)))
            n_cmp += len(diffs)
            if l1 == 1:
                g4 &= all(abs(dv) <= 0.5 for _, dv in diffs)
            print(f"4. ln(m{l1}/m{L0w}) {p} - S1 average at {len(diffs)} matched beta"
                  + (f": max |d| {max(abs(dv) for _, dv in diffs):.2f} (" + ", ".join(f"{b:.3g}: {dv:+.2f}"
                                                                                    for b, dv in diffs[::max(1, len(diffs) // 6)]) + ")"
                     if diffs else " (no supported overlap)") + ("" if l1 == 1 else "  [shown, not gated]"))
    print(f"   gate 4 (region 1) -> {'PASS' if g4 and n_cmp else 'UNRESOLVED (no supported comparison)' if not n_cmp else 'FAIL'}")

    # diagnostics: terminal time blocks, conditional SE, seeds, stages
    for p in W1_SEEDS:
        t = TS[p]
        early, late = t["sweep"] <= 150, t["sweep"] > 150
        mu_e, sd_e, _ = wstats(t["S"][early], t["weights"][early])
        mu_l, _, _ = wstats(t["S"][late], t["weights"][late])
        blk = np.abs(mu_l - mu_e) / sd_r
        n_ch = int(t["chain"].max()) + 1
        a_m = np.array([t["S"][t["chain"] == m].mean(0) for m in range(n_ch)])
        t["se_cond"] = a_m.std(0, ddof=1) / np.sqrt(n_ch)
        recs = WFP[p]["records"]
        print(f"   {p}: terminal blocks 101-150 vs 151-200 |d mean| / S1 sd max {blk.max():.2f} "
              f"({names_w[int(np.argmax(blk))]}), median {np.median(blk):.2f}; conditional SE / S1 sd median "
              f"{np.median(t['se_cond'] / sd_r):.3f}; distinct seeds per stage min {min(r['n_distinct_seeds'] for r in recs)}"
              f" of {WFP[p]['settings']['n_seeds']}; stages {len(recs)} (S1: 85); roots at the end {recs[-1]['n_roots']}")
    z = (ST_W["WA"][0] - ST_W["WB"][0]) / np.sqrt(TS["WA"]["se_cond"] ** 2 + TS["WB"]["se_cond"] ** 2)
    print(f"   WA - WB in combined conditional-SE units: median |z| {np.median(np.abs(z)):.2f}, max {np.abs(z).max():.2f} "
          f"({names_w[int(np.argmax(np.abs(z)))]}); conditional SEs omit inherited population error, so |z| >> 2 "
          "is expected if that error dominates (a diagnostic, not a calibration test)")
    speed = all(h_w1[p] <= 0.6 * 8.3 for p in W1_SEEDS)
    print(f"speed: wall WA {h_w1['WA']:.2f} h, WB {h_w1['WB']:.2f} h (<= {0.6 * 8.3:.2f}) -> {'PASS' if speed else 'MISSED'}")
    acc_ok = g2 and g3 and g4 and n_cmp > 0
    print("reading (pre-stated): " + ("promising for the TNG comparison" if acc_ok and speed else
                                      "accuracy promising, speed target missed" if acc_ok else
                                      "unresolved or failed: name the gate(s) above; check the mixing diagnostics"))
else:
    print("reading (pre-stated): incomplete: no W1 comparison")

# %% [6] SC (GPU; user's go 2026-10-29): one logged waste-free population to beta_end = 0.06, M x P = 256 x 20 with
# systematic seeds (SMCW-T2's candidate: B lost 0.010 vs S1 0.065 at S1's work), own prior draws and seed, adaptive
# CESS 0.8, no terminal phase. Cap SC_CAP_H wall incl. setup, logged per call; rerun to continue after an interruption
# (exact resume). Projection ~3.5-4 GPU h (W1's ~160 s per stage at 128 lanes doubled, ~44 stages to 0.06 as in S0;
# 256 lanes not timed; ~0.5 GB float32 per population on the host, two checkpoint saves per stage).
# Labels: K2's diagnostic dust1 split (0 low, 1 high), evaluation only: the labeler feeds the records (seed_labels,
# crossings, seeds_post_crossing), never the algorithm. log_stages writes every step's selection population (S, V,
# roots, weights, seeds) for [7].
SC = dict(n_seeds=256, chain_length=20, cess_target=0.8, beta_end=0.06, seed_scheme="systematic", log_stages=True)
SC_SEED, SC_CAP_H = 20261103, 4.5
SC_CKPT = os.path.join(WD, "smcw_sc.pkl")
SC_WALL = os.path.join(WD, "smcw_sc_wall.json")
D1_THR = 0.686
J_D1 = list(pilot["summary_names"]).index("dust1")


def labeler_d1(S, V):
    return (np.asarray(S, float)[:, J_D1] >= D1_THR).astype(int)


walls_sc = json.load(open(SC_WALL)) if os.path.exists(SC_WALL) else []
left_sc = 3600 * SC_CAP_H - sum(w["seconds"] for w in walls_sc)
status_sc = smc.load_smc_checkpoint(SC_CKPT)["status"] if os.path.exists(SC_CKPT) else "not started"
if status_sc == "done":
    print("SC: done")
elif left_sc <= 60:
    print(f"SC: cap used ({SC_CAP_H} h wall), status {status_sc!r}; continuing needs the user's go")
else:
    t_call = time.time()
    try:
        sc = smc.smc_run_wastefree(init, move, seed=SC_SEED, checkpoint_path=SC_CKPT, time_budget=left_sc,
                                   labeler=labeler_d1, verbose=1, **SC)
    finally:
        walls_sc.append({"seconds": time.time() - t_call, "ended": time.strftime("%Y-%m-%d %H:%M")})
        json.dump(walls_sc, open(SC_WALL, "w"))
    print(f"SC: status {sc['status']}; beta {sc['beta']:.4g}; stages {sc['step']}; log Z {sc['log_Z']:.3f}; wall "
          f"{sum(w['seconds'] for w in walls_sc) / 3600:.2f} h over {len(walls_sc)} call(s); host max RSS "
          f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.2f} GB")
model.set_parameters(np.asarray(ST["init"]["theta_ref"], float))

# %% [7] SC reading (CPU; after [6]; needs [0] and [6]'s definitions, not the GPU). Pre-stated before the run
# (2026-10-29); the reading is on these quantities, not on whether low dust1 survives (one population cannot measure a
# loss rate):
#   R1 dust1 profile: per step the weighted dust1 10/50/90% and the share of high-dust1 mass at dust1 >= 4 (WA sat at
#      ~5.7 at beta = 1; the ladder's front high states at a median 5.6). Reported.
#   R2 selection: low-dust1 seeds vs M x weighted low share per step. PASS if |n - M w| <= 2 at every step with
#      M w >= 1 (systematic selection; the population is not sorted, so +-1 is typical, not guaranteed); else debug the
#      seed path before any further run.
#   R3 transfer: committed in-chain entries into low dust1 (low for the next C_COMMIT chain states) by the source's
#      dust1 bin, pooled over chains run at beta 0.01-0.06, against the ladder's fresh depth-binned rates (SMCW-C
#      [C1c]) x the population's high chain-states per bin. Within [1/3, 3] of expected -> the ladder's rates transfer;
#      Poisson 95% upper bound of observed < 1/3 of expected -> the population's high states cross less than the
#      ladder's: a crossing move is the lever (tempered transitions, toy first); > 3 -> reported.
#   R4 leak and retention: of those entries, the fraction still low at the chain's end; seeds taken next step from
#      states after an entry, vs M x their weight.
#   R5 context: low-dust1 weighted share and distinct roots among low states per step; log Z at beta_end against S1
#      A / B interpolated in ln beta (reported, not gated).
#   R6 (review 2026-10-29) at beta 0.01-0.06: raw entries (high at t, low at t + 1) and their residence length in the
#      chain (censored at the chain's end), committed reverse crossings low -> high per low chain-state, and the
#      source-depth distribution of high chain-states. The ladder's rates are clues (persistence along replicas that
#      change temperature), not fixed-temperature SMC rates, so R3 is a comparison, not a calibration.
# Outcomes (review 2026-10-29; each that applies is reported):
#   lost at selection: R2 FAIL, or a step with M w_low >= 1 before selection and no low seed -> allocation / resampling;
#   mutation: R3 below, or entries revert (median residence < C_COMMIT and < 25% of raw entries still low at their
#     chain's end) -> a mutation improvement;
#   healthy: none of the above, R3 within or above -> independent full runs to beta = 1 with posterior and evidence
#     comparisons (cost to the user). This screen cannot resolve communication across beta 0.06-0.3.
from scipy.stats import chi2

C_COMMIT, FRONT = 5, (0.01, 0.06)
LADDER_FRONT = {(D1_THR, 1.0): (9, 52), (1.0, 2.0): (9, 509), (2.0, 4.0): (15, 7849), (4.0, np.inf): (7, 36337)}
sc = smc.load_smc_checkpoint(SC_CKPT)
logs = smc.wastefree_stage_log(SC_CKPT)
M_sc, P_sc = SC["n_seeds"], SC["chain_length"]
print(f"SC: status {sc['status']}, stages {sc['step']}, beta {sc['beta']:.4g}, log Z {sc['log_Z']:.3f}, "
      f"{len(logs)} stage logs")


def wq(x, w, qs):
    o = np.argsort(x)
    c = (np.cumsum(w[o]) - 0.5 * w[o]) / w.sum()
    return np.interp(qs, c, x[o])


r2_ok, n_obs, n_exp = True, {b: 0 for b in LADDER_FRONT}, {b: 0.0 for b in LADDER_FRONT}
n_hi_bin = {b: 0 for b in LADDER_FRONT}
leak_end, n_ent_all, ret_seeds, ret_exp = 0, 0, 0, 0.0
res_len, res_cens, n_rev, n_low_src, zero_seed_steps = [], [], 0, 0, []
print("step  beta_new  | low share  low seeds (M w)  low roots | dust1 10/50/90%  high at >= 4 | entries  still low at end")
for k, lg in enumerate(logs):
    w = np.exp(np.asarray(lg["logW"], float))
    w /= w.sum()
    d1 = np.asarray(lg["S"], float)[:, J_D1]
    low = d1 < D1_THR
    seeds = np.asarray(lg["seeds"])
    w_low, n_low = float(w[low].sum()), int(low[seeds].sum())
    if M_sc * w_low >= 1 and abs(n_low - M_sc * w_low) > 2:
        r2_ok = False
    if M_sc * w_low >= 1 and n_low == 0:
        zero_seed_steps.append(k)
    roots_low = len(np.unique(np.asarray(lg["roots"])[low & (w > 0)]))
    q = wq(d1, w, (0.1, 0.5, 0.9))
    hi_deep = float(w[d1 >= 4].sum() / max(w[~low].sum(), 1e-300))
    # the chains this step ran (at beta_new): the next log's population, or the final one
    C = np.asarray(logs[k + 1]["S"] if k + 1 < len(logs) else sc["S"], float)
    ent_txt = ""
    if C.shape[0] == M_sc * P_sc and P_sc > C_COMMIT + 1:
        dc = C[:, J_D1].reshape(M_sc, P_sc)
        lc = dc < D1_THR
        tmax = P_sc - C_COMMIT                                      # sources t = 0 .. P - C_COMMIT - 1
        ent = ~lc[:, :tmax].copy()
        for c in range(1, C_COMMIT + 1):
            ent &= lc[:, c:tmax + c]
        n_e = int(ent.sum())
        n_ent_all += n_e if FRONT[0] <= lg["beta_new"] <= FRONT[1] else 0
        leak = int(np.sum(ent.any(1) & ~lc[:, -1]))
        ent_txt = f"{n_e:5d}    {int(np.sum(ent.any(1) & lc[:, -1]))}/{int(ent.any(1).sum())} chains"
        if FRONT[0] <= lg["beta_new"] <= FRONT[1]:
            leak_end += leak
            raw = ~lc[:, :-1] & lc[:, 1:]                           # raw entries t -> t + 1, residence after them
            for m_i, t_i in zip(*np.nonzero(raw)):
                run = lc[m_i, t_i + 1:]
                res_cens.append(bool(run.all()))
                res_len.append(int(len(run) if run.all() else np.argmin(run)))
            rev = lc[:, :tmax].copy()                               # committed reverse crossings low -> high
            for c in range(1, C_COMMIT + 1):
                rev &= ~lc[:, c:tmax + c]
            n_rev += int(rev.sum())
            n_low_src += int(lc[:, :tmax].sum())
            src = dc[:, :tmax]
            for (b0, b1), (k_l, n_l) in LADDER_FRONT.items():
                inb = ~lc[:, :tmax] & (src >= b0) & (src < b1)
                n_obs[(b0, b1)] += int((ent & inb).sum())
                n_exp[(b0, b1)] += int(inb.sum()) * k_l / n_l
                n_hi_bin[(b0, b1)] += int(inb.sum())
            if k + 1 < len(logs):                                   # retention: next step's seeds after an entry
                first = np.where(ent.any(1), ent.argmax(1), P_sc)
                post = (np.arange(P_sc)[None, :] > first[:, None]) & lc
                wn = np.exp(np.asarray(logs[k + 1]["logW"], float))
                wn /= wn.sum()
                pm = post.reshape(-1)
                ret_seeds += int(pm[np.asarray(logs[k + 1]["seeds"])].sum())
                ret_exp += M_sc * float(wn[pm].sum())
    print(f"{k:4d}  {lg['beta_new']:.4g}  | {w_low:.4f}  {n_low:4d} ({M_sc * w_low:6.1f})  {roots_low:5d} | "
          + "/".join(f"{v:.2f}" for v in q) + f"  {hi_deep:.2f} | {ent_txt}")
print(f"R2 selection: {'PASS' if r2_ok else 'FAIL (debug the seed path)'}")
k_o, e_o = sum(n_obs.values()), sum(n_exp.values())
ub = 0.5 * chi2.ppf(0.975, 2 * k_o + 2)
print("R3 entries at beta 0.01-0.06 by source dust1 (observed / expected from the ladder's fresh rates): "
      + ", ".join(f"[{b0:.3g}, {b1:.3g}) {n_obs[(b0, b1)]}/{n_exp[(b0, b1)]:.1f}" for b0, b1 in LADDER_FRONT)
      + f"; total {k_o}/{e_o:.1f} (95% upper {ub:.1f})")
r3 = ("within" if e_o > 0 and 1 / 3 <= k_o / e_o <= 3 else "below" if ub < e_o / 3 else
      "above" if e_o > 0 and k_o > 3 * e_o else "inconclusive")
print(f"R3 transfer: {r3}")
print(f"R4 leak / retention (front): chains with an entry but high at their end {leak_end}; next-step seeds after an "
      f"entry {ret_seeds} (expected M x weight {ret_exp:.1f})")
for p1 in ("A", "B"):
    fn = os.path.join(WD, f"smc_s1_{p1}.pkl")
    if os.path.exists(fn):
        r1 = smc.load_smc_checkpoint(fn)["records"]
        b1 = np.array([r["beta_new"] for r in r1])
        z1 = np.array([r["log_Z"] for r in r1])
        print(f"R5 log Z at beta {sc['beta']:.4g}: SC {sc['log_Z']:.2f}, S1 {p1} "
              f"{np.interp(np.log(sc['beta']), np.log(b1), z1):.2f}")
n_hi = sum(n_hi_bin.values())
print("R6 high chain-states at beta 0.01-0.06 by dust1: " + ", ".join(
    f"[{b0:.3g}, {b1:.3g}) {n_hi_bin[(b0, b1)] / max(n_hi, 1):.3f}" for b0, b1 in LADDER_FRONT) + f" (of {n_hi})")
rl, rc = np.array(res_len), np.array(res_cens, bool)
persist = float(rc.mean()) if len(rc) else np.nan
print(f"R6 raw entries {len(rl)}: residence median {np.median(rl) if len(rl) else np.nan:.1f} states (censored at the "
      f"chain's end), still low at the end {persist:.2f}; committed reverse crossings {n_rev} per {n_low_src} low "
      f"chain-states ({n_rev / max(n_low_src, 1):.3g})")
found = []
if not r2_ok or zero_seed_steps:
    found.append(f"lost at selection (R2 {'PASS' if r2_ok else 'FAIL'}; steps with M w >= 1 and no low seed: "
                 f"{zero_seed_steps or 'none'}) -> allocation / resampling")
reverting = len(rl) > 0 and np.median(rl) < C_COMMIT and persist < 0.25
if r3 == "below" or reverting:
    found.append(f"mutation (R3 {r3}{'; entries revert' if reverting else ''}) -> a mutation improvement")
if not found and r3 in ("within", "above"):
    found.append("healthy -> independent full runs to beta = 1 with posterior and evidence comparisons (cost to the user)")
print("reading (pre-stated): " + ("; ".join(found) if found else f"no outcome applies (R3 {r3}): reported"))


# %% [7b] SC follow-up checks (CPU; after [7], same kernel). Written 2026-10-30 after the [7] output, so these are
# post-hoc checks of [7]'s readings, labelled as such:
#   (a) R2 used |n - M w| <= 2, which holds only for low states contiguous in the population order; at the hot steps
#       they were spread over ~100-400 lineages, where systematic M-of-N gives binomial-like scatter. Here: is every
#       logged seed set an exact systematic draw (a u in [0, 1) reproducing it), and is each step's low count consistent
#       with the exact distribution of the count over u (mid-p in [0.001, 0.999]; chi2 of the z's within its 99%)?
#       PASS -> "lost at selection" does not apply; FAIL -> debug the seed path before any further run.
#   (b) R6's "entries revert" pooled every crossing of the 0.686 threshold, including jitter of shallow states near it
#       (dust1 10% quantile 0.6-0.9 over the hot steps). Here by the depth of the entered state, deep (< 0.2, the
#       beta = 1 basin sits at 0.088) vs shallow [0.2, 0.686), and by front window: residence, still low at the chain's
#       end, committed reverse crossings per low chain-state. Deep entries that persist (median residence >= C_COMMIT or
#       >= 25% still low at the end) -> "reverting" was the threshold's jitter, not the basin's.
#   (c) R5: SC's log Z at 0.06 is 4.1 / 4.6 nat below S1 A / B (A - B 0.5). Where does the gap open? Per SC step the
#       gap to S1 (interpolated in ln beta), gap / beta, and the median V difference at matched beta. Same prior draws
#       at beta ~ 0 make the step-0 V quantiles directly comparable. Reading: V medians shifted by a constant from
#       beta ~ 0 on and gap ~ -beta x that constant -> a V offset between the runs' setups (check the reference before
#       any further run); V medians equal at beta ~ 0 and the gap opening in a window -> the population missed mass
#       there (report the window; the dust1 split does not show it -> other summaries, evaluation only); W1 WA / WB
#       against S1 at the same betas for scale (WB kept low dust1 and ended 0.84 nat below S1 at beta = 1).
U_GRID = (np.arange(4096) + 0.5) / 4096


def sys_interval(logW, seeds, m):
    """The u-interval [lo, hi) of systematic_resample(logW, m) reproducing ``seeds`` (empty if lo >= hi)."""
    c = np.cumsum(np.exp(np.asarray(logW, float)))
    c[-1] = 1.0
    c0 = np.concatenate([[0.0], c[:-1]])
    k = np.arange(m)
    s = np.asarray(seeds, int)
    return max(0.0, float(np.max(m * c0[s] - k))), min(1.0, float(np.min(m * c[s] - k)))


def sys_counts(logW, mask, m):
    c = np.cumsum(np.exp(np.asarray(logW, float)))
    c[-1] = 1.0
    idx = np.searchsorted(c, (U_GRID[:, None] + np.arange(m)[None, :]) / m, side="left")
    return mask[idx].sum(1)


# (a)
bad_path, zs, mids, rows_a = [], [], [], []
for k, lg in enumerate(logs):
    w = np.exp(np.asarray(lg["logW"], float))
    w /= w.sum()
    low = np.asarray(lg["S"], float)[:, J_D1] < D1_THR
    seeds = np.asarray(lg["seeds"])
    lo, hi = sys_interval(lg["logW"], seeds, M_sc)
    if not (hi - lo > -1e-9 and np.all(np.diff(seeds) >= 0)):
        bad_path.append(k)
    n = int(low[seeds].sum())
    cnt = sys_counts(lg["logW"], low, M_sc)
    mu, sd = cnt.mean(), cnt.std()
    if M_sc * w[low].sum() >= 1:
        mid = float(np.mean(cnt < n) + 0.5 * np.mean(cnt == n))
        mids.append(mid)
        if sd > 0:
            zs.append((n - mu) / sd)
    rows_a.append((k, n, mu, sd, np.sqrt(M_sc * w[low].sum() * (1 - w[low].sum())), len(np.unique(np.asarray(lg["roots"])[low]))))
print("(a) step: low seeds, exact systematic mean +- sd over u (binomial sd), low roots")
print("   " + "; ".join(f"{k}: {n} {mu:.1f}+-{sd:.1f} ({sb:.1f}) r{r}" for k, n, mu, sd, sb, r in rows_a[::5]))
zs, mids = np.array(zs), np.array(mids)
chi_ok = np.sum(zs ** 2) <= chi2.ppf(0.99, len(zs))
mid_ok = np.all((mids >= 0.001) & (mids <= 0.999))
print(f"(a) seed path: {'every step an exact systematic draw' if not bad_path else f'NOT reproducible at steps {bad_path}'}; "
      f"sum of (n - mean) {np.sum([r[1] - r[2] for r in rows_a]):+.1f}; chi2 {np.sum(zs ** 2):.1f} / {len(zs)} "
      f"(99% {chi2.ppf(0.99, len(zs)):.1f}); mid-p range {mids.min():.3f}-{mids.max():.3f}")
print(f"(a) selection (post hoc): {'PASS' if not bad_path and chi_ok and mid_ok else 'FAIL (debug the seed path)'}")

# (b)
DEEP, WINS = 0.2, {"0.01-0.03": (0.01, 0.03), "0.03-0.06": (0.03, 0.0601)}
acc_b = {(wn, d): {"res": [], "cens": []} for wn in WINS for d in ("deep", "shallow")}
rev_b = {(wn, d): [0, 0] for wn in WINS for d in ("deep", "shallow")}
for k, lg in enumerate(logs):
    wn = next((n_ for n_, (a, b) in WINS.items() if a <= lg["beta_new"] < b), None)
    if wn is None:
        continue
    C = np.asarray(logs[k + 1]["S"] if k + 1 < len(logs) else sc["S"], float)
    dc = C[:, J_D1].reshape(M_sc, P_sc)
    lc = dc < D1_THR
    for m_i, t_i in zip(*np.nonzero(~lc[:, :-1] & lc[:, 1:])):
        d = "deep" if dc[m_i, t_i + 1] < DEEP else "shallow"
        run = lc[m_i, t_i + 1:]
        acc_b[(wn, d)]["cens"].append(bool(run.all()))
        acc_b[(wn, d)]["res"].append(int(len(run) if run.all() else np.argmin(run)))
    tmax = P_sc - C_COMMIT
    rev = lc[:, :tmax].copy()
    for c in range(1, C_COMMIT + 1):
        rev &= ~lc[:, c:tmax + c]
    deep_src = dc[:, :tmax] < DEEP
    for d, sel in (("deep", deep_src), ("shallow", ~deep_src)):
        rev_b[(wn, d)][0] += int((rev & sel).sum())
        rev_b[(wn, d)][1] += int((lc[:, :tmax] & sel).sum())
print("(b) raw entries into low dust1 by the entered state's depth (residence censored at the chain's end):")
persist_deep = []
for (wn, d), v in acc_b.items():
    r_, c_ = np.array(v["res"]), np.array(v["cens"], bool)
    pr = float(c_.mean()) if len(c_) else np.nan
    if d == "deep" and len(r_):
        persist_deep.append(np.median(r_) >= C_COMMIT or pr >= 0.25)
    nr, nl = rev_b[(wn, d)]
    print(f"    beta {wn} {d:7s}: {len(r_):5d} entries, residence median {np.median(r_) if len(r_) else np.nan:.1f}, "
          f"still low at the end {pr:.2f}; committed reverse crossings {nr} per {nl} low chain-states "
          f"({nr / max(nl, 1):.3g})")
print("(b) reading (post hoc): " + ("deep entries persist: 'reverting' was the threshold's jitter" if persist_deep
      and all(persist_deep) else "deep entries revert too: the mutation outcome stands" if persist_deep
      else "no deep entries at the front: reported"))

# (c)
def path_of(fn):
    rr = smc.load_smc_checkpoint(fn)["records"]
    return (np.array([r["beta_new"] for r in rr]), np.array([r["log_Z"] for r in rr]),
            np.array([r["V_quantiles"] for r in rr], float))


b_sc, z_sc, vq_sc = path_of(SC_CKPT)
refs = {f"S1 {p}": os.path.join(WD, f"smc_s1_{p}.pkl") for p in ("A", "B")}
refs.update({f"W1 {p}": os.path.join(WD, f"smcw_w1_{p}.pkl") for p in ("WA", "WB")})     # [4] not run here
B_SHOW = (1e-6, 1e-4, 1e-3, 0.003, 0.006, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.06)
print("(c) log Z gap to S1 A at beta " + " ".join(f"{b:g}" for b in B_SHOW))
pa = path_of(refs["S1 A"])
zA = lambda bb: np.interp(np.log(bb), np.log(pa[0]), pa[1])
for name, fn in [("SC", SC_CKPT)] + list(refs.items())[1:]:
    if not os.path.exists(fn):
        continue
    b_, z_, _ = path_of(fn) if name != "SC" else (b_sc, z_sc, vq_sc)
    g = [np.interp(np.log(bb), np.log(b_), z_) - zA(bb) if b_[0] <= bb <= b_[-1] else np.nan for bb in B_SHOW]
    print(f"    {name:6s} " + " ".join(f"{x:+.2f}" for x in g))
g_sc = z_sc - zA(b_sc)
sel = b_sc >= 0.005
print(f"(c) SC gap / beta over beta >= 0.005: {np.round(g_sc[sel] / b_sc[sel], 1)}")
vqA = np.array([np.interp(np.log(b_sc), np.log(pa[0]), pa[2][:, j]) for j in range(3)]).T
print(f"(c) step-0 V 5/50/95%: SC {np.round(vq_sc[0], 1)}, S1 A first record {np.round(pa[2][0], 1)} (beta "
      f"{b_sc[0]:.2g} / {pa[0][0]:.2g})")
print("(c) median V, SC - S1 A at matched beta: " + ", ".join(
    f"{b_sc[k]:.3g}: {vq_sc[k, 1] - vqA[k, 1]:+.1f}" for k in range(0, len(b_sc), 5)))


# %% [7c] Where the waste-free log Z gap comes from (CPU; after [7b], same kernel). Written 2026-10-30 after [7b](c):
# all three waste-free populations (SC 256 x 20 systematic, WA / WB 128 x 20 multinomial) fall 2.3-4.6 nat below S1
# A over beta 0.006-0.025 and stay flat after; S1 B tracks A within 0.6. Not a V offset (gap / beta not constant,
# median V differences of both signs) and not the dust1 basin (SC kept it, WA lost it, both ~ -4). Two general
# candidates: (i) lag: the population trails the moving target at the front (a waste-free state at chain position t
# has t moves since its seed, ~9.5 on average per stage vs S1's 20 at a similar stage count; Z-hat stays unbiased for
# invariant kernels, but ln Z-hat then falls low with a heavy right tail); (ii) a configuration S1 holds and the
# waste-free populations miss (not dust1).
# Primary, reference-free: the drift along SC's chains at fixed beta_new. Seeds selected from an equilibrated population
# give a stationary chain (E V_t constant in t); a lagging population relaxes along the chain. Drift of V (last minus
# seed, mean over the M chains, z against its standard error) and of each summary (in population sd).
# Secondary: SC's chain population vs the exploration ladder's slot states at the nearest rung (|d ln beta| <= 0.15,
# sweeps >= BURN_L): standardized summary differences and V quantiles; S1 A / B's median V from their records.
# Pre-stated reading:
#   lag: at >= half of the steps with beta_new in 0.006-0.025 the V drift is positive with z >= 3, and at beta >= 0.04
#     the drift is within z < 3 and no summary differs from the ladder by > 0.3 sd -> relaxation per stage at the
#     front is the lever: a general adaptive move count (more moves per lineage while the along-chain drift is
#     significant), a bounded scene screen over the gap window first (user's go);
#   missed configuration: some summary differs from the ladder by > 0.5 sd at every matched step over 0.025-0.06 ->
#     report which (evaluation only) before any full run;
#   neither: reported; the gap stays unexplained (waste-free ln Z-hat scatter).
BURN_L, GAP_WIN, LATE = 1000, (0.006, 0.025), 0.04
names_s = list(pilot["summary_names"])
b_lad = np.asarray(pilot["betas"], float)
sw_l = np.asarray(pilot["summary_sweeps"])
keep_l = sw_l >= BURN_L
S_lad = np.asarray(pilot["summaries"], np.float32)[keep_l]           # (T, slots, J), slot order
V_lad = np.asarray(pilot["V"], float)[sw_l][keep_l]                  # (T, slots), slot order
pb = path_of(refs["S1 B"]) if os.path.exists(refs["S1 B"]) else None
print("(c2) beta_new | V drift seed->last (z) | top summary drift (sd) | SC V 5/50/95 | ladder slot beta, V 5/50/95 | "
      "S1 A / B median V | max |SC - ladder| (sd)")
win_z, late_ok, miss = [], [], {}
for k, lg in enumerate(logs):
    bn = lg["beta_new"]
    if bn < 0.003:
        continue
    src = logs[k + 1] if k + 1 < len(logs) else sc
    CS = np.asarray(src["S"], float).reshape(M_sc, P_sc, -1)
    CV = np.asarray(src["V"], float).reshape(M_sc, P_sc)
    dv = CV[:, -1] - CV[:, 0]
    z = dv.mean() / (dv.std(ddof=1) / np.sqrt(M_sc))
    sd_pop = CS.reshape(-1, CS.shape[-1]).std(0)
    ds = (CS[:, -1].mean(0) - CS[:, 0].mean(0)) / np.where(sd_pop > 0, sd_pop, np.nan)
    j_top = int(np.nanargmax(np.abs(ds)))
    flat_S, flat_V = CS.reshape(-1, CS.shape[-1]), CV.reshape(-1)
    txt_l, dmax = "        -", np.nan
    j_l = int(np.argmin(np.abs(np.log(b_lad) - np.log(bn))))
    if abs(np.log(b_lad[j_l]) - np.log(bn)) <= 0.15:
        Sl, Vl = S_lad[:, j_l].astype(float), V_lad[:, j_l]
        sdl = Sl.std(0)
        dd = (flat_S.mean(0) - Sl.mean(0)) / np.where(sdl > 0, sdl, np.nan)
        j_m = int(np.nanargmax(np.abs(dd)))
        dmax = float(np.abs(dd[j_m]))
        txt_l = (f"{b_lad[j_l]:.3g}, " + "/".join(f"{v:.0f}" for v in np.percentile(Vl, [5, 50, 95]))
                 + f" | ... | {dmax:.2f} ({names_s[j_m]})")
        if 0.025 <= bn <= 0.06:
            for j in np.nonzero(np.abs(dd) > 0.5)[0]:
                miss[names_s[j]] = miss.get(names_s[j], 0) + 1
            miss["_n"] = miss.get("_n", 0) + 1
        if bn >= LATE:
            late_ok.append(z < 3 and dmax <= 0.3)
    elif bn >= LATE:
        late_ok.append(z < 3)
    if GAP_WIN[0] <= bn <= GAP_WIN[1]:
        win_z.append(z)
    s1 = f"{np.interp(np.log(bn), np.log(pa[0]), pa[2][:, 1]):.0f}" + (
        f" / {np.interp(np.log(bn), np.log(pb[0]), pb[2][:, 1]):.0f}" if pb is not None else "")
    txt_l = txt_l.replace("...", s1) if "..." in txt_l else txt_l + f" | {s1} | -"
    print(f"  {bn:.4g} | {dv.mean():+8.1f} ({z:+5.1f}) | {names_s[j_top]} {ds[j_top]:+.2f} | "
          + "/".join(f"{v:.0f}" for v in np.percentile(flat_V, [5, 50, 95])) + f" | {txt_l}")
win_z = np.array(win_z)
lag = len(win_z) > 0 and np.mean(win_z >= 3) >= 0.5 and len(late_ok) > 0 and all(late_ok)
n_m = miss.pop("_n", 0)
missed = [nm for nm, c in miss.items() if n_m > 0 and c == n_m]
print(f"(c2) gap window {GAP_WIN}: V drift z >= 3 at {int(np.sum(win_z >= 3))} / {len(win_z)} steps; beta >= {LATE}: "
      f"settled {sum(late_ok)} / {len(late_ok)}; summaries > 0.5 sd from the ladder at every matched step over "
      f"0.025-0.06 ({n_m} steps): {missed or 'none'}")
print("(c2) reading (pre-stated): " + "; ".join(
    [s for s, ok in (("lag -> relaxation per stage at the front (adaptive move count; bounded screen, user's go)", lag),
                     (f"missed configuration in {missed} (evaluation only) before any full run", bool(missed))) if ok]
    or ["neither: the gap stays unexplained (waste-free ln Z-hat scatter)"]))


# %% [7d] log Z increments by thermodynamic integration (CPU; after [7c], same kernel). Written 2026-10-30 after [7c]
# (post hoc, labelled): [7c]'s pre-stated reading printed "neither", but its window (0.006-0.025, from the coarse gap
# table) was wider than where the gap opens. Over beta 0.016-0.023 SC's median V (= log-likelihood, same convention as
# the ladder) sat 300-900 below the ladder's and 30-500 below S1's, with the along-chain drift at z >= 3 in 4 of 6
# steps; S1 itself sat below the ladder at 0.018-0.020. d ln Z / d beta = E_beta[V], so each population's own mean V
# integrated over beta should reproduce its ln Z-hat increments, and the ladder's gives a third, independent increment.
# Per window: TI of the ladder's slot means (trapezoid over the slots; SE from 10 batch means per slot, and the
# half-grid trapezoid as a discretization check), TI of SC's chain-population means, and the ln Z-hat increments of SC,
# S1 A / B, WA / WB (interpolated in ln beta).
# Pre-stated reading:
#   SC's TI matches SC's ln Z-hat increment within 0.5 nat in each window -> the gap is SC's population's V, not the
#     estimator's bookkeeping;
#   the ladder's TI exceeds S1's increment over 0.015-0.025 by > max(1 nat, 3 SE + discretization) -> S1 lags too, so
#     no SMC run here is a log Z reference across this transition; within that -> S1 is the reference and the waste-free
#     deficit there is lag;
#   logmass[core] (SC vs ladder 0.58-0.77 sd at beta 0.03-0.06 in [7c], V matching) is reported by quantiles,
#     evaluation only.
TI_WIN = ((0.006, 0.015), (0.015, 0.025), (0.025, 0.06), (0.006, 0.06))


def ti(b, e, lo, hi):
    """Trapezoid of e(b) over [lo, hi], e interpolated linearly in b at the ends."""
    m = (b > lo) & (b < hi)
    bb = np.concatenate([[lo], b[m], [hi]])
    ee = np.concatenate([[np.interp(lo, b, e)], e[m], [np.interp(hi, b, e)]])
    return float(np.trapz(ee, bb))


o_l = np.argsort(b_lad)
bl = b_lad[o_l]
El = V_lad[:, o_l].mean(0)
nb = 10
Tb = V_lad.shape[0] // nb
Eb = V_lad[:nb * Tb, o_l].reshape(nb, Tb, -1).mean(1)              # (batches, slots)
b_c, E_c = [], []
for k, lg in enumerate(logs):
    src = logs[k + 1] if k + 1 < len(logs) else sc
    b_c.append(lg["beta_new"])
    E_c.append(float(np.mean(np.asarray(src["V"], float))))
b_c, E_c = np.array(b_c), np.array(E_c)
zpath = {"SC": (b_sc, z_sc)}
for nm in ("S1 A", "S1 B", "W1 WA", "W1 WB"):
    if os.path.exists(refs[nm]):
        p_ = path_of(refs[nm])
        zpath[nm] = (p_[0], p_[1])
inc = lambda nm, lo, hi: float(np.diff(np.interp(np.log([lo, hi]), np.log(zpath[nm][0]), zpath[nm][1]))[0])
s1_lags = None
print("(d) window | ladder TI (SE, half-grid diff) | SC TI of its chain means | ln Z-hat increments: "
      + ", ".join(zpath))
for lo, hi in TI_WIN:
    t_l = ti(bl, El, lo, hi)
    se = np.std([ti(bl, Eb[i], lo, hi) for i in range(nb)], ddof=1) / np.sqrt(nb)
    disc = abs(ti(bl[::2], El[::2], lo, hi) - t_l)
    t_c = ti(b_c, E_c, lo, hi)
    incs = {nm: inc(nm, lo, hi) for nm in zpath}
    print(f"  [{lo:g}, {hi:g}] | {t_l:9.2f} ({se:.2f}, {disc:.2f}) | {t_c:9.2f} (vs own {incs['SC']:+.2f}: "
          f"{t_c - incs['SC']:+.2f}) | " + ", ".join(f"{v:9.2f}" for v in incs.values()))
    if (lo, hi) == (0.015, 0.025) and "S1 A" in incs:
        s1_ref = max(incs["S1 A"], incs.get("S1 B", -np.inf))
        s1_lags = t_l - s1_ref > max(1.0, 3 * se + disc)
J_LMC = names_s.index("logmass[core]")
for bq in (0.0197, 0.06):
    k_ = int(np.argmin(np.abs(np.log(b_c) - np.log(bq))))
    src = logs[k_ + 1] if k_ + 1 < len(logs) else sc
    j_l = int(np.argmin(np.abs(np.log(b_lad) - np.log(bq))))
    print(f"(d) logmass[core] 5/25/50/75/95% at beta {b_c[k_]:.3g}: SC "
          + "/".join(f"{v:.2f}" for v in np.percentile(np.asarray(src["S"], float)[:, J_LMC], [5, 25, 50, 75, 95]))
          + f"; ladder slot {b_lad[j_l]:.3g} "
          + "/".join(f"{v:.2f}" for v in np.percentile(S_lad[:, j_l, J_LMC], [5, 25, 50, 75, 95])))
print("(d) reading (pre-stated): " + ("S1 lags too: no SMC run here is a log Z reference across 0.015-0.025"
      if s1_lags else "S1 is the reference; the waste-free deficit over the transition is lag" if s1_lags is False
      else "S1 A missing: reported"))


# %% [7e] What lags in SC's transition (CPU; after [7c], same kernel; evaluation only). Written 2026-10-30 after SMCW-T4
# (toy not informative: no lag at P = 20; at equal work waste-free was no worse than S1 there, unlike the scene).
# Before any scene run: which coordinates distinguish SC's lagging states? Steps with beta_new in LAG_WIN (V drift
# z >= 3 in [7c]). Per step: (1) SC chain population vs the ladder slot, standardized mean difference per summary (ladder
# sd); (2) within SC, the low-V tail (V below the ladder's 5% quantile): its share, and per summary the standardized
# difference tail vs rest (SC sd); (3) per summary the along-chain drift (last - seed) / population sd.
# Pre-stated reading (over the LAG_WIN steps):
#   localized: <= 5 summaries reach |tail vs rest| >= 1 at most steps and the same ones differ from the ladder by
#     >= 0.5 -> the lag runs along a few slow coordinates (names reported, evaluation only): the local kernel's slow
#     directions (cf. the parked within-region kernel item) are the lever to examine;
#   diffuse: no summary reaches 1 at most steps -> a broad contraction lag: move count / schedule is the lever to
#     examine;
#   otherwise mixed, reported.
LAG_WIN = (0.016, 0.023)
hits_tail, hits_lad, n_lw = {}, {}, 0
for k, lg in enumerate(logs):
    bn = lg["beta_new"]
    if not LAG_WIN[0] <= bn <= LAG_WIN[1]:
        continue
    n_lw += 1
    src = logs[k + 1] if k + 1 < len(logs) else sc
    S_c, V_c = np.asarray(src["S"], float), np.asarray(src["V"], float)
    CS = S_c.reshape(M_sc, P_sc, -1)
    j_l = int(np.argmin(np.abs(np.log(b_lad) - np.log(bn))))
    Sl, Vl = S_lad[:, j_l].astype(float), V_lad[:, j_l]
    sdl = np.where(Sl.std(0) > 0, Sl.std(0), np.nan)
    d_lad = (S_c.mean(0) - Sl.mean(0)) / sdl
    tail = V_c < np.percentile(Vl, 5)
    sdc = np.where(S_c.std(0) > 0, S_c.std(0), np.nan)
    d_tail = (S_c[tail].mean(0) - S_c[~tail].mean(0)) / sdc if 10 <= tail.sum() <= len(tail) - 10 else np.full(len(sdc), np.nan)
    d_ch = (CS[:, -1].mean(0) - CS[:, 0].mean(0)) / sdc
    top_t = np.argsort(-np.nan_to_num(np.abs(d_tail)))[:6]
    top_l = np.argsort(-np.nan_to_num(np.abs(d_lad)))[:6]
    for j in np.nonzero(np.abs(np.nan_to_num(d_tail)) >= 1)[0]:
        hits_tail[names_s[j]] = hits_tail.get(names_s[j], 0) + 1
    for j in np.nonzero(np.abs(np.nan_to_num(d_lad)) >= 0.5)[0]:
        hits_lad[names_s[j]] = hits_lad.get(names_s[j], 0) + 1
    print(f"(e) beta {bn:.4g} (ladder slot {b_lad[j_l]:.3g}): low-V tail {tail.mean():.2f} of SC (ladder 0.05)")
    print("    tail vs rest: " + ", ".join(f"{names_s[j]} {d_tail[j]:+.2f}" for j in top_t))
    print("    SC vs ladder: " + ", ".join(f"{names_s[j]} {d_lad[j]:+.2f} (chain drift {d_ch[j]:+.2f})" for j in top_l))
most = lambda h: sorted([nm for nm, c in h.items() if c > n_lw / 2])
loc_t, loc_l = most(hits_tail), most(hits_lad)
both = sorted(set(loc_t) & set(loc_l))
print(f"(e) summaries with |tail vs rest| >= 1 at most of {n_lw} steps: {loc_t or 'none'}; |SC vs ladder| >= 0.5: "
      f"{loc_l or 'none'}; both: {both or 'none'}")
print("(e) reading (pre-stated): " + ("localized along " + ", ".join(both) if both and len(loc_t) <= 5 else
      "diffuse: a broad contraction lag" if not loc_t else "mixed: reported"))


# %% [7f] How far SC's chains move each coordinate in the transition (CPU; after [7e], same kernel; evaluation only).
# Written 2026-10-30 after [7e]: its pre-stated reading printed "diffuse", but SC's offsets from the ladder at
# 0.016-0.023 concentrated in galaxy-wide coordinates (shared tage, dust4, log_hbeta_to_l5500 at 0.5-1.6 ladder sd; the
# three logzsol regional means in lockstep, i.e. its smooth level) with along-chain drift <= 0.13 sd per 19 moves.
# From SC's records (movement over each step's chains): seed-to-last correlation across chains and pooled within-chain
# sd / population sd, for those coordinates, dust1 and the median over all summaries.
# Pre-stated reading: seed-to-last correlation >= 0.9 for tage, dust4, log_hbeta_to_l5500 and logzsol[mid] at most
# LAG_WIN steps while the median over summaries is < 0.7 -> within a stage the chains barely move the galaxy-wide
# coordinates (consistent with a lag along them; a hypothesis for a prospective test, not a verdict); otherwise reported.
FOCUS = ["tage", "dust4", "log_hbeta_to_l5500", "logzsol[mid]", "dust1"]
j_f = [names_s.index(n_) for n_ in FOCUS]
n_ok, n_st = 0, 0
print("(f) beta_new | seed-last corr: " + ", ".join(FOCUS) + ", median all | within / population sd: same")
for rec in sc["records"]:
    bn = rec["beta_new"]
    mv = rec.get("movement")
    if mv is None or not (0.01 <= bn <= 0.03):
        continue
    cr, wp = np.asarray(mv["seed_last_corr"], float), np.asarray(mv["within_over_population_sd"], float)
    print(f"  {bn:.4g} | " + " ".join(f"{cr[j]:.2f}" for j in j_f) + f" {np.nanmedian(cr):.2f} | "
          + " ".join(f"{wp[j]:.2f}" for j in j_f) + f" {np.nanmedian(wp):.2f}")
    if LAG_WIN[0] <= bn <= LAG_WIN[1]:
        n_st += 1
        n_ok += int(np.all(cr[j_f[:4]] >= 0.9) and np.nanmedian(cr) < 0.7)
print(f"(f) reading (pre-stated): {n_ok} / {n_st} LAG_WIN steps meet it -> "
      + ("the chains barely move the galaxy-wide coordinates within a stage" if n_st and n_ok > n_st / 2
         else "reported (not met)"))


# %% [8] SB projection (CPU; needs [0] and [6]'s definitions). Written 2026-10-30 (review of the SB design adopted):
# a fresh population, M = 256 systematic, CESS 0.8, P = 20 to the branch point beta B_BR, then P = 40 to B_END (a
# predetermined schedule; the window comes from SC's log Z gap, not from configuration labels: a mechanism screen, not
# a method). Projection from SC's measured per-stage move seconds: hot part as SC's stages with beta_new < B_BR, the
# window's move seconds x 39 / 19, non-move time per stage (selection, checkpoint saves, stage logs; from SC's logged
# wall when present) scaled by N; stages beyond B_END omitted. SC's adaptive path stands in for the new run's (its
# stage count can change with P); this is an unverified projection. The cap is frozen at 1.25 x the projection
# (rounded up to 0.25 h) in SB_CAP_FILE on the first run of [9].
B_BR, B_END = 0.012, 0.03
sc_recs = smc.load_smc_checkpoint(SC_CKPT)["records"]
b_r = np.array([r["beta_new"] for r in sc_recs])
sec_r = np.array([r["seconds"] for r in sc_recs])
walls_sc = json.load(open(SC_WALL)) if os.path.exists(SC_WALL) else []
wall_sc = sum(w["seconds"] for w in walls_sc)
over = (wall_sc - sec_r.sum()) / len(sec_r) if walls_sc else np.nan
hot_m, win_m = b_r < B_BR, (b_r >= B_BR) & (b_r <= B_END)
proj = {}
for P_w in (20, 40, 80):
    mv = sec_r[hot_m].sum() + sec_r[win_m].sum() * (P_w - 1) / 19
    ov = np.nan_to_num(over) * (hot_m.sum() + win_m.sum() * P_w / 20)
    proj[P_w] = (mv + ov) / 3600
print(f"SC: {len(sec_r)} stages, move {sec_r.sum() / 3600:.2f} h, logged wall {wall_sc / 3600:.2f} h "
      f"({len(walls_sc)} calls), non-move {over:.0f} s per stage; hot part (beta_new < {B_BR}) {hot_m.sum()} stages "
      f"{sec_r[hot_m].sum() / 3600:.2f} h move; window [{B_BR}, {B_END}] {win_m.sum()} stages {sec_r[win_m].sum() / 3600:.2f} h")
print("SB projection to beta " + f"{B_END}: " + ", ".join(f"P = {p} in the window {h:.2f} h" for p, h in proj.items())
      + (" (non-move time unknown: SC wall log missing)" if not walls_sc else ""))
SB_PROJ_H = proj[40]


# %% [9] SB (GPU; needs the user's go): base population (P = 20) to the branch point, a complete branch checkpoint
# there, then the P = 40 branch to B_END. Own seed and prior draws (independent of SC); labeler as SC (evaluation only);
# stage logs on. Cap frozen in SB_CAP_FILE (incl. setup and the branch save), logged per call; rerun to continue (exact
# resume of both phases). Host memory ~1 GB per population copy at P = 40 (two checkpoint saves per stage). The base
# run, continued later with P = 20, is a paired P = 20 arm (shared history and stream); P = 80 is a later option.
SB_SEED = 20261104
SCHED40 = ((0.0, 20), (B_BR, 40))
SB = dict(n_seeds=256, cess_target=0.8, beta_end=B_END, seed_scheme="systematic", log_stages=True)
SB_CKPT, SB40_CKPT = os.path.join(WD, "smcw_sb.pkl"), os.path.join(WD, "smcw_sb40.pkl")
SB_WALL, SB_CAP_FILE = os.path.join(WD, "smcw_sb_wall.json"), os.path.join(WD, "smcw_sb_cap.json")
if not os.path.exists(SB_CAP_FILE):
    json.dump({"cap_h": float(np.ceil(1.25 * SB_PROJ_H * 4) / 4), "projection_h": float(SB_PROJ_H),
               "written": time.strftime("%Y-%m-%d %H:%M")}, open(SB_CAP_FILE, "w"))
SB_CAP_H = json.load(open(SB_CAP_FILE))["cap_h"]
walls_sb = json.load(open(SB_WALL)) if os.path.exists(SB_WALL) else []
left_sb = lambda: 3600 * SB_CAP_H - sum(w["seconds"] for w in walls_sb)
SB_BRANCH = smc.wastefree_branch_path(SB_CKPT, B_BR)


def sb_call(what, fn):
    t_call = time.time()
    try:
        return fn()
    finally:
        walls_sb.append({"seconds": time.time() - t_call, "what": what, "ended": time.strftime("%Y-%m-%d %H:%M")})
        json.dump(walls_sb, open(SB_WALL, "w"))


print(f"SB: cap {SB_CAP_H} h (projection {json.load(open(SB_CAP_FILE))['projection_h']:.2f} h), "
      f"{left_sb() / 3600:.2f} h left")
if left_sb() > 60 and not os.path.exists(SB_BRANCH):
    sb = sb_call("base", lambda: smc.smc_run_wastefree(
        init, move, chain_length=20, seed=SB_SEED, checkpoint_path=SB_CKPT, time_budget=left_sb(), labeler=labeler_d1,
        verbose=1, branch_at=(B_BR,), stop_at_branch=True, **SB))
    print(f"SB base: status {sb['status']}; beta {sb['beta']:.4g}; stages {sb['step']}; log Z {sb['log_Z']:.3f}")
if os.path.exists(SB_BRANCH) and not os.path.exists(SB40_CKPT):
    smc.branch_wastefree(SB_BRANCH, SB40_CKPT, chain_length=SCHED40)
if os.path.exists(SB40_CKPT):
    st40 = smc.load_smc_checkpoint(SB40_CKPT)
    if st40["status"] != "done" and left_sb() > 60:
        st40 = sb_call("P40", lambda: smc.smc_run_wastefree(
            init, move, chain_length=SCHED40, seed=SB_SEED, checkpoint_path=SB40_CKPT, time_budget=left_sb(),
            labeler=labeler_d1, verbose=1, **SB))
    print(f"SB P = 40: status {st40['status']}; beta {st40['beta']:.4g}; stages {st40['step']}; log Z "
          f"{st40['log_Z']:.3f}; wall {sum(w['seconds'] for w in walls_sb) / 3600:.2f} h over {len(walls_sb)} call(s); "
          f"host max RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.2f} GB")
elif left_sb() <= 60:
    print(f"SB: cap used ({SB_CAP_H} h); continuing needs the user's go")
model.set_parameters(np.asarray(ST["init"]["theta_ref"], float))


# %% [10] SB reading (CPU; after [9]; self-contained apart from [0], [6], [8]-[9] definitions). Frozen 2026-10-30
# before the run (review adopted). Quantities, the same code for SC (P = 20) and SB40:
#   E (evidence): the window increment ln Z-hat(0.025) - ln Z-hat(0.015) (interpolated in ln beta) against the
#     ladder's TI over the same window; discrepancy d = ladder - increment. SC: d = 12.75 - 8.67 = 4.08 (recomputed).
#   O (offsets): on the grid G_SB = 0.016, 0.018, 0.020, 0.022, 0.024, the chain population after the step nearest each
#     grid beta (|d ln beta| <= 0.1) against the nearest ladder slot: the RMS over FOCUS_SB of the standardized mean
#     differences (ladder sd), averaged over the grid. FOCUS_SB fixed now: dust4, tage, log_hbeta_to_l5500, logzsol[mid].
#   Reported, not gated: the mean V difference to the ladder per grid beta (ladder sd), distinct roots at the end, the
#     window's stage count and P, cap hits (status), measured wall per phase, log Z at B_BR against SC and S1 A / B.
# Outcomes (pre-stated; one new population against historical SC is a screen, not a causal verdict: run-to-run
# variability and the ladder's uncertainty remain, and a larger P changes N and the adaptive temperatures):
#   both improve (d_SB <= 0.6 d_SC, i.e. <= 2.45 at SC's 4.08, and O_SB <= 0.6 O_SC) -> evidence that longer chains
#     help, consistent with insufficient relaxation; next an independent bounded repeat (user's go) before any full run;
#   neither improves -> P = 40 did not resolve the discrepancy (does not rule out chain length; P = 80 or the paired
#     P = 20 continuation are options);
#   one improves, not the other -> inconclusive.
G_SB = (0.016, 0.018, 0.020, 0.022, 0.024)
FOCUS_SB = ["dust4", "tage", "log_hbeta_to_l5500", "logzsol[mid]"]
W_SB = (0.015, 0.025)
names_sb = list(pilot["summary_names"])
j_sb = [names_sb.index(n_) for n_ in FOCUS_SB]
bl_sb = np.asarray(pilot["betas"], float)
sw_sb = np.asarray(pilot["summary_sweeps"])
kp_sb = sw_sb >= 1000
S_l_sb = np.asarray(pilot["summaries"], np.float32)[kp_sb]
V_l_sb = np.asarray(pilot["V"], float)[sw_sb][kp_sb]
o_sb = np.argsort(bl_sb)
E_l_sb = V_l_sb[:, o_sb].mean(0)


def ti_sb(lo, hi):
    b, e = bl_sb[o_sb], E_l_sb
    m = (b > lo) & (b < hi)
    return float(np.trapz(np.r_[np.interp(lo, b, e), e[m], np.interp(hi, b, e)], np.r_[lo, b[m], hi]))


def read_run(ckpts):
    """Records of the last checkpoint (they include a branch's shared history) and its stage logs, preceded by the base
    run's logs before the branch point (a continued base run's later logs belong to another arm)."""
    st_ = smc.load_smc_checkpoint(ckpts[-1])
    lg_ = [lg for c in ckpts[:-1] for lg in smc.wastefree_stage_log(c) if float(lg["beta_new"]) < B_BR]
    lg_ = sorted(lg_ + smc.wastefree_stage_log(ckpts[-1]), key=lambda d: float(d["beta_new"]))
    return st_, lg_


def readings(ckpts):
    st_, lg_ = read_run(ckpts)
    b = np.array([r["beta_new"] for r in st_["records"]])
    z = np.array([r["log_Z"] for r in st_["records"]])
    inc = float(np.diff(np.interp(np.log(W_SB), np.log(b), z))[0])
    d = ti_sb(*W_SB) - inc
    rms, dv = [], []
    b_lg = np.array([float(l_["beta_new"]) for l_ in lg_])
    for g in G_SB:
        k = int(np.argmin(np.abs(np.log(b_lg) - np.log(g))))
        if abs(np.log(b_lg[k]) - np.log(g)) > 0.1:
            rms.append(np.nan)
            dv.append(np.nan)
            continue
        pop = lg_[k + 1] if k + 1 < len(lg_) else st_
        S_c, V_c = np.asarray(pop["S"], float), np.asarray(pop["V"], float)
        j_l = int(np.argmin(np.abs(np.log(bl_sb) - np.log(g))))
        Sl = S_l_sb[:, j_l].astype(float)
        dd = (S_c[:, j_sb].mean(0) - Sl[:, j_sb].mean(0)) / Sl[:, j_sb].std(0)
        rms.append(float(np.sqrt(np.mean(dd ** 2))))
        dv.append(float((V_c.mean() - V_l_sb[:, j_l].mean()) / V_l_sb[:, j_l].std()))
    win = (b >= W_SB[0]) & (b <= W_SB[1])
    return {"inc": inc, "d": d, "O": float(np.nanmean(rms)), "rms": rms, "dV": dv, "roots": st_["records"][-1]["n_roots"],
            "n_win": int(win.sum()), "P_win": sorted({r.get("chain_length", 20) for r, w_ in zip(st_["records"], win) if w_}),
            "status": st_["status"], "beta": st_["beta"], "zbr": float(np.interp(np.log(B_BR), np.log(b), z))}


rd = {"SC (P = 20)": readings([SC_CKPT]), "SB40": readings([SB_CKPT, SB40_CKPT])}
print(f"ladder TI over {W_SB}: {ti_sb(*W_SB):.2f}")
for nm, r in rd.items():
    print(f"{nm}: status {r['status']} (beta {r['beta']:.4g}); window increment {r['inc']:.2f}, d {r['d']:.2f}; O {r['O']:.2f} "
          f"(grid " + " ".join(f"{x:.2f}" for x in r["rms"]) + "); mean V vs ladder (sd) "
          + " ".join(f"{x:+.2f}" for x in r["dV"]) + f"; window stages {r['n_win']} at P {r['P_win']}; roots at the end "
          f"{r['roots']}; log Z at {B_BR}: {r['zbr']:.2f}")
for p1 in ("A", "B"):
    fn = os.path.join(WD, f"smc_s1_{p1}.pkl")
    if os.path.exists(fn):
        r1 = smc.load_smc_checkpoint(fn)["records"]
        print(f"S1 {p1} log Z at {B_BR}: "
              f"{np.interp(np.log(B_BR), np.log([r['beta_new'] for r in r1]), [r['log_Z'] for r in r1]):.2f}")
walls_rd = json.load(open(SB_WALL)) if os.path.exists(SB_WALL) else []
print("SB wall: " + ", ".join(f"{w['what']} {w['seconds'] / 3600:.2f} h" for w in walls_rd)
      + f"; total {sum(w['seconds'] for w in walls_rd) / 3600:.2f} h (cap {SB_CAP_H} h)")
r0, r1_ = rd["SC (P = 20)"], rd["SB40"]
e_ok, o_ok = r1_["d"] <= 0.6 * r0["d"], r1_["O"] <= 0.6 * r0["O"]
print("SB reading (pre-stated): " + (
    "both improve: evidence that longer chains help (consistent with insufficient relaxation); next an independent "
    "bounded repeat (user's go)" if e_ok and o_ok else
    "neither improves: P = 40 did not resolve the discrepancy (chain length not ruled out)" if not (e_ok or o_ok) else
    f"inconclusive (evidence {'improves' if e_ok else 'does not'}, offsets {'improve' if o_ok else 'do not'})")
      + ("" if r1_["status"] == "done" else f"; SB40 not done ({r1_['status']}): provisional"))
