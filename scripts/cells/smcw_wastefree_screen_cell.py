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
from spased.fitting.production import run_production_ladder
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
