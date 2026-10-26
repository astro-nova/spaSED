# === SMCW (GPU, gated): waste-free tempered SMC, stage W0 (design and review: todo/waste_free_smc_design.md) ===
# Runs after `python -m pytest tests/dev/test_smc2.py` passes on the server, when the GPU is free (one GPU job at a
# time). Same target, pilot, kernel and labels as S1: run cell [0] of smc1_screen_cell.py first in this kernel (pilot,
# PCS, ST, run_lanes, init, labeler, LEAVES, WD; model.theta = P2's reference).
# W0 (proposed cap 0.5 GPU h wall in total, logged): [1] a smoke run at M = 8, P = 5, three fixed stages and a short
# terminal phase (shapes, finite V, alignment, labels, checkpoint/resume); [2] bounded timing and peak memory of the
# chain move at the candidate shapes (64 lanes x 39 sweeps' storage; 128 lanes) at hot / front / cold beta, from the
# pilot's stored slot states (timing inputs only), plus the cost of evaluating prior draws; [3] the projection for W1.
# Small-shape timing is not a whole-run projection; unmeasured costs are reported as such. W1 needs its own go.

import json, os, resource, time
import numpy as np
import jax
from spased.dev import jax_smc2 as smc
from spased.fitting.production import run_production_ladder

W0_CAP_H = 0.5
W0_WALL = os.path.join(WD, "smcw_w0_wall.json")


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


def run_lanes_all(start, n, deadline):
    """The S1 lane runner, keeping every sweep's state (keep_ladder_every=1) and summaries (trace_every=1)."""
    import contextlib, io
    tb = None if deadline is None else max(deadline - time.time(), 30.0)
    with contextlib.redirect_stdout(io.StringIO()):
        return run_production_ladder(obs_list, model, sm, spatial_priors, preconditioners=PCS, continue_from=start,
                                     num_sweeps=int(n), exchange=False, region=None, trace_every=1,
                                     keep_every=10 ** 9, keep_ladder_every=1, independence=False, time_budget=tb,
                                     batch_size=16, verbose=1, progress="transient", final_report=False)


# %% [0] setup (CPU): the chain move on the S1 pilot
move = smc.lane_chain_mutator(pilot, run_lanes_all)
print(f"chain move: independence eligible for beta <= {move.beta_independence:.3g}; W0 cap {W0_CAP_H} h, "
      f"{w0_left() / 60:.0f} min left")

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
