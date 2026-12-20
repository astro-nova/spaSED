# === SMC1 (GPU, gated): the SMC screen, stage S0 (design and review: todo/smc_screen_design.md) ===
# Runs only when the plan authorizes it (after the next K3 checkpoint, if the hybrid stays start-dependent) and the
# GPU is free (one GPU job at a time). Uses P2's exploration ladder as the frozen pilot (step sizes, metrics,
# integration times, preconditioner bands): same target and preconditioners, model.theta = P2's reference. On the
# reworked code, run SYNC0 [POST] first: P2's pilot is only valid there if it PASSes.
# Needs the notebook setup (obs_list, model with its emulator, sm, spatial_priors) and WD = the P2 work directory.
# S0: one population, N = 128, fixed K = 20 full sweeps per step, CESS* 0.8, resampling at ESS < 0.5 N, to beta = 0.06
# (past the front), cap 1.5 GPU h. Region labels (P2's frozen leaves) are evaluation only.
# Pre-stated S0 -> S1 reading (design): reach beta = 0.06 within the cap; bookkeeping checks pass; mutation moves the
# weight-dominating families (movement and duplicate spread, not acceptance alone); projected S1 cost <= 6 GPU h per
# population. No standalone root-count gate. Bring the projection to the user before S1.

import contextlib, io, json, os, pickle, time
import numpy as np
from spased.dev import jax_smc2 as smc
from spased.dev.regional.production import run_production_ladder
try:                                            # reading P2's frozen regions (labels only)
    from spased.fitting import pipeline as pl
except ImportError:
    from spased.dev import p2_pipeline_frozen as pl

WD = WD if "WD" in globals() else "../data/manda-agn/obj800993163492677125/pipeline_test"
S0 = dict(n_particles=128, k_sweeps=20, cess_target=0.8, ess_resample=0.5, beta_end=0.06, seed=20261022)
BUDGET_S0_H = 1.5
# S0 continuation (user, 2026-10-23): S0 stopped on its budget at beta 0.019 (step 31). [2c] at step 31: within-basin
# movement healthy (within-family / within-label sd median 0.85 over summaries), dust2 the slowest (0.37-0.54) and
# continuous inside its label (no sub-states); spread ~ sqrt(K) ([2b]), so K = 10 would drop the six slowest to a
# median ~0.43. Continue the same population to beta_end at the same K = 20 (measures the post-front step count for
# the S1 projection), cap 1.5 GPU h for the continuation.
CONT_FROM_STEP, BUDGET_CONT_H = 31, 1.5
WALL_LOG = os.path.join(WD, "smc_s0_continuation_wall.json")        # wall time of every [1c] call
CKPT = os.path.join(WD, "smc_s0.pkl")


def load(name):
    with open(os.path.join(WD, name), "rb") as f:
        return pickle.load(f)


# %% [0] setup (CPU): pilot, preconditioners, reference point, lane runner, labels
pilot = load("explore.pkl")
PCS = load("preconditioners.pkl")
ST = load("pipeline_state.pkl")
assert "q = prior" in str(pilot.get("reference", "")), f"pilot reference {pilot.get('reference')!r}: not the full prior"
model.set_parameters(np.asarray(ST["init"]["theta_ref"], float))      # the pilot's centring reference


def run_lanes(start, n, deadline):
    # a transient sweep bar inside each SMC step (verbose 1 for the bar; the driver's per-call notes go to stdout,
    # which is dropped here; the bar is a widget / stderr and stays visible)
    tb = None if deadline is None else max(deadline - time.time(), 30.0)
    with contextlib.redirect_stdout(io.StringIO()):
        return run_production_ladder(obs_list, model, sm, spatial_priors, preconditioners=PCS, continue_from=start,
                                     num_sweeps=int(n), exchange=False, region=None, trace_every=1,
                                     keep_every=10 ** 9, keep_ladder_every=None, independence=False, time_budget=tb,
                                     batch_size=16, verbose=1, progress="transient", final_report=False)


P = ST["partition"].get("p2b", {}).get("original") or ST["partition"]
LEAVES = list(P["leaves"])


def labeler(S, V):
    lab = np.full(len(V), -1)
    for l in LEAVES:
        lab[pl._inside(P["regions"][l], np.asarray(S, float), np.asarray(V, float))] = l
    return lab


mutate = smc.lane_mutator(pilot, run_lanes)
init = smc.exact_prior_init(model, spatial_priors, smc.lane_evaluator(pilot, run_lanes))
print(f"pilot: {len(pilot['betas'])} slots, bands {np.round(pilot['band_betas'], 4).tolist()}, independence "
      f"eligible for beta <= {mutate.beta_independence:.3g}; S0 settings {S0}")

# %% [1] S0 (GPU; rerun to continue until it reports done or a stop)
st = smc.smc_run(init, mutate, labeler=labeler, summary_scale=np.asarray(pilot["state"]["sd_ref"], float),
                 checkpoint_path=CKPT, time_budget=3600 * BUDGET_S0_H, verbose=1, **S0)
print(f"S0 status: {st['status']}; beta {st['beta']:.4g}; steps {st['step']}; log Z {st['log_Z']:.3f}; "
      f"GPU seconds {st['seconds']:.0f}")
model.set_parameters(np.asarray(ST["init"]["theta_ref"], float))

# %% [1b] optional peek while [1] runs (a SEPARATE CPU kernel, no model needed; the checkpoint is replaced atomically
# after every step, so reading it does not disturb the run). Per step: acceptance, independence acceptance, and for
# the three least-moved summaries the pre/post correlation at sweep 20 and, after a resampling, the duplicate spread
# (sd among children of one parent / population sd). Rough reading (not a gate): corr >= 0.95 with duplicate spread
# <= 0.1 on the same summaries for several steps = mutation is not separating duplicates in those directions.
import os, pickle
import numpy as np
WD = WD if "WD" in globals() else "../data/manda-agn/obj800993163492677125/pipeline_test"
with open(os.path.join(WD, "smc_s0.pkl"), "rb") as f:
    st_peek = pickle.load(f)
if "names_peek" not in globals():
    with open(os.path.join(WD, "explore.pkl"), "rb") as f:
        names_peek = list(pickle.load(f)["summary_names"])
for r in st_peek["records"]:
    dg, mv = r.get("diag") or {}, r.get("movement") or {}
    kl = max([k for k in mv if isinstance(k, int)], default=None)            # last recorded sweep (K may change)
    line = (f"{r['step']:4d}  K {r.get('k_sweeps', 20):2d}  beta {r['beta_new']:.3e}  acc "
            f"{dg.get('acceptance', np.nan):.2f}  indep {dg.get('independence_acceptance', np.nan):.2f}  families "
            f"{r['n_roots']:3d} (largest {r['largest_family']:.2f})  ")
    if kl is not None:
        c, ds = mv[kl]["corr"], mv.get("duplicate_spread")
        o = np.argsort(-np.nan_to_num(c, nan=-1))[:3]
        line += "  ".join(f"{names_peek[j]} corr {c[j]:.2f}" + (f" dup {ds[j]:.2f}" if ds is not None else "")
                          for j in o)
    print(line)
print(f"status {st_peek.get('status')}; beta {st_peek['beta']:.4g}; GPU seconds {st_peek['seconds']:.0f}")

# %% [1c] S0 continuation to beta_end, same settings (GPU, ~1.4 GPU h projected, cap 1.5 GPU h wall time for the
# continuation, including setup, compilation and interrupted work; authorized by the user 2026-10-23). Same
# population and checkpoint as [1]. Every call's wall time is appended to WALL_LOG; a rerun after an interruption
# gets only the remaining budget.
walls =json.load(open(WALL_LOG)) if os.path.exists(WALL_LOG) else []
left = 3600 * BUDGET_CONT_H - sum(w["seconds"] for w in walls)
if left <= 60:
    print(f"continuation budget used ({sum(w['seconds'] for w in walls) / 3600:.2f} GPU h): not started")
else:
    t_call = time.time()
    try:
        st = smc.smc_run(init, mutate, labeler=labeler, summary_scale=np.asarray(pilot["state"]["sd_ref"], float),
                         checkpoint_path=CKPT, time_budget=left, verbose=1, **S0)
    finally:
        walls.append({"seconds": time.time() - t_call, "ended": time.strftime("%Y-%m-%d %H:%M")})
        with open(WALL_LOG, "w") as f:
            json.dump(walls, f)
    print(f"S0 status: {st['status']}; beta {st['beta']:.4g}; steps {st['step']}; continuation wall "
          f"{sum(w['seconds'] for w in walls) / 3600:.2f} h over {len(walls)} call(s)")
model.set_parameters(np.asarray(ST["init"]["theta_ref"], float))

# %% [2] S0 report and the S1 projection (CPU)
st = smc.load_smc_checkpoint(CKPT)
R = st["records"]
names = list(pilot["summary_names"])
print("step   K  beta        dbeta      CESS  ESS before  resampled  families  largest  acc   leapfrog  indep.acc  "
      "slowest summaries at the last sweep (corr)  labels: mass / count")
for r in R:
    dg = r.get("diag") or {}
    mv = r.get("movement") or {}
    kl = max([k for k in mv if isinstance(k, int)], default=None)
    slow = ""
    if kl is not None:
        c = mv[kl]["corr"]
        o = np.argsort(-np.nan_to_num(c, nan=-1))[:3]
        slow = ", ".join(f"{names[j]} {c[j]:.2f}" for j in o)
    lab = r.get("labels") or {}
    print(f"{r['step']:4d}  {r.get('k_sweeps', 20):2d}  {r['beta_new']:.4e}  {r['delta']:.3e}  {r['cess']:.2f}  "
          f"{r['ess_before']:9.1f}  "
          f"{str(r['resampled']):9s}  {r['n_roots']:8d}  {r['largest_family']:.2f}  {dg.get('acceptance', np.nan):.2f}  "
          f"{dg.get('n_leapfrog', np.nan):8.1f}  {dg.get('independence_acceptance', np.nan):9.2f}  {slow:36s}  "
          + " ".join(f"{l}:{v['mass']:.2f}/{v['count']}" for l, v in sorted(lab.items())))
sec_step = np.median([r["seconds"] for r in R]) if R else np.nan
sec_ps = (np.median([r["seconds"] / (S0["n_particles"] * r.get("k_sweeps", S0["k_sweeps"])) for r in R])
          if R else np.nan)                                     # per particle-sweep (records may differ in K)
# remaining path (from the beta S0 reached, not from beta_end: S0 may stop early) to 1 from the pilot's V spread per
# slot (as SMC0), at CESS* 0.8; the Gaussian approximation is calibrated by S0's own steps over the pilot's range
Vp = np.asarray(pilot["V"], float)
b = np.asarray(pilot["betas"], float)
sig = Vp.std(0)


def gauss_steps(lo, hi):
    return sum(max(min(b[k + 1], hi) - max(b[k], lo), 0.0) * 0.5 * (sig[k] + sig[k + 1])
               for k in range(1, len(b) - 1)) / np.sqrt(-np.log(S0["cess_target"]))


n_meas = sum(r["beta_new"] > b[1] for r in R)                  # measured steps inside the pilot's beta range
m_pred = gauss_steps(b[1], st["beta"])
ratio = n_meas / m_pred if n_meas >= 5 and m_pred > 0 else 1.0
m_rest = gauss_steps(st["beta"], 1.0)
steps_full = len(R) + ratio * m_rest
h_s1 = steps_full * S0["k_sweeps"] * 256 * sec_ps / 3600
print(f"\nmeasured: {sec_step:.1f} s per step (median over all records) at N = {S0['n_particles']} "
      f"({sec_ps * 1e3:.2f} ms per particle-sweep); S0 used {st['seconds'] / 3600:.2f} GPU h for {len(R)} steps, "
      f"reached beta {st['beta']:.4g}")
print(f"Gaussian approximation over S0's range (beta {b[1]:.3g} .. {st['beta']:.3g}): {m_pred:.1f} predicted vs "
      f"{n_meas} measured steps -> calibration x{ratio:.2f}" + ("" if n_meas >= 5 else " (too few steps; uncalibrated)"))
print(f"projected S1 per population (N = 256 to beta = 1): ~{steps_full:.0f} steps ({len(R)} measured + "
      f"{ratio * m_rest:.0f} projected from beta {st['beta']:.3g}, of which "
      f"{ratio * gauss_steps(st['beta'], S0['beta_end']):.0f} below {S0['beta_end']}) -> ~{h_s1:.1f} GPU h (rule: <= 6)")
print("reading (pre-stated): " + ("S0 -> S1 go on cost; check movement / duplicate spread above, then ask the user"
                                  if st["status"] == "done" and h_s1 <= 6 else
                                  "no go as configured (stop / unfinished / projection over the cap)"))

# %% [2b] does K buy movement, and the local step rate (CPU; diagnostic, not a gate). For the slowest summaries:
# correlation and displacement (msd, in pilot sd units) at sweeps 2/5/10/20. msd still growing ~linearly from 10 to 20
# = diffusive movement that K pays for; flat from 10 to 20 = K beyond 10 buys little (the population spread is then
# between families, which local moves do not cross). Local projection: the last steps' dbeta held to beta_end, then
# their dbeta/beta held to 1 (bounds the uncalibrated part with S0's own rate, not the pilot's Gaussian).
def last_sweep(r):
    return max([k for k in (r.get("movement") or {}) if isinstance(k, int)], default=None)


def slowest(r, n=3):
    kl = last_sweep(r)
    return [] if kl is None else [int(j) for j in np.argsort(-np.nan_to_num(r["movement"][kl]["corr"], nan=-1))[:n]]


slow_j = sorted({j for r in R[-12:] for j in slowest(r)})
print("step   K  beta       " + "  ".join(f"{names[j][:22]:>22s} corr@2/5/10/20 | msd@2/5/10/20" for j in slow_j))
for r in R[-12:]:
    mv = r.get("movement") or {}
    ks = [k for k in (2, 5, 10, 20) if k in mv]
    print(f"{r['step']:4d}  {r.get('k_sweeps', 20):2d}  {r['beta_new']:.3e}  " + "  ".join(
        "/".join(f"{mv[k]['corr'][j]:.2f}" for k in ks) + " | " + "/".join(f"{mv[k]['msd'][j]:.3f}" for k in ks)
        for j in slow_j))
k_proj = R[-1].get("k_sweeps", S0["k_sweeps"]) if R else S0["k_sweeps"]
Rk = [r for r in R if r.get("k_sweeps", S0["k_sweeps"]) == k_proj]          # cost from records at the current K
sec_ps_k = np.median([r["seconds"] / (S0["n_particles"] * k_proj) for r in Rk])
bl = np.array([r["beta_new"] for r in R[-8:]])
dl = np.array([r["delta"] for r in R[-8:]])
d_now, rel_now = np.median(dl[-4:]), np.median((dl / bl)[-4:])
n_to_end = max(S0["beta_end"] - st["beta"], 0.0) / d_now
n_to_one = np.log(1.0 / max(S0["beta_end"], st["beta"])) / np.log1p(rel_now)
n_s1 = len(R) + n_to_end + n_to_one
h_s1_local = n_s1 * k_proj * 256 * sec_ps_k / 3600
print(f"\nlocal rate: dbeta {d_now:.2e} (dbeta/beta {rel_now:.3f}) over the last steps -> ~{n_to_end:.0f} steps to "
      f"{S0['beta_end']} at constant dbeta, ~{n_to_one:.0f} from there to 1 at constant dbeta/beta")
print(f"S1 per population at N = 256, K = {k_proj} ({sec_ps_k * 1e3:.2f} ms per particle-sweep from {len(Rk)} records "
      f"at that K): ~{n_s1:.0f} steps -> ~{h_s1_local:.1f} GPU h (linear in N; rule <= 6)")

# %% [2c] within-basin movement at the current checkpoint (CPU; diagnostic). [2b]'s msd is in sd_ref units (the
# summaries' sd under q, the prior), and the population sd behind corr / duplicate spread is mostly between families;
# neither is the width of a basin at the current beta. Here: the pooled sd among the current descendants of one parent
# of the last resampling (no resampling since, so particle i descends from parent par[i]), after the sweeps since it,
# relative to the pooled sd within the frozen labels (evaluation only; weights near equal since the resampling).
# Ratio ~1: children spread over their basin (the kernel is not the limit at this beta); << 1: slow within basins.
# Supporting evidence, a heuristic: not a measured autocorrelation time.
def pooled_sd(S, groups):
    """Pooled within-group sd (ddof 1 per group: unbiased variance for small families; a mean of per-family
    ddof-0 sds is biased low by ~45% for pairs)."""
    ss, dof = 0.0, 0
    for g in np.unique(groups):
        m = groups == g
        if m.sum() > 1:
            ss = ss + ((S[m] - S[m].mean(0)) ** 2).sum(0)
            dof += int(m.sum()) - 1
    return np.sqrt(ss / dof) if dof else np.full(S.shape[1], np.nan)


def within_basin(st):
    res = [i for i, r in enumerate(st["records"]) if r["resampled"]]
    if not res or st["S"] is None:
        return None
    S, par = np.asarray(st["S"], float), np.asarray(st["parents"][-1])
    n_steps = len(st["records"]) - res[-1]                    # mutations since that resampling (its own included)
    sweeps = sum(r.get("k_sweeps", S0["k_sweeps"]) for r in st["records"][res[-1]:])
    lab = np.asarray(labeler(S, st["V"]))
    sd_fam, sd_lab = pooled_sd(S, par), pooled_sd(S, lab)
    sizes = np.array([(par == p).sum() for p in np.unique(par)])
    return {"ratio": sd_fam / np.where(sd_lab > 0, sd_lab, np.nan), "sd_fam": sd_fam, "sd_lab": sd_lab,
            "sd_pop": S.std(0, ddof=1), "n_fam": int((sizes > 1).sum()), "fam_sizes": np.sort(sizes[sizes > 1])[::-1],
            "S": S, "par": par, "lab": lab, "labels": {int(l): int((lab == l).sum()) for l in np.unique(lab)},
            "resampled_step": st["records"][res[-1]]["step"], "n_steps": n_steps, "sweeps": sweeps}


wb = within_basin(st)
if wb is None:
    print("no resampling yet: unassessed")
else:
    jj = slowest(R[-1], 6)
    print(f"step {R[-1]['step']}: families of the resampling at step {wb['resampled_step']}, after {wb['sweeps']} "
          f"sweeps over {wb['n_steps']} step(s){'' if wb['n_steps'] == 1 else ' (beta changed in between)'}; "
          f"{wb['n_fam']} families with > 1 child; label counts {wb['labels']}")
    for j in jj:
        print(f"  {names[j]:28s} within-family sd {wb['sd_fam'][j]:.3g}  within-label sd {wb['sd_lab'][j]:.3g}  "
              f"population sd {wb['sd_pop'][j]:.3g}  ratio {wb['ratio'][j]:.2f}")
    rr = wb["ratio"][np.isfinite(wb["ratio"])]
    print(f"all summaries: ratio median {np.median(rr):.2f}, 10th percentile {np.percentile(rr, 10):.2f}, "
          f"{np.mean(rr < 0.5):.0%} below 0.5; family sizes {wb['fam_sizes'].tolist()}")
    # clumped or continuous inside the largest label: family means of the slowest summary, sorted, in within-label sd
    # units. Clusters with gaps >~ 1 = sub-states at this beta (the dust1 two-basin kind), which local moves are not
    # expected to cross; a continuous projection only shows no obvious separation along this one summary.
    j0, l0 = jj[0], max(wb["labels"], key=wb["labels"].get)
    m0 = wb["lab"] == l0
    x = wb["S"][m0, j0]
    fams = [(x[wb["par"][m0] == p].mean(), int((wb["par"][m0] == p).sum())) for p in np.unique(wb["par"][m0])]
    fams.sort()
    z = (np.array([f[0] for f in fams]) - x.mean()) / wb["sd_lab"][j0]
    print(f"label {l0} ({m0.sum()} particles), {names[j0]}: family means in within-label sd units "
          f"(size): " + "  ".join(f"{zi:+.2f}({f[1]})" for zi, f in zip(z, fams)))
    xs = np.sort((x - x.mean()) / wb["sd_lab"][j0])
    print(f"  particles sorted (within-label sd units): {np.round(xs, 2).tolist()}")
    print(f"  largest gap between neighbouring particles: {np.diff(xs).max():.2f} at {xs[np.argmax(np.diff(xs))]:+.2f}")

# %% [2d] pre-stated reading of the continuation (CPU; stated 2026-10-23 before [1c] ran; run [2b] and [2c] first).
# S0's total budget is revised to ~3 GPU h (1.5 + 1.5 continuation). The reading establishes whether the population
# traverses the front and refines the S1 cost; it does not establish posterior weights or commit to S1.
#   (a) decides: S0 reaches beta_end within the continuation cap (status "done"; continuation wall time from
#       WALL_LOG, including setup and interrupted work, <= BUDGET_CONT_H). FAIL -> stop this configuration before S1.
#   (b) reports: the S1 projection from the post-front local rate ([2b]), against the 6 GPU h cap (above it: the
#       user's call, POC rule). S1 is a separate decision in every case.
#   (c) supports: within-basin movement ([2c]), the six slowest summaries' within-family / within-label sd ratio,
#       median >= 0.5 (step 31: ~0.60). Below -> a movement concern to resolve with the user before S1, not by
#       itself a stop; no resampling yet -> unassessed, not a mutation failure.
walls = json.load(open(WALL_LOG)) if os.path.exists(WALL_LOG) else []
h_cont = sum(w["seconds"] for w in walls) / 3600
Rc = [r for r in R if r["step"] > CONT_FROM_STEP]
ok_a = st["status"] == "done" and h_cont <= BUDGET_CONT_H
r_slow = np.nanmedian(wb["ratio"][slowest(R[-1], 6)]) if wb is not None and Rc else np.nan
c_txt = ("unassessed (no resampling)" if not np.isfinite(r_slow) else
         "supports" if r_slow >= 0.5 else "movement concern: resolve with the user before S1")
print(f"(a) reached beta_end: status {st['status']}, beta {st['beta']:.4g}, continuation {len(Rc)} steps, "
      f"{h_cont:.2f} h wall over {len(walls)} call(s) (completed steps {sum(r['seconds'] for r in Rc) / 3600:.2f} h; "
      f"cap {BUDGET_CONT_H}) -> {'PASS' if ok_a else 'FAIL'}")
print(f"(b) S1 projection at K = {S0['k_sweeps']}, N = 256: ~{h_s1_local:.1f} GPU h per population (cap 6; "
      f"heuristic: constant dbeta / beta to 1, linear in N) -> {'within' if h_s1_local <= 6 else 'over the cap'}")
print(f"(c) within-family / within-label sd, six slowest summaries"
      + (f" ({wb['sweeps']} sweeps since the resampling at step {wb['resampled_step']})" if wb is not None else "")
      + f": median {r_slow:.2f} (>= 0.5) -> {c_txt}")
print("reading (pre-stated): " + ("S0 traversed the front: bring the S1 configuration (K = 20, N = 256, 2 populations) "
                                  "and its cost to the user as a separate decision" if ok_a else
                                  "stop this configuration before S1"))

# %% [3] S1 (GPU; authorized by the user 2026-10-25): two independent populations A and B, run one after the other,
# with S0's frozen settings (same pilot, mutation, labels) except N = 256, beta_end = 1 and their own seeds. Cap 8 GPU h
# wall per population (projection 5.1-6.2 h; the cold end is untested), including setup and interrupted work, logged
# per call. B starts only after A reports done; a stop of A on its cap or a numerical stop ends S1 (B not started).
# Nothing from A changes B's settings. Rerun to continue after an interruption (each population gets only its remaining
# budget). Run [0] first (pilot, mutate, init, labeler).
S1 = dict(n_particles=256, k_sweeps=20, cess_target=0.8, ess_resample=0.5, beta_end=1.0)
S1_SEEDS = {"A": 20261025, "B": 20261026}
BUDGET_S1_H = 8.0
S1_CKPT = {p: os.path.join(WD, f"smc_s1_{p}.pkl") for p in S1_SEEDS}
S1_WALL = {p: os.path.join(WD, f"smc_s1_{p}_wall.json") for p in S1_SEEDS}


def s1_walls(p):
    return json.load(open(S1_WALL[p])) if os.path.exists(S1_WALL[p]) else []


def s1_status(p):
    return smc.load_smc_checkpoint(S1_CKPT[p])["status"] if os.path.exists(S1_CKPT[p]) else "not started"


for p in ("A", "B"):
    if p == "B" and s1_status("A") != "done":
        print(f"B not started: A status {s1_status('A')!r}")
        break
    if s1_status(p) == "done":
        print(f"{p}: done")
        continue
    walls = s1_walls(p)
    left = 3600 * BUDGET_S1_H - sum(w["seconds"] for w in walls)
    if left <= 60:
        print(f"{p}: cap used ({sum(w['seconds'] for w in walls) / 3600:.2f} h wall), status {s1_status(p)!r}: S1 ends")
        break
    t_call = time.time()
    try:
        st1 = smc.smc_run(init, mutate, labeler=labeler, summary_scale=np.asarray(pilot["state"]["sd_ref"], float),
                          checkpoint_path=S1_CKPT[p], time_budget=left, verbose=1, seed=S1_SEEDS[p], **S1)
    finally:
        walls.append({"seconds": time.time() - t_call, "ended": time.strftime("%Y-%m-%d %H:%M")})
        with open(S1_WALL[p], "w") as f:
            json.dump(walls, f)
    print(f"{p}: status {st1['status']}; beta {st1['beta']:.4g}; steps {st1['step']}; log Z {st1['log_Z']:.3f}; "
          f"wall {sum(w['seconds'] for w in walls) / 3600:.2f} h over {len(walls)} call(s)")
    if st1["status"] != "done":
        break
model.set_parameters(np.asarray(ST["init"]["theta_ref"], float))

# %% [3b] optional peek while [3] runs (a SEPARATE CPU kernel, no model needed): progress of both populations, and
# per frozen label the mass / count / regional ESS along the path (evaluation only).
import json, os, pickle
import numpy as np
WD = WD if "WD" in globals() else "../data/manda-agn/obj800993163492677125/pipeline_test"
for p in ("A", "B"):
    fn = os.path.join(WD, f"smc_s1_{p}.pkl")
    if not os.path.exists(fn):
        print(f"{p}: not started")
        continue
    with open(fn, "rb") as f:
        sp = pickle.load(f)
    wl = os.path.join(WD, f"smc_s1_{p}_wall.json")
    wall_h = sum(w["seconds"] for w in json.load(open(wl))) / 3600 if os.path.exists(wl) else np.nan
    print(f"{p}: status {sp['status']}; beta {sp['beta']:.4g}; steps {sp['step']}; wall {wall_h:.2f} h (completed "
          f"steps {sum(r['seconds'] for r in sp['records']) / 3600:.2f} h)")
    for r in sp["records"][-8:]:
        print(f"  {r['step']:4d}  beta {r['beta_new']:.3e}  ESS {r['ess_before']:6.1f}{' R' if r['resampled'] else '  '}"
              f"  families {r['n_roots']:3d} (largest {r['largest_family']:.2f})  {r['seconds']:.0f} s  "
              + " ".join(f"{l}:{v['mass']:.2f}/{v['count']}/{v['ess']:.0f}" for l, v in sorted((r.get('labels') or {}).items())))

# %% [4] S1 reading (CPU; pre-stated in todo/smc_screen_design.md "S1 promising"; run [2]-[2c] once first for their
# helpers). Promising (candidate for S2, not validated weights) iff:
#   1. both populations reach beta = 1 within their caps with identical frozen settings;
#   2. every frozen region with mass >= 1% in either run: both masses positive and |d ln w| <= 1 nat; every region
#      |d w| <= 0.05 (coarse screen tolerances, not accuracy specifications);
#   3. every known region represented in both runs (count > 0), or reported unresolved (no pseudocounts; a zero or
#      very sparse region is unresolved, not negligible);
#   4. no unresolved indication that agreement comes from nearly unchanged duplicates: within-family / within-label sd
#      ratio ([2c]'s within_basin) on the six slowest summaries, median >= 0.5 in both, with families per region shown;
#   5. hierarchy comparison only where its weights passed its own checks, same region definitions (by hand; none
#      automated here).
# Reported beside: raw masses, counts, regional weight ESS, families and largest family share per region, log Z.
def s1_regions(st):
    W = np.exp(np.asarray(st["logW"], float) - np.logaddexp.reduce(st["logW"]))
    lab = np.asarray(labeler(st["S"], st["V"]))
    out = {}
    for l in LEAVES:
        m = lab == l
        w = W[m]
        fam = np.bincount(np.asarray(st["roots"])[m], weights=w) if m.any() else np.zeros(1)
        out[l] = {"mass": float(w.sum()), "count": int(m.sum()),
                  "ess": float(w.sum() ** 2 / np.sum(w ** 2)) if w.sum() > 0 else 0.0,
                  "families": int((fam > 0).sum()), "largest_family": float(fam.max() / w.sum()) if w.sum() > 0 else np.nan}
    return out


SP = {p: smc.load_smc_checkpoint(S1_CKPT[p]) for p in S1_SEEDS if os.path.exists(S1_CKPT[p])}
h_wall = {p: sum(w["seconds"] for w in s1_walls(p)) / 3600 for p in S1_SEEDS}
ok1 = all(p in SP and SP[p]["status"] == "done" and h_wall[p] <= BUDGET_S1_H for p in S1_SEEDS)
for p in S1_SEEDS:
    s = SP.get(p)
    print(f"{p}: status {s['status'] if s else 'not started'}; " + (f"beta {s['beta']:.4g}; steps {s['step']}; log Z "
          f"{s['log_Z']:.3f}; " if s else "") + f"wall {h_wall[p]:.2f} h (cap {BUDGET_S1_H})")
print(f"1. both reach beta = 1 within the cap -> {'PASS' if ok1 else 'FAIL'}")
if ok1:
    reg = {p: s1_regions(SP[p]) for p in S1_SEEDS}
    ok2, ok3, unresolved = True, True, []
    print("region  " + "  ".join(f"{p}: mass / count / ESS / families (largest share)" for p in S1_SEEDS)
          + "  d ln w  d w")
    for l in LEAVES:
        a, b = reg["A"][l], reg["B"][l]
        dw = b["mass"] - a["mass"]
        big = max(a["mass"], b["mass"]) >= 0.01
        dln = np.log(b["mass"] / a["mass"]) if a["mass"] > 0 and b["mass"] > 0 else np.nan
        ok2 &= abs(dw) <= 0.05 and (not big or (np.isfinite(dln) and abs(dln) <= 1.0))
        if a["count"] == 0 or b["count"] == 0:
            ok3 = False
            unresolved.append(l)
        print(f"  {str(l):>4s}  " + "  ".join(f"{x['mass']:.4f} / {x['count']:3d} / {x['ess']:5.1f} / {x['families']} "
                                        f"({x['largest_family']:.2f})" for x in (a, b))
              + f"  {dln:+.2f}  {dw:+.4f}" + ("" if big else "  (< 1%)"))
    print(f"2. masses agree (>= 1%: |d ln w| <= 1; all: |d w| <= 0.05) -> {'PASS' if ok2 else 'FAIL'}")
    print(f"3. every known region represented in both -> {'PASS' if ok3 else 'FAIL: unresolved ' + str(unresolved)}")
    ok4 = True
    for p in S1_SEEDS:
        wbp = within_basin(SP[p])
        if wbp is None:
            ok4 = False
            print(f"   {p}: within-basin movement unassessed (no resampling)")
            continue
        r6 = float(np.nanmedian(wbp["ratio"][slowest(SP[p]["records"][-1], 6)]))
        rr = wbp["ratio"][np.isfinite(wbp["ratio"])]
        ok4 &= r6 >= 0.5
        print(f"   {p}: within-family / within-label sd, six slowest {r6:.2f}, all summaries median {np.median(rr):.2f} "
              f"({wbp['sweeps']} sweeps since the resampling at step {wbp['resampled_step']}); families total "
              f"{SP[p]['records'][-1]['n_roots']}")
    print(f"4. no duplicate-driven agreement indicated -> {'PASS' if ok4 else 'unresolved indication'}")
    print("5. hierarchy comparison: by hand, only for validated hierarchy weights with the same regions")
    print("reading (pre-stated): " + ("S1 promising: candidate for S2 (not validated weights); bring to the user"
                                      if ok2 and ok3 and ok4 else
                                      "S1 not promising: report which of 2-4 failed (reproducibility / coverage / "
                                      "movement); a failure stops this configuration"))
else:
    print("reading (pre-stated): budget or numerical stop; no beta = 1 weights")

# %% [4b] where the regions left the populations (CPU; evaluation only, after [4]). Labels are recorded after each
# step's mutation, with the weights after reweighting / resampling. A count changes only by resampling or by mutation
# (frozen labels are a geometric partition, so particles can move between them); a step without resampling isolates
# mutation. At a resampling the expected count is ~N x the previous mass: losing a region held by ~1 expected particle
# is sampling loss, losing one held by many is not. ln(m_l / m_ref) (ref = the region holding beta = 1's mass) is shown
# where both regions have ESS >= 5: a trend along the path, not a weight, and nothing past the last represented beta.
def label_track(R, l):
    return [(r["labels"] or {}).get(l, {"mass": 0.0, "count": 0, "ess": 0.0}) for r in R]


for p in S1_SEEDS:
    R1 = SP[p]["records"]
    N1 = SP[p]["settings"]["n_particles"]
    print(f"{p}: {len(R1)} steps; resamplings {sum(r['resampled'] for r in R1)}")
    for l in LEAVES:
        tr = label_track(R1, l)
        alive = [i for i, t in enumerate(tr) if t["count"] > 0]
        if not alive:
            print(f"  region {l}: never present")
            continue
        ipk = int(np.argmax([t["mass"] for t in tr]))
        re_entries = sum(1 for i in range(1, len(tr)) if tr[i]["count"] > 0 and tr[i - 1]["count"] == 0)
        txt = (f"  region {l}: peak mass {tr[ipk]['mass']:.3f} at beta {R1[ipk]['beta_new']:.3g} (step {R1[ipk]['step']}); "
               f"re-entries {re_entries}; last present step {R1[alive[-1]]['step']} (beta {R1[alive[-1]]['beta_new']:.3g}, "
               f"mass {tr[alive[-1]]['mass']:.2e}, count {tr[alive[-1]]['count']}, ESS {tr[alive[-1]]['ess']:.1f})")
        if alive[-1] + 1 < len(R1):
            j = alive[-1] + 1
            txt += (f"; left at step {R1[j]['step']} by " + (f"resampling (expected count ~{N1 * tr[alive[-1]]['mass']:.2f}) "
                    f"or mutation" if R1[j]["resampled"] else "mutation (no resampling)"))
        print(txt)
    l_ref = max(LEAVES, key=lambda l: label_track(R1[-1:], l)[0]["mass"])        # the region holding beta = 1's mass
    others = [l for l in LEAVES if l != l_ref]
    print(f"  step  beta        R  {l_ref}: mass / count / ESS  " + "  ".join(f"{l}: mass / count / ESS  ln(m/m{l_ref})"
                                                                              for l in others))
    for r in R1:
        if r["beta_new"] < 0.01:
            continue
        t0 = label_track([r], l_ref)[0]
        cells = [f"{t0['mass']:.3f} / {t0['count']:3d} / {t0['ess']:5.1f}"]
        for l in others:
            t = label_track([r], l)[0]
            lr = (np.log(t["mass"] / t0["mass"]) if min(t["ess"], t0["ess"]) >= 5 and t["mass"] > 0 and t0["mass"] > 0
                  else np.nan)
            cells.append(f"{t['mass']:.3f} / {t['count']:3d} / {t['ess']:5.1f}  {lr:+6.2f}")
        print(f"  {r['step']:4d}  {r['beta_new']:.3e}  {'R' if r['resampled'] else ' '}  " + "  ".join(cells))

# %% [4c] the posterior inside the region holding beta = 1's mass: A vs B, and both vs P2's long beta = 1 lanes (CPU;
# after [4]; no sampling). [4] shows where the mass goes; this asks whether A and B give the same inference inside that
# region (B descends ~99% from one root; beta = 1 has ~100-sweep slow axes, SMC gives 20 sweeps per step). Per summary
# and V: weighted mean, sd and 5/50/95% quantiles of A and B, their mean difference in pooled posterior sd, the sd
# ratio. Reference: P2's fixed-beta lanes at beta = 1 (discovery + confirmation), frames after BURN_REF sweeps inside
# the region, lanes with >= half their frames there; lane offsets persist >= 500 sweeps (G0b), so the reference's own
# uncertainty is the spread of its lane means, shown beside (the lanes are not ground truth either).
# Pre-stated reading (2026-10-26, before the cell ran): A and B agree iff for every summary |d mean| <= 0.5 pooled sd
# and the sd ratio is within [2/3, 3/2], with median |d mean| <= 0.2 sd. Two runs are a disagreement check, not an
# error bar (weight ESS overstates independence under shared ancestry). Versus the reference: reported; an SMC mean
# outside the range of the reference's lane means on any summary is flagged, not failed.
BURN_REF = 150
SLOW_4C = ("dust1", "logmass[core]", "dust2[core]", "logzsol[core]", "tage", "dust4", "dust_index")
names_v = names + ["V"]


def wquant(x, w, qs):
    o = np.argsort(x)
    c = (np.cumsum(w[o]) - 0.5 * w[o]) / w.sum()
    return np.interp(qs, c, x[o])


def smc_moments(st, leaf):
    W = np.exp(np.asarray(st["logW"], float) - np.logaddexp.reduce(st["logW"]))
    S, V = np.asarray(st["S"], float), np.asarray(st["V"], float)
    m = np.asarray(labeler(S, V)) == leaf
    X, w = np.column_stack([S, V])[m], W[m] / W[m].sum()
    mu = w @ X
    sd = np.sqrt((w @ (X - mu) ** 2) / (1 - np.sum(w ** 2)))           # unbiased for normalized weights
    q = np.array([wquant(X[:, j], w, (0.05, 0.5, 0.95)) for j in range(X.shape[1])])
    return {"mean": mu, "sd": sd, "q": q, "n": int(m.sum()), "ess": float(1 / np.sum(w ** 2))}


L0 = max(LEAVES, key=lambda l: s1_regions(SP["A"])[l]["mass"])
mom = {p: smc_moments(SP[p], L0) for p in S1_SEEDS}

# reference lanes at beta = 1 (column 0 of a lane record is the reference slot)
ref_runs = []
if ST.get("discovery"):
    D = ST["discovery"]
    rd = load(D["file"])
    cols = np.flatnonzero(np.asarray(D["lane_slot"]) == D["slots"][-1]) + 1
    ref_runs.append(("discovery", np.asarray(rd["summaries"], float)[BURN_REF:, cols],
                     np.asarray(rd["V"], float)[BURN_REF:, cols]))
if ST.get("confirm"):
    rc = load(ST["confirm"]["file"])
    ref_runs.append(("confirm", np.asarray(rc["summaries"], float)[BURN_REF:, 1:],
                     np.asarray(rc["V"], float)[BURN_REF:, 1:]))
lane_means, frames = [], []
for kind, S_, V_ in ref_runs:
    for j in range(V_.shape[1]):
        m = np.asarray(labeler(S_[:, j], V_[:, j])) == L0
        if m.mean() >= 0.5 and m.sum() >= 50:
            X = np.column_stack([S_[m, j], V_[m, j]])
            lane_means.append(X.mean(0))
            frames.append(X)
lane_means = np.array(lane_means)
have_ref = len(lane_means) >= 2
if have_ref:
    ref_mean, ref_sd = lane_means.mean(0), np.concatenate(frames).std(0, ddof=1)
    ref_lo, ref_hi, ref_scatter = lane_means.min(0), lane_means.max(0), lane_means.std(0, ddof=1)
print(f"region {L0}: A {mom['A']['n']} particles (weight ESS {mom['A']['ess']:.0f}), B {mom['B']['n']} "
      f"({mom['B']['ess']:.0f}); reference: {len(lane_means)} beta = 1 lanes in the region, "
      f"{sum(len(f) for f in frames)} frames after {BURN_REF} sweeps")

a, b = mom["A"], mom["B"]
sd_pool = np.sqrt(0.5 * (a["sd"] ** 2 + b["sd"] ** 2))
d_ab = (a["mean"] - b["mean"]) / sd_pool
r_sd = a["sd"] / b["sd"]
print("summary                     A mean (sd)          B mean (sd)          dAB/sd  sdA/sdB" +
      ("   ref mean (lane scatter/sd)  A-ref/sd  B-ref/sd" if have_ref else ""))
for j in np.argsort(-np.abs(d_ab)):
    line = (f"{names_v[j][:26]:26s}  {a['mean'][j]:9.4g} ({a['sd'][j]:.3g})  {b['mean'][j]:9.4g} ({b['sd'][j]:.3g})  "
            f"{d_ab[j]:+6.2f}  {r_sd[j]:7.2f}")
    if have_ref:
        out = [not (ref_lo[j] <= x["mean"][j] <= ref_hi[j]) for x in (a, b)]
        line += (f"   {ref_mean[j]:9.4g} ({ref_scatter[j] / sd_pool[j]:.2f})  "
                 f"{(a['mean'][j] - ref_mean[j]) / sd_pool[j]:+7.2f}{'*' if out[0] else ' '} "
                 f"{(b['mean'][j] - ref_mean[j]) / sd_pool[j]:+7.2f}{'*' if out[1] else ' '}")
    print(line)
if have_ref:
    print("  * = SMC mean outside the range of the reference lane means (flag, not a failure)")
print("\nquantiles 5 / 50 / 95% (slow summaries and V):")
for n in [n for n in SLOW_4C if n in names_v] + ["V"]:
    j = names_v.index(n)
    print(f"  {n:26s}  A " + " / ".join(f"{v:.4g}" for v in a["q"][j]) + "   B "
          + " / ".join(f"{v:.4g}" for v in b["q"][j]))
ok_mean = np.all(np.abs(d_ab) <= 0.5) and np.median(np.abs(d_ab)) <= 0.2
ok_sd = np.all((r_sd >= 2 / 3) & (r_sd <= 1.5))
print(f"\nA vs B: |d mean| max {np.abs(d_ab).max():.2f} ({names_v[int(np.argmax(np.abs(d_ab)))]}), median "
      f"{np.median(np.abs(d_ab)):.2f} (<= 0.5 / 0.2) -> {'PASS' if ok_mean else 'FAIL'}; sd ratio "
      f"{r_sd.min():.2f}..{r_sd.max():.2f} (within [0.67, 1.5]) -> {'PASS' if ok_sd else 'FAIL'}")
print("reading (pre-stated): " + ("A and B give the same inference inside the region at screen tolerance"
                                  if ok_mean and ok_sd else
                                  "A and B disagree inside the region: name the summaries; cold-end mutation (20 sweeps "
                                  "per step against ~100-sweep slow axes) is the first suspect, to be shown, not assumed"))

# %% [5] beta = 1 extension of both S1 populations (GPU; first block 50 sweeps x 256 chains ~14 GPU min per population
# at 62.7 ms per particle-sweep; cap EXT_CAP_H wall per population, logged in its output file). Review adopted
# 2026-10-26: A and B extended separately, own random streams, weights kept, the frozen kernel. The final particles
# continue as independent fixed-temperature chains at beta = 1 with the production kernel and the pilot's frozen
# beta = 1 settings (fixed-length HMC with its step size, metric and integration time, plus collective slices; no
# exchange, no independence proposals): the same mutation as SMC's steps, chunked in EXT_KEEP sweeps (restarting the
# lanes between chunks is exact: no kernel state carries over; chunk c's seed is derived from (seed, c), so a longer
# EXT_SWEEPS continues the same chains). The kernel leaves pi_1 invariant, so each particle keeps its final SMC weight
# along its chain: every stored state is a weighted posterior draw, correlated along its chain as in ordinary MCMC
# (50 sweeps x 256 chains = 12,800 stored states, not independent samples; slow directions ~100 sweeps). This adds
# within-region samples; it cannot change the split of mass between regions. Stored: the full state of every chain
# every EXT_KEEP sweeps, V at those sweeps, summaries every sweep. Rerun to continue after an interruption. Lengthening
# beyond the first block (a few hundred sweeps, ~1.3 GPU h per population at 300) needs the user's go after [5b].
EXT_POPS, EXT_SEEDS = ("A", "B"), {"A": 20261027, "B": 20261028}
EXT_SWEEPS, EXT_KEEP, EXT_CAP_H = 50, 5, 0.5
EXT_FILE = {p: os.path.join(WD, f"smc_s1_{p}_beta1.pkl") for p in EXT_POPS}
mutate1 = smc.lane_mutator(pilot, run_lanes, record_sweeps=tuple(range(1, EXT_KEEP + 1)), independence=False)
print(f"source slot {mutate1.source_slot(1.0)} (beta {pilot['betas'][mutate1.source_slot(1.0)]:.4g})")
for p in EXT_POPS:
    ext_settings = {"pop": p, "keep": EXT_KEEP, "seed": EXT_SEEDS[p]}
    if os.path.exists(EXT_FILE[p]):
        with open(EXT_FILE[p], "rb") as f:
            ext = pickle.load(f)
        assert ext["settings"] == ext_settings, f"{EXT_FILE[p]} has settings {ext['settings']}, not {ext_settings}"
    else:
        src = smc.load_smc_checkpoint(S1_CKPT[p])
        assert src["status"] == "done" and src["beta"] == 1.0, f"{p}: status {src['status']}, beta {src['beta']}"
        ext = {"settings": ext_settings, "source": os.path.basename(S1_CKPT[p]),
               "logW": np.asarray(src["logW"], float), "roots": np.asarray(src["roots"]),
               "S0": np.asarray(src["S"], float), "V0": np.asarray(src["V"], float),
               "theta": np.asarray(src["theta"], np.float32), "done": 0,
               "states": [], "state_sweeps": [], "V": [], "S": [], "summary_sweeps": [], "acceptance": [],
               "n_leapfrog": [], "seconds": 0.0, "summary_names": names}
    left = 3600 * EXT_CAP_H - ext["seconds"]
    deadline = time.time() + left
    t_call = time.time()
    print(f"{p}: {ext['done']} / {EXT_SWEEPS} sweeps done; {left / 60:.0f} min of the cap left")
    while ext["done"] < EXT_SWEEPS and left > 60:
        k = min(EXT_KEEP, EXT_SWEEPS - ext["done"])
        c = ext["done"] // EXT_KEEP
        t0 = time.time()
        out = mutate1(ext["theta"], 1.0, k, int(np.random.default_rng([EXT_SEEDS[p], c]).integers(0, 2 ** 62)),
                      deadline)
        if out is None:
            print("  stopped on the cap inside a chunk (that chunk is not stored)")
            break
        ext["theta"] = np.asarray(out["theta"], np.float32)
        ext["states"].append(ext["theta"])
        ext["state_sweeps"].append(ext["done"] + k)
        ext["V"].append(np.asarray(out["V"], float))
        for j in sorted(out["S_trace"]):
            ext["S"].append(np.asarray(out["S_trace"][j], float))
            ext["summary_sweeps"].append(ext["done"] + j)
        ext["acceptance"].append(out["diag"]["acceptance"])
        ext["n_leapfrog"].append(out["diag"]["n_leapfrog"])
        ext["done"] += k
        ext["seconds"] += time.time() - t0
        with open(EXT_FILE[p] + ".tmp", "wb") as f:
            pickle.dump(ext, f, protocol=4)
        os.replace(EXT_FILE[p] + ".tmp", EXT_FILE[p])
        left = 3600 * EXT_CAP_H - ext["seconds"]
        print(f"  sweeps {ext['done']:3d}: acceptance {out['diag']['acceptance']:.2f}, leapfrog "
              f"{out['diag']['n_leapfrog']:.1f}, {time.time() - t0:.0f} s")
    print(f"{p}: {ext['done']} / {EXT_SWEEPS} sweeps, {ext['seconds'] / 60:.1f} min in completed chunks "
          f"(this call {(time.time() - t_call) / 60:.1f} min wall) -> {EXT_FILE[p]}")
    if ext["done"] < EXT_SWEEPS:
        break
model.set_parameters(np.asarray(ST["init"]["theta_ref"], float))

# %% [5b] the extension: drift, A vs B over time windows, label crossings, and the samples (CPU; after [4], [4c]
# and [5]: uses labeler, LEAVES, SP, wquant and EXT_FILE). Weighted (each particle its SMC weight) statistics per window of EXT_WIN sweeps
# (sweep 0 = the SMC endpoint, shown as "end"), for the slow summaries, FeII and V-free summaries:
#   drift: window mean minus the endpoint mean, in endpoint sd units, per population;
#   A vs B: per window, mean difference in pooled sd and the sd ratio A/B (FeII: 2.14 at the endpoint);
#   crossings: frozen labels at the kept states (every EXT_KEEP sweeps): chains that change label, weighted mass outside
#   the region holding beta = 1's mass.
# Reading (pre-stated 2026-10-26, before [5] ran): the block is settled iff in both populations every shown |drift|
# <= 0.2 sd in every window and, in the last window, A vs B |d mean| <= 0.5 sd on every shown summary. Then use the
# stored states (from SAMPLE_FROM). Drift, or A/B disagreement that persists across windows (incl. FeII's sd ratio
# outside [2/3, 3/2]) -> a few hundred sweeps (user's go). 50 sweeps against ~100-sweep slow axes cannot by itself show
# full relaxation of those directions; a settled block is a consistency check, not that proof.
EXT_WIN, SAMPLE_FROM = 10, 0
SHOW_X = ("dust1", "logmass[core]", "dust2[core]", "logzsol[core]", "tage", "dust4", "dust_index", "log_lfeii_to_l5500")
EX = {}
for p in EXT_POPS:
    if os.path.exists(EXT_FILE[p]):
        with open(EXT_FILE[p], "rb") as f:
            EX[p] = pickle.load(f)
names_x = list(EX[EXT_POPS[0]]["summary_names"])
show_j = [names_x.index(n) for n in SHOW_X if n in names_x]
n_done = min(e["done"] for e in EX.values())
wins = [(0, 0)] + [(a, min(a + EXT_WIN - 1, n_done)) for a in range(1, n_done + 1, EXT_WIN)]


def win_stats(e, a, z):
    w = np.exp(e["logW"] - np.logaddexp.reduce(e["logW"]))
    T = np.concatenate([e["S0"][None], np.asarray(e["S"], float)])[a:z + 1]          # (sweeps, 256, J)
    X = T.reshape(-1, T.shape[-1])
    ww = np.tile(w, len(T)) / len(T)
    mu = ww @ X
    sd = np.sqrt(ww @ (X - mu) ** 2)
    q = np.array([wquant(X[:, j], ww, (0.05, 0.5, 0.95)) for j in range(X.shape[1])])
    return mu, sd, q


ST_W = {p: [win_stats(EX[p], a, z) for a, z in wins] for p in EX}
lab_w = lambda a, z: "end" if z == 0 else f"{a}-{z}"
for p in EX:
    e = EX[p]
    print(f"{p}: {e['done']} sweeps; acceptance {np.mean(e['acceptance']):.2f}, leapfrog {np.mean(e['n_leapfrog']):.1f}; "
          f"drift (window mean - endpoint mean) / endpoint sd")
    print("  summary                   " + "  ".join(f"{lab_w(a, z):>7s}" for a, z in wins[1:]))
    mu0, sd0, _ = ST_W[p][0]
    for j in show_j:
        print(f"  {names_x[j]:24s}  " + "  ".join(f"{(m[j] - mu0[j]) / sd0[j]:+7.2f}" for m, _, _ in ST_W[p][1:]))
max_drift = max(abs((ST_W[p][k][0][j] - ST_W[p][0][0][j]) / ST_W[p][0][1][j])
                for p in EX for k in range(1, len(wins)) for j in show_j) if len(wins) > 1 else np.nan
if len(EX) == 2:
    print("A vs B per window: d mean / pooled sd | sd ratio A/B")
    print("  summary                   " + "  ".join(f"{lab_w(a, z):>14s}" for a, z in wins))
    for j in show_j:
        cells = []
        for k in range(len(wins)):
            (ma, sa, _), (mb, sb, _) = ST_W["A"][k], ST_W["B"][k]
            cells.append(f"{(ma[j] - mb[j]) / np.sqrt(0.5 * (sa[j] ** 2 + sb[j] ** 2)):+6.2f} | {sa[j] / sb[j]:5.2f}")
        print(f"  {names_x[j]:24s}  " + "  ".join(f"{c:>14s}" for c in cells))
    (ma, sa, qa), (mb, sb, qb) = ST_W["A"][-1], ST_W["B"][-1]
    d_last = np.abs(ma - mb)[show_j] / np.sqrt(0.5 * (sa ** 2 + sb ** 2))[show_j]
    print(f"quantiles 5 / 50 / 95% in the last window ({lab_w(*wins[-1])}):")
    for j in show_j:
        print(f"  {names_x[j]:24s}  A " + " / ".join(f"{v:.4g}" for v in qa[j]) + "   B "
              + " / ".join(f"{v:.4g}" for v in qb[j]))
else:
    d_last = np.array([np.nan])

# crossings at the kept states (labels need V, stored at the kept states only)
L0x = max(LEAVES, key=lambda l: s1_regions(SP["A"])[l]["mass"])
for p in EX:
    e = EX[p]
    w = np.exp(e["logW"] - np.logaddexp.reduce(e["logW"]))
    S_all = np.concatenate([e["S0"][None], np.asarray(e["S"], float)])
    idx = np.r_[0, e["state_sweeps"]].astype(int)
    V_k = np.concatenate([e["V0"][None], np.asarray(e["V"], float)])
    labs = np.array([labeler(S_all[t], V_k[i]) for i, t in enumerate(idx)])          # (kept, 256)
    changes = (np.diff(labs, axis=0) != 0).sum(0)
    out_mass = ((labs != L0x) * w).sum(1)
    print(f"{p}: chains that changed label {int((changes > 0).sum())} / {labs.shape[1]} (label changes total "
          f"{int(changes.sum())}); weighted mass outside region {L0x} at the kept states: "
          + " ".join(f"{m_:.3f}" for m_ in out_mass))
settled = (np.isfinite(max_drift) and max_drift <= 0.2 and np.all(d_last <= 0.5))
print(f"max |drift| {max_drift:.2f} sd (<= 0.2), last-window A vs B max |d mean| {np.nanmax(d_last):.2f} sd (<= 0.5)")
print("reading (pre-stated): " + ("block settled at screen tolerance: use the stored states from SAMPLE_FROM"
                                  if settled else
                                  "drift or A/B disagreement: name the summaries; a few hundred sweeps needs the user's go"))

# the samples: physical theta (model.layout order) of every chain every EXT_KEEP sweeps from SAMPLE_FROM on, A and B
# pooled with equal total weight (both estimate the same posterior), each state carrying its particle's weight.
# Field-shaped maps: model.layout.unpack(theta_s[i], xp=np).
th_l, w_l, pop_l = [], [], []
for p in EX:
    e = EX[p]
    w = np.exp(e["logW"] - np.logaddexp.reduce(e["logW"]))
    keep = [i for i, s_ in enumerate(e["state_sweeps"]) if s_ >= SAMPLE_FROM]
    TH = np.asarray(e["states"], np.float32)[keep]                                   # (n_kept, 256, ndim)
    th_l.append(TH.reshape(-1, TH.shape[-1]))
    w_l.append(np.tile(w, len(TH)) / (len(TH) * len(EX)))
    pop_l += [p] * TH.shape[0] * TH.shape[1]
theta_s, w_s, pop_s = np.concatenate(th_l), np.concatenate(w_l), np.array(pop_l)
print(f"samples: {theta_s.shape[0]} stored states (ndim {theta_s.shape[1]}) from {len(EX)} population(s), weights "
      f"w_s (sum {w_s.sum():.3f}); correlated along each chain, not independent draws")

# %% [6] region 2 vs region 0 at beta = 1 from existing data (CPU, minutes; after [4] and [4b]; no sampling; proposed
# after review 2026-10-26). For fixed regions, m_c(beta) = Z_c(beta) / Z(beta), so
#   ln(m2/m0)(1) = ln(m2/m0)(b_h) + [ln Z2(1) - ln Z2(b_h)] - [ln Z0(1) - ln Z0(b_h)],
# each tail the integral of the region's <V> over beta (here edge-wise BAR between rungs, H.ladder_sum). Sources:
#   hand-off ln(m2/m0)(b_h): S1's weighted label masses ([4b] trajectory), A and B separately, at restricted-ladder rungs
#     b_h inside S1's supported range (both regions' weight ESS >= R6_ESS), interpolated linearly only between two
#     consecutive supported S1 steps; rough se ~ 1/sqrt(ESS of region 2) (a heuristic, not an error bar);
#   region-0 tail: P2's exploration ladder, its in-region-0 frames at the restricted rungs' slots (all rows, first and
#     second half of the rows);
#   region-2 tail: P2b's restricted ladders for region 2 (segment_2_A / _B), second half and last quarter of their common
#     record; and a hybrid (ladder in-region-2 frames from b_h to k*, restricted ladder from k*), k* = the coldest rung
#     with >= R6_MINFR ladder frames in region 2 on every slot from b_h.
# Known limits (history, K3): the restricted ladders were still drifting at 400 sweeps and their region-2 composition at
# intermediate beta disagreed with the exploration ladder's; the exploration ladder made no round trips. So the result
# is a range over variants, not a weight. Pre-stated reading (2026-10-26, before the cell ran): every variant
# ln(m2/m0)(1) <= -7 -> points to negligible; every variant >= -2 -> points to appreciable; otherwise inconclusive
# (stratified allocation or a dedicated restricted run becomes the candidate experiment). Labels: the same frozen
# partition P as S1's labeler.
from spased.dev.regional import hierarchy as H

R6_REG, R6_ESS, R6_MINFR, R6_BLOCKS, R6_NBOOT = 2, 5.0, 50, (50, 200), 50
rng6 = np.random.default_rng(6)
pipe6 = pl._Pipeline(None, None, None, None, WD, None, None, None, 0)
E6 = pipe6.ladder_frames()
bex6, n_rows6 = np.asarray(E6["betas"], float), len(E6["rows"])
L0r = max(LEAVES, key=lambda l: s1_regions(SP["A"])[l]["mass"])
seg6 = [pl._load(os.path.join(WD, f"segment_{R6_REG}_{g}.pkl")) for g in "AB"]
b_r = np.asarray(seg6[0]["betas"], float)[1:]
assert np.allclose(b_r, np.asarray(seg6[1]["betas"], float)[1:]), "restricted ladders A / B have different rungs"
slots6 = np.array([int(np.argmin(np.abs(bex6 - b))) for b in b_r])
n_c6 = min(len(r["V"]) for r in seg6)
Vseg6 = [np.asarray(r["V"], float)[:n_c6, 1:] for r in seg6]
WIN6 = {"2nd half": slice(n_c6 // 2, n_c6), "4th quarter": slice(3 * n_c6 // 4, n_c6)}
ROWS6 = {"all rows": lambda t: np.ones(len(t), bool), "1st half": lambda t: t < n_rows6 // 2,
         "2nd half": lambda t: t >= n_rows6 // 2}
rows_in6 = {l: [np.flatnonzero(pl._inside(P["regions"][l], E6["S"][:, k], E6["V"][:, k])) for k in slots6]
            for l in (L0r, R6_REG)}
print(f"regions: {R6_REG} vs {L0r}; restricted rungs {len(b_r)} (beta {b_r[0]:.4f}..{b_r[-1]:.4g}), common record "
      f"{n_c6} sweeps; ladder rows {n_rows6}; max |ladder slot beta - rung beta| {np.max(np.abs(bex6[slots6] - b_r)):.2e}")


def s1_track6(p):
    out = []
    for r in SP[p]["records"]:
        lab = r["labels"] or {}
        a, z = lab.get(R6_REG), lab.get(L0r)
        ok = (a is not None and z is not None and min(a["ess"], z["ess"]) >= R6_ESS and a["mass"] > 0 and z["mass"] > 0)
        out.append((r["beta_new"], np.log(a["mass"] / z["mass"]) if ok else np.nan, ok, a["ess"] if a else 0.0))
    return out


def handoff6(track, b):
    """Linear interpolation between two consecutive supported S1 steps bracketing b (else None)."""
    for (b1, l1, ok1, e1), (b2, l2, ok2, e2) in zip(track[:-1], track[1:]):
        if ok1 and ok2 and b1 <= b <= b2:
            return l1 + (l2 - l1) * (b - b1) / (b2 - b1), min(e1, e2)
    return None


def ladder_tail(l, j, sel, k_end=None):
    """ln Z_l(b_r[k_end]) - ln Z_l(b_r[j]) from the exploration ladder's in-region frames (None if a slot is short)."""
    k_end = len(b_r) - 1 if k_end is None else k_end
    Vb = [E6["V"][t[sel(t)], slots6[k]] for k, t in zip(range(j, k_end + 1), rows_in6[l][j:k_end + 1])]
    return H.ladder_sum_ragged(Vb, b_r[j:k_end + 1]) if min(len(v) for v in Vb) >= R6_MINFR else None


def ladder_tail_se(l, j, k_end=None):
    k_end = len(b_r) - 1 if k_end is None else k_end
    ses = []
    for blk in R6_BLOCKS:
        vals = []
        for _ in range(R6_NBOOT):
            w = np.bincount(H.moving_blocks(n_rows6, blk, rng6), minlength=n_rows6)
            Vb = [np.repeat(E6["V"][t, slots6[k]], w[t]) for k, t in zip(range(j, k_end + 1), rows_in6[l][j:k_end + 1])]
            if min(len(v) for v in Vb) >= 2:
                vals.append(H.ladder_sum_ragged(Vb, b_r[j:k_end + 1]))
        ses.append(float(np.std(vals)) if vals else np.inf)
    return max(ses)


def restricted_tail(g, j, win):
    return H.ladder_sum([Vseg6[g][win][:, j:]], b_r[j:])


def restricted_tail_se(g, j, win):
    V = Vseg6[g][win]
    n = len(V)
    return max(float(np.std([H.ladder_sum([V[H.moving_blocks(n, blk, rng6), j:]], b_r[j:]) for _ in range(R6_NBOOT)]))
               for blk in sorted({max(2, n // 10), max(2, n // 5)}))


tracks6 = {p: s1_track6(p) for p in S1_SEEDS}
sup = [b for p in S1_SEEDS for b, _, ok, _ in tracks6[p] if ok]
js6 = [j for j, b in enumerate(b_r) if any(handoff6(tracks6[p], b) is not None for p in S1_SEEDS)]
print(f"S1 supported range (both ESS >= {R6_ESS}): beta {min(sup):.4f}..{max(sup):.4f}; hand-off rungs "
      + ", ".join(f"{b_r[j]:.4f}" for j in js6))
res6 = []
for j in js6:
    # tails (independent of the S1 population)
    t0 = {name: ladder_tail(L0r, j, sel) for name, sel in ROWS6.items()}
    t0_se = ladder_tail_se(L0r, j) if t0["all rows"] is not None else np.nan
    t2 = {}
    for g, gn in enumerate("AB"):
        for wn, win in WIN6.items():
            t2[f"restricted {gn}, {wn}"] = restricted_tail(g, j, win)
    t2_se = {gn: restricted_tail_se(g, j, WIN6["2nd half"]) for g, gn in enumerate("AB")}
    drift = {gn: (H.ladder_sum([Vseg6[g][n_c6 // 2:3 * n_c6 // 4, j:]], b_r[j:])
                  - H.ladder_sum([Vseg6[g][3 * n_c6 // 4:, j:]], b_r[j:])) for g, gn in enumerate("AB")}
    covered = [k for k in range(j, len(b_r)) if all(len(rows_in6[R6_REG][m]) >= R6_MINFR for m in range(j, k + 1))]
    k_star = covered[-1] if covered and covered[-1] > j else None
    if k_star is not None:
        hot = ladder_tail(R6_REG, j, ROWS6["all rows"], k_star)
        for g, gn in enumerate("AB"):
            t2[f"hybrid {gn} (k* {b_r[k_star]:.4f})"] = hot + H.ladder_sum([Vseg6[g][WIN6["2nd half"]][:, k_star:]],
                                                                          b_r[k_star:])
    f6 = lambda x: "n/a (short coverage)" if x is None else f"{x:.2f}"
    print(f"\nb_h {b_r[j]:.4f}: region-0 tail {f6(t0['all rows'])} (se {t0_se:.2f}; 1st / 2nd half rows "
          f"{f6(t0['1st half'])} / {f6(t0['2nd half'])}); region-2 tail se A {t2_se['A']:.2f} B {t2_se['B']:.2f}; restricted "
          f"drift 3rd - 4th quarter A {drift['A']:+.2f} B {drift['B']:+.2f}")
    for name, v in t2.items():
        print(f"    region-2 tail {name:32s} {v:9.2f}")
    for p in S1_SEEDS:
        h = handoff6(tracks6[p], b_r[j])
        if h is None:
            continue
        for rn, v0 in t0.items():
            if v0 is None:
                continue
            for name, v2 in t2.items():
                res6.append({"pop": p, "b_h": b_r[j], "lnr_h": h[0], "ess_h": h[1], "rows": rn, "tail2": name,
                             "lnr1": h[0] + v2 - v0})
        sub = [r["lnr1"] for r in res6 if r["pop"] == p and r["b_h"] == b_r[j]]
        print(f"  S1 {p}: ln(m2/m0)(b_h) {h[0]:+.2f} (region-2 ESS {h[1]:.0f}, rough se {1 / np.sqrt(h[1]):.2f}) -> "
              f"ln(m2/m0)(1) over {len(sub)} variants: min {min(sub):+.1f}, median {np.median(sub):+.1f}, max {max(sub):+.1f}")
if res6:
    v6 = np.array([r["lnr1"] for r in res6])
    print(f"\nall variants ({len(v6)}): ln(m2/m0)(1) min {v6.min():+.1f}, median {np.median(v6):+.1f}, max {v6.max():+.1f}"
          f"  (m2 / (m0 + m2) {1 / (1 + np.exp(-v6.max())):.2g} at the max)")
    for key in ("pop", "b_h", "rows", "tail2"):
        meds = {}
        for r in res6:
            meds.setdefault(r[key], []).append(r["lnr1"])
        print(f"  by {key:5s}: " + "; ".join(f"{k if not isinstance(k, float) else f'{k:.4f}'}: median "
                                            f"{np.median(v):+.1f}" for k, v in meds.items()))
    reading6 = ("points to negligible" if v6.max() <= -7 else "points to appreciable" if v6.min() >= -2 else
                "inconclusive")
else:
    reading6 = "inconclusive (no supported hand-off rung)"
print(f"reading (pre-stated): {reading6}. A range over unsettled inputs, not a weight.")
