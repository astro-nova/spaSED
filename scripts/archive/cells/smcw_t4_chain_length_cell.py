# === SMCW-T4 (CPU, ~15-30 min): does a longer fixed chain remove the lag through a fast transition? (known answers) ===
# Review of SC's [7c]-[7d] (2026-10-30): before any adaptive controller, test whether a predetermined longer chain
# (same M = 256, systematic seeds, CESS 0.8) remedies the lag. Here: fixed P = 20 / 40 / 80 and S1 (256 x K20) on a
# toy with a fast transition and exact answers; independent repetitions. Numpy only (no GPU, no scene). The drift z
# below is recorded as a diagnostic for a later controller, not used by any arm (its sd / sqrt(M) ignores genealogy).
#
# Target: theta = (c, y_1..y_D), c in {0, 1} (stored as a float), prior c ~ Bernoulli(1/2), y ~ N(0, TAU^2 I);
# V(c, y) = A_c - |y|^2 / (2 S_c^2), nested components (same centre): c = 0 broad (S_0 = 1, A_0 = 0), c = 1 narrow and
# higher (S_1 = 0.1, A_1 = 540). ln Z_c(beta) = ln 1/2 + beta A_c + (D / 2) ln(S_c^2 / (S_c^2 + beta TAU^2)), exact; the
# c = 1 share goes 0.5 (beta 0) -> 0.19 (0.01) -> 0.5 (0.02) -> 0.93 (0.03) -> ~1 (0.05): a transition over beta
# 0.01-0.03 with E[V] rising by a few hundred, as on the AGN host (0.015-0.025). c is evaluation only.
# Move per sweep (pi_beta-invariant): y an exact AR(1) for its conditional given c (rho = RHO; RHO = 0 is an exact
# independent draw), then a flip c -> 1 - c at fixed y by Metropolis. Converts arrive at the low-|y| tail of c = 0 and
# relax in y at rate rho^2 per sweep (the slow part).
#
# Arms: WF 256 x 20 / 40 / 80 systematic, S1 256 x K20 (systematic when ESS < N/2); to beta_end = 0.1. Per RHO in
# (0.0 control, 0.95 main, 0.98 slow), R runs per arm.
# Pre-stated reading:
#   control (RHO 0): every arm |ln mean(Zhat/Z)| <= 0.2 and |share error| <= 0.02 at every B_EVAL -> measurement sound;
#     else debug before reading the rest;
#   informative (per RHO): WF 256 x 20's median ln Z error at beta_end <= -1, or its mean c = 1 share error <= -0.05 at a
#     B_EVAL in 0.01-0.03; else the toy does not reproduce the scene's lag at that RHO (reported, no P conclusion);
#   remedy (informative RHO): the smallest P in (40, 80) with |median ln Z error| <= 0.3, the bootstrap 95% interval of
#     ln mean(Zhat/Z) covering 0 and |mean share error| <= 0.02 at every B_EVAL -> longer fixed chains fix the toy's lag;
#     its work relative to S1 is reported; the scene test is then 256 x that P vs SC's logged 256 x 20 to beta ~ 0.03;
#     none at P = 80 -> chain length alone does not fix it; the schedule (CESS target) is the next variable, toy first.
#   Diagnostic (for the later controller): at RHO 0.98, the share of transition stages with drift z < 3 while the share
#   error is <= -0.05 (small drift that must not count as success).

import time
import numpy as np
from scipy.special import logsumexp
from spased.dev import jax_smc2 as smc

TAU, D = 1.0, 20
S_C, A_C = np.array([1.0, 0.1]), np.array([0.0, 540.0])
BETA_END = 0.1
RHOS = (0.0, 0.95, 0.98)
R_OF = {0.0: 20, 0.95: 40, 0.98: 40}
B_EVAL = (0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.05, BETA_END)
TRANS = (0.01, 0.03)
ARMS4 = {"WF 256 x 20 sys": ("wf", {"n_seeds": 256, "chain_length": 20, "seed_scheme": "systematic"}),
         "WF 256 x 40 sys": ("wf", {"n_seeds": 256, "chain_length": 40, "seed_scheme": "systematic"}),
         "WF 256 x 80 sys": ("wf", {"n_seeds": 256, "chain_length": 80, "seed_scheme": "systematic"}),
         "S1 256 x K20": ("basic", {"n_particles": 256, "k_sweeps": 20})}


def V_of(th):
    th = np.asarray(th, float)
    c = (th[..., 0] > 0.5).astype(int)
    return A_C[c] - 0.5 * np.sum(th[..., 1:] ** 2, -1) / S_C[c] ** 2


def labeler(S, V):
    return (np.asarray(S, float)[:, 0] > 0.5).astype(int)


def lnz_exact(beta):
    l = np.log(0.5) + beta * A_C + 0.5 * D * np.log(S_C ** 2 / (S_C ** 2 + beta * TAU ** 2))
    return float(logsumexp(l)), float(np.exp(l[1] - logsumexp(l)))


DRIFT = []                                                          # (arm, rho, rep, beta, z) per move call
CUR = {}


def chain(theta, beta, k, seed, rho):
    r = np.random.default_rng(seed)
    th = np.asarray(theta, np.float32).astype(float)
    c, y = (th[:, 0] > 0.5).astype(int), th[:, 1:].copy()
    v0 = V_of(th)
    out = np.empty((len(c), int(k), th.shape[1]))
    for t in range(int(k)):
        sd = 1 / np.sqrt(1 / TAU ** 2 + beta / S_C[c] ** 2)
        y = rho * y + np.sqrt(1 - rho ** 2) * sd[:, None] * r.standard_normal(y.shape)
        q = 0.5 * np.sum(y ** 2, -1)
        cn = 1 - c
        dl = beta * ((A_C[cn] - q / S_C[cn] ** 2) - (A_C[c] - q / S_C[c] ** 2))
        c = np.where(np.log(r.random(len(c))) < dl, cn, c)
        out[:, t, 0], out[:, t, 1:] = c, y
    out = out.astype(np.float32)
    V = V_of(out)
    dv = V[:, -1] - v0
    DRIFT.append((CUR["arm"], rho, CUR["rep"], beta, dv.mean() / max(dv.std(ddof=1), 1e-300) * np.sqrt(len(dv))))
    return out, V


def wf_move4(rho):
    def move(theta, beta, k, seed, deadline):
        th, V = chain(theta, beta, k, seed, rho)
        return {"theta": th, "V": V, "S": th[..., :1].astype(float)}
    return move


def s1_mutate4(rho):
    def mutate(theta, beta, k, seed, deadline):
        th, V = chain(theta, beta, k, seed, rho)
        return {"theta": th[:, -1], "V": V[:, -1], "S": th[:, -1, :1].astype(float)}
    return mutate


def init4(n, rng):
    th = np.concatenate([(rng.random((n, 1)) < 0.5).astype(float), TAU * rng.standard_normal((n, D))], 1)
    th = th.astype(np.float32)
    return {"theta": th, "V": V_of(th), "S": th[:, :1].astype(float)}


def c1_share(lab_stats):
    return 0.0 if not lab_stats or 1 not in lab_stats else lab_stats[1]["mass"]


def analyse4(st, n_per_step):
    recs = st["records"]
    b = np.array([r["beta_new"] for r in recs])
    ex = [lnz_exact(x) for x in b]
    dz = np.array([r["log_Z"] for r in recs]) - np.array([e[0] for e in ex])
    dsh = np.array([c1_share(r["labels"]) for r in recs]) - np.array([e[1] for e in ex])   # post-move population
    lb = np.log(b)
    return {"dz_end": float(dz[-1]), "dz": np.interp(np.log(B_EVAL), lb, dz),
            "dsh": np.interp(np.log(B_EVAL), lb, dsh), "stages": len(recs), "work": n_per_step * len(recs),
            "b": b, "dsh_stage": dsh}


print("exact c = 1 share: " + ", ".join(f"{b:g}: {lnz_exact(b)[1]:.3f}" for b in B_EVAL)
      + f"; ln Z({BETA_END:g}) = {lnz_exact(BETA_END)[0]:.3f}")
res4 = {}
n_runs = sum(R_OF[r] for r in RHOS) * len(ARMS4)
try:
    from tqdm.auto import tqdm
    bar = tqdm(total=n_runs, unit="run", desc="SMCW-T4")
except ImportError:
    bar = None
t0 = time.time()
for i_r, rho in enumerate(RHOS):
    for a, (name, (kind, kw)) in enumerate(ARMS4.items()):
        rows = []
        for rep in range(R_OF[rho]):
            s = 4000000 + 100000 * i_r + 10000 * a + rep
            CUR.update(arm=name, rep=rep)
            if kind == "basic":
                st = smc.smc_run(init4, s1_mutate4(rho), seed=s, beta_end=BETA_END, labeler=labeler, verbose=0,
                                 progress=False, **kw)
                n_step = kw["n_particles"] * kw["k_sweeps"]
            else:
                st = smc.smc_run_wastefree(init4, wf_move4(rho), seed=s, beta_end=BETA_END, labeler=labeler,
                                           verbose=0, progress=False, **kw)
                n_step = kw["n_seeds"] * (kw["chain_length"] - 1)
            if st["status"] != "done":
                print(f"{name} rho {rho} rep {rep}: status {st['status']}")
                continue
            rows.append(analyse4(st, n_step))
            if bar is not None:
                bar.update(1)
        res4[(rho, name)] = rows
if bar is not None:
    bar.close()
print(f"SMCW-T4: {n_runs} runs in {(time.time() - t0) / 60:.1f} min")


def ln_mean_ratio(dz, n_boot=2000, seed=0):
    r = np.random.default_rng(seed)
    est = logsumexp(dz) - np.log(len(dz))
    bs = [logsumexp(dz[r.integers(0, len(dz), len(dz))]) - np.log(len(dz)) for _ in range(n_boot)]
    return est, np.percentile(bs, [2.5, 97.5])


DR = np.array([(d[1], d[3], d[4]) for d in DRIFT], dtype=float)
DR_ARM = np.array([d[0] for d in DRIFT])
DR_REP = np.array([d[2] for d in DRIFT])
verdict = {}
for rho in RHOS:
    print(f"\nRHO = {rho:g} (R = {R_OF[rho]}); ln Z error at beta_end, mean c = 1 share error at "
          + " ".join(f"{b:g}" for b in B_EVAL))
    ok_rho = {}
    w1 = np.mean([r["work"] for r in res4[(rho, "S1 256 x K20")]]) if res4.get((rho, "S1 256 x K20")) else np.nan
    for name in ARMS4:
        rows = res4[(rho, name)]
        if not rows:
            continue
        dze = np.array([r["dz_end"] for r in rows])
        lm, ci = ln_mean_ratio(dze)
        dsh = np.mean([r["dsh"] for r in rows], 0)
        dzm = np.median([r["dz"] for r in rows], 0)
        m = (DR_ARM == name) & (DR[:, 0] == rho) & (DR[:, 1] >= TRANS[0]) & (DR[:, 1] <= TRANS[1])
        zmax = np.median([DR[m & (DR_REP == rp), 2].max() for rp in np.unique(DR_REP[m])]) if m.any() else np.nan
        work = np.mean([r["work"] for r in rows])
        print(f"  {name:16s} ln Z err median {np.median(dze):+.2f} (mean {dze.mean():+.2f}, ln mean(Z/Z) {lm:+.2f} "
              f"[{ci[0]:+.2f}, {ci[1]:+.2f}]); median ln Z err along beta "
              + " ".join(f"{x:+.2f}" for x in dzm) + "; share err " + " ".join(f"{x:+.3f}" for x in dsh)
              + f"; stages {np.mean([r['stages'] for r in rows]):.0f}, work {work:.3g} ({work / w1:.2f} x S1); "
                f"transition drift z max (median over runs) {zmax:.1f}")
        ok_rho[name] = (np.median(dze), ci, dsh)
    verdict[rho] = ok_rho
    if rho == 0.98:
        m = (DR[:, 0] == rho) & (DR[:, 1] >= TRANS[0]) & (DR[:, 1] <= TRANS[1])
        n_small, n_bad = 0, 0
        for name in ARMS4:
            for rp, row in enumerate(res4[(rho, name)]):
                mm = m & (DR_ARM == name) & (DR_REP == rp)
                if not mm.any():
                    continue
                zb, zz = DR[mm, 1], DR[mm, 2]
                err = np.interp(zb, row["b"], row["dsh_stage"])
                bad = err <= -0.05
                n_bad += int(bad.sum())
                n_small += int((bad & (zz < 3)).sum())
        print(f"  diagnostic: transition stages with share error <= -0.05: {n_bad}; of those with drift z < 3: "
              f"{n_small} ({n_small / max(n_bad, 1):.2f})")

ctl = verdict.get(0.0, {})
ctl_ok = bool(ctl) and all(abs(ln_mean_ratio(np.array([r["dz_end"] for r in res4[(0.0, n)]]))[0]) <= 0.2
                           and np.all(np.abs(v[2]) <= 0.02) for n, v in ctl.items())
print(f"\ncontrol (RHO 0): {'sound' if ctl_ok else 'NOT sound: debug before reading the rest'}")
for rho in RHOS[1:]:
    v = verdict.get(rho, {})
    base = v.get("WF 256 x 20 sys")
    if base is None:
        continue
    tw = [i for i, b in enumerate(B_EVAL) if TRANS[0] <= b <= TRANS[1]]
    informative = base[0] <= -1 or np.min(base[2][tw]) <= -0.05
    fix = next((p for p in (40, 80) if (f"WF 256 x {p} sys" in v and abs(v[f"WF 256 x {p} sys"][0]) <= 0.3
                                        and v[f"WF 256 x {p} sys"][1][0] <= 0 <= v[f"WF 256 x {p} sys"][1][1]
                                        and np.all(np.abs(v[f"WF 256 x {p} sys"][2]) <= 0.02))), None)
    print(f"RHO {rho:g}: " + ("not informative (no lag at P = 20): reported" if not informative else
          f"remedy at P = {fix}: longer fixed chains fix the toy's lag" if fix else
          "not remedied at P = 80: chain length alone does not fix it; the schedule is next (toy first)"))
