# === SMCW-T (CPU, ~20-40 min at R = 50): basin extinction, S1 vs waste-free selection, on a known two-basin toy ===
# Review of W1 (2026-10-27): W1 resamples every step (multinomial, M = 128 seeds), S1 only when ESS < N/2 (systematic,
# N = 256). If chains rarely cross basins, a minority's share then drifts with ~M categorical draws per step and can go
# extinct although its true weight grows (WA: the low-dust1 basin, ~5% at the front, all of the beta = 1 mass). This
# cell tests that mechanism and the implementation on a target with known answers. Numpy only (no GPU, no scene).
#
# Target: theta = (x, y_1..y_D); prior x ~ N(0, TAU^2), y ~ N(0, TAU_Y^2); V = max(V_A(x), V_B(x)) - |y|^2 / (2 S_Y^2),
# V_k = C_k - (x - M_k)^2 / (2 S_k^2). Basin label = argmax_k V_k(x) (evaluation only). For beta >> S_A^2 / TAU^2,
# ln(m_B / m_A) ~ beta (C_B - C_A) + ln(S_B / S_A) - (M_B^2 - M_A^2) / (2 TAU^2) = 20 beta - 3.4: B ~5% at beta ~0.02,
# ~e^16.6 times A at beta = 1 (the scene's front share and WA's deficit). The D nuisance dimensions give a scene-like
# stage count. Exact ln Z(1) and m_B(beta) by quadrature (x) and in closed form (y).
# Move per sweep: x random-walk Metropolis restricted to the current label (invariant, never crosses), then with
# probability EPS a basin jump (affine map between the basins' Gaussian approximations at beta, Jacobian included; an
# involution on label-flipping pairs), above BETA_BAR only; below it EPS_HOT (the hot end mixes, as on the ladder);
# y an exact AR(1) (rho 0.8). EPS = 0: crossings only hot, so extinction after BETA_BAR is selection only.
#
# Arms (same move, target and CESS 0.8): S1 (N = 256, K = 20, systematic when ESS < N/2), waste-free 128 x 20
# multinomial (W1), 128 x 20 systematic (same cost), 256 x 20 multinomial (seed count at fixed trajectory length),
# 256 x 10 multinomial (seed count at W1's cost). Work = particle-sweeps summed over steps.
#
# Pre-stated reading (R = 50 per arm and EPS; binomial SE <= 0.07):
#   mechanism reproduced iff WF 128 x 20 multinomial loses B at EPS = 0 in >= 0.15 more runs than S1 and most of its
#     losses are "selection" (B present before selection, no B seed);
#   candidate for the scene screen: a waste-free arm losing B in <= S1's rate + 0.05 at <= S1's work;
#   implementation check: in runs that keep B, |mean ln Z error| <= 3 SE + 0.1 for every arm (else debug first);
#   no waste-free arm loses B more often than S1 -> the toy does not support selection drift; look at the scene's
#     front movement instead.
# EPS = 1e-3 is secondary (rare crossings: are discoveries kept?).

import time
import numpy as np
from scipy.special import logsumexp
from spased.dev import jax_smc2 as smc

TAU, TAU_Y, S_Y, D = 10.0, 3.0, 0.3, 50
M_A, S_A, C_A = 0.0, 1.0, 0.0
M_B, S_B, C_B = 6.0, 0.04, 20.0
BETA_BAR, EPS_HOT = 0.005, 0.2
R = 50
EPS_LIST = (0.0, 1e-3)
ARMS = {"S1 256 x K20 (sys, ESS < N/2)": ("basic", {"n_particles": 256, "k_sweeps": 20}),
        "WF 128 x 20 multinomial": ("wf", {"n_seeds": 128, "chain_length": 20, "seed_scheme": "multinomial"}),
        "WF 128 x 20 systematic": ("wf", {"n_seeds": 128, "chain_length": 20, "seed_scheme": "systematic"}),
        "WF 256 x 20 multinomial": ("wf", {"n_seeds": 256, "chain_length": 20, "seed_scheme": "multinomial"}),
        "WF 256 x 10 multinomial": ("wf", {"n_seeds": 256, "chain_length": 10, "seed_scheme": "multinomial"})}


def v_parts(x):
    return C_A - 0.5 * ((x - M_A) / S_A) ** 2, C_B - 0.5 * ((x - M_B) / S_B) ** 2


def basin(x):
    va, vb = v_parts(x)
    return (vb > va).astype(int)                                     # 1 = B


def V_of(th):
    return np.maximum(*v_parts(th[..., 0])) - 0.5 * np.sum((th[..., 1:] / S_Y) ** 2, -1)


def labeler(S, V):
    return basin(np.asarray(S, float)[:, 0])


def gauss_approx(beta):
    """Centre and sd of each basin's tempered Gaussian piece (A, B)."""
    out = []
    for m, s in ((M_A, S_A), (M_B, S_B)):
        prec = 1 / TAU ** 2 + beta / s ** 2
        out.append((beta * m / s ** 2 / prec, 1 / np.sqrt(prec)))
    return out


def chain(theta, beta, k, seed, eps):
    r = np.random.default_rng(seed)
    th = np.asarray(theta, np.float32).astype(float)
    x, y = th[:, 0].copy(), th[:, 1:].copy()
    (mu_a, sd_a), (mu_b, sd_b) = gauss_approx(beta)
    h = np.array([0.8 * sd_a, min(0.8 * sd_b, 0.2)])
    ratio = sd_b / sd_a
    lpx = lambda z: -0.5 * (z / TAU) ** 2 + beta * np.maximum(*v_parts(z))
    sd_y = 1 / np.sqrt(1 / TAU_Y ** 2 + beta / S_Y ** 2)
    e = EPS_HOT if beta < BETA_BAR else eps
    out = np.empty((len(x), int(k), th.shape[1]))
    for t in range(int(k)):
        lx = basin(x)
        z = x + h[lx] * r.standard_normal(len(x))                    # label-preserving local move
        acc = (basin(z) == lx) & (np.log(r.random(len(x))) < lpx(z) - lpx(x))
        x = np.where(acc, z, x)
        lx = basin(x)                                                # basin jump: an involution on flipping pairs
        z = np.where(lx == 0, mu_b + (x - mu_a) * ratio, mu_a + (x - mu_b) / ratio)
        lj = np.where(lx == 0, np.log(ratio), -np.log(ratio))
        acc = (r.random(len(x)) < e) & (basin(z) != lx) & (np.log(r.random(len(x))) < lpx(z) - lpx(x) + lj)
        x = np.where(acc, z, x)
        y = 0.8 * y + 0.6 * sd_y * r.standard_normal(y.shape)        # exact AR(1), rho 0.8
        out[:, t, 0], out[:, t, 1:] = x, y
    out = out.astype(np.float32)
    return out, V_of(out.astype(float))


def wf_move(eps):
    def move(theta, beta, k, seed, deadline):
        th, V = chain(theta, beta, k, seed, eps)
        return {"theta": th, "V": V, "S": th[..., :1].astype(float)}
    return move


def s1_mutate(eps):
    def mutate(theta, beta, k, seed, deadline):
        th, V = chain(theta, beta, k, seed, eps)
        return {"theta": th[:, -1], "V": V[:, -1], "S": th[:, -1, :1].astype(float)}
    return mutate


def init(n, rng):
    th = np.concatenate([TAU * rng.standard_normal((n, 1)), TAU_Y * rng.standard_normal((n, D))], 1)
    th = th.astype(np.float32)
    return {"theta": th, "V": V_of(th.astype(float)), "S": th[:, :1].astype(float)}


XG = np.linspace(-60.0, 60.0, 240001)


def exact(beta):
    lp = -0.5 * (XG / TAU) ** 2 - np.log(TAU * np.sqrt(2 * np.pi)) + beta * np.maximum(*v_parts(XG))
    lz = logsumexp(lp) + np.log(XG[1] - XG[0]) + 0.5 * D * np.log(S_Y ** 2 / (beta * TAU_Y ** 2 + S_Y ** 2))
    return lz, float(np.exp(logsumexp(lp[basin(XG) == 1]) - logsumexp(lp)))


LNZ1 = exact(1.0)[0]
print("exact m_B(beta): " + ", ".join(f"{b:g}: {exact(b)[1]:.3g}" for b in
                                      (0, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0))
      + f"; ln Z(1) = {LNZ1:.3f}")


def b_mass(lab_stats):
    return 0.0 if not lab_stats or 1 not in lab_stats else lab_stats[1]["mass"]


def analyse(kind, st, n_per_step):
    recs = st["records"]
    post = [b_mass(r["labels"]) for r in recs]                       # after each move
    kept = post[-1] > 0
    out = {"kept": kept, "stages": len(recs), "work": n_per_step * len(recs), "dlnZ": st["log_Z"] - LNZ1,
           "beta_loss": np.nan, "mode": None}
    if not kept:
        j = max([i for i, m in enumerate(post) if m > 0], default=-1) + 1          # the step that lost B for good
        out["beta_loss"] = recs[j]["beta_new"]
        if kind == "wf":
            sl = recs[j]["seed_labels"] or {}
            out["mode"] = ("hot start" if j == 0 and b_mass(recs[0]["labels_weighted"]) == 0 else
                           "selection" if sl.get(1, 0) == 0 else "move")
        else:
            out["mode"] = "resampling" if recs[j]["resampled"] else "move"
    return out


results = {}
n_runs = len(ARMS) * len(EPS_LIST) * R
try:
    from tqdm.auto import tqdm
    bar = tqdm(total=n_runs, unit="run", desc="SMCW-T")
except ImportError:
    bar = None
t0 = time.time()
for eps in EPS_LIST:
    for a, (name, (kind, kw)) in enumerate(ARMS.items()):
        rows = []
        for rep in range(R):
            s = 10000 * a + rep + (0 if eps == 0 else 500000)
            if kind == "basic":
                st = smc.smc_run(init, s1_mutate(eps), seed=s, labeler=labeler, verbose=0, progress=False, **kw)
                n_step = kw["n_particles"] * kw["k_sweeps"]
            else:
                st = smc.smc_run_wastefree(init, wf_move(eps), seed=s, labeler=labeler, verbose=0, progress=False,
                                           **kw)
                n_step = kw["n_seeds"] * (kw["chain_length"] - 1)
            if st["status"] != "done":
                print(f"{name} eps {eps} rep {rep}: status {st['status']}")
                continue
            rows.append(analyse(kind, st, n_step))
            if bar is not None:
                bar.update(1)
        results[(eps, name)] = rows
if bar is not None:
    bar.close()
print(f"SMCW-T: {n_runs} runs in {(time.time() - t0) / 60:.1f} min")

for eps in EPS_LIST:
    print(f"\nEPS = {eps:g} (crossings above beta {BETA_BAR}; EPS_HOT {EPS_HOT} below)")
    for name in ARMS:
        rows = results[(eps, name)]
        n = len(rows)
        lost = np.array([not r["kept"] for r in rows])
        p = lost.mean()
        modes = {}
        for r in rows:
            if r["mode"]:
                modes[r["mode"]] = modes.get(r["mode"], 0) + 1
        dz = np.array([r["dlnZ"] for r in rows if r["kept"]])
        se = dz.std(ddof=1) / np.sqrt(len(dz)) if len(dz) > 1 else np.nan
        print(f"  {name:32s} lost B {lost.sum():3d}/{n} ({p:.2f} +- {np.sqrt(p * (1 - p) / max(n, 1)):.2f})"
              + (f", median beta of loss {np.nanmedian([r['beta_loss'] for r in rows if not r['kept']]):.3g}, "
                 + ", ".join(f"{k} {v}" for k, v in sorted(modes.items())) if lost.any() else "")
              + f"; kept: ln Z err mean {dz.mean():+.3f} +- {se:.3f}, median {np.median(dz):+.3f}"
              + f"; stages {np.mean([r['stages'] for r in rows]):.0f}, work {np.mean([r['work'] for r in rows]):.3g}"
              if len(dz) else f"  {name:32s} lost B in every run ({n})")
# === SMCW-T (CPU, ~20-40 min at R = 50): basin extinction, S1 vs waste-free selection, on a known two-basin toy ===
# Review of W1 (2026-10-27): W1 resamples every step (multinomial, M = 128 seeds), S1 only when ESS < N/2 (systematic,
# N = 256). If chains rarely cross basins, a minority's share then drifts with ~M categorical draws per step and can go
# extinct although its true weight grows (WA: the low-dust1 basin, ~5% at the front, all of the beta = 1 mass). This
# cell tests that mechanism and the implementation on a target with known answers. Numpy only (no GPU, no scene).
#
# Target: theta = (x, y_1..y_D); prior x ~ N(0, TAU^2), y ~ N(0, TAU_Y^2); V = max(V_A(x), V_B(x)) - |y|^2 / (2 S_Y^2),
# V_k = C_k - (x - M_k)^2 / (2 S_k^2). Basin label = argmax_k V_k(x) (evaluation only). For beta >> S_A^2 / TAU^2,
# ln(m_B / m_A) ~ beta (C_B - C_A) + ln(S_B / S_A) - (M_B^2 - M_A^2) / (2 TAU^2) = 20 beta - 3.4: B ~5% at beta ~0.02,
# ~e^16.6 times A at beta = 1 (the scene's front share and WA's deficit). The D nuisance dimensions give a scene-like
# stage count. Exact ln Z(1) and m_B(beta) by quadrature (x) and in closed form (y).
# Move per sweep: x random-walk Metropolis restricted to the current label (invariant, never crosses), then with
# probability EPS a basin jump (affine map between the basins' Gaussian approximations at beta, Jacobian included; an
# involution on label-flipping pairs), above BETA_BAR only; below it EPS_HOT (the hot end mixes, as on the ladder);
# y an exact AR(1) (rho 0.8). EPS = 0: crossings only hot, so extinction after BETA_BAR is selection only.
#
# Arms (same move, target and CESS 0.8): S1 (N = 256, K = 20, systematic when ESS < N/2), waste-free 128 x 20
# multinomial (W1), 128 x 20 systematic (same cost), 256 x 20 multinomial (seed count at fixed trajectory length),
# 256 x 10 multinomial (seed count at W1's cost). Work = particle-sweeps summed over steps.
#
# Pre-stated reading (R = 50 per arm and EPS; binomial SE <= 0.07):
#   mechanism reproduced iff WF 128 x 20 multinomial loses B at EPS = 0 in >= 0.15 more runs than S1 and most of its
#     losses are "selection" (B present before selection, no B seed);
#   candidate for the scene screen: a waste-free arm losing B in <= S1's rate + 0.05 at <= S1's work;
#   implementation check: in runs that keep B, |mean ln Z error| <= 3 SE + 0.1 for every arm (else debug first);
#   no waste-free arm loses B more often than S1 -> the toy does not support selection drift; look at the scene's
#     front movement instead.
# EPS = 1e-3 is secondary (rare crossings: are discoveries kept?).

import time
import numpy as np
from scipy.special import logsumexp
from spased.dev import jax_smc2 as smc

TAU, TAU_Y, S_Y, D = 10.0, 3.0, 0.3, 50
M_A, S_A, C_A = 0.0, 1.0, 0.0
M_B, S_B, C_B = 6.0, 0.04, 20.0
BETA_BAR, EPS_HOT = 0.005, 0.2
R = 50
EPS_LIST = (0.0, 1e-3)
ARMS = {"S1 256 x K20 (sys, ESS < N/2)": ("basic", {"n_particles": 256, "k_sweeps": 20}),
        "WF 128 x 20 multinomial": ("wf", {"n_seeds": 128, "chain_length": 20, "seed_scheme": "multinomial"}),
        "WF 128 x 20 systematic": ("wf", {"n_seeds": 128, "chain_length": 20, "seed_scheme": "systematic"}),
        "WF 256 x 20 multinomial": ("wf", {"n_seeds": 256, "chain_length": 20, "seed_scheme": "multinomial"}),
        "WF 256 x 10 multinomial": ("wf", {"n_seeds": 256, "chain_length": 10, "seed_scheme": "multinomial"})}


def v_parts(x):
    return C_A - 0.5 * ((x - M_A) / S_A) ** 2, C_B - 0.5 * ((x - M_B) / S_B) ** 2


def basin(x):
    va, vb = v_parts(x)
    return (vb > va).astype(int)                                     # 1 = B


def V_of(th):
    return np.maximum(*v_parts(th[..., 0])) - 0.5 * np.sum((th[..., 1:] / S_Y) ** 2, -1)


def labeler(S, V):
    return basin(np.asarray(S, float)[:, 0])


def gauss_approx(beta):
    """Centre and sd of each basin's tempered Gaussian piece (A, B)."""
    out = []
    for m, s in ((M_A, S_A), (M_B, S_B)):
        prec = 1 / TAU ** 2 + beta / s ** 2
        out.append((beta * m / s ** 2 / prec, 1 / np.sqrt(prec)))
    return out


def chain(theta, beta, k, seed, eps):
    r = np.random.default_rng(seed)
    th = np.asarray(theta, np.float32).astype(float)
    x, y = th[:, 0].copy(), th[:, 1:].copy()
    (mu_a, sd_a), (mu_b, sd_b) = gauss_approx(beta)
    h = np.array([0.8 * sd_a, min(0.8 * sd_b, 0.2)])
    ratio = sd_b / sd_a
    lpx = lambda z: -0.5 * (z / TAU) ** 2 + beta * np.maximum(*v_parts(z))
    sd_y = 1 / np.sqrt(1 / TAU_Y ** 2 + beta / S_Y ** 2)
    e = EPS_HOT if beta < BETA_BAR else eps
    out = np.empty((len(x), int(k), th.shape[1]))
    for t in range(int(k)):
        lx = basin(x)
        z = x + h[lx] * r.standard_normal(len(x))                    # label-preserving local move
        acc = (basin(z) == lx) & (np.log(r.random(len(x))) < lpx(z) - lpx(x))
        x = np.where(acc, z, x)
        lx = basin(x)                                                # basin jump: an involution on flipping pairs
        z = np.where(lx == 0, mu_b + (x - mu_a) * ratio, mu_a + (x - mu_b) / ratio)
        lj = np.where(lx == 0, np.log(ratio), -np.log(ratio))
        acc = (r.random(len(x)) < e) & (basin(z) != lx) & (np.log(r.random(len(x))) < lpx(z) - lpx(x) + lj)
        x = np.where(acc, z, x)
        y = 0.8 * y + 0.6 * sd_y * r.standard_normal(y.shape)        # exact AR(1), rho 0.8
        out[:, t, 0], out[:, t, 1:] = x, y
    out = out.astype(np.float32)
    return out, V_of(out.astype(float))


def wf_move(eps):
    def move(theta, beta, k, seed, deadline):
        th, V = chain(theta, beta, k, seed, eps)
        return {"theta": th, "V": V, "S": th[..., :1].astype(float)}
    return move


def s1_mutate(eps):
    def mutate(theta, beta, k, seed, deadline):
        th, V = chain(theta, beta, k, seed, eps)
        return {"theta": th[:, -1], "V": V[:, -1], "S": th[:, -1, :1].astype(float)}
    return mutate


def init(n, rng):
    th = np.concatenate([TAU * rng.standard_normal((n, 1)), TAU_Y * rng.standard_normal((n, D))], 1)
    th = th.astype(np.float32)
    return {"theta": th, "V": V_of(th.astype(float)), "S": th[:, :1].astype(float)}


XG = np.linspace(-60.0, 60.0, 240001)


def exact(beta):
    lp = -0.5 * (XG / TAU) ** 2 - np.log(TAU * np.sqrt(2 * np.pi)) + beta * np.maximum(*v_parts(XG))
    lz = logsumexp(lp) + np.log(XG[1] - XG[0]) + 0.5 * D * np.log(S_Y ** 2 / (beta * TAU_Y ** 2 + S_Y ** 2))
    return lz, float(np.exp(logsumexp(lp[basin(XG) == 1]) - logsumexp(lp)))


LNZ1 = exact(1.0)[0]
print("exact m_B(beta): " + ", ".join(f"{b:g}: {exact(b)[1]:.3g}" for b in
                                      (0, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0))
      + f"; ln Z(1) = {LNZ1:.3f}")


def b_mass(lab_stats):
    return 0.0 if not lab_stats or 1 not in lab_stats else lab_stats[1]["mass"]


def analyse(kind, st, n_per_step):
    recs = st["records"]
    post = [b_mass(r["labels"]) for r in recs]                       # after each move
    kept = post[-1] > 0
    out = {"kept": kept, "stages": len(recs), "work": n_per_step * len(recs), "dlnZ": st["log_Z"] - LNZ1,
           "beta_loss": np.nan, "mode": None}
    if not kept:
        j = max([i for i, m in enumerate(post) if m > 0], default=-1) + 1          # the step that lost B for good
        out["beta_loss"] = recs[j]["beta_new"]
        if kind == "wf":
            sl = recs[j]["seed_labels"] or {}
            out["mode"] = ("hot start" if j == 0 and b_mass(recs[0]["labels_weighted"]) == 0 else
                           "selection" if sl.get(1, 0) == 0 else "move")
        else:
            out["mode"] = "resampling" if recs[j]["resampled"] else "move"
    return out


results = {}
n_runs = len(ARMS) * len(EPS_LIST) * R
try:
    from tqdm.auto import tqdm
    bar = tqdm(total=n_runs, unit="run", desc="SMCW-T")
except ImportError:
    bar = None
t0 = time.time()
for eps in EPS_LIST:
    for a, (name, (kind, kw)) in enumerate(ARMS.items()):
        rows = []
        for rep in range(R):
            s = 10000 * a + rep + (0 if eps == 0 else 500000)
            if kind == "basic":
                st = smc.smc_run(init, s1_mutate(eps), seed=s, labeler=labeler, verbose=0, progress=False, **kw)
                n_step = kw["n_particles"] * kw["k_sweeps"]
            else:
                st = smc.smc_run_wastefree(init, wf_move(eps), seed=s, labeler=labeler, verbose=0, progress=False,
                                           **kw)
                n_step = kw["n_seeds"] * (kw["chain_length"] - 1)
            if st["status"] != "done":
                print(f"{name} eps {eps} rep {rep}: status {st['status']}")
                continue
            rows.append(analyse(kind, st, n_step))
            if bar is not None:
                bar.update(1)
        results[(eps, name)] = rows
if bar is not None:
    bar.close()
print(f"SMCW-T: {n_runs} runs in {(time.time() - t0) / 60:.1f} min")

for eps in EPS_LIST:
    print(f"\nEPS = {eps:g} (crossings above beta {BETA_BAR}; EPS_HOT {EPS_HOT} below)")
    for name in ARMS:
        rows = results[(eps, name)]
        n = len(rows)
        lost = np.array([not r["kept"] for r in rows])
        p = lost.mean()
        modes = {}
        for r in rows:
            if r["mode"]:
                modes[r["mode"]] = modes.get(r["mode"], 0) + 1
        dz = np.array([r["dlnZ"] for r in rows if r["kept"]])
        se = dz.std(ddof=1) / np.sqrt(len(dz)) if len(dz) > 1 else np.nan
        print(f"  {name:32s} lost B {lost.sum():3d}/{n} ({p:.2f} +- {np.sqrt(p * (1 - p) / max(n, 1)):.2f})"
              + (f", median beta of loss {np.nanmedian([r['beta_loss'] for r in rows if not r['kept']]):.3g}, "
                 + ", ".join(f"{k} {v}" for k, v in sorted(modes.items())) if lost.any() else "")
              + f"; kept: ln Z err mean {dz.mean():+.3f} +- {se:.3f}, median {np.median(dz):+.3f}"
              + f"; stages {np.mean([r['stages'] for r in rows]):.0f}, work {np.mean([r['work'] for r in rows]):.3g}"
              if len(dz) else f"  {name:32s} lost B in every run ({n})")
