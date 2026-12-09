# === SMCW-T3 (CPU, ~20-30 min): does the scene's measured crossing rate let a population regain a lost basin? ===
# Run in the kernel where SMCW-T and SMCW-T2 ran (uses their target, init, labeler, gauss_approx, v_parts, basin, V_of,
# exact, b_mass, analyse2, TAU, TAU_Y, S_Y, BETA_BAR, EPS_HOT). Numpy only.
# SMCW-C [C1b] (2026-10-29): on P2's exploration ladder, high -> low dust1 entries by replicas not low for >= 200 sweeps
# are 40 / 44,747 = 8.9e-4 per high replica-sweep at beta 0.01-0.06 and 9 / 43,014 = 2.1e-4 at 0.06-0.3 (mostly deep),
# i.e. ~4.6 and ~1.1 per S1-sized stage, yet WA never regained the low basin. Remaining hypothesis: rediscovered states
# are born at ~1/N and are dropped by selection (weak retention), worst under multinomial selection every step.
# SMCW-T never measured the toy's ACCEPTED crossing rate, so its EPS = 1e-3 result is not yet comparable with the scene.
# This cell: the toy chain with counters (accepted A -> B jumps per A particle-sweep, per beta window), EPS above
# BETA_BAR in EPS3, arms S1 (256 x K20), WF 128 x 20 multinomial (W1), WF 128 x 20 systematic; R3 runs each.
# Pre-stated reading at the scene-matched EPS (the EPS whose toy front-window rate is nearest 8.9e-4 in log; matched
# if within x2, else the bracketing pair is reported and the reading interpolates):
#   WF 128 x 20 multinomial keeps B in >= 0.9 of runs -> at the scene's rate even W1's selection regains the basin in
#     the toy: WA's failure is outside this mechanism (the ladder's per-state rate does not transfer to an SMC
#     population); next is a direct measurement in a scene population (a bounded logged screen, user's go);
#   WF multinomial loses B in >= 0.15 more runs than S1 and WF systematic, and those lose <= 0.05 -> weak retention under
#     multinomial selection explains WA: selection (systematic, S1-style) + Z-combined populations is the lever;
#   every arm loses B in >= 0.15 -> the scene's rate is too low for any of these selection schemes: a crossing move is
#     the lever (tempered transitions on the toy next); otherwise intermediate, reported.

EPS3 = (3e-4, 1e-3, 3e-3)
R3 = 100
SCENE_RATE = {"front 0.01-0.06": 8.9e-4, "0.06-0.3": 2.1e-4}
WIN = {"hot < 0.01": (0.0, 0.01), "front 0.01-0.06": (0.01, 0.06), "0.06-0.3": (0.06, 0.3), "cold >= 0.3": (0.3, 1.01)}
ARMS3 = {"S1 256 x K20 (sys, ESS < N/2)": ARMS["S1 256 x K20 (sys, ESS < N/2)"],
         "WF 128 x 20 multinomial": ARMS["WF 128 x 20 multinomial"],
         "WF 128 x 20 systematic": ARMS["WF 128 x 20 systematic"]}
COUNT = {}                                                          # (eps, window) -> [A sweeps, A->B, B sweeps, B->A]


def window_of(beta):
    return next(w for w, (lo, hi) in WIN.items() if lo <= beta < hi)


def chain3(theta, beta, k, seed, eps):
    """SMCW-T's chain, plus counts of accepted basin jumps per window."""
    r = np.random.default_rng(seed)
    th = np.asarray(theta, np.float32).astype(float)
    x, y = th[:, 0].copy(), th[:, 1:].copy()
    (mu_a, sd_a), (mu_b, sd_b) = gauss_approx(beta)
    h = np.array([0.8 * sd_a, min(0.8 * sd_b, 0.2)])
    ratio = sd_b / sd_a
    lpx = lambda z: -0.5 * (z / TAU) ** 2 + beta * np.maximum(*v_parts(z))
    sd_y = 1 / np.sqrt(1 / TAU_Y ** 2 + beta / S_Y ** 2)
    e = EPS_HOT if beta < BETA_BAR else eps
    cnt = COUNT.setdefault((eps, window_of(beta)), [0, 0, 0, 0])
    out = np.empty((len(x), int(k), th.shape[1]))
    for t in range(int(k)):
        lx = basin(x)
        z = x + h[lx] * r.standard_normal(len(x))
        acc = (basin(z) == lx) & (np.log(r.random(len(x))) < lpx(z) - lpx(x))
        x = np.where(acc, z, x)
        lx = basin(x)
        z = np.where(lx == 0, mu_b + (x - mu_a) * ratio, mu_a + (x - mu_b) / ratio)
        lj = np.where(lx == 0, np.log(ratio), -np.log(ratio))
        acc = (r.random(len(x)) < e) & (basin(z) != lx) & (np.log(r.random(len(x))) < lpx(z) - lpx(x) + lj)
        cnt[0] += int(np.sum(lx == 0))
        cnt[1] += int(np.sum(acc & (lx == 0)))
        cnt[2] += int(np.sum(lx == 1))
        cnt[3] += int(np.sum(acc & (lx == 1)))
        x = np.where(acc, z, x)
        y = 0.8 * y + 0.6 * sd_y * r.standard_normal(y.shape)
        out[:, t, 0], out[:, t, 1:] = x, y
    out = out.astype(np.float32)
    return out, V_of(out.astype(float))


def wf_move3(eps):
    def move(theta, beta, k, seed, deadline):
        th, V = chain3(theta, beta, k, seed, eps)
        return {"theta": th, "V": V, "S": th[..., :1].astype(float)}
    return move


def s1_mutate3(eps):
    def mutate(theta, beta, k, seed, deadline):
        th, V = chain3(theta, beta, k, seed, eps)
        return {"theta": th[:, -1], "V": V[:, -1], "S": th[:, -1, :1].astype(float)}
    return mutate


results3 = {}
n_runs = len(ARMS3) * len(EPS3) * R3
try:
    from tqdm.auto import tqdm
    bar = tqdm(total=n_runs, unit="run", desc="SMCW-T3")
except ImportError:
    bar = None
t0 = time.time()
for e_i, eps in enumerate(EPS3):
    for a, (name, (kind, kw)) in enumerate(ARMS3.items()):
        rows = []
        for rep in range(R3):
            s = 3000000 + 100000 * e_i + 10000 * a + rep
            if kind == "basic":
                st = smc.smc_run(init, s1_mutate3(eps), seed=s, labeler=labeler, verbose=0, progress=False, **kw)
                n_step = kw["n_particles"] * kw["k_sweeps"]
            else:
                st = smc.smc_run_wastefree(init, wf_move3(eps), seed=s, labeler=labeler, verbose=0, progress=False,
                                           **kw)
                n_step = kw["n_seeds"] * (kw["chain_length"] - 1)
            if st["status"] != "done":
                print(f"{name} eps {eps} rep {rep}: status {st['status']}")
                continue
            rows.append(analyse2(kind, st, n_step))
            if bar is not None:
                bar.update(1)
        results3[(eps, name)] = rows
if bar is not None:
    bar.close()
print(f"SMCW-T3: {n_runs} runs in {(time.time() - t0) / 60:.1f} min")

rate = {}
for eps in EPS3:
    print(f"\nEPS = {eps:g} above beta {BETA_BAR} (EPS_HOT {EPS_HOT} below); accepted jumps per particle-sweep, all arms "
          "pooled:")
    for w in WIN:
        c = COUNT.get((eps, w), [0, 0, 0, 0])
        rate[(eps, w)] = c[1] / c[0] if c[0] else np.nan
        print(f"  {w:16s} A -> B {rate[(eps, w)]:.3g} ({c[1]} in {c[0]})"
              + (f" [scene fresh {SCENE_RATE[w]:.2g}]" if w in SCENE_RATE else "")
              + f"; B -> A {c[3] / c[2] if c[2] else np.nan:.3g}")
    for name in ARMS3:
        rows = results3[(eps, name)]
        n = len(rows)
        lost = np.mean([not r["kept"] for r in rows])
        tr = np.mean([r["transient"] > 0 for r in rows])
        dz = np.array([r["dlnZ"] for r in rows if r["kept"]])
        print(f"  {name:32s} lost B at the end {lost:.2f} +- {np.sqrt(lost * (1 - lost) / n):.2f} ({n} runs); runs with "
              f"B-free stages before B's last presence {tr:.2f}"
              + (f"; kept: ln Z err sd {dz.std(ddof=1):.2f}, ln mean(Zhat/Z) {logsumexp(dz) - np.log(len(dz)):+.2f}"
                 if len(dz) > 1 else ""))

lr = {eps: np.log(rate[(eps, "front 0.01-0.06")] / SCENE_RATE["front 0.01-0.06"]) for eps in EPS3
      if rate[(eps, "front 0.01-0.06")] > 0}
if lr:
    e_m = min(lr, key=lambda e: abs(lr[e]))
    matched = abs(lr[e_m]) <= np.log(2)
    print(f"\nscene-matched EPS: {e_m:g} (toy front rate / scene {np.exp(lr[e_m]):.2f}; "
          f"{'matched within x2' if matched else 'NOT within x2: read between the bracketing EPS'})")
    lost = {name: np.mean([not r["kept"] for r in results3[(e_m, name)]]) for name in ARMS3}
    p_mult, p_s1 = lost["WF 128 x 20 multinomial"], lost["S1 256 x K20 (sys, ESS < N/2)"]
    p_sys = lost["WF 128 x 20 systematic"]
    if p_mult <= 0.1:
        verdict = ("W1's selection regains the basin at the scene's rate in the toy: WA's failure lies outside this "
                   "mechanism; next a direct measurement in a scene population (logged screen, user's go)")
    elif min(lost.values()) >= 0.15:
        verdict = "every arm loses B: the scene's rate is too low for these schemes; a crossing move is the lever"
    elif p_mult - max(p_s1, p_sys) >= 0.15 and max(p_s1, p_sys) <= 0.05:
        verdict = "weak retention under multinomial selection explains WA: selection + Z-combined populations is the lever"
    else:
        verdict = "intermediate"
    print(f"reading (pre-stated{'' if matched else ', provisional: not matched within x2'}): {verdict}")
