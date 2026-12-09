# === SMCW-T2 (CPU, ~30-40 min at R = 200): S1 vs systematic waste-free, tighter, on SMCW-T's two-basin toy ===
# Run in the kernel where SMCW-T ran: uses its target, moves and helpers (s1_mutate, wf_move, init, labeler, exact,
# LNZ1, b_mass, analyse, ARMS, EPS_LIST). Numpy only.
# SMCW-T (2026-10-29, R = 50): multinomial selection every step reproduced the extinction (WF 128 x 20 multinomial lost B
# in 27/50 at EPS = 0, all at selection; S1 1/50); WF 128 x 20 systematic lost 4/50 (0.08, bar 0.07) at half S1's work
# with the smallest ln Z scatter. ln Zhat errors match an unbiased Zhat (mean + var/2 ~ 0) except WF 128 x 20 systematic
# at EPS = 1e-3: ln mean(Zhat/Z) -0.16 [-0.30, -0.04] (1 of 5 intervals; mean + var/2 -0.12, ~1 SE).
# This cell: S1, WF 128 x 20 systematic (half S1's work), WF 256 x 20 systematic (S1's work, new); R = 200 per arm and
# EPS (binomial SE ~0.02), fresh seeds. Extra per-run logs: B-free stages before B's last presence ("transient", EPS =
# 1e-3), selection steps that drop B (B weighted > 0, no B seed; WF only), ln(m_B hat / m_B) at the first stage with
# beta >= 0.05 (after the front; exact m_B ~0.09).
#
# Pre-stated reading:
#   candidate for the scene screen: a WF systematic arm whose EPS = 0 loss rate is <= S1's + 0.05 at <= S1's work; if
#     both pass, 128 x 20 unless its rate exceeds 256 x 20's by > 2 combined SE;
#   implementation: at EPS = 1e-3 every arm has |ln mean(Zhat/Z)| <= 0.1 or a 90% bootstrap interval containing 0;
#     else debug the systematic M-of-N seed path before any scene run;
#   no WF systematic arm passes -> S1 stays the scene arm; waste-free closes on this toy (scope: seed selection at
#     <= 256 seeds without crossings above the front);
#   secondary: at EPS = 1e-3, whether runs with transient B-free stages carry the low ln Z (mean error with vs without).

ARMS2 = {"S1 256 x K20 (sys, ESS < N/2)": ARMS["S1 256 x K20 (sys, ESS < N/2)"],
         "WF 128 x 20 systematic": ARMS["WF 128 x 20 systematic"],
         "WF 256 x 20 systematic": ("wf", {"n_seeds": 256, "chain_length": 20, "seed_scheme": "systematic"})}
R2 = 200
BETA_FRONT = 0.05


def analyse2(kind, st, n_per_step):
    out = analyse(kind, st, n_per_step)
    recs = st["records"]
    post = np.array([b_mass(r["labels"]) for r in recs])
    present = np.nonzero(post > 0)[0]
    out["transient"] = int((post[: present[-1]] == 0).sum()) if len(present) else 0
    out["sel_drop"] = (sum(1 for r in recs if b_mass(r["labels_weighted"]) > 0 and not (r["seed_labels"] or {}).get(1, 0))
                       if kind == "wf" else 0)
    j = next((i for i, r in enumerate(recs) if r["beta_new"] >= BETA_FRONT), None)
    out["front"] = (np.nan if j is None else
                    np.log(post[j] / exact(recs[j]["beta_new"])[1]) if post[j] > 0 else -np.inf)
    return out


results2 = {}
n_runs = len(ARMS2) * len(EPS_LIST) * R2
try:
    from tqdm.auto import tqdm
    bar = tqdm(total=n_runs, unit="run", desc="SMCW-T2")
except ImportError:
    bar = None
t0 = time.time()
for eps in EPS_LIST:
    for a, (name, (kind, kw)) in enumerate(ARMS2.items()):
        rows = []
        for rep in range(R2):
            s = 2000000 + 10000 * a + rep + (0 if eps == 0 else 500000)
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
            rows.append(analyse2(kind, st, n_step))
            if bar is not None:
                bar.update(1)
        results2[(eps, name)] = rows
if bar is not None:
    bar.close()
print(f"SMCW-T2: {n_runs} runs in {(time.time() - t0) / 60:.1f} min")

rng_b = np.random.default_rng(0)
for eps in EPS_LIST:
    print(f"\nEPS = {eps:g}")
    p_s1 = np.mean([not r["kept"] for r in results2[(eps, next(iter(ARMS2)))]])
    for name in ARMS2:
        rows = results2[(eps, name)]
        n = len(rows)
        lost = np.array([not r["kept"] for r in rows])
        p = lost.mean()
        se_d = np.sqrt(p * (1 - p) / n + p_s1 * (1 - p_s1) / n)
        modes = {}
        for r in rows:
            if r["mode"]:
                modes[r["mode"]] = modes.get(r["mode"], 0) + 1
        print(f"  {name:32s} lost B {lost.sum():3d}/{n} ({p:.3f} +- {np.sqrt(p * (1 - p) / n):.3f}; "
              f"vs S1 {p - p_s1:+.3f} +- {se_d:.3f})" + (", " + ", ".join(f"{k} {v}" for k, v in sorted(modes.items()))
                                                         if modes else "")
              + f"; work {np.mean([r['work'] for r in rows]):.3g}")
        kept = [r for r in rows if r["kept"]]
        if len(kept) < 2:
            continue
        dz = np.array([r["dlnZ"] for r in kept])
        boot = [logsumexp(b) - np.log(len(dz)) for b in rng_b.choice(dz, (2000, len(dz)))]
        fr = np.array([r["front"] for r in kept])
        n_absent = int(np.isneginf(fr).sum())                        # B absent there, found again later
        fr = fr[np.isfinite(fr)]
        tr = np.array([r["transient"] > 0 for r in kept])
        print(f"      kept {len(dz)}: ln Z err sd {dz.std(ddof=1):.2f}, mean + var/2 {dz.mean() + dz.var(ddof=1) / 2:+.2f}"
              f" (SE {dz.std(ddof=1) / np.sqrt(len(dz)):.2f}), ln mean(Zhat/Z) {logsumexp(dz) - np.log(len(dz)):+.2f}"
              f" [{np.percentile(boot, 5):+.2f}, {np.percentile(boot, 95):+.2f}]")
        print(f"      ln(m_B hat / m_B) at beta >= {BETA_FRONT}: median {np.median(fr):+.2f}, 10% {np.percentile(fr, 10):+.2f}"
              f" (absent {n_absent})"
              f"; selection drops per run {np.mean([r['sel_drop'] for r in kept]):.2f}; runs with transient B-free "
              f"stages {tr.sum()}" + (f" (ln Z err mean {dz[tr].mean():+.2f} vs {dz[~tr].mean():+.2f} without)"
                                      if 0 < tr.sum() < len(tr) else ""))
