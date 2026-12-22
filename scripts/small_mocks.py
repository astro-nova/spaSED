"""Does sampling the SFH times in log fix the sampler on the small mocks? (todo/new_plan.md, test ladder rungs 1 and 2)

Run on the GPU server from the repository root, one scene at a time (each call continues where the last one stopped):

    python scripts/small_mocks.py one              # the mock galaxy's 3 x 3 scene summed to one zone, 5 parameters
    python scripts/small_mocks.py 3x3              # 3 x 3 pixels at 0.6", 29 parameters
    python scripts/small_mocks.py 3x3 --report     # only print the report of what is finished

What it does: makes the scene and stages 1-3; a reference posterior from six separate populations of a gradient-free
sampler (differential evolution, in physical units: it shares only the model with NRPT); then full NRPT
fits (warmup, ladder, production) for two arms, "linear" (today's sampler) and "log" (tage and tau sampled in log, priors
unchanged), four runs each from dispersed starts with different seeds. Everything else is identical between the arms: the
settings are those of the 18 x 18 mock's four-run test. The truth is never used. Output: tests/mock_galaxy/small_mocks/.

Pass rule, fixed before the runs. For every run and every summary, the fraction of NRPT draws below the reference's 16, 50
and 84% points must be 0.16, 0.50 and 0.84:
  DISAGREES   a fraction is off by more than its Monte Carlo error allows (3 sigma for the whole table: the user's
              level of 2026-12-17, divided by the number of comparisons)
  UNRESOLVED  the run is too short to tell: the correlation time has not settled, or 3 sigma exceeds +-0.1 in
              probability (the user's tolerance of 2026-11-23)
  ok          otherwise
An arm PASSES when every entry is ok, FAILS when any disagrees, and is UNRESOLVED otherwise: continue it with a larger
--sweeps (production is extended, not restarted). On simulated chains that are right by construction the rule gave a false
FAILS in at most 2% of arms, and it caught a single run that was off by 0.3 sigma in about 9 of 10 (2026-12-22).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
if "xla_gpu_deterministic_ops" not in os.environ.get("XLA_FLAGS", ""):      # identical reruns (user, 2026-12-20)
    os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " --xla_gpu_deterministic_ops=true").strip()

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MOCK = ROOT / "tests" / "mock_galaxy"
sys.path[:0] = [str(MOCK), str(ROOT / "scripts" / "stiffness")]
ARMS = {"linear": "physical", "log": "declared"}
SEEDS = (1, 2, 3, 4)
N_POP, POP_SIZE = 6, 256                      # reference populations and their size
QUANTILES = (0.16, 0.5, 0.84)
SIGMA, TOLERANCE = 3.0, 0.1


# ---------------------------------------------------------------------------
# the pass rule (numpy only)
# ---------------------------------------------------------------------------

def has_settled(profile, n_chains):
    """The correlation time of ``n_chains`` runs together no longer grows with the batch length: the longest batches
    give no more than a quarter-length ones, beyond 3 sigma of a batch-means estimate (relative error
    sqrt(2 / (number of batches - 1)))."""
    tau, m = profile["tau"], profile["batches"]
    if len(tau) < 3 or not np.all(np.isfinite(tau[-3:])):
        return False
    return bool(tau[-1] <= tau[-3] * (1 + SIGMA * np.sqrt(2.0 / (n_chains * (m[-1] - 1)))))


def reference_table(ref_runs):
    """``{summary: (values at the 16 / 50 / 84% points, their error in probability)}`` from separate reference runs
    ``{summary: (values, weights)}``: the error is the scatter between the runs."""
    out = {}
    for nm in ref_runs[0]:
        x = np.concatenate([r[nm][0] for r in ref_runs])
        w = np.concatenate([r[nm][1] / np.sum(r[nm][1]) for r in ref_runs])
        o = np.argsort(x)
        cuts = np.interp(QUANTILES, np.cumsum(w[o]) / w.sum(), x[o])
        per = np.array([[np.sum(r[nm][1] * (r[nm][0] <= c)) / np.sum(r[nm][1]) for c in cuts] for r in ref_runs])
        out[nm] = (cuts, per.std(axis=0, ddof=1) / np.sqrt(len(per)))
    return out


def judge(ref_runs, chains, tau_profile):
    """``ref_runs``: list of ``{summary: (values, weights)}``; ``chains``: ``{run: {summary: values in chain order}}``.
    Returns ``(rows, z_limit, reference_ok)`` with one row per run and summary."""
    from scipy.special import ndtr, ndtri
    table = reference_table(ref_runs)
    z_lim = float(-ndtri(ndtr(-SIGMA) / (len(QUANTILES) * len(table) * max(len(chains), 1))))
    q = np.array(QUANTILES)
    rows = []
    for nm, (cuts, ref_err) in table.items():
        # one run's correlation-time profile is too noisy to say whether it has settled (perfect chains failed a quarter
        # of the time), so that is judged on the arm's runs together; each run's error uses the longer of the two times
        n_min = min((len(ch[nm]) for ch in chains.values()), default=0)
        arm = [tau_profile(np.stack([np.asarray(ch[nm], float)[-n_min:] <= c for ch in chains.values()]).astype(float),
                           min_batches=16) for c in cuts] if chains else []
        for run, ch in chains.items():
            v = np.asarray(ch[nm], float)
            frac, err, settled = [], [], True
            for c, qq, pa in zip(cuts, QUANTILES, arm):
                ind = (v <= c).astype(float)
                if ind.min() == ind.max():                      # never crossed: maximally wrong, error unknown
                    frac.append(ind[0]), err.append(np.nan)
                    settled = False
                    continue
                tau = max(pa["tau_max"], tau_profile(ind, min_batches=16)["tau_max"], 0.5)
                frac.append(ind.mean()), err.append(np.sqrt(qq * (1 - qq) * 2 * tau / len(v)))
                settled &= has_settled(pa, len(chains))
            frac, err = np.array(frac), np.array(err)
            total = np.hypot(err, ref_err)
            with np.errstate(invalid="ignore"):
                z = np.abs(frac - q) / total
            precise = bool(np.all(SIGMA * total <= TOLERANCE))
            wrong = bool(settled and np.any(z > z_lim))
            rows.append({"run": run, "summary": nm, "fraction": frac, "error": total, "z": z,
                         "ess": float(np.nanmin(q * (1 - q) / err ** 2)) if np.isfinite(err).any() else 0.0,
                         "verdict": "DISAGREES" if wrong else "ok" if settled and precise else "UNRESOLVED"})
    # usable: the reference takes at most half of the error budget (in variance) of the +-0.1 rule
    return rows, z_lim, bool(max(e.max() for _, e in table.values()) * SIGMA <= TOLERANCE / np.sqrt(2))


def arm_verdict(rows, complete):
    if not complete:
        return "INCOMPLETE"
    v = [r["verdict"] for r in rows]
    return "FAILS" if "DISAGREES" in v else "PASSES" if v and all(x == "ok" for x in v) else "UNRESOLVED"


# ---------------------------------------------------------------------------
# scenes
# ---------------------------------------------------------------------------

def scene(name, out):
    """(model, observations, starts, summary function); stages 1-3 are made on the first call."""
    import subprocess
    import fit_setup as fs
    from spased import priors
    from spased.fitting import (FitConfig, ScienceConfig, InferenceConfig, ExecutionConfig, prepare_model, fit_integrated,
                                initialize_model, load_result)
    data, wd = out / "data_3x3", out / "stages_3x3"
    if not (data / "summary.json").exists():
        subprocess.run([sys.executable, str(MOCK / "generate_mock.py"), "--grid-n", "3", "--pixel-scale", "0.6",
                        "--bin-observations", "--outdir", str(data)], check=True)
    if not (wd / "03_initialization.h5").exists():
        obs = fs.gm.load_observations(obs_dir=data / "observations", error_floor=fs.ERROR_FLOOR)
        obs.zred = fs.gm.ZRED
        cfg = FitConfig(science=ScienceConfig(integrated_error_floor=fs.ERROR_FLOOR,       # as nbs/02 Fitting.ipynb
                                              integrated_prior_mapping={"logmass": priors.TopHat(mini=8, maxi=13)},
                                              report_quantities=["log_mass_formed", "mw_age", "tau", "logzsol", "dust2"],
                                              report_fields=["logmass", "tage", "dust2"]),
                        inference=InferenceConfig.from_dict({"initialization": {"n_seeds": 2}}, seed=0,
                                                            source="small_mocks.py: two dispersed starts"),
                        execution=ExecutionConfig(workdir=str(wd), max_call_minutes=120, max_total_hours=6))
        prepared = prepare_model(obs, model=fs.build_fit_model(grid_n=3, pixel_scale=0.6), emulator="build", config=cfg)
        integrated = fit_integrated(prepared)
        initialize_model(prepared, integrated, method="dynesty_dispersed", config=cfg)
    if name == "one":
        res = load_result(str(wd), 2)
        model, obs = res.model1, res.observations1
        lo, hi = (np.asarray(b, float) for b in model.layout.bounds())
        starts = np.random.default_rng(100).uniform(lo + 1e-3 * (hi - lo), hi - 1e-3 * (hi - lo), (len(SEEDS), len(lo)))
        model.set_parameters(np.asarray(res.nested["samples"][int(np.argmax(res.nested["logl"]))], float))
    else:
        res = load_result(str(wd), 1)
        model, obs = res.model, res.observations
        init = load_result(str(wd), 3)
        two = np.asarray(init.starts, float)
        starts = two[np.arange(len(SEEDS)) % len(two)]
        model.set_parameters(np.asarray(init.best_start, float))
    idx = {k: np.arange(model.ndim)[model.theta_index[k]].reshape(-1) for k in model.theta_index}

    def summaries(X):
        X = np.atleast_2d(np.asarray(X, float))
        s = {k: X[:, i[0]] for k, i in idx.items() if len(i) == 1}
        for k, i in idx.items():
            if len(i) == 9:
                s[f"{k} mean"] = X[:, i].mean(1)
                s[f"{k} centre"] = X[:, i[4]]
                s[f"{k} centre - rest"] = X[:, i[4]] - np.delete(X[:, i], 4, axis=1).mean(1)
        return s
    return model, obs, starts, summaries


def reference(model, obs, starts, summ, path, t_end):
    """Separate differential-evolution populations (ter Braak 2006) on prior x likelihood, in physical units. The length
    doubles, the first half always discarded, until the populations agree within :func:`reference_usable` and the kept
    half shows no drift between its own halves at the same level. Saved at every doubling; continues from there."""
    z = np.load(path) if path.exists() else None
    if z is not None and bool(z["done"]):
        return z
    import jax
    import jax.numpy as jnp
    lp, _, _ = model.build_log_posterior_fn(obs, model.components, spatial_priors=model.spatial_priors, u_ref="init")
    logp = jax.vmap(lambda th: lp.physical.log_likelihood(th) + lp.physical.log_prior(th))
    lo, hi = (jnp.asarray(b, jnp.float32) for b in model.layout.bounds())
    d, h = len(lo), POP_SIZE // 2

    def propose(X, k, g0):
        """Moves of one half of a population along differences of the other half."""
        ks = jax.random.split(k, 8)
        me, other = jnp.arange(h) + g0 * h, (1 - g0) * h
        i = jax.random.randint(ks[0], (h,), 0, h)
        j = (i + jax.random.randint(ks[1], (h,), 1, h)) % h
        scale = jax.random.choice(ks[2], jnp.array([1.0, 0.5, 0.25])) * 2.38 / jnp.sqrt(2.0 * d)
        scale = jnp.where(jax.random.uniform(ks[3]) < 0.1, 1.0, scale)
        some = jax.random.uniform(ks[4], (h, d)) < jax.random.choice(ks[5], jnp.array([0.1, 0.4, 1.0]))
        P = X[me] + some * (scale * (X[other + i] - X[other + j]) + 1e-4 * (hi - lo) * jax.random.normal(ks[6], (h, d)))
        return me, P, jnp.log(jax.random.uniform(ks[7], (h,)))

    def step(c, k):
        X, l = c
        for g0 in (0, 1):
            k, k1 = jax.random.split(k)
            me, P, lu = jax.vmap(lambda x, kk: propose(x, kk, g0))(X, jax.random.split(k1, N_POP))
            me = me[0]
            inside = jnp.all((P > lo) & (P < hi), axis=-1)
            lq = jnp.where(inside, logp(jnp.clip(P, lo, hi).reshape(-1, d)).reshape(N_POP, h), -jnp.inf)
            take = lu < lq - l[:, me]
            X = X.at[:, me].set(jnp.where(take[..., None], P, X[:, me]))
            l = l.at[:, me].set(jnp.where(take, lq, l[:, me]))
        return (X, l), None

    block = jax.jit(lambda X, l, k: jax.lax.scan(step, (X, l), jax.random.split(k, 100))[0])
    if z is not None:
        X, n = jnp.asarray(z["last"]), int(z["steps"])
    else:
        rng, wid, n = np.random.default_rng(0), np.asarray(hi - lo), 0
        X = jnp.asarray(np.stack([np.clip(starts[i % len(starts)] + 0.03 * wid * rng.standard_normal((POP_SIZE, d)),
                                          np.asarray(lo) + 1e-3 * wid, np.asarray(hi) - 1e-3 * wid)
                                  for i in range(N_POP)]), jnp.float32)
    l = logp(X.reshape(-1, d)).reshape(N_POP, POP_SIZE)
    limit, t0 = TOLERANCE / np.sqrt(2) / SIGMA, time.time()
    while True:
        goal, kept = max(2 * n, 3200), []
        thin = max(goal // 2 // 100 // 16, 1)                        # about 16 stored generations per doubling
        while n < goal:
            X, l = block(X, l, jax.random.fold_in(jax.random.PRNGKey(0), n))
            n += 100
            if n > goal // 2 and (n // 100) % thin == 0:
                kept.append(np.asarray(X))
        A = np.stack(kept)                                           # (generations, populations, members, d)
        table = reference_table(population_runs(A, summ))
        m = len(A) // 2
        first, second = summ(A[:m].reshape(-1, d)), summ(A[-m:].reshape(-1, d))
        drift = max(float(np.max(np.abs((first[k][:, None] <= c).mean(0) - (second[k][:, None] <= c).mean(0))))
                    for k, (c, _) in table.items())
        err = max(float(e.max()) for _, e in table.values())
        done = bool(err <= limit and drift <= 2 * limit)             # a difference of halves has twice the whole's error
        print(f"[reference] {n} steps, {(time.time() - t0) / 60:.1f} min: error {err:.3f} (needs {limit:.3f}), drift {drift:.3f} "
              f"(needs {2 * limit:.3f}) in probability: {'done' if done else 'continue'}", flush=True)
        np.savez(path, kept=A, last=np.asarray(X), steps=n, done=done, error=err)
        if done:
            return np.load(path)
        if time.time() > t_end:
            raise SystemExit("time cap reached before the reference settled: run the same command again to continue")


def population_runs(A, summ):
    return [{k: (v, np.ones(len(v))) for k, v in summ(A[:, i].reshape(-1, A.shape[-1])).items()} for i in range(A.shape[1])]


def run_settings(nr, arm, seed, sweeps, quick=False):
    """The 18 x 18 four-run test's settings (tests/mock_galaxy/repeat_runs.py) without its readiness diagnostic."""
    return nr.NRPTSettings(n_rounds=6 if quick else 10, n_chains_initial=10, max_collisions=100, kind="m1", patch=2,
                           batch_size=16, resident=True, rungs_per_band=3, record_warmup=False, keep_every=1,
                           n_production=int(sweeps), seed=int(seed), coordinates=ARMS[arm])


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("scene", choices=["one", "3x3"])
    p.add_argument("--report", action="store_true", help="only report the finished runs")
    p.add_argument("--sweeps", type=int, default=4096, help="production sweeps per run; larger extends finished runs")
    p.add_argument("--cap-hours", type=float, default=3.0, help="stop starting work after this long; run again to go on")
    p.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    p.add_argument("--out", type=Path, default=MOCK / "small_mocks")
    p.add_argument("--quick", action="store_true", help="a short check that the script runs; its verdicts mean nothing")
    a = p.parse_args()
    if a.quick:
        a.sweeps = min(a.sweeps, 200)
        a.out = a.out / "quick"
    a.out.mkdir(parents=True, exist_ok=True)
    t_end = time.time() + 3600 * a.cap_hours
    from spased.dev import nrpt_physical as nr
    from spased.dev import smc_mutation as smc
    model, obs, starts, summ = scene(a.scene, a.out)
    ref_path = a.out / f"reference_{a.scene}.npz"
    if a.report and not (ref_path.exists() and bool(np.load(ref_path)["done"])):
        raise SystemExit("no finished reference yet")
    ref = reference(model, obs, starts, summ, ref_path, t_end)
    path = lambda arm, seed: a.out / f"nrpt_{a.scene}_{arm}_seed{seed}.pkl"
    if not a.report:
        target = smc.scene_target(obs, model, model.components, model.spatial_priors, preconditioners="identity",
                                  slices=False, verbose=0)
        for seed, x0 in zip(SEEDS, starts):                         # both arms at each seed, so a partial campaign compares
            for arm in a.arms:
                left = t_end - time.time()
                if left < 60:
                    print("[runs] time cap reached: run the same command again to continue")
                    break
                print(f"[runs] {a.scene} {arm} seed {seed}", flush=True)
                st = nr.run_nrpt(target, run_settings(nr, arm, seed, a.sweeps, a.quick), init_theta=x0.astype(np.float32),
                                 checkpoint_path=str(path(arm, seed)), time_budget=left, verbose=0)
                print(f"[runs]   {st['status']}, {st['seconds'] / 60:.1f} min, {len(st['betas'])} temperatures", flush=True)
    report(nr, a, ref, summ, path)


def report(nr, a, ref, summ, path):
    ref_runs = population_runs(ref["kept"], summ)
    print(f"\n===== {a.scene}: report =====" + ("  (--quick: verdicts mean nothing)" if a.quick else ""))
    print(f"reference: {int(ref['steps'])} steps of {N_POP} populations, error {float(ref['error']):.3f} in probability")
    for nm, (c, _) in reference_table(ref_runs).items():
        print(f"  {nm:24s} 16 / 50 / 84%: " + " / ".join(f"{v:.3f}" for v in c))
    verdicts, health = {}, {}
    for arm in ARMS:
        chains = {}
        print(f"\n--- {arm} ---")
        for seed in SEEDS:
            if not path(arm, seed).exists():
                continue
            st = nr.load_checkpoint(str(path(arm, seed)))
            P = st.get("prod")
            if st["status"] != "done" or not P or not len(P["V"]):
                print(f"seed {seed}: {st['status']} in {st['phase']} (not judged)")
                continue
            chains[seed] = summ(np.stack(P["cold"]))
            cap, div, acc = (np.stack(P[k]).astype(float) for k in ("cap", "ediv", "acc"))
            trips, _ = nr.round_trips(np.stack(P["rep"]), len(st["betas"]))
            health.setdefault(arm, []).append(float(np.mean(cap[:, -1] + div[:, -1] > 0)))
            print(f"seed {seed}: {len(P['V'])} sweeps, {st['seconds'] / 60:.0f} min, {len(st['betas'])} temperatures, {trips} round "
                  f"trips; coldest: acceptance {acc[:, -1].mean():.2f}, sweeps with a divergence {div[:, -1].mean():.1%}, "
                  f"at the reflection cap {cap[:, -1].mean():.1%}")
            chains[seed]["_minutes"] = st["seconds"] / 60
        minutes = {k: c.pop("_minutes") for k, c in chains.items()}
        rows, z_lim, ref_ok = judge(ref_runs, chains, nr.tau_profile) if chains else ([], np.nan, True)
        if rows:
            print(f"{'summary':24s} " + " ".join(f"{'seed ' + str(k):>22s}" for k in chains) + "    (fraction below the reference "
                  "median, 0.50 is right; worst z)")
            for nm in ref_runs[0]:
                cells = [r for r in rows if r["summary"] == nm]
                print(f"{nm:24s} " + " ".join(f"{r['fraction'][1]:5.2f} {np.nanmax(np.r_[r['z'], 0]):5.1f} {r['verdict']:>10s}"
                                              for r in cells))
            for k in chains:
                w = min((r for r in rows if r["run"] == k), key=lambda r: r["ess"])
                print(f"seed {k}: slowest {w['summary']}, {w['ess']:.0f} effective draws, {60 * w['ess'] / minutes[k]:.0f} per hour "
                      "of total time")
        verdicts[arm] = arm_verdict(rows, len(chains) == len(SEEDS))
        print(f"{arm}: {verdicts[arm]} ({len(chains)} of {len(SEEDS)} runs; z limit {z_lim:.1f})")
        if rows and not ref_ok:
            verdicts[arm] = "UNRESOLVED" if verdicts[arm] != "INCOMPLETE" else verdicts[arm]
            print("WARNING: the reference is not precise enough to judge anything against it")
    lin, log = verdicts["linear"], verdicts["log"]
    print("\nREADING: " + (
        "none, this was only a check that the script runs." if a.quick else
        "not all runs are finished. Run the same command again to continue." if "INCOMPLETE" in (lin, log) else
        "log samples this scene correctly and today's sampler does not. Go up one rung." if log == "PASSES" and lin == "FAILS" else
        "both arms are correct here, so this scene does not show the failure. Go up one rung." if (log, lin) == ("PASSES", "PASSES")
        else "log samples this scene correctly; today's sampler could not be judged at this length. Go up one rung."
        if log == "PASSES" else
        "log gives a wrong answer on a small scene. Stop here and debug; do not go up." if log == "FAILS" else
        "not enough samples to judge log. Rerun with a larger --sweeps (four times the present one)."))
    (a.out / f"report_{a.scene}.json").write_text(json.dumps({"verdicts": verdicts, "failures_at_coldest": health,
                                                               "sweeps": a.sweeps, "driver": nr.VERSION}, indent=1))


if __name__ == "__main__":
    main()
