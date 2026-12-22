"""Does sampling the SFH times in log fix the sampler on the small mocks? (todo/new_plan.md, test ladder rungs 1 and 2)

Run on the GPU server from the repository root, one scene at a time (each call continues where the last one stopped):

    python scripts/small_mocks.py one              # the mock galaxy's 3 x 3 scene summed to one zone, 5 parameters
    python scripts/small_mocks.py 3x3              # 3 x 3 pixels at 0.6", 29 parameters
    python scripts/small_mocks.py 3x3 --report     # only print the report of what is finished
    python scripts/small_mocks.py 3x3 --reference-steps 102400     # judge the finished runs against a longer reference

On a CPU with cores to spare, the seeds can run side by side once the reference is finished:

    for s in 1 2 3 4; do python scripts/small_mocks.py 3x3 --seeds $s & done; wait
    python scripts/small_mocks.py 3x3 --report

What it does: makes the scene and stages 1-3; a reference posterior from six separate populations of a gradient-free
sampler (differential evolution, in physical units: it shares only the model with NRPT) that start on different
sides of the metallicity valley's narrow neck and must agree on how much lies beyond it; then full NRPT
fits (warmup, ladder, production) for two arms, "linear" (today's sampler) and "log" (tage and tau sampled in log, priors
unchanged), four runs each from dispersed starts with different seeds. Everything else is identical between the arms: the
settings are those of the 18 x 18 mock's four-run test. The truth is never used. Output: tests/mock_galaxy/small_mocks/.

Pass rule, fixed before the runs. For every run and every summary, the fraction of NRPT draws below the reference's 16, 50
and 84% points must be 0.16, 0.50 and 0.84, and the share at low metallicity (logzsol below -0.7) the reference's:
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
# arm: (coordinates, shortest warmup round). "log-ladder" is "log" with early rounds long enough to resize the ladder on
# (user, 2026-12-22); the first two keep the 2, 4, 8 ... sweep rounds they were first run with
ARMS = {"linear": ("physical", 2), "log": ("declared", 2), "log-ladder": ("declared", 32)}
SEEDS = (1, 2, 3, 4)
N_POP, POP_SIZE = 6, 256                      # reference populations and their size
QUANTILES = (0.16, 0.5, 0.84)
NECK = -0.7                                   # logzsol of the thinly populated neck in this mock's age-dust-metallicity valley
BEYOND = "share beyond the neck"              # the summary 1 (logzsol < NECK) or 0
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
    """``{summary: (cuts, the posterior fraction below each, its error)}`` from separate reference runs ``{summary:
    (values, weights)}``: the values at the 16 / 50 / 84% points, or for the share beyond the neck that share itself. The
    error is the scatter between the runs. A share outside 1-99% is left out (nothing to find there)."""
    out = {}
    for nm in ref_runs[0]:
        x = np.concatenate([r[nm][0] for r in ref_runs])
        w = np.concatenate([r[nm][1] / np.sum(r[nm][1]) for r in ref_runs])
        if nm == BEYOND:
            cuts, q = np.array([0.5]), np.array([np.sum(w * (x <= 0.5)) / w.sum()])
            if not 0.01 <= q[0] <= 0.99:
                continue
        else:
            o = np.argsort(x)
            cuts, q = np.interp(QUANTILES, np.cumsum(w[o]) / w.sum(), x[o]), np.array(QUANTILES)
        per = np.array([[np.sum(r[nm][1] * (r[nm][0] <= c)) / np.sum(r[nm][1]) for c in cuts] for r in ref_runs])
        out[nm] = (cuts, q, per.std(axis=0, ddof=1) / np.sqrt(len(per)))
    return out


def judge(ref_runs, chains, tau_profile):
    """``ref_runs``: list of ``{summary: (values, weights)}``; ``chains``: ``{run: {summary: values in chain order}}``.
    Returns ``(rows, z_limit, reference_ok)`` with one row per run and summary."""
    from scipy.special import ndtr, ndtri
    table = reference_table(ref_runs)
    z_lim = float(-ndtri(ndtr(-SIGMA) / (len(QUANTILES) * len(table) * max(len(chains), 1))))
    rows = []
    for nm, (cuts, q, ref_err) in table.items():
        # one run's correlation-time profile is too noisy to say whether it has settled (perfect chains failed a quarter
        # of the time), so that is judged on the arm's runs together; each run's error uses the longer of the two times
        n_min = min((len(ch[nm]) for ch in chains.values()), default=0)
        arm = [tau_profile(np.stack([np.asarray(ch[nm], float)[-n_min:] <= c for ch in chains.values()]).astype(float),
                           min_batches=16) for c in cuts] if chains else []
        for run, ch in chains.items():
            v = np.asarray(ch[nm], float)
            frac, err, settled = [], [], True
            for c, qq, pa in zip(cuts, q, arm):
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
            rows.append({"run": run, "summary": nm, "fraction": frac, "right": q, "error": total, "ref_error": ref_err, "z": z,
                         "ess": float(np.nanmin(q * (1 - q) / err ** 2)) if np.isfinite(err).any() else 0.0,
                         "verdict": "DISAGREES" if wrong else "ok" if settled and precise else "UNRESOLVED"})
    # usable: the reference takes at most half of the error budget (in variance) of the +-0.1 rule
    return rows, z_lim, bool(max(e.max() for *_, e in table.values()) * SIGMA <= TOLERANCE / np.sqrt(2))


def together(rows):
    """The arm's runs taken as one, per summary: ``{summary: (mean fraction - right, its error, the reference's share of
    that error, z)}``, one value per cut. A lean shared by all runs shows here and not in ``judge``, which takes them one
    by one. The runs' own errors average down; the reference's does not, because every run is compared with the same one.
    Read beside the verdict, never part of it."""
    out = {}
    for nm in dict.fromkeys(r["summary"] for r in rows):
        rs = [r for r in rows if r["summary"] == nm]
        ref = rs[0]["ref_error"]
        own = np.stack([np.sqrt(np.maximum(r["error"] ** 2 - ref ** 2, 0)) for r in rs])
        err = np.hypot(np.sqrt((own ** 2).sum(0)) / len(rs), ref)
        off = np.mean([r["fraction"] for r in rs], axis=0) - rs[0]["right"]
        with np.errstate(invalid="ignore", divide="ignore"):
            out[nm] = (off, err, ref, np.abs(off) / err)
    return out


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
        initialize_model(prepared, integrated, method="dynesty_dispersed", refine="amplitudes", config=cfg)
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
        s[BEYOND] = (X[:, idx["logzsol"][0]] < NECK).astype(float)
        for k, i in idx.items():
            if len(i) == 9:
                s[f"{k} mean"] = X[:, i].mean(1)
                s[f"{k} centre"] = X[:, i[4]]
                s[f"{k} centre - rest"] = X[:, i[4]] - np.delete(X[:, i], 4, axis=1).mean(1)
        return s
    return model, obs, starts, summaries


def reference(model, obs, starts, summ, path, t_end, min_steps=0):
    """Separate differential-evolution populations (ter Braak 2006) on prior x likelihood, in physical units.

    Populations 1-2 start below the neck in metallicity, 3-4 above it, 5-6 along the whole valley. They sample the
    posterior times exp(bias(logzsol)), which evens out the marginal of logzsol so that the neck is crossed often; the
    weights exp(-bias) undo it exactly. The bias is re-estimated at every doubling and fixed in between. It lifts parts
    of the marginal by at most e^FLAT: what lies lower still cannot matter at the +-0.1 of the pass rule.

    The length doubles, the first half always discarded, until every summary, the share beyond the neck included, agrees
    between the populations and does not drift within the kept half, at two successive lengths. Saved at every doubling; continues from there.
    ``min_steps``: keep doubling a finished reference up to this length, and stop there even if it no longer agrees."""
    z = np.load(path) if path.exists() else None
    if z is not None and "weights" not in z.files:                    # made before the valley was covered (2026-12-22)
        print("[reference] the saved reference is from an earlier version: making a new one (sampler runs are kept)")
        z = None
    if z is not None and bool(z["done"]) and int(z["steps"]) >= min_steps:
        return z
    import jax
    import jax.numpy as jnp
    from spased.utils.progress import tqdm
    lp, _, _ = model.build_log_posterior_fn(obs, model.components, spatial_priors=model.spatial_priors, u_ref="init")
    one = lambda th: lp.physical.log_likelihood(th) + lp.physical.log_prior(th)
    logp = jax.vmap(one)
    lo, hi = (jnp.asarray(b, jnp.float32) for b in model.layout.bounds())
    d, h = len(lo), POP_SIZE // 2
    iz = int(np.arange(d)[model.theta_index["logzsol"]].reshape(-1)[0])
    FLAT, edges = 6.0, np.linspace(float(lo[iz]), float(hi[iz]), 45)
    mid = jnp.asarray(0.5 * (edges[1:] + edges[:-1]), jnp.float32)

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

    def step(c, k, bias):
        X, l = c                                                     # l includes the bias
        for g0 in (0, 1):
            k, k1 = jax.random.split(k)
            me, P, lu = jax.vmap(lambda x, kk: propose(x, kk, g0))(X, jax.random.split(k1, N_POP))
            me = me[0]
            inside = jnp.all((P > lo) & (P < hi), axis=-1)
            lq = logp(jnp.clip(P, lo, hi).reshape(-1, d)).reshape(N_POP, h) + jnp.interp(P[..., iz], mid, bias)
            lq = jnp.where(inside, lq, -jnp.inf)
            take = lu < lq - l[:, me]
            X = X.at[:, me].set(jnp.where(take[..., None], P, X[:, me]))
            l = l.at[:, me].set(jnp.where(take, lq, l[:, me]))
        return (X, l), None

    block = jax.jit(lambda X, l, k, bias: jax.lax.scan(lambda c, kk: step(c, kk, bias), (X, l), jax.random.split(k, 100))[0])
    if z is not None:
        X, n, bias, good_before = jnp.asarray(z["last"]), int(z["steps"]), z["next_bias"], bool(z["good"])
    else:
        rng, wid, n, bias, good_before = np.random.default_rng(0), np.asarray(hi - lo), 0, np.zeros(len(mid)), False
        valley = valley_states(one, np.asarray(lo, float), np.asarray(hi, float), iz, starts)
        low, high = valley[valley[:, iz] < NECK], valley[valley[:, iz] >= NECK]
        X = jnp.asarray(np.stack([np.clip(v[rng.integers(0, len(v), POP_SIZE)] + 0.03 * wid * rng.standard_normal((POP_SIZE, d)),
                                          np.asarray(lo) + 1e-3 * wid, np.asarray(hi) - 1e-3 * wid)
                                  for v in (low, low, high, high, valley, valley)]), jnp.float32)
    limit, t0 = TOLERANCE / np.sqrt(2) / SIGMA, time.time()
    while True:
        goal, kept = max(2 * n, 3200), []
        b = jnp.asarray(bias, jnp.float32)
        l = logp(X.reshape(-1, d)).reshape(N_POP, POP_SIZE) + jnp.interp(X[..., iz], mid, b)
        thin = max(goal // 2 // 100 // 16, 1)                        # about 16 stored generations per doubling
        bar = tqdm(total=goal, initial=n, desc="reference", unit="step")
        while n < goal:
            X, l = block(X, l, jax.random.fold_in(jax.random.PRNGKey(0), n), b)
            l.block_until_ready()                                    # so that the bar shows work done, not queued
            n += 100
            bar.update(100)
            if n > goal // 2 and (n // 100) % thin == 0:
                kept.append(np.asarray(X))
        bar.close()
        A = np.stack(kept)                                           # (generations, populations, members, d)
        W = np.exp(-np.interp(A[..., iz], np.asarray(mid), bias))   # undoes the bias
        table = reference_table(population_runs(A, W, summ))
        m = len(A) // 2
        halves = [(summ(a_.reshape(-1, d)), w_.ravel() / w_.sum()) for a_, w_ in ((A[:m], W[:m]), (A[-m:], W[-m:]))]
        below = lambda s, w, k, cuts: np.array([np.sum(w * (s[k] <= c)) for c in cuts])
        drift = max(float(np.max(np.abs(below(*halves[0], k, c) - below(*halves[1], k, c)))) for k, (c, *_) in table.items())
        err = max(float(e.max()) for *_, e in table.values())
        good = bool(err <= limit and drift <= 2 * limit)             # a difference of halves has twice the whole's error
        done, good_before = good and good_before, good               # at two lengths in a row: once can be too early
        share = (W * (A[..., iz] < NECK)).sum((0, 2)) / W.sum((0, 2))
        print(f"[reference] {n} steps, {(time.time() - t0) / 60:.1f} min: error {err:.3f} (needs {limit:.3f}), drift {drift:.3f} "
              f"(needs {2 * limit:.3f}); share beyond the neck, started low / high / both: "
              + " ".join(f"{v:.2f}" for v in share) + f" -> {'done' if done else 'good, confirming' if good else 'continue'}", flush=True)
        # the next stretch's bias, from this one's marginal: lift it to level, by at most FLAT
        hist = np.histogram(A[..., iz], bins=edges, weights=W)[0]
        with np.errstate(divide="ignore"):
            lm = np.log(hist / hist.max())
        next_bias = np.minimum(-lm, FLAT)
        np.savez(path, kept=A, weights=W, last=np.asarray(X), steps=n, done=done, good=good, error=err, bias=bias, next_bias=next_bias)
        bias = next_bias
        if done and n >= min_steps:
            return np.load(path)
        if min_steps and n >= min_steps:
            raise SystemExit(f"the reference does not agree with itself at {n} steps: nothing can be judged against it")
        if time.time() > t_end:
            raise SystemExit("time cap reached before the reference settled: run the same command again to continue")


def population_runs(A, W, summ):
    return [{k: (v, W[:, i].ravel()) for k, v in summ(A[:, i].reshape(-1, A.shape[-1])).items()} for i in range(A.shape[1])]


def valley_states(logp, lo, hi, iz, starts):
    """States along the metallicity valley: everything else refitted at fixed logzsol, walking the grid up and down from
    each of two starts (truth-free: the scene's own starting states)."""
    import jax
    import jax.numpy as jnp
    from scipy.optimize import minimize
    vg = jax.jit(jax.value_and_grad(lambda th: -logp(th)))
    grid = lo[iz] + (hi[iz] - lo[iz]) * np.linspace(0.02, 0.98, 12)
    other = np.arange(len(lo)) != iz
    wid = (hi - lo)[other]

    def fit(z, th):
        th = th.copy()
        th[iz] = z

        def obj(u):
            th[other] = lo[other] + u * wid
            v, g = vg(jnp.asarray(th, jnp.float32))
            return float(v), np.asarray(g, float)[other] * wid
        res = minimize(obj, np.clip((th[other] - lo[other]) / wid, 1e-3, 1 - 1e-3), jac=True, method="L-BFGS-B",
                       bounds=[(1e-3, 1 - 1e-3)] * int(other.sum()), options=dict(maxiter=150))
        th[other] = lo[other] + res.x * wid
        return th.copy()

    out = []
    for th0 in np.asarray(starts, float)[:2]:
        k = int(np.argmin(np.abs(grid - th0[iz])))
        for zs in (grid[k:], grid[:k][::-1]):
            th = th0.copy()
            for z in zs:
                th = fit(z, th)
                out.append(th)
    print(f"[reference] {len(out)} starting states along the valley, logzsol {grid[0]:.2f} to {grid[-1]:.2f}", flush=True)
    return np.array(out)


def run_settings(nr, arm, seed, sweeps, quick=False):
    """The 18 x 18 four-run test's settings (tests/mock_galaxy/repeat_runs.py) without its readiness diagnostic."""
    return nr.NRPTSettings(n_rounds=6 if quick else 10, n_chains_initial=10, max_collisions=100, kind="m1", patch=2,
                           batch_size=16, resident=True, rungs_per_band=3, record_warmup=False, keep_every=1,
                           n_production=int(sweeps), seed=int(seed), coordinates=ARMS[arm][0],
                           min_round_sweeps=ARMS[arm][1])


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("scene", choices=["one", "3x3"])
    p.add_argument("--report", action="store_true", help="only report the finished runs")
    p.add_argument("--reference-steps", type=int, default=0, metavar="N",
                   help="double a copy of the finished reference up to N steps, then report the finished runs against it; "
                        "no NRPT runs, and the original reference and its report are kept")
    p.add_argument("--sweeps", type=int, default=4096, help="production sweeps per run; larger extends finished runs")
    p.add_argument("--cap-hours", type=float, default=3.0, help="stop starting work after this long; run again to go on")
    p.add_argument("--arms", nargs="+", default=["linear", "log"], choices=list(ARMS))
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS), choices=SEEDS,
                   help="run only these, without a report: one process per seed runs them side by side (CPU), then --report")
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
    if a.report and not (ref_path.exists() and "weights" in np.load(ref_path).files and bool(np.load(ref_path)["done"])):
        raise SystemExit("no finished reference yet")
    if a.reference_steps:
        import shutil
        if not (ref_path.exists() and bool(np.load(ref_path)["done"])):
            raise SystemExit("no finished reference to extend: run without --reference-steps first")
        longer = a.out / f"reference_{a.scene}_{a.reference_steps}.npz"
        if not longer.exists():
            shutil.copy2(ref_path, longer)
        ref_path, a.report = longer, True
    ref = reference(model, obs, starts, summ, ref_path, t_end, a.reference_steps)
    path = lambda arm, seed: a.out / f"nrpt_{a.scene}_{arm}_seed{seed}.pkl"
    if not a.report:
        target = smc.scene_target(obs, model, model.components, model.spatial_priors, preconditioners="identity",
                                  slices=False, verbose=0)
        for seed, x0 in zip(SEEDS, starts):                         # both arms at each seed, so a partial campaign compares
            if seed not in a.seeds:
                continue
            for arm in a.arms:
                left = t_end - time.time()
                if left < 60:
                    print("[runs] time cap reached: run the same command again to continue")
                    break
                print(f"[runs] {a.scene} {arm} seed {seed}", flush=True)
                st = nr.run_nrpt(target, run_settings(nr, arm, seed, a.sweeps, a.quick), init_theta=x0.astype(np.float32),
                                 checkpoint_path=str(path(arm, seed)), time_budget=left, verbose=0)
                print(f"[runs]   {st['status']}, {st['seconds'] / 60:.1f} min, {len(st['betas'])} temperatures", flush=True)
    if a.report or set(a.seeds) == set(SEEDS):                      # else other processes may be writing their runs
        report(nr, a, ref, summ, path)


def report(nr, a, ref, summ, path):
    ref_runs = population_runs(ref["kept"], ref["weights"], summ)
    table = reference_table(ref_runs)
    print(f"\n===== {a.scene}: report =====" + ("  (--quick: verdicts mean nothing)" if a.quick else ""))
    print(f"reference: {int(ref['steps'])} steps of {N_POP} populations, error {float(ref['error']):.3f} in probability")
    for nm, (c, q, e) in table.items():
        print(f"  {nm:24s} " + (f"{1 - q[0]:.3f} +- {e[0]:.3f}" if nm == BEYOND else
                                "16 / 50 / 84%: " + " / ".join(f"{v:.3f}" for v in c)))
    verdicts, health = {}, {}
    for arm in ARMS:
        if arm == "log-ladder" and not any(path(arm, seed).exists() for seed in SEEDS):
            continue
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
                  f"at the reflection cap {cap[:, -1].mean():.1%}; weakest swap link {np.nanmean(np.stack(P['swap']), axis=0).min():.2f}")
            chains[seed]["_minutes"] = st["seconds"] / 60
        minutes = {k: c.pop("_minutes") for k, c in chains.items()}
        rows, z_lim, ref_ok = judge(ref_runs, chains, nr.tau_profile) if chains else ([], np.nan, True)
        if rows:
            print(f"{'summary':28s} " + " ".join(f"{'seed ' + str(k):>22s}" for k in chains) + "    (fraction below the reference "
                  "median, 0.50 is right; worst z)")
            for nm in table:
                cells = [r for r in rows if r["summary"] == nm]
                label = f"{nm} ({1 - cells[0]['right'][0]:.2f})" if nm == BEYOND else nm
                shown = lambda r: 1 - r["fraction"][0] if nm == BEYOND else r["fraction"][1]
                print(f"{label:28s} " + " ".join(f"{shown(r):5.2f} {np.nanmax(np.r_[r['z'], 0]):5.1f} {r['verdict']:>10s}"
                                              for r in cells))
            if BEYOND in table:
                print("crossings of the neck at the coldest temperature: " + ", ".join(
                    f"seed {k} {int(np.sum(np.diff(c[BEYOND]) != 0))}" for k, c in chains.items()))
            for k in chains:
                w = min((r for r in rows if r["run"] == k), key=lambda r: r["ess"])
                print(f"seed {k}: slowest {w['summary']}, {w['ess']:.0f} effective draws, {60 * w['ess'] / minutes[k]:.0f} per hour "
                      "of total time")
        if rows:
            print(f"all {len(chains)} runs together (not part of the verdict; the cut furthest off in z):")
            for nm, (off, err, ref_err, z) in together(rows).items():
                i = int(np.argmax(np.nan_to_num(z)))
                cut = "share" if nm == BEYOND else f"{QUANTILES[i]:.0%}"
                sign = -1 if nm == BEYOND else 1                    # the table's fraction is the share NOT beyond
                print(f"  {nm:24s} {cut:>5s}: off by {sign * off[i]:+.3f} +- {err[i]:.3f} (reference alone {ref_err[i]:.3f}), "
                      f"z {z[i]:.1f}")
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
    longer = f"_ref{a.reference_steps}" if a.reference_steps else ""
    (a.out / f"report_{a.scene}{longer}.json").write_text(json.dumps({"verdicts": verdicts, "failures_at_coldest": health,
                                                               "sweeps": a.sweeps, "driver": nr.VERSION}, indent=1))


if __name__ == "__main__":
    main()
