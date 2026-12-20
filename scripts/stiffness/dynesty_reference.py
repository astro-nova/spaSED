"""Reference posteriors by nested sampling for the stiffness-remedy comparison (todo/stiffness_remedy_design.md § 5.2):
dynesty validated on a small bounded Gaussian funnel with exact independent draws, then applied to the reduced mock.

    python scripts/stiffness/dynesty_reference.py --target funnel --n 3 --seeds 0 1 2     # validation (numpy, CPU)
    python scripts/stiffness/dynesty_reference.py --target reduced --seeds 0 1 2          # the reduced mock (GPU)

Construction: uniform prior transforms over each free parameter's box; every other prior factor is added to the
log-likelihood once (the funnel: its whole log density, which is flat in s and holds the continuity term; the reduced
mock: the scene's continuity prior; the scalar TopHat priors are the boxes). This samples the intended posterior for
these fixed priors. Settings: nlive / dlogz / bound / sample from spased/config/inference.default.yaml (section
"integrated", the stage-2 nested-sampling defaults), overridable. Each seed is an independent run; the printout gives
logZ +- err, the Kish ESS, posterior summaries with Monte Carlo errors, the between-run scatter, and (funnel) the
comparison with exact draws. Output: one npz per run (samples, logwt, logl, logz, logzerr, an equal-weight resample).
``load_reference(paths)`` returns the pooled equal-weight samples for the scoring scripts.

Guards (review 2026-12-20): duplicate seeds are refused; a run that stops on ``maxcall`` before the ``dlogz`` criterion
(dynesty's "stopped short" warning, or the call count at the limit) is truncated and fails the verdict; the status file
of the target is deleted before sampling (a failed or interrupted rerun leaves no stale pass); the status binds the
verdict to the dynesty settings, the seeds, the run files (sha1), this script's ``REFERENCE_VERSION`` and, for the
reduced mock, the model fingerprint (grid and pixel scale included). The reduced run refuses to start unless the funnel
status passed with the same dynesty settings. A failed verdict exits with code 1.
"""
import hashlib
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "dev"))
sys.path.insert(0, str(ROOT / "tests" / "mock_galaxy"))
OUT = Path(__file__).resolve().parent / "out"
REFERENCE_VERSION = "2026-12-20b"


def sha1_of(path):
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()


def defaults():
    import yaml
    d = yaml.safe_load(open(ROOT / "spased" / "config" / "inference.default.yaml"))["integrated"]
    return {k: d[k] for k in ("nlive", "dlogz", "bound", "sample", "maxcall")}


def run_one(loglike, lo, hi, seed, nlive, dlogz, bound, sample, maxcall):
    import dynesty
    from dynesty.utils import resample_equal
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    span = hi - lo
    import warnings
    t0 = time.time()
    sampler = dynesty.NestedSampler(loglike, lambda u: lo + u * span, len(lo), nlive=int(nlive), bound=bound,
                                    sample=sample, rstate=np.random.default_rng(int(seed)))
    mc = None if maxcall in (None, "null") else int(maxcall)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sampler.run_nested(dlogz=float(dlogz), maxcall=mc, print_progress=False)
    r = sampler.results
    ncall = int(np.sum(r.ncall))
    truncated = bool(any("stopped short" in str(w_.message) for w_ in caught) or (mc is not None and ncall >= mc))
    w = np.exp(r.logwt - r.logz[-1])
    w = w / w.sum()
    eq = resample_equal(r.samples, w, rstate=np.random.default_rng(int(seed) + 1000))
    return {"samples": r.samples, "logwt": r.logwt, "logl": r.logl, "logz": float(r.logz[-1]),
            "logzerr": float(r.logzerr[-1]), "weights": w, "equal": eq, "kish": float(1.0 / np.sum(w ** 2)),
            "ncall": ncall, "truncated": truncated, "seconds": time.time() - t0}


def weighted_stats(x, w):
    w = w / w.sum()
    m = float(w @ x)
    sd = float(np.sqrt(w @ (x - m) ** 2))
    o = np.argsort(x)
    c = np.cumsum(w[o])
    q = [float(np.interp(p, c, x[o])) for p in (0.16, 0.5, 0.84)]
    return m, sd, q


def report(runs, summ_fn, ref=None, sigma=3.0):
    names = list(summ_fn(runs[0]["samples"][:2]))
    print(f"{'run':>4s} {'logZ':>10s} {'+-':>6s} {'Kish ESS':>9s} {'ncall':>9s} {'min':>6s}")
    for i, r in enumerate(runs):
        print(f"{i:4d} {r['logz']:10.3f} {r['logzerr']:6.3f} {r['kish']:9.0f} {r['ncall']:9d} {r['seconds'] / 60:6.1f}"
              + ("  TRUNCATED (maxcall before dlogz)" if r.get("truncated") else ""))
    print(f"\n{'summary':14s} " + " ".join(f"{'run ' + str(i) + ' mean (MC err)':>24s}" for i in range(len(runs)))
          + (f" {'exact mean (err)':>22s}  worst |z| vs exact" if ref is not None else "") + "   max pairwise |z|")
    flags = []
    for nm in names:
        cells, ms, es = [], [], []
        for r in runs:
            x = summ_fn(r["samples"])[nm]
            m, sd, _ = weighted_stats(x, r["weights"])
            e = sd / np.sqrt(r["kish"])
            ms.append(m)
            es.append(e)
            cells.append(f"{m:12.4g} ({e:8.2g})")
        pz = max((abs(ms[i] - ms[j]) / np.hypot(es[i], es[j]) for i in range(len(ms)) for j in range(i + 1, len(ms))),
                 default=np.nan)
        row = f"{nm:14s} " + " ".join(f"{c:>24s}" for c in cells)
        if ref is not None:
            xr = summ_fn(ref)[nm]
            mr, er = float(xr.mean()), float(xr.std(ddof=1) / np.sqrt(len(xr)))
            zr = max(abs(m - mr) / np.hypot(e, er) for m, e in zip(ms, es))
            row += f" {mr:12.4g} ({er:7.2g})  {zr:8.2f}"
            flags.append(zr)
        row += f"   {pz:8.2f}"
        print(row)
        flags.append(pz)
    print("\n(|z| is in combined Monte Carlo errors; the dynesty errors use the Kish ESS of the weights, an "
          "approximation; the between-run scatter is the empirical check)")
    pz = [f for i, f in enumerate(flags) if (ref is None) or i % 2 == 1]
    zr = [f for i, f in enumerate(flags) if ref is not None and i % 2 == 0]
    truncated = [i for i, r in enumerate(runs) if r.get("truncated")]
    consistent = bool(len(runs) >= 2 and not truncated and np.all(np.nan_to_num(pz, nan=np.inf) <= sigma))
    exact_ok = None if ref is None else bool(np.all(np.asarray(zr) <= sigma))
    print(f"verdict: between-run consistency {'ok' if consistent else 'NOT ESTABLISHED'} (all pairwise |z| <= {sigma:g}, "
          f"at least two runs)" + ("" if exact_ok is None else f"; agreement with the exact reference "
          f"{'ok' if exact_ok else 'FAILED'} (|z| <= {sigma:g})")
          + (f"; truncated runs {truncated}: not a reference" if truncated else ""))
    return {"consistent": consistent, "truncated": truncated, "exact_ok": exact_ok, "pairwise_z": [float(x) for x in pz],
            "exact_z": [float(x) for x in zr]}


def load_reference(paths):
    """Pooled equal-weight samples of the saved runs (npz paths)."""
    return np.concatenate([np.load(p)["equal"] for p in paths])


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--target", choices=["funnel", "reduced"], required=True)
    p.add_argument("--n", type=int, default=3, help="funnel: grid size (n x n map + s)")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--workdir", default=str(ROOT / "tests" / "mock_galaxy" / "fitting_reduced"))
    for k, v in defaults().items():
        p.add_argument(f"--{k}", default=v, type=type(v) if v is not None else str)
    p.add_argument("--sigma", type=float, default=3.0,
                   help="agreement level in combined MC errors (the user's readiness level 3, reused as a draft)")
    a = p.parse_args()
    cfg = {k: getattr(a, k) for k in ("nlive", "dlogz", "bound", "sample", "maxcall")}
    print(f"dynesty settings {cfg} (defaults: inference.default.yaml 'integrated')")
    if len(set(a.seeds)) != len(a.seeds):
        raise SystemExit(f"duplicate seeds {a.seeds}: independent runs need distinct seeds")

    if a.target == "funnel":
        from funnel_reference import funnel_spec, log_density, reference_draws, summaries
        spec = funnel_spec(n=a.n)
        ll = lambda th: float(log_density(spec, th)[0])
        OUT.mkdir(exist_ok=True)
        status = OUT / f"dynesty_funnel{a.n}_status.json"
        status.unlink(missing_ok=True)                              # no stale pass survives a rerun
        runs, files = [], {}
        for sd in a.seeds:
            r = run_one(ll, spec["lo"], spec["hi"], sd, **cfg)
            fp = OUT / f"dynesty_funnel{a.n}_seed{sd}.npz"
            np.savez(fp, **{k: v for k, v in r.items() if k != "weights"}, weights=r["weights"])
            files[str(sd)] = sha1_of(fp)
            runs.append(r)
        ref, acc = reference_draws(spec, np.random.default_rng(123), 20000)
        print(f"funnel n {a.n} ({spec['d']} parameters); exact reference: 20,000 independent draws (box acceptance "
              f"{acc:.4f})")
        verdict = report(runs, lambda th: summaries(spec, th), ref, a.sigma)
        verdict.update(target="funnel", n=a.n, seeds=list(a.seeds), passed=bool(verdict["consistent"] and verdict["exact_ok"]),
                       dynesty=cfg, files=files, version=REFERENCE_VERSION,
                       spec={k: float(spec[k]) for k in ("q", "w0", "kappa", "B")})
        status.write_text(json.dumps(verdict, indent=1))
        print(f"status written: {status} (passed: {verdict['passed']})")
        if not verdict["passed"]:
            raise SystemExit(1)
        return

    fstat = OUT / "dynesty_funnel3_status.json"
    fs = json.loads(fstat.read_text()) if fstat.exists() else {}
    why = ("absent" if not fs else "failed" if not fs.get("passed") else
           f"other dynesty settings {fs.get('dynesty')}" if fs.get("dynesty") != cfg else
           f"other script version {fs.get('version')}" if fs.get("version") != REFERENCE_VERSION else None)
    if why:
        raise SystemExit(f"the nested-sampling workflow is not validated on the funnel ({fstat}: {why}): run "
                         f"--target funnel --n 3 with these settings first")
    status = Path(a.workdir) / "dynesty_status.json"
    status.unlink(missing_ok=True)

    import jax
    import jax.numpy as jnp
    from spased.fitting import load_result
    prepared = load_result(a.workdir, 1)
    model = prepared.model
    lp, _, _ = model.build_log_posterior_fn(prepared.observations, model.components,
                                            spatial_priors=model.spatial_priors)
    phys = lp.physical
    f = jax.jit(lambda th: phys.log_likelihood(th) + phys.log_prior(th))
    full = jax.jit(lambda th: phys(th))
    lo, hi = (np.asarray(x, float) for x in model.layout.bounds())
    init = load_result(a.workdir, 3)
    pts = [np.asarray(init.best_start, float)] + [lo + u * (hi - lo) for u in np.random.default_rng(0).uniform(
        0.2, 0.8, (3, len(lo)))]
    from spased.dev import smc_mutation as sm
    model.set_parameters(np.asarray(init.best_start, float))
    tgt = sm.scene_target(prepared.observations, model, model.components, model.spatial_priors,
                          preconditioners="identity", slices=False)
    space = sm._space(tgt, False)
    t_lo, t_hi = np.asarray(space["lo"], float), np.asarray(space["hi"], float)
    box_ok = bool(np.allclose(t_lo, lo) and np.allclose(t_hi, hi))
    pts += list(np.asarray(tgt["sample_reference"](np.random.default_rng(1), 4), float))
    nrpt = jax.jit(lambda th: space["log_q"](th) + space["V"](th))
    diffs = np.array([float(f(jnp.asarray(t, jnp.float32))) - float(nrpt(jnp.asarray(t, jnp.float32))) for t in pts])
    scale = max(1.0, float(np.median(np.abs([float(f(jnp.asarray(t, jnp.float32))) for t in pts]))))
    spread = float(diffs.max() - diffs.min())
    target_ok = bool(box_ok and spread <= 1e-4 * scale)
    print(f"reduced mock: {len(lo)} parameters; prior boxes of the nested target and the NRPT target agree: {box_ok}; "
          f"nested log density - NRPT (log q + V) at {len(pts)} points (stage-3 start, 3 interior, 4 exact prior draws): "
          f"spread {spread:.3g} (float32 tolerance 1e-4 x {scale:.3g}): {'ok' if target_ok else 'MISMATCH'}")
    ll = lambda th: float(f(jnp.asarray(th)))
    lay = model.layout

    def summ(th):
        th = np.atleast_2d(th)
        out = {k: [] for k in ("tau", "logzsol", "logmass mean", "tage mean", "dust2 mean")}
        for t in th:
            fd = lay.unpack(t, xp=np)
            out["tau"].append(float(np.ravel(fd["tau"])[0]))
            out["logzsol"].append(float(np.ravel(fd["logzsol"])[0]))
            for m in ("logmass", "tage", "dust2"):
                out[f"{m} mean"].append(float(np.mean(fd[m])))
        return {k: np.asarray(v) for k, v in out.items()}

    if not target_ok:
        raise SystemExit("the nested target does not match the NRPT target: stop")
    runs, files = [], {}
    for sd in a.seeds:
        r = run_one(ll, lo, hi, sd, **cfg)
        fp = Path(a.workdir) / f"dynesty_reduced_seed{sd}.npz"
        np.savez(fp, **{k: v for k, v in r.items() if k != "weights"}, weights=r["weights"])
        files[str(sd)] = sha1_of(fp)
        runs.append(r)
    verdict = report(runs, summ, None, a.sigma)
    verdict.update(target="reduced", seeds=list(a.seeds), target_ok=target_ok, funnel_validated=True,
                   passed=bool(verdict["consistent"] and target_ok), dynesty=cfg, files=files,
                   version=REFERENCE_VERSION, fingerprint=model.fingerprint(), n_parameters=int(len(lo)))
    status.write_text(json.dumps(verdict, indent=1))
    print(f"status written: {status} (usable as a reference: {verdict['passed']})")
    if not verdict["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
