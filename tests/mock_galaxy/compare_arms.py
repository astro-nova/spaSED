"""Compare finished NRPT arms of the mock-galaxy comparison (todo/12_17_plan.md): one compact, pasteable printout.

Run on the server from this directory, after the arms finished (defaults: arms A and B, seed 0, workdir ../fitting
as in nbs/02 Fitting.ipynb):

    python compare_arms.py                     # A vs B, seed 0
    python compare_arms.py --arms A B C --seed 0 --workdir fitting
    python compare_arms.py --kernel            # per-rung frozen kernel only (pilot vs production acceptance)

Sections (sampler reliability and mock recovery are reported separately, todo/sampler_gates.md):
  1. per arm: identity (settings that differ, target fingerprint), warmup rounds, readiness looks and rebuilds, cost,
     ladder, round trips, lineage origins;
  2. per arm and quantity: posterior mean / sd / 16-50-84, the batch-length tau profile (resolved or not), ESS, Monte
     Carlo error, and a first-half / second-half shift in Monte Carlo errors;
  3. arm differences per quantity in Monte Carlo errors and in posterior sd (arms sharing the seed schedule and start
     are NOT independent repeats: agreement here is not evidence for G4);
  4. recovery: truth minus posterior mean in posterior sd, per arm (evaluation only).
The truth enters nothing but section 4.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

REPORT = ["log_mass_formed", "mw_age", "tau", "logzsol", "dust2"]


def parse():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--arms", nargs="+", default=["A", "B"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workdir", default=str(HERE / "fitting"))
    p.add_argument("--kernel", action="store_true", help="only the per-rung frozen-kernel tables (no quantities)")
    return p.parse_args()


def regions(gm, geo, ny, nx):
    """Annuli of the Sersic profile (6 equal-count bins, clump +- 2 px excluded), the clump pixel and its 2-3 px ring:
    the definitions of nbs/03 Results.ipynb."""
    cy, cx = geo["clump_yx_px"]
    r = gm.elliptical_radius((ny, nx), geo["yc_px"], geo["xc_px"], gm.GALAXY["q"], gm.GALAXY["pa_deg"]) / geo["re_px"]
    dist = np.hypot(*np.meshgrid(np.arange(ny) - cy, np.arange(nx) - cx, indexing="ij"))
    near = dist < 2
    edges = np.quantile(r[~near], np.linspace(0, 1, 7))
    inner = (~near) & (r >= edges[0]) & (r <= edges[1])
    outer = (~near) & (r >= edges[-2]) & (r <= edges[-1])
    return {"inner": inner, "outer": outer, "ring": (dist >= 2) & (dist < 3), "clump": (int(round(cy)), int(round(cx)))}


def dct_centre(maps_):
    from scipy.fft import dctn
    c = dctn(np.asarray(maps_, float), norm="ortho", axes=(-2, -1))
    return -(c[..., 0, 2] + c[..., 2, 0]) / np.sqrt(2)


def spatial_quantities(fields, reg):
    """{name: (n,)} from field maps (n, ny, nx); works for the truth with n = 1."""
    iy, ix = reg["clump"]
    out = {}
    for k in ("tage", "dust2"):
        f = fields[k]
        a, b = f[:, reg["inner"]].mean(1), f[:, reg["outer"]].mean(1)
        out[f"{k} inner"], out[f"{k} outer"], out[f"{k} inner-outer"] = a, b, a - b
    out["dust2 clump-ring"] = fields["dust2"][:, iy, ix] - fields["dust2"][:, reg["ring"]].mean(1)
    for k in ("logmass", "tage", "dust2"):
        out[f"{k} DCT centre"] = dct_centre(fields[k])
    return out


def summarise(nr, x):
    x = np.asarray(x, np.float64)
    n = len(x)
    prof = nr.tau_profile(x)
    tbm = nr.tau_batch_means(x)
    fin = [t for t in (prof["tau_max"], tbm) if np.isfinite(t) and t > 0]
    tau = max(fin) if fin else np.nan
    sd = float(np.std(x, ddof=1))
    ess = n / (2 * tau) if np.isfinite(tau) else np.nan
    mcse = sd / np.sqrt(ess) if np.isfinite(ess) else np.nan
    h = n // 2
    mcse_h = sd / np.sqrt(h / (2 * tau)) if np.isfinite(tau) else np.nan
    half_z = (x[h:].mean() - x[:h].mean()) / (np.sqrt(2) * mcse_h) if np.isfinite(mcse_h) and mcse_h > 0 else np.nan
    q16, q50, q84 = np.quantile(x, [0.16, 0.5, 0.84])
    return dict(mean=float(x.mean()), sd=sd, q16=q16, q50=q50, q84=q84, tau=tau, ess=ess, mcse=mcse,
                resolved=bool(prof["resolved"]), prof=prof, half_z=half_z, n=n)


def fmt(v, w=8, p=3):
    return f"{v:{w}.{p}g}" if np.isfinite(v) else f"{'nan':>{w}s}"


def arm_header(name, st, rep):
    s = st["settings"]
    print(f"\n=== arm {name}: status {st['status']}, phase {st['phase']}, version {st.get('version')}, "
          f"metric {s.get('kind')}, readiness {s.get('readiness')} (act > {s.get('readiness_sigma')} sigma, warn > "
          f"{s.get('readiness_warn_sigma')}), extra-sweep budget {s.get('readiness_extra_sweeps')}, used "
          f"{st.get('readiness_extra_used', 0)}, accept {s.get('readiness_accept')}")
    print(f"target fingerprint {st.get('target_fingerprint')}")
    for r_ in st["rounds"]:
        nsw = r_.get("sweeps") or 2 ** int(r_["round"])
        extra = (f" [pilot only; readiness attempt {r_.get('readiness_attempt')}: {r_.get('readiness_decision')}]"
                 if r_.get("pilot_only") else "")
        lam = r_.get("Lambda")
        print(f"  round {r_['round']:2d}: N {r_['N']:3d} -> {r_.get('N_next', r_['N'])}, Lambda "
              f"{fmt(lam if lam is not None else np.nan, 6, 4)}, {nsw:5d} sweeps, "
              f"{(r_['seconds'] + r_.get('build_seconds', 0)) / 60:6.1f} min, fallbacks {r_.get('metric_fallbacks')}"
              f"{extra}")
    for rec in st.get("readiness") or []:
        tr, ce = rec.get("trend") or {}, rec.get("centre") or {}
        print(f"  readiness look: round {rec['round']}, attempt {rec['attempt']}, W {rec['W']}, band rungs "
              f"{rec['band']} (build {rec['build']}), mode {rec['mode']}: {rec.get('decision')}; trend "
              f"{fmt(tr.get('sigma_overall', np.nan), 5, 3)} sigma (p {fmt(tr.get('p_overall', np.nan), 7, 2)}, worst "
              f"{tr.get('worst')}); centre {fmt(ce.get('sigma', np.nan), 5, 3)} sigma, "
              f"{fmt(ce.get('distance', np.nan), 5, 3)} widths; rebuilt from {rec.get('rebuilt_from')}"
              + (f"; REBUILD FAILED: {rec['rebuild_failed']}" if rec.get("rebuild_failed") else ""))
        for w_ in rec.get("reasons") or []:
            print(f"      - {w_}")
    if st.get("readiness_warning"):
        print(f"  readiness warning kept: {st['readiness_warning']}")
    P = st["prod"]
    N = len(st["betas"])
    fin = np.asarray(P["origin"][-1], int) if P.get("origin") else None
    print(f"  cost: {rep['warmup_hours']:.2f} h warmup incl. builds, {rep['production_hours']:.2f} h production, "
          f"{rep['total_hours']:.2f} h total; production {rep['production_sweeps']} sweeps, N {N}, Lambda "
          f"{rep['Lambda']:.2f}, round trips {rep['round_trips']}; energy div {rep['energy_div']:.2%}, cap "
          f"{rep['cap']:.2%}; cold local acceptance {rep['local_acceptance'][-1]:.2f}")
    if fin is not None:
        print(f"  lineage origins at the end: {int(np.sum(fin == 0))} rungs from the start, {int(np.sum(fin == 1))} "
              f"from the initial reference draws, {int(np.sum(fin == 2))} from later rung-0 draws")
    print(f"  {'cold rung (driver summaries)':30s} {'tau prof':>9s} {'ESS':>6s} {'ESS/h':>7s}  profile (last 4)")
    for nm, t in rep["cold"].items():
        pr = t["profile"]
        print(f"  {nm:30s} {fmt(pr['tau_max'], 8, 3)}{' ' if t['resolved'] else '<'} {fmt(t['ess'], 6, 4)} "
              f"{fmt(t['ess_per_hour'], 7, 4)}  {np.round(pr['tau'][-4:], 1).tolist()}")


def kernel_table(name, st, rep, n_top=6):
    """The frozen kernel per rung (the last n_top rungs and the median over rungs >= 1): the last pilot's acceptance
    probability (over its candidate steps) and cap rate, the frozen step distribution (E[eps], E[L], E[eps L]),
    production's realised acceptance, acceptance probability, cap and energy-divergence rates; then the top rungs'
    realised acceptance by production quarter. Reads: pilot fine and production low, or acceptance falling over
    production -> the state moved after the freeze; pilot already low or larger steps than the other arm -> step
    selection."""
    N = len(st["betas"])
    r10 = st["rounds"][-1]
    P = st["prod"]
    pil_acc = np.asarray(r10.get("pilot_acc_prob") if r10.get("pilot_acc_prob") is not None else np.full(N, np.nan))
    wr = st.get("warm") or []
    pil_cap = (np.mean(np.stack(wr[-1]["cap"]), axis=0) if wr and wr[-1].get("cap") and len(wr[-1]["cap"][0]) == N
               else np.full(N, np.nan))
    me = np.array([np.nan if d_ is None else float(d_["p"] @ np.asarray(d_["eps"])) for d_ in st["dist"]])
    mL = np.array([np.nan if d_ is None else float(d_["p"] @ np.asarray(d_["L"])) for d_ in st["dist"]])
    mT = np.asarray(rep["mean_T"], float)
    acc = np.stack(P["acc"]).astype(float)                          # (sweeps, N)
    ediv = np.stack(P["ediv"]).astype(float)
    ediv = ediv.mean(0) if ediv.ndim == 2 else np.full(N, np.nan)
    cols = dict(pilot_acc=pil_acc, pilot_cap=pil_cap, E_eps=me, E_L=mL, E_epsL=mT, prod_acc=acc.mean(0),
                prod_accp=np.asarray(rep["acc_prob"], float), prod_cap=np.asarray(rep["cap_per_rung"], float),
                prod_ediv=ediv)
    print(f"\n=== arm {name}: frozen kernel per rung (round {r10['round']} pilot -> production); slot of rung: "
          f"{np.asarray(st['slot_of']).tolist()}")
    print(f"{'rung':>6s} {'beta':>8s} " + " ".join(f"{k:>9s}" for k in cols))
    for k in list(range(max(1, N - n_top), N)) + ["median"]:
        if k == "median":
            vals = [np.nanmedian(v[1:]) for v in cols.values()]
            print(f"{'median':>6s} {'':>8s} " + " ".join(fmt(x, 9, 3) for x in vals))
        else:
            print(f"{k:6d} {st['betas'][k]:8.3g} " + " ".join(fmt(v[k], 9, 3) for v in cols.values()))
    q = np.array_split(np.arange(len(acc)), 4)
    print("realised acceptance by production quarter: "
          + "; ".join(f"rung {k}: " + " ".join(f"{acc[i, k].mean():.2f}" for i in q) for k in range(N - 3, N)))


def main():
    a = parse()
    from spased.fitting import load_result
    from spased.fitting.quantities import batch_fields, resolve_quantities, evaluate_quantities
    from spased.dev import nrpt_physical as nr
    from astropy.io import fits
    import generate_mock as gm

    wd = a.workdir
    if a.kernel:
        for arm in a.arms:
            st = nr.load_checkpoint(os.path.join(wd, f"nrpt_arm{arm}_seed{a.seed}.pkl"))
            kernel_table(arm, st, nr.nrpt_report(st, None, verbose=False))
        return
    model = load_result(wd, 1).model
    ny, nx = model.layout.grid_shape
    geo = json.load(open(HERE / "data" / "summary.json"))["config"]["sersic"]
    reg = regions(gm, geo, ny, nx)
    qs = resolve_quantities(model, REPORT, verbose=False)

    # truth (section 4 only)
    true_model = gm.load_model(HERE / "data" / "summary.json")
    tf = fits.open(HERE / "data" / "truth.fits")
    truth = dict(zip(REPORT, evaluate_quantities(true_model, resolve_quantities(true_model, REPORT, verbose=False),
                                                 np.asarray(true_model.theta)[None])[0]))
    truth.update({k: float(v[0]) for k, v in spatial_quantities(
        {k: tf[k.upper()].data[None] for k in ("logmass", "tage", "dust2")}, reg).items()})

    runs, settings = {}, {}
    for arm in a.arms:
        path = os.path.join(wd, f"nrpt_arm{arm}_seed{a.seed}.pkl")
        st = nr.load_checkpoint(path)
        rep = nr.nrpt_report(st, None, verbose=False)
        X = np.asarray(np.stack(st["prod"]["cold"]), np.float64)
        assert X.shape[1] == model.ndim, f"arm {arm}: the states do not match the stage-1 model"
        vals = dict(zip(REPORT, evaluate_quantities(model, qs, X).T))
        vals.update(spatial_quantities(batch_fields(model, X), reg))
        vals["V (cold)"] = np.stack(st["prod"]["V"])[:, -1][-len(X):]
        hrs = rep["total_hours"]
        summ = {k: summarise(nr, v) for k, v in vals.items()}
        for v in summ.values():
            v["ess_h"] = v["ess"] / hrs
        runs[arm] = (st, rep, summ, path)
        settings[arm] = st["settings"]

    print(f"mock galaxy arms {a.arms}, seed {a.seed}, workdir {wd}; ndim {model.ndim}")
    keys = sorted(set().union(*[s.keys() for s in settings.values()]))
    diff = {k: [settings[arm].get(k) for arm in a.arms] for k in keys
            if len({repr(settings[arm].get(k)) for arm in a.arms}) > 1}
    print(f"settings that differ between arms: {diff}")
    fps = {arm: runs[arm][0].get("target_fingerprint") for arm in a.arms}
    print(f"same target fingerprint: {len(set(map(str, fps.values()))) == 1}")
    for arm in a.arms:
        arm_header(arm, runs[arm][0], runs[arm][1])

    names = list(runs[a.arms[0]][2])
    print("\n=== posterior per arm ('<': tau profile still rising -> ESS and MC error overstate precision; "
          "half z: second-half minus first-half mean in MC errors)")
    print(f"{'quantity':22s} {'arm':>3s} {'mean':>9s} {'sd':>8s} {'16%':>8s} {'84%':>8s} {'tau':>7s} {'ESS':>6s} "
          f"{'ESS/h':>7s} {'MCSE':>8s} {'half z':>6s}  tau profile (last 4)")
    for nm in names:
        for arm in a.arms:
            v = runs[arm][2][nm]
            print(f"{nm:22s} {arm:>3s} {fmt(v['mean'], 9, 4)} {fmt(v['sd'])} {fmt(v['q16'])} {fmt(v['q84'])} "
                  f"{fmt(v['tau'], 6, 3)}{' ' if v['resolved'] else '<'} {fmt(v['ess'], 6, 4)} {fmt(v['ess_h'], 7, 4)} "
                  f"{fmt(v['mcse'])} {fmt(v['half_z'], 6, 2)}  {np.round(v['prof']['tau'][-4:], 1).tolist()}")

    ref = a.arms[0]
    for arm in a.arms[1:]:
        print(f"\n=== arm {arm} minus arm {ref} (same seed schedule and start: not independent repeats; z_MC is only "
              f"meaningful where both profiles are resolved)")
        print(f"{'quantity':22s} {'diff':>9s} {'z_MC':>7s} {'diff/sd':>8s} {'ESS/h ratio':>11s}  resolved ({ref}, {arm})")
        for nm in names:
            u, v = runs[ref][2][nm], runs[arm][2][nm]
            d = v["mean"] - u["mean"]
            z = d / np.hypot(u["mcse"], v["mcse"])
            print(f"{nm:22s} {fmt(d, 9, 3)} {fmt(z, 7, 2)} {fmt(d / np.sqrt(0.5 * (u['sd'] ** 2 + v['sd'] ** 2)), 8, 2)} "
                  f"{fmt(v['ess_h'] / u['ess_h'], 11, 3)}  {u['resolved']}, {v['resolved']}")

    print("\n=== recovery (evaluation only): (truth - posterior mean) / posterior sd; truth inside 16-84%?")
    print(f"{'quantity':22s} {'truth':>9s} " + " ".join(f"{'z_' + arm:>7s} {'in':>3s}" for arm in a.arms))
    for nm in names:
        if nm not in truth:
            continue
        row = f"{nm:22s} {fmt(truth[nm], 9, 4)} "
        for arm in a.arms:
            v = runs[arm][2][nm]
            row += f"{fmt((truth[nm] - v['mean']) / v['sd'], 7, 2)} {'y' if v['q16'] <= truth[nm] <= v['q84'] else 'n':>3s} "
        print(row)


if __name__ == "__main__":
    main()
