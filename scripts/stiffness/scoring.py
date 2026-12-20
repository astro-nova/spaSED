"""Scoring of NRPT runs against a reference posterior for the stiffness-remedy comparison (todo/stiffness_remedy_design.md
§ 6). Shared by toy_arms.py and reduced_arms.py.

Uncertainty is statistic-specific (review 2026-12-20; the earlier normal-density quantile errors were off by factors
0.72-3.2 on the funnel):
  - chain, means and occupancy proportions: the batch means at doubling batch lengths (at least four batches),
    SE_b^2 = var(batch means) / n_batches; the largest is used and the statistic is "resolved" when the profile has
    stopped growing (``nrpt_physical.tau_resolved`` on SE_b^2). An unresolved statistic is reported as such and never
    counted as agreement;
  - chain, 16 / 50 / 84% quantiles (:func:`quantile_se`, review 2026-12-20: batch quantiles of two-point batches are
    means and overstated the error 2.3-2.7x): the quantile indicator's batch-mean error x the sparsity 1/f(x_q) from
    order statistics with the Hall-Sheather bandwidth. Validated on 256 exact funnel chains of 1,024 draws and on
    AR(1) chains: estimated / empirical SE 1.13-1.23, the same conservative bias as the means' 1.07-1.15;
  - exact iid reference (the funnel): the same statistic on ``ref_batches`` disjoint batches of the reference;
  - nested-sampling reference: the between-run scatter of the statistic over the independent runs (its standard error
    sd / sqrt(k)), and at least two runs are required.
z = (chain - reference) / sqrt(SE_chain^2 + SE_ref^2). Efficiency: ESS of the mean from the largest batch-means tau,
per total GPU second; across seeds, the slowest resolved collective summary's ESS / s with its spread, over eligible
runs only (finished; remedy arms with an explicit validation pass; no calibration warning), the comparative ranking
withheld when a prescribed run is missing or ineligible or an arm is unresolved.
"""
import numpy as np

STATS = ("mean", "q16", "q50", "q84")


def _stat(name):
    return {"mean": np.mean, "q16": lambda x: np.quantile(x, 0.16), "q50": lambda x: np.quantile(x, 0.5),
            "q84": lambda x: np.quantile(x, 0.84)}[name]


def batch_se(nr, x, fn, min_batches=4):
    """(largest SE over the doubling-batch-length profile, resolved, profile) for statistic ``fn`` of chain ``x``."""
    x = np.asarray(x, np.float64)
    n = len(x)
    lengths, batches, se2 = [], [], []
    b = 2
    while n // b >= int(min_batches):
        m = n // b
        v = np.array([fn(x[n - m * b + i * b: n - m * b + (i + 1) * b]) for i in range(m)])
        lengths.append(b)
        batches.append(m)
        se2.append(float(np.var(v, ddof=1) / m))
        b *= 2
    if not se2 or not max(se2) > 0:                                # no variation: nothing is resolved
        return (np.nan if not se2 else 0.0), False, {"lengths": lengths, "se2": se2}
    return float(np.sqrt(max(se2))), bool(nr.tau_resolved(se2, batches)), {"lengths": lengths, "se2": se2}


def quantile_se(nr, x, q, alpha=0.05):
    """Standard error of the q-quantile of chain ``x`` (review 2026-12-20: batch quantiles from two-point batches are
    means, which overstated the error 2.3-2.7 times): SE = SE(mean of 1[x <= x_q]) * s(q), with the indicator mean's
    error from its batch-length profile (:func:`batch_se`, resolved by the tau rule) and the sparsity
    s(q) = 1/f(x_q) by the order-statistic difference quotient (Q(q+h) - Q(q-h)) / 2h with the Hall & Sheather (1988)
    bandwidth at level ``alpha`` = 0.05 (their and Koenker 2005, sec. 3.4, convention). A kernel density with Scott's
    bandwidth was tried first and biased the error on heavy-tailed summaries by 0.8-1.8x. Returns (se, resolved)."""
    from scipy.stats import norm
    x = np.asarray(x, np.float64)
    n = x.size
    xq = float(np.quantile(x, q))
    se_i, ok, _ = batch_se(nr, (x <= xq).astype(float), np.mean)
    if not (np.isfinite(se_i) and se_i > 0):
        return np.nan, False
    z = norm.ppf(1 - alpha / 2)
    zq = norm.ppf(q)
    h = n ** (-1 / 3) * z ** (2 / 3) * (1.5 * norm.pdf(zq) ** 2 / (2 * zq ** 2 + 1)) ** (1 / 3)
    lo, hi = max(q - h, 0.0), min(q + h, 1.0)
    spars = (np.quantile(x, hi) - np.quantile(x, lo)) / (hi - lo)
    if not (np.isfinite(spars) and spars > 0):
        return np.nan, False
    return float(se_i * spars), bool(ok)


def ref_se_iid(r, fn, ref_batches=32):
    """Standard error of ``fn`` for iid reference draws from ``ref_batches`` disjoint batches (a numerical choice)."""
    r = np.asarray(r, np.float64)
    m = len(r) // ref_batches
    v = np.array([fn(r[i * m:(i + 1) * m]) for i in range(ref_batches)])
    return float(np.std(v, ddof=1) / np.sqrt(ref_batches) * np.sqrt(m * ref_batches / len(r)))


def ref_se_runs(groups, fn):
    """Standard error of ``fn`` from the scatter over independent reference runs (lists of equal-weight samples)."""
    v = np.array([fn(np.asarray(g, np.float64)) for g in groups])
    return (float(np.std(v, ddof=1) / np.sqrt(len(v))) if len(v) >= 2 else np.nan), float(np.mean(v))


def tau_and_ess(nr, x):
    import warnings
    x = np.asarray(x, np.float64)
    with warnings.catch_warnings():                                 # a constant series has no tau (NaN)
        warnings.simplefilter("ignore", RuntimeWarning)
        prof = nr.tau_profile(x)
    fin = [t for t in (prof["tau_max"], nr.tau_batch_means(x)) if np.isfinite(t) and t > 0]
    tau = max(fin) if fin else np.nan
    return tau, (len(x) / (2 * tau) if np.isfinite(tau) else np.nan), bool(prof["resolved"])


def score_run(nr, st, summ_fn, ref=None, ref_groups=None, stiff_fn=None, collective=()):
    """``summ_fn(states (n, d)) -> {name: (n,)}``; the reference as iid draws ``ref`` (m, d) or as independent runs
    ``ref_groups`` (list of (m_i, d) equal-weight samples). ``stiff_fn(states) -> bool`` an occupancy indicator.
    ``collective``: the summary names counted as collective for the efficiency ranking. Returns a dict."""
    P = st["prod"]
    X = np.asarray(np.stack(P["cold"]), np.float64)
    S = summ_fn(X)
    if ref_groups is not None:
        Rg = [summ_fn(np.asarray(g, np.float64)) for g in ref_groups]
    else:
        R = summ_fn(ref)
    if stiff_fn is not None:
        S["stiff occupancy"] = stiff_fn(X).astype(float)
        if ref_groups is not None:
            for g, rg in zip(ref_groups, Rg):
                rg["stiff occupancy"] = stiff_fn(np.asarray(g)).astype(float)
        else:
            R["stiff occupancy"] = stiff_fn(ref).astype(float)
    total_s = float(st["seconds"])
    out = {"total_hours": total_s / 3600, "production_sweeps": len(P["V"]), "summaries": {},
           "validation_pass": None, "calibration_warning": st.get("calibration_warning")}
    for nm, x in S.items():
        tau, ess, ok_tau = tau_and_ess(nr, x)
        rows = {}
        for sname in STATS if nm != "stiff occupancy" else ("mean",):
            fn = _stat(sname)
            if sname == "mean":
                se_c, ok_c, _ = batch_se(nr, x, fn)
            else:
                se_c, ok_c = quantile_se(nr, x, {"q16": 0.16, "q50": 0.5, "q84": 0.84}[sname])
            if ref_groups is not None:
                se_r, val_r = ref_se_runs([rg[nm] for rg in Rg], fn)
            else:
                se_r, val_r = ref_se_iid(R[nm], fn), float(fn(R[nm]))
            val_c = float(fn(x))
            z = (val_c - val_r) / np.hypot(se_c, se_r) if np.isfinite(se_r) else np.nan
            rows[sname] = {"chain": val_c, "ref": val_r, "se_chain": se_c, "se_ref": se_r, "z": float(z),
                           "resolved": bool(ok_c and np.isfinite(se_r))}
        out["summaries"][nm] = {"stats": rows, "tau": float(tau), "ess": float(ess), "tau_resolved": ok_tau,
                                "ess_per_second": float(ess / total_s) if total_s > 0 else np.nan,
                                "collective": nm in collective}
    N = len(st["betas"])
    acc = np.stack(P["acc"]).astype(float)[:, N - 1]
    out["cold"] = {"acceptance": float(acc.mean()), "cap": float(np.stack(P["cap"]).astype(float)[:, N - 1].mean()),
                   "energy_div": float(np.stack(P["ediv"]).astype(float)[:, N - 1].mean())}
    if P.get("r_elig"):
        el = np.stack(P["r_elig"])[:, N - 1].astype(bool)
        tk = np.stack(P["r_take"])[:, N - 1].astype(bool)
        out["cold"].update(retry_eligible=float(el.mean()),
                           retry_accepted_of_eligible=float(tk[el].mean()) if el.any() else np.nan)
    va = st.get("validation")
    if va is not None:
        out["validation_pass"] = bool(va["pass_all"])
    ce = st.get("ceiling")
    if ce is not None:
        out["calibration_status_cold"] = ce["status"][N - 1]
        out["eps_cap_cold"] = float(ce["eps_cap"][N - 1])
    mode = str(st["settings"].get("step_ceiling", "none"))
    out["step_ceiling"] = mode
    why = []
    if st.get("status") != "done":
        why.append(f"status {st.get('status')}")
    if mode != "none" and out["validation_pass"] is not True:            # remedy arms need an explicit pass
        why.append("no validation pass" if out["validation_pass"] is None else "validation not passed")
    if st.get("calibration_warning"):
        why.append("calibration warning")
    out["ineligible_reasons"] = why
    out["eligible_for_comparison"] = not why
    return out


def slowest_collective(r):
    """The smallest ESS / s among the run's resolved collective summaries (NaN when any collective is unresolved)."""
    v = [s["ess_per_second"] for s in r["summaries"].values() if s["collective"]]
    ok = all(s["tau_resolved"] for s in r["summaries"].values() if s["collective"])
    return float(min(v)) if (v and ok) else np.nan


def print_table(results, names, expected=None):
    """``results``: {(arm, seed): score dict}; ``expected``: every (arm, seed) the design prescribes (default: the keys
    of ``results``). Per run and summary the worst |z| over mean and quantiles ('<' when a statistic is unresolved),
    ESS / s, cold-rung health, validation and eligibility; then per arm the slowest resolved collective ESS / s over its
    ELIGIBLE runs only (median and range), with the missing and ineligible runs listed. The comparative ranking is
    withheld when a prescribed run is missing or ineligible or an arm's aggregate is unresolved (review 2026-12-20).
    Returns {"aggregates", "missing", "ineligible", "ranking" (None when withheld), "withheld_because"}."""
    expected = sorted(set(expected) if expected is not None else set(results))
    print(f"{'arm':>13s} {'seed':>4s} {'h':>5s} " + " ".join(f"{n[:14]:>20s}" for n in names)
          + "   cold acc / cap / div / retry-elig / valid. / eligible")
    for (arm, seed), r in sorted(results.items()):
        cells = []
        for n in names:
            v = r["summaries"].get(n)
            if v is None:
                cells.append(f"{'-':>20s}")
                continue
            zs = [abs(x["z"]) for x in v["stats"].values() if np.isfinite(x["z"])]
            unres = not all(x["resolved"] for x in v["stats"].values())
            cells.append(f"{max(zs) if zs else float('nan'):5.1f}{'<' if unres else ' '} {v['ess_per_second']:10.3g}/s")
        c = r["cold"]
        why = r.get("ineligible_reasons") or []
        print(f"{arm:>13s} {seed:4d} {r['total_hours']:5.2f} " + " ".join(f"{x:>20s}" for x in cells)
              + f"   {c['acceptance']:.2f} / {c['cap']:.3f} / {c['energy_div']:.3f} / "
              f"{c.get('retry_eligible', float('nan')):.3f} / {r.get('validation_pass')} / {r['eligible_for_comparison']}"
              + (f" ({'; '.join(why)})" if why else ""))
    missing = [k for k in expected if k not in results]
    inel = [k for k in expected if k in results and not results[k]["eligible_for_comparison"]]
    arms = sorted({a for a, _ in expected} | {a for a, _ in results})
    print("\nslowest resolved collective ESS / s per arm, eligible runs only (median [min, max]; n resolved / n eligible "
          "/ n prescribed):")
    agg = {}
    for a in arms:
        pres = [k for k in expected if k[0] == a]
        v = np.array([slowest_collective(results[k]) for k in pres if k in results
                      and results[k]["eligible_for_comparison"]], float)
        ok = v[np.isfinite(v)]
        agg[a] = float(np.median(ok)) if (ok.size and ok.size == v.size == len(pres)) else np.nan
        extra = [f"missing seeds {[k[1] for k in missing if k[0] == a]}" if any(k[0] == a for k in missing) else "",
                 f"ineligible seeds {[k[1] for k in inel if k[0] == a]}" if any(k[0] == a for k in inel) else ""]
        extra = "; ".join(x for x in extra if x)
        print(f"  {a:>13s}: " + (f"{np.median(ok):.3g} [{ok.min():.3g}, {ok.max():.3g}]" if ok.size else "unresolved")
              + f"; {ok.size} / {v.size} / {len(pres)}" + (f" ({extra})" if extra else ""))
    because = ([f"missing runs {missing}"] if missing else []) + ([f"ineligible runs {inel}"] if inel else []) + \
        [f"arm {a} unresolved" for a in arms if not np.isfinite(agg[a])]
    ranking = None if because else sorted(arms, key=lambda a: -agg[a])
    print("ranking: " + (" > ".join(ranking) if ranking else "WITHHELD (" + "; ".join(because) + ")"))
    return {"aggregates": agg, "missing": missing, "ineligible": inel, "ranking": ranking, "withheld_because": because}
