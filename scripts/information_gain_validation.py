"""Phase 1 validation of the information-gain estimator (todo/information_gain_design.md, section 4).

numpy / scipy only; loads spased/fitting/information.py by path, so it runs without JAX:

    python scripts/information_gain_validation.py [--reps 200] [--out DIR] [--workers N]

Every case is replicated with independent posterior samples and, for empirical priors, independent prior draws.
Reported per estimator and case: the known answer, mean, bias, standard deviation and RMSE over replicates
(no pass / fail rule: the table is the estimator's documented behaviour). Separate sections:

A. known answers (identity, bounded, skewed, narrow, bimodal; independent and correlated draws)
B. coverage check: unresolved rate per number of equal-posterior-mass intervals (detection and false alarms)
C. the conditional lower bound's coverage on a far-tail posterior
D. diagnostics against the replicate truth: half-split spread and Dirichlet prior-side spread vs actual spreads

Prior shape is irrelevant for empirical priors (the estimate depends on q through ranks, up to gap-scale
interpolation), so every case uses a Uniform(0, 1) prior on u, with the analytic CDF or M uniform draws.
"""

import argparse
import importlib.util
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import integrate, special, stats

HERE = os.path.dirname(os.path.abspath(__file__))
MODULE = os.path.join(HERE, "..", "spased", "fitting", "information.py")


def load():
    spec = importlib.util.spec_from_file_location("information", MODULE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


LN2 = np.log(2.0)


# ---------------------------------------------------------------------------------------------------------------
# posterior generators on u in (0, 1) and their exact KL against Uniform(0, 1) (= -differential entropy)
# ---------------------------------------------------------------------------------------------------------------
def ar1_normal(n, rho, rng):
    """Stationary AR(1) with N(0, 1) marginals."""
    e = rng.normal(size=n)
    g = np.empty(n)
    g[0] = e[0]
    s = np.sqrt(1 - rho ** 2)
    for t in range(1, n):
        g[t] = rho * g[t - 1] + s * e[t]
    return g


def make_case(name):
    """(sampler(n, rng) -> u, true KL in bits, correlated: bool)."""
    if name == "identity":
        return (lambda n, r: r.uniform(size=n)), 0.0
    if name == "identity_ar0.9":
        return (lambda n, r: special.ndtr(ar1_normal(n, 0.9, r))), 0.0
    if name == "identity_persistent_magnitude":
        # the reviewer's process: z = sign * |g|, g AR(1) with rho 0.99, sign iid: z ~ N(0, 1) exactly, values
        # uncorrelated, squares strongly correlated
        return (lambda n, r: special.ndtr(np.where(r.uniform(size=n) < 0.5, -1, 1) * np.abs(ar1_normal(n, 0.99, r)))), 0.0
    if name == "beta(2,5)":
        d = stats.beta(2, 5)
        return (lambda n, r: d.rvs(n, random_state=r)), -d.entropy() / LN2
    if name == "beta(20,40)":
        d = stats.beta(20, 40)
        return (lambda n, r: d.rvs(n, random_state=r)), -d.entropy() / LN2
    if name == "beta(20,40)_ar0.9":
        d = stats.beta(20, 40)
        return (lambda n, r: d.ppf(special.ndtr(ar1_normal(n, 0.9, r)))), -d.entropy() / LN2
    if name == "halfnormal_at_bound":
        d = stats.truncnorm(0, 1 / 0.05, loc=0, scale=0.05)                 # piled against u = 0
        return (lambda n, r: d.rvs(n, random_state=r)), -d.entropy() / LN2
    if name.startswith("normal_sd"):
        sd = float(name[len("normal_sd"):])
        d = stats.norm(0.5, sd)
        return (lambda n, r: d.rvs(n, random_state=r)), -d.entropy() / LN2
    if name == "bimodal":
        w, m, s = np.array([0.7, 0.3]), np.array([0.3, 0.7]), np.array([0.02, 0.005])
        pdf = lambda x: np.sum(w * stats.norm.pdf(x, m, s))
        f = lambda x: -pdf(x) * np.log(pdf(x)) if pdf(x) > 0 else 0.0
        h = sum(integrate.quad(f, lo, hi, limit=400, epsabs=1e-12)[0] for lo, hi in
                [(0, 0.2), (0.2, 0.4), (0.4, 0.65), (0.65, 0.75), (0.75, 1)])

        def sampler(n, r):
            k = r.uniform(size=n) < w[1]
            return np.where(k, r.normal(m[1], s[1], n), r.normal(m[0], s[0], n))
        return sampler, -h / LN2
    if name.startswith("uniform_bits"):
        b = float(name[len("uniform_bits"):])
        width = 2.0 ** -b
        return (lambda n, r: r.uniform(0.5 - width / 2, 0.5 + width / 2, n)), b
    raise KeyError(name)


KNOWN = ["identity", "identity_ar0.9", "identity_persistent_magnitude", "beta(2,5)", "beta(20,40)",
         "beta(20,40)_ar0.9", "halfnormal_at_bound", "normal_sd0.05", "normal_sd0.01", "normal_sd0.001", "bimodal"]
ESTIMATORS = [("kde", "fd"), ("histogram", "fd"), ("histogram", 16)]
PRIORS = ["analytic", 1000, 10000]
NS = [512, 4096]


def _one_known(args):
    case, n, prior, est, bins, rep, seed = args
    inf = load()
    sampler, true = make_case(case)
    rng = np.random.default_rng([seed, rep, NS.index(n), PRIORS.index(prior), KNOWN.index(case)])
    u = sampler(n, rng)
    kw = dict(estimator=est, bins=bins, half_split=True)
    if prior == "analytic":
        r = inf.kl_to_prior_1d(u, prior_cdf=lambda x: np.clip(x, 0, 1), **kw)
        gb = inf.gaussian_bound_bits(np.clip(u, 1e-300, 1 - 1e-16))
    else:
        pri = rng.uniform(size=prior)
        r = inf.kl_to_prior_1d(u, prior_draws=pri, coverage_intervals=2, **kw)
        gb = inf.gaussian_bound_bits(inf.prior_cdf_values(u, prior_draws=pri))
    hs = r["half_split_bits"]
    return dict(case=case, n=n, prior=str(prior), estimator=f"{est}/{bins}", rep=rep, true=true, bits=r["bits"],
                status=r["status"], h1=np.nan if hs is None else hs[0], h2=np.nan if hs is None else hs[1],
                gauss=gb)


def section_a(reps, seed, pool):
    jobs = [(c, n, p, e, b, k, seed) for c in KNOWN for n in NS for p in PRIORS for e, b in ESTIMATORS
            for k in range(reps)]
    rows = list(pool.map(_one_known, jobs, chunksize=64))
    table = []
    keys = sorted({(r["case"], r["n"], r["prior"], r["estimator"]) for r in rows},
                  key=lambda k: (KNOWN.index(k[0]), k[1], PRIORS.index(int(k[2]) if k[2].isdigit() else k[2]), k[3]))
    for key in keys:
        rr = [r for r in rows if (r["case"], r["n"], r["prior"], r["estimator"]) == key]
        x = np.array([r["bits"] for r in rr], float)
        ok = np.isfinite(x)
        true = rr[0]["true"]
        hs = np.array([abs(r["h1"] - r["h2"]) / 2 for r in rr])
        g = np.array([r["gauss"] for r in rr])
        table.append(dict(case=key[0], n=key[1], prior=key[2], estimator=key[3], true=true,
                          unresolved=float(np.mean(~ok)), mean=float(np.mean(x[ok])) if ok.any() else np.nan,
                          bias=float(np.mean(x[ok]) - true) if ok.any() else np.nan,
                          sd=float(np.std(x[ok], ddof=1)) if ok.sum() > 1 else np.nan,
                          rmse=float(np.sqrt(np.mean((x[ok] - true) ** 2))) if ok.any() else np.nan,
                          half_split_rms=float(np.sqrt(np.nanmean(hs[ok] ** 2))) if ok.any() else np.nan,
                          gauss_mean=float(np.mean(g)), gauss_above_true=float(np.mean(g > true))))
    return table


# ---------------------------------------------------------------------------------------------------------------
# B. coverage check: unresolved rate per number of intervals
# ---------------------------------------------------------------------------------------------------------------
COVER_CASES = ["identity", "beta(20,40)", "normal_sd0.001", "uniform_bits10", "uniform_bits12", "narrow_mode"]
BS = [2, 4, 8, 16, 32, 64]


def _narrow_mode_sampler():
    """A broad mode (90%) plus a narrow one (10%, width 2^-14 in u) far from it."""
    def s(n, r):
        k = r.uniform(size=n) < 0.1
        return np.where(k, r.uniform(0.8, 0.8 + 2.0 ** -14, n), r.beta(20, 40, n))
    return s


def _one_cover(args):
    case, n, M, rep, seed = args
    inf = load()
    rng = np.random.default_rng([seed, 77, rep, n, M, COVER_CASES.index(case)])
    sampler = _narrow_mode_sampler() if case == "narrow_mode" else make_case(case)[0]
    u = sampler(n, rng)
    pri = rng.uniform(size=M)
    return dict(case=case, n=n, M=M, rep=rep,
                **{f"B{B}": not inf.coverage_check(u, pri, intervals=B)["covered"] for B in BS})


def section_b(reps, seed, pool):
    jobs = [(c, n, M, k, seed) for c in COVER_CASES for n in NS for M in (1000, 10000, 100000) for k in range(reps)]
    rows = list(pool.map(_one_cover, jobs, chunksize=64))
    out = []
    for c in COVER_CASES:
        for n in NS:
            for M in (1000, 10000, 100000):
                rr = [r for r in rows if (r["case"], r["n"], r["M"]) == (c, n, M)]
                out.append(dict(case=c, n=n, M=M, **{f"B{B}": float(np.mean([r[f"B{B}"] for r in rr])) for B in BS}))
    return out


# ---------------------------------------------------------------------------------------------------------------
# C. conditional lower bound on a far-tail posterior (the arm A mass-contrast situation, in prior-sd units)
# ---------------------------------------------------------------------------------------------------------------
def _one_tail(args):
    rep, seed, M, conf = args
    inf = load()
    rng = np.random.default_rng([seed, 99, rep, M])
    mu, sd = 5.3 / 0.78, 0.3 / 0.78                                   # posterior in prior-sd units, prior N(0, 1)
    true = (np.log(1 / sd) + (sd ** 2 + mu ** 2) / 2 - 0.5) / LN2
    post = rng.normal(mu, sd, 4096)
    pri = rng.normal(size=M)
    r = inf.kl_to_prior_1d(post, prior_draws=pri, coverage_intervals=2, confidence=conf)
    return dict(rep=rep, M=M, true=true, status=r["status"], lb=r["lower_bound_bits"])


def section_c(reps, seed, pool, conf=0.95):
    out = []
    for M in (1000, 10000):
        rows = list(pool.map(_one_tail, [(k, seed, M, conf) for k in range(reps)]))
        lb = np.array([r["lb"] for r in rows])
        out.append(dict(M=M, true=rows[0]["true"], unresolved=float(np.mean([r["status"] == "unresolved" for r in rows])),
                        lb_median=float(np.nanmedian(lb)), lb_below_true=float(np.mean(lb[np.isfinite(lb)] <= rows[0]["true"])),
                        confidence=conf))
    return out


# ---------------------------------------------------------------------------------------------------------------
# D. Dirichlet prior-side spread vs the actual spread over independent prior-draw sets (posterior sample fixed)
# ---------------------------------------------------------------------------------------------------------------
D_CASES = ["beta(20,40)", "normal_sd0.01", "normal_sd0.001", "bimodal"]


def _one_prior_spread(args):
    case, M, est, bins, seed = args
    inf = load()
    rng = np.random.default_rng([seed, 5, D_CASES.index(case), M])
    u = make_case(case)[0](4096, rng)
    actual = []
    for k in range(100):
        pri = rng.uniform(size=M)
        actual.append(inf.kl_to_prior_1d(u, prior_draws=pri, estimator=est, bins=bins, half_split=False)["bits"])
    pri = rng.uniform(size=M)
    r = inf.kl_to_prior_1d(u, prior_draws=pri, estimator=est, bins=bins, half_split=False, prior_spread=100, seed=seed)
    return dict(case=case, M=M, estimator=f"{est}/{bins}", actual_sd=float(np.nanstd(actual, ddof=1)),
                actual_mean=float(np.nanmean(actual)), dirichlet_sd=r["prior_spread_sd"], one_estimate=r["bits"])


def section_d(seed, pool):
    jobs = [(c, M, e, b, seed) for c in D_CASES for M in (1000, 10000) for e, b in ESTIMATORS[:2]]
    return list(pool.map(_one_prior_spread, jobs))


# ---------------------------------------------------------------------------------------------------------------
def fmt_table(rows, cols, floatfmt="{:.4g}"):
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join(floatfmt.format(r[c]) if isinstance(r[c], float) else str(r[c])
                                       for c in cols) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261217)
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    with ProcessPoolExecutor(a.workers) as pool:
        A = section_a(a.reps, a.seed, pool)
        B = section_b(a.reps, a.seed, pool)
        C = section_c(a.reps, a.seed, pool)
        D = section_d(a.seed, pool)
    text = ["## A. Known answers (bits; over replicates)",
            fmt_table(A, ["case", "n", "prior", "estimator", "true", "mean", "bias", "sd", "rmse", "unresolved",
                          "half_split_rms", "gauss_mean", "gauss_above_true"]),
            "\n## B. Coverage check: fraction unresolved, by equal-posterior-mass intervals B",
            fmt_table(B, ["case", "n", "M"] + [f"B{B}" for B in BS]),
            "\n## C. Conditional lower bound, far-tail posterior (prior N(0,1), posterior N(6.79, 0.385))",
            fmt_table(C, ["M", "true", "unresolved", "lb_median", "lb_below_true", "confidence"]),
            "\n## D. Prior-side spread: Dirichlet propagation vs actual over 100 prior-draw sets (n = 4096)",
            fmt_table(D, ["case", "M", "estimator", "actual_mean", "actual_sd", "dirichlet_sd", "one_estimate"])]
    text = "\n".join(text)
    print(text)
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        with open(os.path.join(a.out, "information_gain_validation.md"), "w") as f:
            f.write(text + "\n")
        with open(os.path.join(a.out, "information_gain_validation.json"), "w") as f:
            json.dump(dict(A=A, B=B, C=C, D=D, reps=a.reps, seed=a.seed), f, indent=1, default=float)


if __name__ == "__main__":
    sys.exit(main())
