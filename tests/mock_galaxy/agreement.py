"""Do independent runs of the same fit agree closely enough? (user, 2026-12-22; replaces the R-hat < 1.01 rule)

Every quantity's draws from all runs are ranked together and turned into normal scores (as R-hat does: no assumption on the
shape, tails tamed). For each pair of runs, in units of the runs' own spread:

    centre   difference of the means                   limit CENTRE = 0.5 posterior sd
    width    ratio of the standard deviations          limit WIDTH = 1.3 (30%)

each with a Monte Carlo error from the correlation time of its own series, estimated on all runs together. A quantity reads
    DISAGREE    a difference exceeds its limit beyond its error (3 sigma for the whole table of quantities and pairs)
    agree       every difference plus 2 errors stays below its limit
    unresolved  otherwise, and whenever the correlation times still grow with the batch length: the errors are then too
                small to trust (without this, correct runs of ~4 independent draws were called DISAGREE in a third of tables)
The runs DISAGREE if any quantity does, agree if all do. Differences too small to matter never count as a failure.

Simulated chains, 16 quantities, 4 or 2 runs (2026-12-22; tests/misc/agreement_rule.py): correct runs of 50 or
more independent draws were never called DISAGREE (3,000 tables; with fewer than 10 draws, in up to 6%); runs off by 1 sd or more, half as
wide, stuck partway or missing a second solution never agreed (7,000). Correct runs need about 200 independent draws each to agree half the time or more, 300-400 to do so nine times in ten.
Agreement cannot show an error that all runs share.
"""
import itertools

import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import rankdata

CENTRE, WIDTH = 0.5, 1.3                # the user's limits, 2026-12-22
SIGMA, Z_AGREE, MIN_BATCHES = 3.0, 2.0, 8


def _correlation_time(S):
    """(tau, settled) of series ``S`` (runs, draws), averaged over the runs; settled: no growth beyond noise over the last
    fourfold increase of the batch length."""
    from spased.dev.nrpt_physical import tau_profile
    p = tau_profile(S, min_batches=MIN_BATCHES)
    t, m = p["tau"], p["batches"]
    settled = (len(t) >= 3 and np.all(np.isfinite(t[-3:]))
               and t[-1] <= t[-3] * (1 + SIGMA * np.sqrt(2 / (len(S) * (m[-1] - 1)))))
    return max(p["tau_max"], 0.5), bool(settled)


def compare(X):
    """One quantity, ``X`` (runs, draws): every pair's centre difference and |ln width ratio| with their errors, whether the
    correlation times have settled, and the independent draws per run."""
    X = np.asarray(X, np.float64)
    R, n = X.shape
    Z = ndtri((rankdata(X).reshape(R, n) - 0.375) / (X.size + 0.25))
    m, s = Z.mean(1), Z.std(1, ddof=1)
    if not np.all(s > 0):                                            # a run that never moved
        one = np.ones(1)
        return {"centre": np.inf * one, "centre_err": 0 * one, "width": np.inf * one, "width_err": 0 * one,
                "settled": False, "draws": 0.0}
    sd = np.sqrt(np.mean(s ** 2))
    U = (Z - m[:, None]) / s[:, None]
    W = 0.5 * (U ** 2 - 1)                                           # how each draw moves ln(standard deviation)
    (tc, ok_c), (tw, ok_w) = _correlation_time(U), _correlation_time(W)
    i, j = np.array(list(itertools.combinations(range(R), 2))).T
    ec, ew = s / sd * np.sqrt(2 * tc / n), W.std(1) * np.sqrt(2 * tw / n)
    return {"centre": np.abs(m[i] - m[j]) / sd, "centre_err": np.hypot(ec[i], ec[j]),
            "width": np.abs(np.log(s[i] / s[j])), "width_err": np.hypot(ew[i], ew[j]),
            "settled": ok_c and ok_w, "draws": n / (2 * tc)}


def judge(quantities):
    """``{name: X (runs, draws)}`` -> ``(verdict, {name: comparison with its "reading"})``."""
    out = {k: compare(X) for k, X in quantities.items()}
    z = -ndtri(ndtr(-SIGMA) / sum(2 * len(c["centre"]) for c in out.values()))
    for c in out.values():
        wrong = (np.any(c["centre"] - z * c["centre_err"] > CENTRE) or np.any(c["width"] - z * c["width_err"] > np.log(WIDTH)))
        close = (np.all(c["centre"] + Z_AGREE * c["centre_err"] < CENTRE)
                 and np.all(c["width"] + Z_AGREE * c["width_err"] < np.log(WIDTH)))
        c["reading"] = "unresolved" if not c["settled"] else "DISAGREE" if wrong else "agree" if close else "unresolved"
        c["why"] = ("" if c["reading"] != "unresolved" else "too few draws" if c["settled"] else
                    "large gap, still drifting or stuck" if wrong else "still drifting or stuck")
    v = [c["reading"] for c in out.values()]
    return "DISAGREE" if "DISAGREE" in v else "agree" if all(x == "agree" for x in v) else "unresolved", out
