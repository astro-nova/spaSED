"""
tuning.py -- Buchholz, Chopin & Jacob (2021) pilot tuning of HMC step size and length (numpy only).

The pilot draws ``eps ~ U(0, eps_max)`` and ``L ~ U{1..L_max}`` for one transition each and scores them;
:func:`pretune_update` turns the pilot into a categorical (eps, L) distribution and the next pilot's ranges
(Algorithm 6, following the authors' ``hsmc`` code where the paper is ambiguous). Copied unchanged from
``spased.dev.smc_mutation``.
"""

import dataclasses

import numpy as np

from .errors import SamplerStop

__all__ = ["PilotRule", "median_regression_slope", "pretune_update", "pilot_step_limit",
           "limit_step_distribution"]


@dataclasses.dataclass(frozen=True)
class PilotRule:
    """The pilot rule's published settings (sources: Buchholz et al. 2021 paper and ``hsmc`` code; the same
    defaults as ``spased.dev.smc_mutation.SMCSettings``): first pilot range ``epsilon_initial`` 0.1 and
    ``L_max_initial`` 100 (paper); acceptance target 0.9 (paper and code); ``L_max`` moves by ``L_max_step`` 5
    when the selected mass at ``L_max`` is above ``L_max_upper_fraction`` 0.1 or below ``L_max_lower_fraction``
    0.05 (code)."""

    epsilon_initial: float = 0.1
    target_acceptance: float = 0.9
    L_max_initial: int = 100
    L_max_step: int = 5
    L_max_upper_fraction: float = 0.1
    L_max_lower_fraction: float = 0.05


def median_regression_slope(x, y):
    """Slope b of the median (least absolute deviation) regression ``y ~ b x`` without intercept, x >= 0: the
    weighted median of ``y / x`` with weights ``x`` (rows with x = 0 carry no information)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = (x > 0) & np.isfinite(y)
    if not ok.any():
        return np.nan
    r, w = y[ok] / x[ok], x[ok]
    o = np.argsort(r)
    c = np.cumsum(w[o])
    return float(r[o][np.searchsorted(c, 0.5 * c[-1])])


def pretune_update(eps, L, dH, acc_prob, jump2, L_max, s):
    """Buchholz et al. (2021) Algorithm 6 from one pilot transition per chain: returns ``(dist, info)`` with the
    categorical (eps, L) distribution ``dist = {"eps", "L", "p"}`` and the next eps* and L_max in ``info``. ``s``:
    any object with the :class:`PilotRule` fields. Raises :class:`SamplerStop` when every score is zero or
    non-finite."""
    eps, L = np.asarray(eps, float), np.asarray(L, int)
    target = abs(np.log(s.target_acceptance))
    absE = np.where(np.isfinite(dH), np.abs(dH), 1e6)
    absE = np.clip(absE, 0.0, 1e6)
    b = median_regression_slope(eps ** 2, absE)
    eps_reg = float(np.sqrt(target / b)) if np.isfinite(b) and b > 0 else np.inf
    below = absE < target
    eps_emp = float(eps[below].max()) if below.any() else float(eps.max())
    eps_next = max(eps_reg, eps_emp) if np.isfinite(eps_reg) else eps_emp
    with np.errstate(invalid="ignore", over="ignore"):              # inf jump x zero acceptance -> score 0
        score = np.asarray(jump2, float) * np.clip(np.asarray(acc_prob, float), 0.0, 1.0) / L
    score = np.where(np.isfinite(score) & (score > 0), score, 0.0)
    tot = score.sum()
    if not tot > 0:
        raise SamplerStop("pretuning failed: every pilot score is zero or non-finite (incomplete calibration)")
    p = score / tot
    at_max = float(p[L == L_max].sum())
    L_next = int(L_max)
    if at_max > s.L_max_upper_fraction:
        L_next = L_max + int(s.L_max_step)
    elif at_max < s.L_max_lower_fraction and L_max - int(s.L_max_step) >= 1:
        L_next = L_max - int(s.L_max_step)
    info = {"slope": b, "eps_regression": eps_reg, "eps_empirical": eps_emp, "eps_next": float(eps_next),
            "L_max": int(L_max), "L_max_next": L_next, "mass_at_L_max": at_max,
            "pilot_acceptance": float(np.mean(np.clip(acc_prob, 0, 1))),
            "pilot_zero_scores": int(np.sum(score == 0)),
            "selected_mean_eps": float(p @ eps), "selected_mean_L": float(p @ L)}
    return {"eps": eps, "L": L, "p": p}, info


def pilot_step_limit(eps, energy_divergent):
    """``step_limit="pilot_divergence"``: the largest pilot step below the smallest pilot step whose transition had
    an energy divergence. None when no pilot transition diverged. Raises :class:`SamplerStop` when the smallest
    pilot step diverged."""
    eps = np.asarray(eps, float)
    div = np.asarray(energy_divergent, bool)
    if not div.any():
        return None
    e_div = float(eps[div].min())
    below = eps < e_div
    if not below.any():
        raise SamplerStop(f"step limit: the smallest pilot step ({e_div:.3g}) had an energy divergence; no smaller "
                          "observed step (incomplete calibration)")
    return float(eps[below].max())


def limit_step_distribution(dist, eps_s):
    """Every (eps, L) of ``dist`` with eps > eps_s becomes (T / L', L') with T = eps L and L' = ceil(T / eps_s):
    the integration time is kept, the step is at most eps_s; entries with eps <= eps_s and the probabilities are
    unchanged."""
    eps, L = np.asarray(dist["eps"], float), np.asarray(dist["L"], int)
    over = eps > eps_s
    T = eps * L
    L2 = np.where(over, np.ceil(T / eps_s).astype(int), L)
    eps2 = np.where(over, T / L2, eps)
    return {"eps": eps2, "L": L2, "p": np.asarray(dist["p"], float)}
