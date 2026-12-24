"""
assessment.py -- what a fit supports, quantity by quantity (numpy only).

A fit can be informative for some quantities and unresolved for others: morphology, source position, stellar mass
and star formation history can have very different correlation times. :func:`quantity_assessment` gives, per named
physical quantity, its posterior median and 16-84% interval, the autocorrelation time of its trace by three
estimators, the effective sample size from the largest, and whether the correlation time is resolved
(:data:`spased.inference.autocorr.RESOLUTION_RULE`). There are no quality labels beyond "resolved" /
"unresolved": how many effective samples a science question needs is the user's call.

Traces are taken over every production sweep when the sampler recorded the quantity; otherwise the quantity is
evaluated on the kept states (one every ``keep_every`` sweeps), and its correlation time is converted to sweeps.
"""

import numpy as np

from ..inference.autocorr import assess_trace, RESOLUTION_RULE

__all__ = ["quantity_assessment", "unresolved", "RESOLUTION_RULE"]


def _quantiles(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan, np.nan, np.nan
    q = np.percentile(x, [16, 50, 84])
    return float(q[1]), float(q[0]), float(q[2])


def quantity_assessment(sample_set, quantities, model=None, include_V=True):
    """Rows (dicts) per quantity: ``quantity``, ``label``, ``units``, ``median``, ``q16``, ``q84``, ``n`` (values
    in the trace), ``spacing`` (sweeps between them), ``tau_sweeps`` (largest autocorrelation time, in sweeps),
    ``ess``, ``resolved``, ``reason``, ``source``.

    ``quantities``: resolved :class:`~spased.fitting.quantities.Quantity` objects. Those the sampler recorded are
    read from the traces; the others are evaluated on the kept states with ``model``."""
    rows = []
    kept = None
    spacing_kept = 1
    if sample_set.sweep is not None and len(sample_set.sweep) > 1:
        d = np.diff(np.asarray(sample_set.sweep))
        spacing_kept = int(np.median(d)) if d.size else 1
    for q in quantities:
        if q.name in sample_set.traces:
            x, spacing, source = sample_set.traces[q.name], 1, "every production sweep"
        else:
            if model is None:
                continue
            if kept is None:
                from .quantities import evaluate_quantities
                kept = {qq.name: v for qq, v in zip(quantities, evaluate_quantities(
                    model, quantities, np.asarray(sample_set.theta, float)).T)}
            x, spacing, source = kept[q.name], spacing_kept, f"kept states (every {spacing_kept} sweeps)"
        rows.append(_row(q.name, q.label, q.units, sample_set.by_chain(x), spacing, source))
    if include_V and "V" in sample_set.traces:
        rows.append(_row("V", "V = ln L (+ ln p - ln q)", "nats", sample_set.by_chain(sample_set.traces["V"]), 1,
                         "every production sweep"))
    return rows


def _row(name, label, units, x, spacing, source):
    a = assess_trace(x)
    med, lo, hi = _quantiles(x)
    return {"quantity": name, "label": label, "units": units, "median": med, "q16": lo, "q84": hi, "n": a["n"],
            "spacing": int(spacing), "tau_sweeps": a["tau_max"] * spacing if np.isfinite(a["tau_max"]) else np.nan,
            "tau_geyer": a["tau_geyer"], "tau_tukey_hanning": a["tau_tukey_hanning"],
            "tau_batch_means": a["tau_batch_means"], "ess": a["ess"], "resolved": bool(a["resolved"]),
            "reason": a["reason"], "source": source}


def unresolved(rows, include_V=False):
    """Names of the unresolved quantities."""
    return [r["quantity"] for r in rows if not r["resolved"] and (include_V or r["quantity"] != "V")]
