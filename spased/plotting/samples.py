"""Figures of samples: weighted corner plots, traces against sampler steps, pair plots by group, and estimates
across sampling windows. Weighted summaries use :func:`spased.utils.stats.weighted_quantile`."""

import matplotlib.pyplot as plt
import numpy as np

from ..utils.stats import weighted_quantile, normalize_weights

__all__ = ["plot_corner", "plot_traces", "plot_pairs", "plot_stability"]


def _weighted_hist(x, w, bins, rng):
    h, e = np.histogram(x, bins=bins, range=rng, weights=w)
    return h, e


def plot_corner(X, labels, weights=None, ranges=None, prior_ranges=None, markers=None,
                title=None, max_points=20000, seed=0):
    """Weighted corner plot of a few physical quantities.

    Diagonal: weighted histograms with the median and 16–84% interval
    (titles); a note flags weight accumulating at a prior boundary
    (``prior_ranges``). Off-diagonal: weighted 2D histograms with 68% / 95%
    contours. ``markers``: ``{label: (k,) values or (m, k)}`` points drawn
    on every panel (e.g. selected starts)."""
    X = np.asarray(X, float)
    n, k = X.shape
    w = normalize_weights(weights, n)
    if n > max_points:
        idx = np.random.default_rng(seed).choice(n, max_points, replace=False, p=w)
        X, w = X[idx], np.full(max_points, 1.0 / max_points)
    if ranges is None:
        q = weighted_quantile(X, [0.002, 0.998], w)
        ranges = [(q[0, j], q[1, j]) if q[1, j] > q[0, j] else (q[0, j] - 1, q[0, j] + 1)
                  for j in range(k)]
    fig, axes = plt.subplots(k, k, figsize=(2.2 * k + 0.6, 2.2 * k + 0.6), squeeze=False)
    notes = []
    for i in range(k):
        for j in range(k):
            ax = axes[i, j]
            if j > i:
                ax.set_visible(False)
                continue
            if i == j:
                h, e = _weighted_hist(X[:, i], w, 40, ranges[i])
                ax.stairs(h, e, color="k")
                q = weighted_quantile(X[:, i], [0.16, 0.5, 0.84], w)[:, ]
                for v in q:
                    ax.axvline(v, color="C0", ls="--", lw=0.8)
                ax.set_title(f"{q[1]:.3g} (+{q[2] - q[1]:.2g} / −{q[1] - q[0]:.2g})", fontsize=7)
                ax.set_yticks([])
                if prior_ranges is not None and prior_ranges[i] is not None:
                    a, b = prior_ranges[i]
                    span = (b - a) if np.isfinite(b - a) else np.inf
                    if np.isfinite(span):
                        edge = w[(X[:, i] < a + 0.01 * span) | (X[:, i] > b - 0.01 * span)].sum()
                        for v in (a, b):
                            ax.axvline(v, color="r", lw=0.8)
                        if edge > 0.05:
                            notes.append(f"{labels[i]}: {100 * edge:.0f}% of the weight within 1% "
                                         "of a prior bound")
            else:
                H, xe, ye = np.histogram2d(X[:, j], X[:, i], bins=30,
                                           range=[ranges[j], ranges[i]], weights=w)
                ax.imshow(H.T, origin="lower", extent=[xe[0], xe[-1], ye[0], ye[-1]],
                          aspect="auto", cmap="Greys")
                flat = np.sort(H.ravel())[::-1]
                cum = np.cumsum(flat) / max(flat.sum(), 1e-300)
                levels = sorted({flat[min(np.searchsorted(cum, p), len(flat) - 1)]
                                 for p in (0.95, 0.68)})
                if len(levels) == 2 and levels[0] < levels[1]:
                    ax.contour(0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1]), H.T,
                               levels=levels, colors="C0", linewidths=0.8)
                if markers:
                    for lab, pts in markers.items():
                        P = np.atleast_2d(pts)
                        ax.plot(P[:, j], P[:, i], "x", ms=5, label=lab)
            if i == k - 1:
                ax.set_xlabel(labels[j], fontsize=8)
            else:
                ax.set_xticklabels([])
            if j == 0 and i > 0:
                ax.set_ylabel(labels[i], fontsize=8)
            elif j > 0:
                ax.set_yticklabels([])
            ax.tick_params(labelsize=7)
    if markers and k > 1:
        axes[1, 0].legend(fontsize=6)
    if title or notes:
        fig.suptitle((title or "") + ("\n" + "; ".join(notes) if notes else ""), fontsize=9)
    fig.tight_layout()
    return fig


def plot_traces(x, values, labels, chi2_per_pixel=None, failures=None, marks=None,
                xlabel="completed step", title=None, series=None):
    """Traces of physical quantities (one panel each) against step or time,
    with an optional χ²/pixel panel (total image χ² over the used pixels,
    not a reduced χ²; an array per step or ``(steps, values)`` for a
    subset), numerical-failure markers and vertical lines at adaptation
    changes. ``series``: optional labels of separate full-run repetitions
    or chains (one colour each; named in the legend up to ten)."""
    values = np.atleast_2d(np.asarray(values, float))
    k = values.shape[1]
    extra = chi2_per_pixel is not None
    fig, axes = plt.subplots(k + extra, 1, sharex=True, figsize=(8, 1.6 * (k + extra) + 0.6),
                             squeeze=False)
    x = np.asarray(x, float)
    names = [] if series is None else list(np.unique(series))
    named = 0 < len(names) <= 10
    groups = [(None, np.ones(len(x), bool))] if series is None else [
        (s if named else None, np.asarray(series) == s) for s in names]
    for j in range(k):
        ax = axes[j, 0]
        for lab, sel in groups:
            ax.plot(x[sel], values[sel, j], lw=0.7, label=lab)
        ax.set_ylabel(labels[j], fontsize=8)
        ax.tick_params(labelsize=7)
        if failures is not None and np.any(failures):
            f = np.asarray(failures, bool)
            ax.plot(x[f], values[f, j], "rx", ms=4, label="numerical failure")
    if extra:
        ax = axes[k, 0]
        if isinstance(chi2_per_pixel, tuple):          # evaluated at a subset of steps
            ax.plot(chi2_per_pixel[0], chi2_per_pixel[1], ".-", lw=0.7, ms=2, color="k")
        else:
            ax.plot(x, chi2_per_pixel, lw=0.7, color="k")
        ax.set_ylabel("χ²/pixel", fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in axes[:, 0]:
        for m in (marks or []):
            ax.axvline(m, color="0.6", lw=0.6, ls=":")
    axes[-1, 0].set_xlabel(xlabel)
    if named or (failures is not None and np.any(failures)):
        axes[0, 0].legend(fontsize=7)
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig


def plot_pairs(X, labels, groups, title=None, group_names=None, max_points=5000, seed=0):
    """Pair plot of physical quantities coloured by candidate solution."""
    X = np.asarray(X, float)
    groups = np.asarray(groups)
    if len(X) > max_points:
        idx = np.random.default_rng(seed).choice(len(X), max_points, replace=False)
        X, groups = X[idx], groups[idx]
    k = X.shape[1]
    fig, axes = plt.subplots(k, k, figsize=(2.1 * k + 0.6, 2.1 * k + 0.6), squeeze=False)
    ug = [g for g in np.unique(groups) if g >= 0] if groups.dtype.kind in "iu" else \
        list(np.unique(groups))
    for i in range(k):
        for j in range(k):
            ax = axes[i, j]
            if j > i:
                ax.set_visible(False)
                continue
            for c, g in enumerate(ug):
                sel = groups == g
                name = group_names.get(g, g) if group_names else g
                if i == j:
                    ax.hist(X[sel, i], bins=30, histtype="step", color=f"C{c}", density=True,
                            label=str(name))
                else:
                    ax.plot(X[sel, j], X[sel, i], ".", ms=1.5, color=f"C{c}", alpha=0.5)
            if i == k - 1:
                ax.set_xlabel(labels[j], fontsize=8)
            if j == 0 and i > 0:
                ax.set_ylabel(labels[i], fontsize=8)
            ax.tick_params(labelsize=7)
    axes[0, 0].legend(fontsize=7, title="candidate", title_fontsize=7)
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig


def plot_stability(window_centers, medians, errors, labels, probability=None, title=None):
    """Estimates of each quantity in consecutive eligible windows (and
    independent repetitions) with error bars; optional region probabilities
    against sampling time (``probability``: ``{"t", "p" (n_t, n_regions),
    "lo", "hi", "names"}``)."""
    medians = np.atleast_2d(np.asarray(medians, float))
    errors = np.atleast_2d(np.asarray(errors, float))
    k = medians.shape[1]
    extra = probability is not None
    fig, axes = plt.subplots(k + extra, 1, sharex=False, figsize=(7, 1.5 * (k + extra) + 0.6),
                             squeeze=False)
    for j in range(k):
        ax = axes[j, 0]
        ax.errorbar(window_centers, medians[:, j], yerr=errors[:, j], fmt="o-", ms=3, lw=0.8)
        ax.set_ylabel(labels[j], fontsize=8)
        ax.tick_params(labelsize=7)
    axes[k - 1, 0].set_xlabel("eligible sampling window (time order)")
    if extra:
        ax = axes[k, 0]
        t = np.asarray(probability["t"], float)
        P = np.asarray(probability["p"], float)
        for r in range(P.shape[1]):
            ax.plot(t, P[:, r], "o-", ms=3, label=str(probability["names"][r]))
            if "lo" in probability:
                ax.fill_between(t, np.asarray(probability["lo"])[:, r],
                                np.asarray(probability["hi"])[:, r], alpha=0.2)
        ax.set_ylim(0, 1)
        ax.set_ylabel("region probability", fontsize=8)
        ax.set_xlabel("fraction of the production window used")
        ax.legend(fontsize=7)
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig
