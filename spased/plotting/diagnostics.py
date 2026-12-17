"""Figures of the methods' diagnostics: the emulator's accuracy and the sampler's ladder and adaptation."""

import matplotlib.pyplot as plt
import numpy as np

from ._common import _MAX_COLS

__all__ = ["plot_emulator_histograms", "plot_ladder", "plot_rounds"]


def plot_emulator_histograms(random, band_names, max_relative=None, max_noise=None):
    """Per-band distribution of the emulator's error on independent
    validation states: ``100 (emulated - reference) / reference`` where the
    reference flux is at least 1 sigma (top), and ``(emulated - reference) /
    sigma`` where it is below 10 sigma (bottom; percentages are unstable
    there). Zero and the configured accuracy requirement are marked; the
    median and 95th percentile of the absolute error are annotated."""
    ref = np.asarray(random["reference"], float)
    emu = np.asarray(random["emulated"], float)
    sig = np.asarray(random["band_noise"], float)
    nb = ref.shape[1]
    ncols = min(nb, _MAX_COLS)
    nrows = int(np.ceil(nb / ncols))
    fig, axes = plt.subplots(2 * nrows, ncols, figsize=(2.6 * ncols, 4.4 * nrows), squeeze=False)
    verdict = []
    for b in range(nb):
        r, c = divmod(b, ncols)
        a_top, a_bot = axes[2 * r, c], axes[2 * r + 1, c]
        meas = ref[:, b] >= sig[b]
        pct = 100.0 * (emu[meas, b] - ref[meas, b]) / ref[meas, b]
        faint = ref[:, b] < 10 * sig[b]
        nz = (emu[faint, b] - ref[faint, b]) / sig[b]
        ok = True
        for ax, x, unit, req in ((a_top, pct, "%", None if max_relative is None
                                  else 100 * max_relative),
                                 (a_bot, nz, "σ", max_noise)):
            if x.size:
                lim = max(np.percentile(np.abs(x), 99.5), 1e-6)
                ax.hist(np.clip(x, -lim, lim), bins=60, color="0.4")
                med, p95 = np.median(np.abs(x)), np.percentile(np.abs(x), 95)
                ax.text(0.97, 0.95, f"|med| {med:.2g}{unit}\n|p95| {p95:.2g}{unit}",
                        transform=ax.transAxes, ha="right", va="top", fontsize=6.5)
                if req is not None:
                    for sgn in (-1, 1):
                        ax.axvline(sgn * req, color="r", ls="--", lw=0.8)
                    ok = ok and p95 <= req
            else:
                ax.text(0.5, 0.5, "no points in this range", ha="center", transform=ax.transAxes,
                        fontsize=7)
            ax.axvline(0, color="k", lw=0.8)
            ax.tick_params(labelsize=7)
        a_top.set_title(f"{band_names[b]} ({'pass' if ok else 'FAIL'})", fontsize=8,
                        color="k" if ok else "r")
        a_top.set_xlabel("100 (emu - ref) / ref  [ref ≥ 1σ]", fontsize=7)
        a_bot.set_xlabel("(emu - ref) / σ  [ref < 10σ]", fontsize=7)
        verdict.append(ok)
    for k in range(nb, nrows * ncols):
        r, c = divmod(k, ncols)
        axes[2 * r, c].set_visible(False)
        axes[2 * r + 1, c].set_visible(False)
    fig.suptitle(f"Emulator vs full spectral model on {ref.shape[0]} independent states "
                 "(uniform over the prior box); red: accuracy requirement", fontsize=9)
    fig.tight_layout()
    return fig, verdict


def plot_ladder(betas, rejection=None, acceptance=None, title=None):
    """A tempering ladder: the inverse temperatures (log scale) by rung with the cumulative swap rejection
    (the communication barrier Lambda along the ladder) and, per rung, the local acceptance of the moves."""
    betas = np.asarray(betas, float)
    k = 1 + (rejection is not None) + (acceptance is not None)
    fig, axes = plt.subplots(k, 1, sharex=True, figsize=(7, 1.8 * k + 0.6), squeeze=False)
    r = np.arange(len(betas))
    ax = axes[0, 0]
    ax.semilogy(r[1:], betas[1:], "o-", ms=2.5, lw=0.8, color="k")
    ax.set_ylabel("beta", fontsize=8)
    row = 1
    if rejection is not None:
        rej = np.asarray(rejection, float)
        ax = axes[row, 0]
        ax.step(r[1:], np.cumsum(rej), where="post", color="C0", lw=0.9)
        ax.set_ylabel("cumulative\nrejection (Lambda)", fontsize=8)
        ax2 = ax.twinx()
        ax2.plot(r[1:] - 0.5, rej, ".", ms=3, color="C1")
        ax2.set_ylabel("pair rejection", fontsize=8, color="C1")
        ax2.tick_params(labelsize=7)
        row += 1
    if acceptance is not None:
        ax = axes[row, 0]
        ax.plot(r[1:], np.asarray(acceptance, float)[1:], "o-", ms=2.5, lw=0.8, color="C2")
        ax.set_ylim(0, 1.02)
        ax.set_ylabel("local acceptance", fontsize=8)
    for a in axes[:, 0]:
        a.tick_params(labelsize=7)
    axes[-1, 0].set_xlabel("rung")
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig


def plot_rounds(rounds, title=None):
    """The adaptation rounds of a tempering warmup: the number of rungs and the estimated communication barrier
    Lambda per round (``rounds``: dicts with ``round``, ``N`` and ``Lambda``)."""
    rd = [r for r in rounds if r.get("Lambda") is not None]
    fig, ax = plt.subplots(figsize=(5.5, 2.6))
    if rd:
        x = [r["round"] for r in rd]
        ax.plot(x, [r["N"] for r in rd], "o-", color="k", ms=3, label="rungs N")
        ax2 = ax.twinx()
        ax2.plot(x, [r["Lambda"] for r in rd], "s--", color="C0", ms=3, label="Lambda")
        ax2.set_ylabel("Lambda", color="C0", fontsize=8)
        ax2.tick_params(labelsize=7)
    ax.set_xlabel("warmup round")
    ax.set_ylabel("rungs N", fontsize=8)
    ax.tick_params(labelsize=7)
    if title:
        ax.set_title(title, fontsize=9)
    fig.tight_layout()
    return fig
