# TNG origin-memory check on the finished physical-kernel NRPT run (user 2026-11-23, after the exchange on whether the
# old "regions" were a property of the old sampler coordinates / metric). CPU, seconds; no new sampling.
# Benchmark (CLAUDE.md benchmark rule: evaluation only, nothing here is an input to any method): the historical TNG
# result (history §3.3, old coordinates, fixed-beta batched NUTS from 4 optima): at beta 0.1 and 0.01 R-hat ~ 2 with
# old/clear and young/dusty states coexisting; at beta = 1 one region (R-hat 1.05). Historical beta = 1 regions (§3.2):
# A tage ~1.5, dust2 ~2 (young/dusty); B tage ~7.8, dust2 ~0.3, logmass +0.35 dex (old/clear). That was an earlier fit
# set-up; values are context, not labels.
# Questions: (1) at the rungs with 0.01 <= beta <= 0.1, do both states appear in the production samples? (2) do the
# replicas carry memory there (a replica in one state stays in it), or do they switch within the run?
# Pre-stated reading:
#   both states present AND short replica memory (half-split correlation across replicas within ~2/sqrt(n) of 0,
#     path autocorrelation gone well inside 1,024 sweeps) -> the current kernel + NRPT moves between the benchmark's
#     states at the intermediate betas: evidence that the old separation was (at least partly) a property of the old
#     sampler, on TNG, for this one run from one start;
#   both present AND long memory -> the states persist as separate under the current kernel (the weighting problem is
#     real on a real image);
#   one state only -> inconclusive (lost vs merged cannot be told apart from one start).
# Mechanics: S[t, k] is the summary of the state at rung k after sweep t's swaps, rep[t, k] the replica holding it.
# Summaries are standardized per rung (removes the beta trend), then followed along each replica's path. Rung 0 is a
# fresh exact draw of q every sweep, so a replica visiting rung 0 loses its memory by construction (real mixing).
# Needs: N_PATH (nrpt_physical_cell.py [N0]); `target` (smc_standalone_toy_cell.py [S0]) for the summary names.
import numpy as np
from spased.dev import nrpt_physical as nr

# %% [O0] load
st_o = nr.load_checkpoint(N_PATH)
b_o = np.asarray(st_o["betas"], np.float64)
S_o = np.stack(st_o["prod"]["S"]).astype(np.float64)                     # (T, N, n_summ)
rep_o = np.stack(st_o["prod"]["rep"]).astype(np.int64)                   # (T, N): rung -> replica
T_o, N_o, Q_o = S_o.shape
names_o = nr.summary_names(target) if "target" in globals() else [f"s{q}" for q in range(Q_o)]
assert len(names_o) == Q_o, "summary names do not match the checkpoint (wrong target?)"
mu_o, sd_o = S_o.mean(axis=0), S_o.std(axis=0, ddof=1)
Z_o = (S_o - mu_o) / np.where(sd_o > 0, sd_o, np.nan)                    # per-rung standardized
pos_o = np.argsort(rep_o, axis=1)                                         # (T, n_rep): replica -> rung
Zp_o = np.take_along_axis(Z_o, pos_o[:, :, None], axis=1)                 # (T, n_rep, Q): along replica paths
W_o = np.where((b_o >= 0.01) & (b_o <= 0.1))[0]
print(f"[O0] {T_o} production sweeps, {N_o} rungs, {Q_o} summaries; window rungs {W_o.min()}-{W_o.max()} "
      f"(beta {b_o[W_o.min()]:.3g}-{b_o[W_o.max()]:.3g}, {len(W_o)} rungs)")
lo_hi = np.array([[pos_o[:, i].min(), pos_o[:, i].max()] for i in range(N_o)])
print(f"[O0] replica travel in production: rungs spanned median {np.median(lo_hi[:, 1] - lo_hi[:, 0]):.0f} "
      f"(10-90%: {np.percentile(lo_hi[:, 1] - lo_hi[:, 0], 10):.0f}-{np.percentile(lo_hi[:, 1] - lo_hi[:, 0], 90):.0f}"
      f" of {N_o}); replicas that visited rung 0: {int(np.sum(lo_hi[:, 0] == 0))}, the cold rung: "
      f"{int(np.sum(lo_hi[:, 1] == N_o - 1))}, both: {int(np.sum((lo_hi[:, 0] == 0) & (lo_hi[:, 1] == N_o - 1)))}")

# %% [O1] do both states appear at the window rungs? raw quantiles of the age / dust summaries + the age-minus-dust
# contrast (old/clear high, young/dusty low), pooled over the window rungs after per-rung standardization


def _q(x):
    return " / ".join(f"{v:.3g}" for v in np.percentile(x, [5, 50, 95]))


def _bimodality_coefficient(x):
    """Sarle's bimodality coefficient (g^2 + 1) / (kurtosis_excess + 3 (n-1)^2 / ((n-2)(n-3))); descriptive only
    (uniform 5/9; a normal 1/3; higher = more bimodal or skewed)."""
    x = np.asarray(x, np.float64)
    n = len(x)
    m = x - x.mean()
    s2 = np.mean(m ** 2)
    g = np.mean(m ** 3) / s2 ** 1.5
    k = np.mean(m ** 4) / s2 ** 2 - 3.0
    return float((g ** 2 + 1.0) / (k + 3.0 * (n - 1) ** 2 / ((n - 2) * (n - 3))))


idx_o = {n: q for q, n in enumerate(names_o)}
pairs_o = []
for n in names_o:
    if n.startswith("tage"):
        d = "dust2" + n[len("tage"):]
        if d in idx_o:
            pairs_o.append((n, d))
    elif n == "mean tage" and "mean dust2" in idx_o:
        pairs_o.append((n, "mean dust2"))
if not pairs_o:
    print(f"[O1] no tage / dust2 summary pairs among {names_o}")
show_k = sorted(set([int(W_o[0]), int(W_o[len(W_o) // 2]), int(W_o[-1]), N_o - 1]))
for ta, du in pairs_o:
    print(f"[O1] {ta} / {du}: 5 / 50 / 95% per rung (raw)")
    for k in show_k:
        print(f"   rung {k:3d} beta {b_o[k]:8.3g}: {ta} {_q(S_o[:, k, idx_o[ta]])};  {du} {_q(S_o[:, k, idx_o[du]])}")
    c_w = (Z_o[:, W_o, idx_o[ta]] - Z_o[:, W_o, idx_o[du]]).reshape(-1)
    c_1 = Z_o[:, -1, idx_o[ta]] - Z_o[:, -1, idx_o[du]]
    h, e = np.histogram(c_w, bins=24)
    print(f"   contrast z({ta}) - z({du}): window bimodality coefficient {_bimodality_coefficient(c_w):.3f}, cold rung "
          f"{_bimodality_coefficient(c_1):.3f} (normal 0.333, uniform 0.556); window histogram:")
    for hh, e0 in zip(h, e[:-1]):
        print(f"   {e0:6.2f} {'#' * int(round(60 * hh / h.max()))}")

# %% [O2] replica memory: (a) half-split correlation across replicas of each replica's mean standardized summary over
# its window visits (first vs second half of production); (b) autocorrelation along replica paths (all rungs);
# (c) for contrast, the batch-means tau of the rung sequence at the window rungs (swaps bring new replicas)
half = T_o // 2
in_w = np.isin(pos_o, W_o)                                                # (T, n_rep)


def _spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


lags_o = [1, 8, 64, 512]
print(f"[O2] {'summary':>22s} {'rho halves':>10s} {'n rep':>5s} | path ACF at lags {lags_o} | "
      f"path tau (median) | rung tau (window median)")
for q, n in enumerate(names_o):
    m1, m2 = [], []
    for i in range(N_o):
        a1, a2 = in_w[:half, i], in_w[half:, i]
        if a1.any() and a2.any():
            m1.append(np.nanmean(Zp_o[:half, i, q][a1]))
            m2.append(np.nanmean(Zp_o[half:, i, q][a2]))
    rho = _spearman(np.array(m1), np.array(m2)) if len(m1) >= 3 else np.nan
    zp = Zp_o[:, :, q]
    acf = [float(np.nanmean(zp[:-L] * zp[L:])) for L in lags_o]
    tau_p = np.nanmedian([nr.tau_batch_means(zp[:, i]) for i in range(N_o)])
    tau_r = np.nanmedian([nr.tau_batch_means(S_o[:, k, q]) for k in W_o])
    print(f"[O2] {n:>22s} {rho:10.2f} {len(m1):5d} | " + " ".join(f"{a:6.2f}" for a in acf)
          + f" | {tau_p:8.1f} | {tau_r:8.1f}")
print(f"[O2] reference: with no memory the half-split rho scatters ~ +-{1 / np.sqrt(max(len(m1) - 1, 1)):.2f} (1 sd) "
      f"around 0; ACF ~ 0 at lags beyond the memory. tau in sweeps (batch means; underestimates when tau is "
      f"comparable to {T_o} / {int(np.sqrt(T_o))})")
