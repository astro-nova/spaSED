"""What moves s on the bounded funnel: the local kernel or the ladder? CPU only, from the production records of the
finished toy_arms.py runs (out/toy/<arm>_seed<k>.pkl); no new sampling.

Question (2026-12-21, after toy_score): s gets ~6-22 effective samples per run. Capping removed every cold-rung failure
and gave ~2x shorter tau of s per production sweep (provisional, unresolved profiles), which validation overhead
consumed. What limits s at the cold rung once runaways are gone, and does tempering decorrelate s at all?

Measures per run (production only; sweep order in the driver: rung 0 redrawn exactly, the kernel at every other rung,
then the DEO swaps, then the record, so a replica's change between two records is the kernel's at the rung it held at
the first record; swaps move states without changing them):
  A. cost: production seconds per sweep, transitions per sweep at the cold rung (filling), tau of s at the cold rung
     (the score's estimator, scoring.tau_and_ess) with ESS per total and per production second.
  B. transport: Lambda (sum of mean pair rejections); round trips 0 -> N-1 -> 0, observed and under the
     independent-swap null (the run's own DEO pattern and mean pair acceptances; spased.inference.ladder);
     renewals at the cold rung (arrivals of a replica that held rung 0, an exact prior draw, since it last held the
     cold rung), observed and null, and tau_ren = E[I^2] / (2 E[I]): the tau of s if only renewals changed it.
  C. swap vs kernel at the cold rung: the share of sum (delta s)^2 between records from sweeps whose cold replica
     changed.
  D. excursions: per replica, s on leaving the cold rung and on its next return, correlated by the hottest rung
     reached in between (rung 0 gives ~0 by construction). Does a trip to beta_k decorrelate s?
  E. the local kernel alone: per rung, the one-sweep correlation of a replica's s (and V), and the RMS one-sweep
     change of s in units of that rung's sd, split by the score's stiff label (s >= 2/3) of the state entering the
     sweep; at the cold rung, the correlation of s over l = 1, 2, 4, ... sweeps of uninterrupted residence.
     Rung 0's correlation must be ~0 (alignment check of the records).

Readings, stated before the run (none tests G4 on mock v2; they decide which mechanism a mock v2 check targets):
  - tau_s near tau_ren, little movement within residence (E), deep excursions decorrelating (D): transport limits s.
    Then B: observed round trips / renewals near the null -> the ladder's Lambda sets the rate; well below the null ->
    the local kernels do not renew V between swaps (E's V correlations by rung show where).
  - Excursions to intermediate beta leave s correlated (D near 1 until rung ~0): tempering helps s only through
    exact draws at the bottom; a replica's trip through the ladder keeps its s.
  - tau_s well below tau_ren with a moving cold kernel (E): the cold kernel does the work; E's stiff / other split
    and A's capped / none difference say how much runaways cost it.
  - tau_s well above tau_ren: renewals do not renew s, or the run is not stationary (start memory): check D and the
    trace halves before reading anything else.
Correlations come from dependent pairs; the counts are printed, and small-count cells are noise.

    python scripts/stiffness/toy_transport.py [--arms none,capped,retry] [--seeds 1,2,3,4] [--n-null 8]
"""
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
OUT = Path(__file__).resolve().parent / "out" / "toy"
STIFF = 2.0 / 3.0                                  # the score's stiff label (toy_arms.score)
LAGS = (1, 2, 4, 8, 16, 32, 64)


def positions(rep):
    """(T, N) rung -> replica to (T, R) replica -> rung."""
    return np.argsort(np.asarray(rep, np.int64), axis=1)


def renewals(rep):
    """Sweeps at which the cold rung receives a replica that has held rung 0 since it last held the cold rung (or
    since the start of the record, if it never did). A replica without a rung-0 visit in the record is not counted."""
    rep = np.asarray(rep, np.int64)
    T, N = rep.shape
    since0 = np.zeros(int(rep.max()) + 1, bool)
    since0[rep[0, 0]] = True
    prev = rep[0, N - 1]
    ev = []
    for t in range(1, T):
        c = rep[t, N - 1]
        if c != prev and since0[c]:
            ev.append(t)
        since0[rep[t, 0]] = True
        since0[c] = False
        prev = c
    return np.asarray(ev, np.int64)


def renewal_stats(ev, T):
    I = np.diff(ev).astype(np.float64)
    return {"n": int(len(ev)), "mean_interval": float(T / len(ev)) if len(ev) else np.inf,
            "tau_ren": float(np.mean(I ** 2) / (2 * np.mean(I))) if len(I) else np.nan}


def by_replica(Y, pos):
    """(T, N) values by rung -> (T, R) values of each replica."""
    return np.take_along_axis(np.asarray(Y, np.float64), pos, axis=1)


def _corr(a, b):
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def local_kernel(Y, pos, stiff=None):
    """Per rung k: corr(y_r(t), y_r(t+1)) over replicas r at rung k at record t (the kernel at k acts between), the
    RMS change / sd_k, and (with ``stiff`` (T, R) bool of the entering state) the RMS change split stiff / other."""
    yr = by_replica(Y, pos)
    k = pos[:-1]
    a, b = yr[:-1], yr[1:]
    N = Y.shape[1]
    sd = np.std(Y, axis=0)
    out = {"rho": np.full(N, np.nan), "n": np.zeros(N, int), "rms": np.full(N, np.nan),
           "rms_stiff": np.full(N, np.nan), "n_stiff": np.zeros(N, int), "rms_other": np.full(N, np.nan),
           "n_other": np.zeros(N, int)}
    for r in range(N):
        m = k == r
        out["n"][r] = int(m.sum())
        out["rho"][r] = _corr(a[m], b[m])
        d = (b[m] - a[m]) / sd[r] if sd[r] > 0 else np.full(int(m.sum()), np.nan)
        out["rms"][r] = float(np.sqrt(np.mean(d ** 2))) if d.size else np.nan
        if stiff is not None:
            s_ = stiff[:-1][m]
            for lab, sel in (("stiff", s_), ("other", ~s_)):
                out[f"n_{lab}"][r] = int(sel.sum())
                out[f"rms_{lab}"][r] = float(np.sqrt(np.mean(d[sel] ** 2))) if sel.any() else np.nan
    return out


def residence_lags(Y, rep, lags=LAGS):
    """At the cold rung: corr(y(t), y(t+l)) over t where the same replica held the cold rung at every record t..t+l
    (the cold kernel alone; conditioning on staying selects states whose swaps were rejected)."""
    rep = np.asarray(rep, np.int64)
    y = np.asarray(Y, np.float64)[:, -1]
    c = rep[:, -1]
    same = np.concatenate([[False], c[1:] == c[:-1]])
    run = np.zeros(len(c), int)                    # records since the current resident arrived
    for t in range(1, len(c)):
        run[t] = run[t - 1] + 1 if same[t] else 0
    out = {}
    for l in lags:
        t2 = np.where(run >= l)[0]
        out[l] = (_corr(y[t2 - l], y[t2]), int(len(t2)))
    return out


def swap_share(Y, rep):
    """Share of sum (delta y)^2 at the cold rung from records whose cold replica changed, and that fraction of records."""
    y = np.asarray(Y, np.float64)[:, -1]
    c = np.asarray(rep)[:, -1]
    d2 = np.diff(y) ** 2
    sw = c[1:] != c[:-1]
    tot = d2.sum()
    return {"share": float(d2[sw].sum() / tot) if tot > 0 else np.nan, "swap_fraction": float(sw.mean())}


def excursions(Y, pos):
    """Per replica: s on the last record of a cold residence and on the first record of its next one, with the hottest
    rung reached in between. Returns {hottest rung: (corr, n, median duration)}."""
    yr = by_replica(Y, pos)
    T, R = pos.shape
    N = int(pos.max()) + 1
    rec = {}
    for r in range(R):
        p = pos[:, r]
        cold = np.where(p == N - 1)[0]
        if len(cold) < 2:
            continue
        gaps = np.where(np.diff(cold) > 1)[0]
        for g in gaps:
            t1, t2 = cold[g], cold[g + 1]
            h = int(p[t1 + 1:t2].min())
            rec.setdefault(h, []).append((yr[t1, r], yr[t2, r], t2 - t1))
    out = {}
    for h, v in sorted(rec.items()):
        v = np.asarray(v, np.float64)
        out[h] = (_corr(v[:, 0], v[:, 1]), len(v), float(np.median(v[:, 2])))
    return out


def null_transport(rep, swap, n_null, seed):
    """Round trips and renewals of the independent-swap index process (spased.inference.ladder's null), mean over
    ``n_null`` replicates."""
    from spased.inference.ladder import _null_index_process, round_trips
    rep = np.asarray(rep, np.int64)
    swap = np.asarray(swap, np.float64)
    attempted = np.isfinite(swap)
    acc = np.nan_to_num(np.nanmean(np.where(attempted, swap, np.nan), axis=0), nan=0.0)
    rng = np.random.default_rng([int(seed), 20261221])
    trips, ren = [], []
    for _ in range(int(n_null)):
        rp = _null_index_process(rep[0], attempted, acc, rng)
        trips.append(round_trips(rp, rep.shape[1])[0])
        ren.append(len(renewals(rp)))
    return {"round_trips": float(np.mean(trips)), "renewals": float(np.mean(ren)), "pair_acceptance": acc}


def analyse(st, n_null=8, seed=0, tau_fn=None):
    """All measures of one finished run's checkpoint ``st``. ``tau_fn(x) -> (tau, ess, resolved)``."""
    from spased.inference.ladder import round_trips
    P = st["prod"]
    rep = np.stack(P["rep"]).astype(np.int64)
    swap = np.stack(P["swap"]).astype(np.float64)
    S = np.stack(P["S"]).astype(np.float64)                        # (T, N, n_summ); column 0: s (collective "s")
    Vr = np.stack(P["V"]).astype(np.float64)
    T, N = rep.shape
    s = S[:, :, 0]
    pos = positions(rep)
    total_s = float(st["seconds"])
    prod_s = float(st["seconds"] - P["t0"])
    tau, ess, ok = tau_fn(s[:, -1]) if tau_fn is not None else (np.nan, np.nan, False)
    ntr = np.stack(P["ntr"]).astype(float)[:, N - 1] if P.get("ntr") else np.full(T, np.nan)
    with np.errstate(invalid="ignore"):
        rej = 1.0 - np.nanmean(swap, axis=0)
    ev = renewals(rep)
    nul = null_transport(rep, swap, n_null, seed)
    stiff = by_replica(s, pos) >= STIFF
    return {"N": N, "T": T, "Lambda": float(np.nansum(rej)),
            "seconds_total": total_s, "seconds_production": prod_s, "seconds_per_sweep": prod_s / T,
            "transitions_per_sweep_cold": float(np.nanmean(ntr)),
            "tau_s": tau, "ess_s": ess, "tau_resolved": ok,
            "ess_per_total_s": ess / total_s, "ess_per_production_s": ess / prod_s,
            "round_trips": round_trips(rep, N)[0], "null": nul,
            "renewals": renewal_stats(ev, T),
            "swap": swap_share(s, rep),
            "excursions": excursions(s, pos),
            "local_s": local_kernel(s, pos, stiff), "local_V": local_kernel(Vr, pos),
            "residence": residence_lags(s, rep)}


def _row(v, fmt="{:5.2f}"):
    return " ".join(fmt.format(x) if np.isfinite(x) else "  nan" for x in v)


def report(name, a):
    print(f"\n=== {name}: N {a['N']}, {a['T']} production sweeps, Lambda {a['Lambda']:.2f}, "
          f"{a['seconds_per_sweep']:.3f} s / production sweep, {a['transitions_per_sweep_cold']:.2f} transitions / sweep "
          "at the cold rung")
    print(f"  A  tau_s {a['tau_s']:.1f} sweeps ({'resolved' if a['tau_resolved'] else 'UNRESOLVED'}), ESS {a['ess_s']:.1f}; "
          f"ESS / s total {a['ess_per_total_s']:.3g}, production only {a['ess_per_production_s']:.3g}")
    r, n = a["renewals"], a["null"]
    print(f"  B  round trips {a['round_trips']} (null {n['round_trips']:.1f}); cold renewals {r['n']} "
          f"(null {n['renewals']:.1f}), one per {r['mean_interval']:.1f} sweeps, tau_ren {r['tau_ren']:.1f} "
          f"-> tau_s / tau_ren {a['tau_s'] / r['tau_ren']:.2f}")
    print(f"  C  cold rung: {100 * a['swap']['swap_fraction']:.0f}% of sweeps change the resident; they carry "
          f"{100 * a['swap']['share']:.0f}% of sum (delta s)^2")
    ex = a["excursions"]
    print("  D  excursions from the cold rung, by hottest rung reached: rung: corr(s out, s back) [n, median sweeps]")
    print("     " + "; ".join(f"{h}: {c:.2f} [{k}, {d:.0f}]" for h, (c, k, d) in ex.items()))
    L, LV = a["local_s"], a["local_V"]
    print("  E  by rung 0..N-1 (0 = exact draw, must be ~0):")
    print("     corr s  " + _row(L["rho"]))
    print("     corr V  " + _row(LV["rho"]))
    print("     rms ds  " + _row(L["rms"]) + "   (one-sweep change / rung sd)")
    print("       stiff " + _row(L["rms_stiff"]) + f"   (n at the cold rung {L['n_stiff'][-1]})")
    print("       other " + _row(L["rms_other"]) + f"   (n at the cold rung {L['n_other'][-1]})")
    print("     cold residence, corr(s(t), s(t+l)) [n]: "
          + "; ".join(f"l {l}: {c:.2f} [{k}]" for l, (c, k) in a["residence"].items()))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arms", default="none,capped,retry")
    ap.add_argument("--seeds", default="1,2,3,4")
    ap.add_argument("--n-null", type=int, default=8, help="null replicates (ladder_split's default)")
    args = ap.parse_args(argv)
    from spased.dev import nrpt_physical as nr
    from scoring import tau_and_ess
    tau_fn = lambda x: tau_and_ess(nr, x)
    res = {}
    for seed in [int(x) for x in args.seeds.split(",")]:
        for arm in args.arms.split(","):
            p = OUT / f"{arm}_seed{seed}.pkl"
            if not p.exists():
                print(f"{p.name}: missing")
                continue
            with open(p, "rb") as f:
                st = pickle.load(f)
            if not (st.get("prod") or {}).get("rep"):
                print(f"{p.name}: no production records")
                continue
            res[(arm, seed)] = a = analyse(st, args.n_null, seed, tau_fn)
            report(f"{arm} seed {seed} ({st.get('status')})", a)
    with open(OUT / "transport.pkl", "wb") as f:
        pickle.dump(res, f)
    print(f"\nsaved to {OUT / 'transport.pkl'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
