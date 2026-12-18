"""The v2 truth check of the mock galaxy from existing checkpoints (no sampling): one pasteable printout.

Run on the server from this directory after nbs/02 (stages 1-3) and the NRPT arms:

    python truth_check.py                              # arms A and B, seed 0, every 8th cold state
    python truth_check.py --arms A B --every 8 --workdir fitting

States: the truth (in the fit's layout), stage 3's best start (the NRPT reference, V = 0) and the cold states of each
arm. Sections:
  1. the target: emulator vs exact forward model at the truth, the reference and a few draws per arm; the exact
     model at the truth vs the generator's noiseless images (MODEL extension); fit layout vs truth (prior box);
  2. absolute chi^2 per band (emulator, the sampler's likelihood) and the continuity log prior per map, for the truth,
     the reference and each arm's draws (16 / 50 / 84%, min);
  3. stored V (production, cold rung) vs recomputed -0.5 (chi^2 - chi^2_ref) for the same states, with both the
     emulator and the exact model on the section 1 subset;
  4. KS distance prior -> posterior (exact joint prior draws) for the report quantities and the spatial contrasts.
The truth is evaluation only. Reading guide (todo/sampler_gates.md): a likelihood comparison does not measure posterior
mass; points carry a typical-set offset against draws (compare like with like).
"""
import argparse
import copy
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

REPORT = ["log_mass_formed", "mw_age", "tau", "logzsol", "dust2"]
MAPS = ("logmass", "tage", "dust2")


def parse():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--arms", nargs="+", default=["A", "B"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--every", type=int, default=8, help="every n-th cold state (default 8: 512 of 4,096)")
    p.add_argument("--n-emulator", type=int, default=32, help="draws per arm for emulator vs exact (default 32)")
    p.add_argument("--n-prior", type=int, default=2048, help="exact joint prior draws for section 4")
    p.add_argument("--workdir", default=str(HERE / "fitting"))
    args = p.parse_args()
    if min(args.every, args.n_emulator, args.n_prior) < 1:
        p.error("--every, --n-emulator and --n-prior must all be positive")
    return args


def cold_states(st, ndim):
    """Pair kept states with their post-swap V, including checkpoints saved before cold_sweep."""
    prod = st["prod"]
    if st["status"] != "done" or not prod or not prod["cold"]:
        raise ValueError("Expected a completed NRPT checkpoint with cold states")
    X = np.asarray(prod["cold"], dtype=float)
    V = np.asarray(prod["V"], dtype=float)[:, -1]
    sw = prod.get("cold_sweep")
    if sw is None:
        sw = np.arange(0, len(V), st["settings"]["keep_every"])
    sw = np.asarray(sw, int)
    if (X.shape != (len(X), ndim) or sw.shape != (len(X),) or np.any(np.diff(sw) <= 0)
            or sw[0] < 0 or sw[-1] >= len(V)):
        raise ValueError("Cold states, sweep indices and V do not match")
    return X, V[sw]


def make_predictor(model, obs_set, chunk):
    """Batched predictions on the observed pixels: (n, ndim) -> list per band of (n, ny_b, nx_b), float64."""
    import jax
    import jax.numpy as jnp
    from spased.models.jax_scene_model import jax_predict, _float_dtype
    from spased.utils.observations import image_observations
    imobs = image_observations(obs_set, model.pixel_grid)
    model.prepare_obs(imobs, model.components)
    od, cfm, lay, sm = model._obs_data_cache, model._combined_filter_matrix, model.layout, model.components
    f = jax.jit(jax.vmap(lambda th: jax_predict(th, sm, od, lay, cfm)))

    def predict(T):
        T = np.atleast_2d(np.asarray(T, float))
        pad = (-len(T)) % chunk
        Tp = np.concatenate([T, np.repeat(T[-1:], pad, 0)]) if pad else T
        out = None
        for i in range(0, len(Tp), chunk):
            p = f(jnp.asarray(Tp[i:i + chunk], dtype=_float_dtype()))
            p = [np.asarray(x, np.float64) for x in p]
            out = [[x] for x in p] if out is None else [o + [x] for o, x in zip(out, p)]
        return [np.concatenate(o)[:len(T)] for o in out]
    return predict, imobs


def chi2_bands(preds, imobs):
    """(n, n_bands) chi^2 with the likelihood's weights (floored uncertainty, good pixels)."""
    cols = []
    for p, o in zip(preds, imobs):
        g = np.asarray(o.good, bool)
        r = (p - np.where(g, np.asarray(o.flux, float), 0.0)) / np.where(g, np.asarray(o.uncertainty, float), 1.0)
        cols.append(np.sum(np.where(g, r * r, 0.0), axis=(1, 2)))
    return np.stack(cols, axis=1)


def continuity(model, T, widths):
    """(n, n_maps) continuity log prior per map: -0.5 sum ((x_i - x_j) / sigma)^2 over vertical and horizontal pairs."""
    T = np.atleast_2d(T)
    out = np.zeros((len(T), len(MAPS)))
    for i, th in enumerate(T):
        f = model.layout.unpack(th, xp=np)
        for j, k in enumerate(MAPS):
            x = np.asarray(f[k], float)
            out[i, j] = -0.5 * (np.sum(np.diff(x, axis=0) ** 2) + np.sum(np.diff(x, axis=1) ** 2)) / widths[k] ** 2
    return out


def pct(x):
    x = np.asarray(x, float)
    return f"{np.percentile(x, 16):9.1f} {np.percentile(x, 50):9.1f} {np.percentile(x, 84):9.1f} {np.min(x):9.1f}"


def main():
    a = parse()
    from astropy.io import fits
    from spased.fitting import load_result
    from spased.fitting.quantities import batch_fields, resolve_quantities, evaluate_quantities
    from spased.fitting.information import ks_distance, _prior_states
    from spased.dev import nrpt_physical as nr
    from spased.utils.fingerprint import model_fingerprint, observations_fingerprint
    import generate_mock as gm
    from compare_arms import regions, spatial_quantities

    wd = a.workdir
    prepared = load_result(wd, 1)
    fit, imobs = prepared.model, prepared.observations
    if fit.emulator is None:
        raise ValueError("Expected the mock galaxy's stage-1 photometry emulator")
    theta_ref = np.asarray(load_result(wd, 3).best_start, float)
    fit.set_parameters(theta_ref)                            # same reference as nbs/02 [S0]
    expected = {"model": model_fingerprint(fit, include_state=True),
                "observations": observations_fingerprint(imobs)}
    exact = copy.copy(fit)                                   # identical layout and components
    exact.emulator = None
    names = [o.name for o in imobs]
    ny, nx = fit.layout.grid_shape

    # states
    summary = json.loads((HERE / "data" / "summary.json").read_text())
    c = summary["config"]
    with fits.open(HERE / "data" / "truth.fits") as h:
        tmaps = {k: np.asarray(h[k.upper()].data, float) for k in MAPS}
    theta_true = fit.layout.pack({"tau": c["shared"]["tau"], "logzsol": c["shared"]["logzsol"], **tmaps})
    lo, hi = fit.layout.bounds()
    labels = fit.theta_labels()
    for name, theta in (("truth", theta_true), ("reference", theta_ref)):
        out = ~np.isfinite(theta) | (theta < lo) | (theta > hi)
        if out.any():
            bad = [(labels[i], float(theta[i])) for i in np.flatnonzero(out)[:5]]
            raise ValueError(f"{name} outside the fitted prior box ({int(out.sum())} entries), e.g. {bad}")
    print("Truth and stage-3 reference inside the fitted prior box")

    arms = {}
    for arm in a.arms:
        st = nr.load_checkpoint(os.path.join(wd, f"nrpt_arm{arm}_seed{a.seed}.pkl"))
        parts = st.get("target_parts") or {}
        for key, value in expected.items():
            if parts.get(key) != value:
                raise ValueError(f"Arm {arm}: missing or mismatched {key} fingerprint. Check stages 1 and 3.")
        if parts.get("tempered_continuity"):
            raise ValueError(f"Arm {arm}: V includes tempered priors, so the likelihood-only check does not apply")
        X, Vc = cold_states(st, fit.ndim)
        if not np.all((X >= lo) & (X <= hi)):
            raise ValueError(f"Arm {arm}: cold states outside the fitted prior box")
        idx = np.arange(0, len(X), a.every)
        arms[arm] = dict(X=X, sel=X[idx], V=Vc[idx])

    pe, _ = make_predictor(fit, imobs, 16)
    px, _ = make_predictor(exact, imobs, 8)
    sig = [np.where(np.asarray(o.good, bool), np.asarray(o.uncertainty, float), np.inf) for o in imobs]

    # 1. the target
    print("\n=== 1. forward model: emulator - exact, in floored sigma per band (max |d| / rms d over good pixels)")
    rng = np.random.default_rng(a.seed)
    pts = {"truth": theta_true[None], "reference": theta_ref[None]}
    for arm, d in arms.items():
        d["sub"] = rng.choice(len(d["sel"]), size=min(a.n_emulator, len(d["sel"])), replace=False)
        pts[f"{arm} draws"] = d["sel"][d["sub"]]
    print(f"{'states':12s} " + " ".join(f"{n[:11]:>11s}" for n in names) + f" {'dchi2 tot':>10s}")
    exact_cache = {}
    for lab, T in pts.items():
        e_, x_ = pe(T), px(T)
        exact_cache[lab] = x_
        mx = [np.max(np.abs((e - x) / s)) for e, x, s in zip(e_, x_, sig)]
        rms = [np.sqrt(np.mean(((e - x) / s)[..., np.isfinite(s)] ** 2)) for e, x, s in zip(e_, x_, sig)]
        dchi = np.median(chi2_bands(e_, imobs).sum(1) - chi2_bands(x_, imobs).sum(1))
        print(f"{lab:12s} " + " ".join(f"{m:5.2f}/{r:5.2f}" for m, r in zip(mx, rms)) + f" {dchi:10.2f}")
    print("generator's noiseless MODEL vs the exact fit at the truth (sigma; max |d| / rms d):")
    xt = exact_cache["truth"]
    row = []
    for b, (n, o) in enumerate(zip(names, imobs)):
        with fits.open(HERE / "data" / "observations" / f"{n}.fits") as h:
            g = np.asarray(o.good, bool)
            if (h[0].header["BUNIT"] != "maggies" or not np.array_equal(h["SCI"].data[g], o.flux[g])
                    or not np.array_equal(h["ERR"].data[g], o.input_uncertainty()[g])):
                raise ValueError(f"{n}: FITS units, SCI or ERR differ from the stage-1 data")
            d = (xt[b][0] - h["MODEL"].data) / sig[b]
        row.append(f"{n}: {np.max(np.abs(d[g])):.3f}/{np.sqrt(np.mean(d[g] ** 2)):.3f}")
    print("  " + "; ".join(row))

    # 2. chi^2 and continuity
    n_good = sum(int(np.sum(o.good)) for o in imobs)
    cref = chi2_bands(pe(theta_ref[None]), imobs)[0]
    ctru = chi2_bands(pe(theta_true[None]), imobs)[0]
    print(f"\n=== 2. chi^2 per band (emulator; {n_good} good pixels): truth, reference, then each arm's draws "
          f"(16 / 50 / 84%)")
    print(f"{'band':10s} {'n':>5s} {'truth':>9s} {'reference':>10s} " + " ".join(f"{arm + ' 16/50/84':>24s}"
                                                                          for arm in arms))
    chis = {arm: chi2_bands(pe(d["sel"]), imobs) for arm, d in arms.items()}
    for b, (n, o) in enumerate(zip(names, imobs)):
        row = f"{n:10s} {int(np.sum(o.good)):5d} {ctru[b]:9.1f} {cref[b]:10.1f} "
        for arm in arms:
            q = np.percentile(chis[arm][:, b], [16, 50, 84])
            row += f"   {q[0]:7.1f} {q[1]:7.1f} {q[2]:7.1f}"
        print(row)
    print(f"{'total':10s} {n_good:5d} {ctru.sum():9.1f} {cref.sum():10.1f} " + "".join(
        f"   {pct(chis[arm].sum(1))}" for arm in arms) + "   (arms: 16 / 50 / 84%, min)")
    coverage = fit.spatial_priors.coverage()
    W = {k: float(coverage[k][0].pixel_sigma[k].item()) for k in MAPS}
    ct, cr = continuity(fit, theta_true, W)[0], continuity(fit, theta_ref, W)[0]
    print(f"continuity log prior per map (widths {W}): truth / reference / arms' median (16-84%)")
    for j, k in enumerate(MAPS):
        row = f"  {k:8s} truth {ct[j]:8.1f}  reference {cr[j]:8.1f}"
        for arm, d in arms.items():
            cc = continuity(fit, d["sel"], W)[:, j]
            row += f"  {arm} {np.median(cc):8.1f} ({np.percentile(cc, 16):.1f} to {np.percentile(cc, 84):.1f})"
        print(row)
    for arm, d in arms.items():
        cc = continuity(fit, d["sel"], W).sum(1)
        lnp = -0.5 * chis[arm].sum(1) + cc
        print(f"  lnP (-chi^2/2 + continuity; box priors flat inside) {arm}: median {np.median(lnp):.1f}, max "
              f"{np.max(lnp):.1f}; truth {-0.5 * ctru.sum() + ct.sum():.1f}; reference {-0.5 * cref.sum() + cr.sum():.1f}")

    # 3. stored V
    print("\n=== 3. stored V (cold rung) vs recomputed -0.5 (chi^2 - chi^2_ref)")
    cref_x = chi2_bands(exact_cache["reference"], imobs)[0].sum()
    for arm, d in arms.items():
        ve = -0.5 * (chis[arm].sum(1) - cref.sum())
        vx = -0.5 * (chi2_bands(exact_cache[f"{arm} draws"], imobs).sum(1) - cref_x)
        de, dx = ve - d["V"], vx - d["V"][d["sub"]]
        print(f"  {arm}: stored V median {np.median(d['V']):.2f}; emulator recomputed - stored: median {np.median(de):.3f}, "
              f"max |.| {np.max(np.abs(de)):.3f}, range width {np.ptp(de):.3f} ({len(de)} states); "
              f"exact - stored: median {np.median(dx):.3f}, max |.| "
              f"{np.max(np.abs(dx)):.3f} ({len(dx)} states)")
    print(f"  chi^2_ref (emulator) {cref.sum():.1f}, (exact) {cref_x:.1f}")

    # 4. KS prior -> posterior
    print(f"\n=== 4. KS distance, exact joint prior ({a.n_prior} draws) -> posterior (all cold states; correlated "
          f"states: small distances need care)")
    geo = summary["config"]["sersic"]
    reg = regions(gm, geo, ny, nx)
    qs = resolve_quantities(fit, REPORT, verbose=False)
    Tq = _prior_states(fit, a.n_prior, a.seed)
    prior_vals = dict(zip(REPORT, evaluate_quantities(fit, qs, Tq).T))
    prior_vals.update(spatial_quantities(batch_fields(fit, Tq), reg))
    post = {}
    for arm, d in arms.items():
        v = dict(zip(REPORT, evaluate_quantities(fit, qs, d["X"]).T))
        v.update(spatial_quantities(batch_fields(fit, d["X"]), reg))
        post[arm] = v
    print("* marks an unresolved batch-length profile for the quantity's trace. It does not measure KS precision.")
    print(f"{'quantity':22s} {'prior 16/50/84':>26s} " + " ".join(f"{'KS ' + arm:>8s}" for arm in arms))
    for nm in prior_vals:
        q = np.percentile(prior_vals[nm], [16, 50, 84])
        print(f"{nm:22s} {q[0]:8.3g} {q[1]:8.3g} {q[2]:8.3g} " + " ".join(
            f"{ks_distance(post[arm][nm], prior_vals[nm]):7.3f}"
            f"{' ' if nr.tau_profile(post[arm][nm])['resolved'] else '*'}" for arm in arms))


if __name__ == "__main__":
    main()
