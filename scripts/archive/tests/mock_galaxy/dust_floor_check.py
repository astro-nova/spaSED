"""Does the dust2 floor plus prior-typical roughness push the mock galaxy's dust up (and metallicity down)? From
existing results (no sampling; CPU is enough).

    python dust_floor_check.py --workdir fitting

Hypothesis (todo/history.md 2026-12-18): pixel-scale map structure is unconstrained by the data, so the posterior fills
it with prior-typical roughness (neighbour differences ~ the continuity width, 0.5 for dust2). A field that rough
cannot sit at the truth's low levels (outskirts ~0.1) above the hard floor at 0, so its mean rises; a rough field
reddens less than a smooth one of the same mean (the mean of exp(-tau) exceeds exp(-mean tau)), and metallicity drops
to keep the colours. Predictions, fixed before looking:
  - the draws' dust2 neighbour-difference RMS ~ the prior width (0.5), the truth's far smaller;
  - the effective optical depth tau_eff = -ln(sum m exp(-k dust2) / sum m) of the draws is much closer to the truth's
    than their mean dust2 is (k = 1: V; k = 2: roughly the rest-frame near-UV the bluer bands see);
  - within the draws, rougher dust fields have a higher mean (positive correlation);
  - the outskirts' pixels pile up toward the floor less than a smooth low field would (few pixels below 0.1 although
    the truth's outskirts sit there).
If tau_eff of the draws is as far from the truth's as their mean is, roughness does not explain the extra dust.
The truth is used for evaluation only.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def stats(fields, reg):
    """Per state: mean dust2, mass-weighted mean, tau_eff (k = 1, 2), neighbour-difference RMS, fraction of pixels
    below 0.1 (all / outer annulus), and the same RMS for tage."""
    d, lm, ta = fields["dust2"], fields["logmass"], fields["tage"]
    m = 10.0 ** (lm - lm.max(axis=(1, 2), keepdims=True))
    w = m / m.sum(axis=(1, 2), keepdims=True)

    def rms(x):
        return np.sqrt(0.5 * (np.mean(np.diff(x, axis=1) ** 2, axis=(1, 2)) + np.mean(np.diff(x, axis=2) ** 2, axis=(1, 2))))

    out = {"mean dust2": d.mean(axis=(1, 2)), "mass-weighted dust2": (w * d).sum(axis=(1, 2))}
    for k in (1, 2):
        out[f"tau_eff (k={k}) / k"] = -np.log((w * np.exp(-k * d)).sum(axis=(1, 2))) / k
    out["dust2 neighbour RMS"] = rms(d)
    out["frac dust2 < 0.1"] = (d < 0.1).mean(axis=(1, 2))
    out["frac dust2 < 0.1, outer"] = (d[:, reg["outer"]] < 0.1).mean(axis=1)
    out["outer dust2 mean"] = d[:, reg["outer"]].mean(axis=1)
    out["tage neighbour RMS"] = rms(ta)
    out["logmass neighbour RMS"] = rms(lm)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arms", nargs="+", default=["A", "B"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--every", type=int, default=4)
    p.add_argument("--workdir", default=str(HERE / "fitting"))
    a = p.parse_args()
    from astropy.io import fits
    from spased.fitting import load_result
    from spased.fitting.quantities import batch_fields
    from spased.dev import nrpt_physical as nr
    import generate_mock as gm
    import fit_setup as fs
    from compare_arms import regions

    wd = a.workdir
    model = load_result(wd, 1).model
    ny, nx = model.layout.grid_shape
    geo = json.load(open(HERE / "data" / "summary.json"))["config"]["sersic"]
    reg = regions(gm, geo, ny, nx)
    with fits.open(HERE / "data" / "truth.fits") as h:
        truth = {k: np.asarray(h[k.upper()].data, float)[None] for k in ("logmass", "tage", "dust2")}
    st_t = stats(truth, reg)
    res = {}
    for arm in a.arms:
        st = nr.load_checkpoint(os.path.join(wd, f"nrpt_arm{arm}_seed{a.seed}.pkl"))
        X = np.asarray(np.stack(st["prod"]["cold"]), np.float64)[::a.every]
        res[arm] = stats(batch_fields(model, X), reg)
    print(f"continuity widths {fs.CONTINUITY}; dust2 prior box {fs.prior_bounds()['dust2']}")
    integ = load_result(wd, 2)
    names = list(integ.model1.layout.free_names)
    if "dust2" in names:
        th, w = np.asarray(integ.nested["samples"], float), np.asarray(integ.weights, float)
        x = th[:, names.index("dust2")]
        i = np.argsort(x)
        c = np.cumsum(w[i]) / w.sum()
        print(f"one-zone dust2 (no maps, no roughness) 16 / 50 / 84%: "
              + " / ".join(f"{np.interp(q, c, x[i]):.3f}" for q in (0.16, 0.5, 0.84)))
    print(f"\n{'quantity':26s} {'truth':>8s} " + " ".join(f"{arm + ' 16 / 50 / 84%':>26s}" for arm in res))
    for k in st_t:
        row = f"{k:26s} {st_t[k][0]:8.3f} "
        for arm in res:
            q = np.percentile(res[arm][k], [16, 50, 84])
            row += f"   {q[0]:7.3f} {q[1]:7.3f} {q[2]:7.3f}"
        print(row)
    for arm, r in res.items():
        print(f"arm {arm}: corr(dust2 neighbour RMS, mean dust2) {np.corrcoef(r['dust2 neighbour RMS'], r['mean dust2'])[0, 1]:+.2f}; "
              f"corr(dust2 neighbour RMS, tau_eff k=2) {np.corrcoef(r['dust2 neighbour RMS'], r['tau_eff (k=2) / k'])[0, 1]:+.2f}")


if __name__ == "__main__":
    main()
