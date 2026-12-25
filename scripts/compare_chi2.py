"""Which of several fits to the same images matches them better, by how much and where? Absolute chi^2, on the CPU, without sampling; the fits are only read.

    nice python scripts/compare_chi2.py                              # the finished fits in tests/agn_host_science: map, point, none
    nice python scripts/compare_chi2.py FOLDER FOLDER ...            # these; the first is the one the others are compared with
    options: --draws 20, --radius 0.5 (arcsec, only for the "near the quasar" column)

The ln L saved in a ladder is measured from that run's own reference, so two runs cannot be compared with it. Here the images of posterior draws are predicted again
(with the emulator the fit used) and compared with the data, with the fit's own errors and masks.

READING
  chi^2      mean over the draws. A lower chi^2 by D means a higher likelihood by a factor exp(D / 2).
  p          how many parameters the data really constrain: mean chi^2 of the draws minus chi^2 of their mean image (corrected for the number of draws).
  chi^2 + p  the deviance information criterion: a more flexible model must win here too, not only in chi^2. It is not the evidence.
  Map against point or none: those are (nearly) the map model with its scattered light turned off. If they are far worse, the data exclude that solution within the map
  model. If they are about as good, the map run should have visited it: suspect the sampler. Neither says that the extra light IS scattered.
  An error floor makes chi^2 smaller than the number of pixels, and neighbouring pixels' errors are not independent: read large differences, not small ones.
Output: tests/misc/compare_chi2.png (residuals of every fit, and where the first one gains), .npz, a table.
"""
import argparse
import os
import sys
import time
from pathlib import Path

os.environ.update(JAX_PLATFORMS="cpu", CUDA_VISIBLE_DEVICES="", MPLBACKEND="Agg")              # before JAX is imported: the GPU stays free
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]


def read(folder, n_draws):
    """The fit's observations and the predicted images of ``n_draws`` states spread over its beta = 1 production: ``(observations, [band: (draw, y, x)])``"""
    from slides_test import agn_ladder, settled
    from spased.dev import nrpt_physical as nr
    from spased.fitting import load_result
    from spased.fitting.results import _predictor
    ladder, stages = agn_ladder(folder)
    if ladder is None:
        sys.exit(f"no finished ladder in {folder}")
    prepared, cold = load_result(str(stages), 1), np.stack(settled(nr.load_checkpoint(str(ladder))))
    if cold.shape[1] != prepared.model.ndim:
        sys.exit(f"{folder}: the ladder has {cold.shape[1]} parameters, its model {prepared.model.ndim}")
    states = cold[np.unique(np.linspace(0, len(cold) - 1, n_draws).astype(int))]
    predict, t0 = _predictor(prepared.model, prepared.observations, prepared.model.components), time.time()
    images = [predict(x) for x in states]
    print(f"[chi2] {(folder.parent if folder.name == 'check' else folder).name}: {len(states)} of {len(cold)} states, {time.time() - t0:.0f} s", flush=True)
    return prepared.observations, [np.stack(b) for b in zip(*images)]


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("folders", nargs="*", type=Path)
    a.add_argument("--draws", type=int, default=20)
    a.add_argument("--radius", type=float, default=0.5)
    a.add_argument("--out", type=Path, default=ROOT / "tests" / "misc" / "compare_chi2")
    a = a.parse_args()
    folders = [f.resolve() for f in a.folders]
    if not folders:
        found = sorted((ROOT / "tests" / "agn_host_science").glob("*_ratios-*/ladder_light1.pkl"))
        folders = [f.parent for which in ("map", "point", "none") for f in found if f"_{which}_ratios-" in f.parent.name and "_run" not in f.parent.name]
    if len(folders) < 2:
        sys.exit("give at least two folders of finished fits")
    if a.draws < 2:
        sys.exit("--draws: at least 2")
    # the part of the names that differs, e.g. "map"
    parts = [(f.parent if f.name == "check" else f).name.split("_") for f in folders]
    short = ["_".join(w for w in p if not all(w in q for q in parts)) or f"fit {i + 1}" for i, p in enumerate(parts)]
    short = [f"{s} ({i + 1})" if short.count(s) > 1 else s for i, s in enumerate(short)]

    obs, chi, mean, total, spread, p = None, [], [], [], [], []
    for f in folders:
        o, images = read(f, a.draws)
        if obs is None:
            obs = o
        elif len(o) != len(obs) or not all(np.array_equal(x.good, y.good) and np.allclose(np.asarray(x.flux)[x.good], np.asarray(y.flux)[y.good], rtol=1e-6, atol=0)
                                           and np.allclose(np.asarray(x.uncertainty)[x.good], np.asarray(y.uncertainty)[y.good], rtol=1e-6, atol=0) for x, y in zip(o, obs)):
            sys.exit(f"{f.name} was fitted to other data, errors or masks than {folders[0].name}: their chi^2 cannot be compared")
        res = [np.where(x.good, (np.asarray(x.flux, float) - m) / np.where(x.good, np.asarray(x.uncertainty, float), 1.0), 0.0) for x, m in zip(obs, images)]
        n = len(res[0])
        chi.append([(r ** 2).mean(0) for r in res])                                          # per band: every pixel's mean chi^2 over the draws
        mean.append([r.mean(0) for r in res])
        total.append([c.sum() for c in chi[-1]])
        spread.append(np.std(sum((r ** 2).sum((1, 2)) for r in res), ddof=1))
        p.append([n / (n - 1) * (c.sum() - (m ** 2).sum()) for c, m in zip(chi[-1], mean[-1])])
    total, p = np.array(total), np.array(p)                                                  # (fit, band)
    names = [getattr(o, "name", None) or o.filter_name for o in obs]
    pixels = [int(np.sum(o.good)) for o in obs]

    # near the quasar: around the brightest pixel of the first fit's model image
    near = []
    for o, m in zip(obs, mean[0]):
        model = np.where(o.good, np.asarray(o.flux, float) - m * np.asarray(o.uncertainty, float), -np.inf)
        y0, x0 = np.unravel_index(np.argmax(model), model.shape)
        yy, xx = np.indices(model.shape)
        near.append(np.hypot(yy - y0, xx - x0) * o.pixel_scale <= a.radius)

    print(f"\nchi^2 per band, mean over the draws\n{'':14s}{'pixels':>8s}" + "".join(f"{s[:14]:>15s}" for s in short)
          + "".join(f"{(s[:10] + ' - ' + short[0][:6]):>20s}{'near quasar':>13s}" for s in short[1:]))
    for b, name in enumerate(names):
        print(f"{name[:13]:14s}{pixels[b]:8d}" + "".join(f"{t:15.1f}" for t in total[:, b])
              + "".join(f"{total[i, b] - total[0, b]:+20.1f}{((chi[i][b] - chi[0][b])[near[b]]).sum():+13.1f}" for i in range(1, len(short))))
    print(f"{'all bands':14s}{sum(pixels):8d}" + "".join(f"{t:15.1f}" for t in total.sum(1))
          + "".join(f"{total[i].sum() - total[0].sum():+20.1f}{sum((chi[i][b] - chi[0][b])[near[b]].sum() for b in range(len(names))):+13.1f}" for i in range(1, len(short))))
    print(f"{'draw to draw':22s}" + "".join(f"{s:15.1f}" for s in spread))
    print(f"{'p':22s}" + "".join(f"{x:15.1f}" for x in p.sum(1)))
    dic = total.sum(1) + p.sum(1)
    print(f"{'chi^2 + p':22s}" + "".join(f"{x:15.1f}" for x in dic))
    for i in range(1, len(short)):
        d, e = total[i].sum() - total[0].sum(), dic[i] - dic[0]
        print(f"\n{short[i]} against {short[0]}: chi^2 {abs(d):.1f} {'higher (worse)' if d > 0 else 'lower (better)'}; with the price of flexibility {abs(e):.1f} "
              f"{'higher (worse)' if e > 0 else 'lower (better)'}")

    import matplotlib.pyplot as plt
    rows = len(short) * 2 - 1
    fig, axes = plt.subplots(rows, len(names), figsize=(1.75 * len(names) + 1.2, 1.8 * rows + 0.5), layout="constrained", squeeze=False)
    gain = [[chi[i][b] - chi[0][b] for b in range(len(names))] for i in range(1, len(short))]
    top = max(np.quantile(np.abs(np.concatenate([g[b][obs[b].good] for g in gain for b in range(len(names))])), 0.995), 1e-6)
    for r in range(rows):
        residual = r < len(short)
        for b, ax in enumerate(axes[r]):
            z = mean[r][b] if residual else gain[r - len(short)][b]
            v = 3.0 if residual else top
            im = ax.imshow(np.where(obs[b].good, z, np.nan), origin="lower", cmap="RdBu_r" if residual else "PuOr_r", vmin=-v, vmax=v, interpolation="nearest")
            ax.set(xticks=[], yticks=[])
            ax.set_title(names[b] if r == 0 else "" if residual else f"{gain[r - len(short)][b].sum():+.0f}", fontsize=9)
        axes[r, 0].set_ylabel(short[r] if residual else f"{short[r - len(short) + 1]} worse\nthan {short[0]}", fontsize=9)
        fig.colorbar(im, ax=axes[r], shrink=0.85, label="(data - model) / error" if residual else "difference in chi$^2$")
    fig.suptitle("Residuals of each fit, then where the first one gains (total per band above each panel)", fontsize=10)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out.with_suffix(".png"), dpi=130)
    np.savez(a.out.with_suffix(".npz"), fits=short, bands=names, pixels=pixels, chi2=total, p=p, spread=spread)
    print(f"\nfigure: {a.out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
