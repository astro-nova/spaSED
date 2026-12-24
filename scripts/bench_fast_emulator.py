"""How much faster is the likelihood's gradient with spased/dev/fast_emulator.py? No sampling, about a minute.

    python scripts/bench_fast_emulator.py                 # mock galaxy, mock quasar and a TNG-like scene
    python scripts/bench_fast_emulator.py WORKDIR ...     # other fits instead: folders with a finished stage 1

Per scene, 16 chains, whole likelihood, float32:
    now              every axis looked up per pixel (the emulator until 2026-12-24)
    pipeline         the emulator as it is: shared parameters once per scene where that saves reads, else as "now"
    forward          slopes carried forward (``enabled()``)
    shared           and shared parameters looked up once per scene (``enabled(shared=True)``)
    shared, no loop  the same without the loop that keeps the compiler from recomputing the scene's table for every pixel
    no emulator      fixed colours x the mass map: what is left when the emulator costs nothing

TNG-like: TNG's grid (69 x 69 at 0.05 arcsec, ten bands) with noise as data and the mock galaxy's tables. "5 maps" is TNG's own
layout, with nothing to share: there "shared" must not be slower. The other layouts share some or most parameters.
Arms take turns, so that other jobs disturb them alike. Output: tests/misc/bench_emulator_<device>.png and .json
(other fits: bench_emulator_other_fits_<device>); the gradients must agree to float32 rounding (last column).
"""
import contextlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests" / "mock_galaxy")]
import jax
import jax.numpy as jnp
from spased.dev import fast_emulator as fe
from spased.dev import smc_mutation as smc
from spased.fitting import load_result
from spased.models import photometry_emulator as pe

CHAINS, SECONDS = 16, 2
GALAXY = [ROOT / "tests/mock_galaxy" / d for d in ("fitting", "init_comparison/stages")]
QUASAR = [ROOT / "tests/mock_quasar" / d for d in ("overnight/stages", "init_comparison/stages")]
TNG = {"5 maps (TNG)": (), "metallicity shared": ("logzsol",), "tau shared": ("tau",), "tau, metallicity shared": ("tau", "logzsol"),
       "all but mass shared": ("tau", "logzsol", "tage", "dust2")}


@contextlib.contextmanager
def no_loop():
    fe._LOOP = False
    try:
        with fe.enabled(shared=True):
            yield
    finally:
        fe._LOOP = True


@contextlib.contextmanager
def no_emulator():
    def colours(self, params, n_pix, sm=None, projection=None, chunk_elements=0, tables=None):
        return sum(self._amplitudes(t, params, n_pix, {})[:, :1] * d["scale"] * 0.3 for t, d in zip(self.terms, self._device()))
    pe.PhotometryEmulator.photometry = colours
    try:
        yield
    finally:
        pe.PhotometryEmulator.photometry = fe._original_photometry


ARMS = {"now": fe.standard, "pipeline": contextlib.nullcontext, "forward": fe.enabled, "shared": lambda: fe.enabled(shared=True), "shared, no loop": no_loop,
        "no emulator": no_emulator}
COLORS = {"now": "#9a9a9a", "pipeline": "#2ca02c", "forward": "#257de0", "shared": "#f47230", "shared, no loop": "#f7c4a5", "no emulator": "#191919"}


def tng_like(prepared, shared):
    """The mock galaxy's model on TNG's grid, with the parameters in ``shared`` one value each and the others maps."""
    import fit_setup as fs
    from spased import priors
    from spased.models import Model, PixelGrid
    from spased.observation import ImageObservation
    from spased.priors import ContinuityPrior
    n, scale, rng = 69, 0.04998241614119807, np.random.default_rng(1)
    b, width = fs.prior_bounds(), {"logmass": 0.44, "tage": 0.25, "tau": 0.25, "logzsol": 0.14, "dust2": 0.25}
    start = {"logmass": 7.0, "tage": 0.5 * b["tage"][1], "tau": 1.0, "logzsol": -0.3, "dust2": 0.3}
    par = lambda k: {"free": True, "init": start[k], "prior": priors.TopHat(mini=b[k][0], maxi=b[k][1])}
    fixed = {"zred": {"init": fs.gm.ZRED}, "dust_ratio": {"init": fs.gm.SHARED["dust_ratio"]}, "gas_logu": {"init": fs.gm.GAS_LOGU},
             "igm_factor": {"init": 1.0}}
    maps = [k for k in start if k not in shared]
    model = Model(prepared.model.components, {"shared": {**fixed, **{k: par(k) for k in shared}}, "spatial": {k: par(k) for k in maps}},
                  PixelGrid(n_x=n, n_y=n, pixel_scale=scale), emulator=prepared.model.emulator, verbose=False,
                  spatial_priors=[ContinuityPrior(pixel_sigma={k: width[k] for k in maps})])
    y, x = np.mgrid[-10:11, -10:11]
    psf = np.exp(-(x ** 2 + y ** 2) / 8.0)
    obs = [ImageObservation(flux=1e-10 * rng.normal(1, 0.1, (n, n)), uncertainty=np.full((n, n), 1e-11), mask=np.zeros((n, n), bool),
                            filter_name=o._filter, psf=psf / psf.sum(), pixel_scale=scale, model_pixel_scale=scale)
           for o in prepared.observations]
    for o in obs:
        o.rectify()
    return model, obs


def measure(label, model, observations):
    target = smc.scene_target(observations, model, model.components, model.spatial_priors, preconditioners="identity", slices=False,
                              verbose=0)
    rng, (lo, hi) = np.random.default_rng(0), (np.asarray(b, float) for b in model.layout.bounds())
    x0 = np.clip(np.asarray(model.theta, float), lo + 0.02 * (hi - lo), hi - 0.02 * (hi - lo))
    X = np.clip(x0 + 0.02 * (hi - lo) * rng.standard_normal((CHAINS, len(lo))), lo + 1e-3 * (hi - lo), hi - 1e-3 * (hi - lo))
    X, V, f, out = jnp.asarray(X, jnp.float32), target["V_theta"], {}, {}
    for arm, ctx in ARMS.items():
        with ctx():
            f[arm] = jax.jit(jax.vmap(jax.grad(lambda x: V(x)))).lower(X).compile()
        out[arm] = {"MB": f[arm].memory_analysis().temp_size_in_bytes / 1e6, "g": np.asarray(f[arm](X), float), "s": []}
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < SECONDS or len(out["now"]["s"]) < 3:
        for arm in ARMS:
            t = time.perf_counter()
            f[arm](X).block_until_ready()
            out[arm]["s"].append(time.perf_counter() - t)
    code = {arm: f[arm].as_text() for arm in ("forward", "shared")}
    same = "\n".join(l.split(", metadata=")[0] for l in code["forward"].splitlines()) == \
        "\n".join(l.split(", metadata=")[0] for l in code["shared"].splitlines())
    print(f"\n{label}: {model.layout.grid_shape[0]} x {model.layout.grid_shape[1]}, {model.ndim} parameters"
          + ("; nothing shared to gain: 'shared' compiles to the same program as 'forward'" if same else ""))
    rms = np.sqrt(np.mean(out["now"]["g"] ** 2))
    res = {"same_program": same}
    for arm, o in out.items():
        res[arm] = {"ms": 1e3 * float(np.median(o["s"])), "best_ms": 1e3 * float(np.min(o["s"])), "MB": o["MB"], "difference": float(np.max(np.abs(o["g"] - out["now"]["g"])) / rms)}
        r = res[arm]
        print(f"  {arm:16s} {r['ms']:9.2f} ms (best {r['best_ms']:8.2f})   x{res['now']['ms'] / r['ms']:5.1f}   {r['MB']:8.1f} MB"
              + ("" if arm in ("now", "no emulator") else f"   {r['difference']:.0e}"), flush=True)
    return res


def figure(results, path):
    import matplotlib.pyplot as plt
    ncol = 2 if len(results) > 1 else 1
    nrow = -(-len(results) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.6 * ncol, 2.1 * nrow), layout="constrained", squeeze=False)
    for ax in axes.flat[len(results):]:
        ax.set_visible(False)
    for ax, (label, r) in zip(axes.flat, results.items()):
        arms, top = [a for a in ARMS if a != "no emulator"], r["now"]["ms"]
        for i, a in enumerate(arms):
            ax.barh(i, r[a]["ms"], 0.65, color=COLORS[a])
            ax.text(r[a]["ms"] + 0.01 * top, i, f"{r[a]['ms']:.1f} ms" + (f", x{r['forward']['ms'] / r[a]['ms']:.2g} on forward" if i > 1 else ""),
                    va="center", fontsize=8)
        ax.axvline(r["no emulator"]["ms"], c=COLORS["no emulator"], ls="--", lw=1)
        ax.set(yticks=range(len(arms)), yticklabels=arms, xlim=(0, 1.3 * top))
        ax.set_title(label + (" (same program as forward)" if r["same_program"] else ""), fontsize=9)
        ax.invert_yaxis()
        ax.spines[["top", "right"]].set_visible(False)
    fig.supxlabel(f"ms per likelihood gradient of {CHAINS} chains; dashed: everything but the emulator", fontsize=9)
    fig.savefig(path, dpi=130)


def main():
    def first(folders):
        found = [d for d in folders if (d / "01_model.h5").exists()]
        return found[0] if found else sys.exit(f"no finished stage 1 in {' or '.join(map(str, folders))}")

    results = {}
    if sys.argv[1:]:
        scenes = {Path(d).name if len(sys.argv) == 2 else d: Path(d) for d in sys.argv[1:]}
    else:
        scenes = {"Mock galaxy": first(GALAXY), "Mock quasar": first(QUASAR)}
    print(f"{jax.devices()[0].device_kind}, {CHAINS} chains; time, gain on 'now', working memory, gradient difference / rms")
    for label, wd in scenes.items():
        prepared = load_result(str(wd), 1)
        results[label] = measure(label, prepared.model, prepared.observations)
        if label == "Mock galaxy":
            for layout, shared in TNG.items():
                results[f"TNG-like, {layout}"] = measure(f"TNG-like, {layout}", *tng_like(prepared, shared))
    path = ROOT / "tests" / "misc" / ("bench_emulator_" + ("other_fits_" if sys.argv[1:] else "") + jax.default_backend())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix(".json").write_text(json.dumps(results, indent=1))
    figure(results, path.with_suffix(".png"))
    gain = {label: r["now"]["ms"] / r["pipeline"]["ms"] for label, r in results.items()}
    worst = min(gain, key=gain.get)
    print(f"\nVERDICT: the pipeline's emulator against every axis per pixel: x{gain[worst]:.2f} at worst ({worst}), x{max(gain.values()):.1f} at best; "
          f"below about 0.9 the rule in spased/models/shared_lookup.py is wrong on this device\nfigure: {path.with_suffix('.png')}")


if __name__ == "__main__":
    main()
