"""Where does a sweep's time go? Knock out one part of the pipeline's kernel at a time and time a leapfrog step. No sampling.

    python scripts/profile_sweep.py                     # mock quasar, and TNG's size with delayed-tau and with binned SFHs
    python scripts/profile_sweep.py --scenes tng        # some of: quasar tng bins
    python scripts/profile_sweep.py --fit WORKDIR ...   # other fits: folders with a finished stage 1

One leapfrog step of 16 chains (float32), as a ladder runs them: 16 temperatures, each with its own metric. The parts are the drops in time when
one more thing is replaced by something that costs nothing, in this order: the emulator, the rest of the likelihood (PSF, pixels, chi^2), the
priors, the metric, the random numbers. What is left is bookkeeping. Then the same step with the leaner kernel of spased/dev/lean_kernel.py, with
one metric per chain (a ladder) and with one for all (chains at beta = 1), and with a coarser metric patch. Last, what the driver does on the
CPU between kernel calls, per sweep of N temperatures.

"bins" builds a small emulator for a model with maps of SFR ratios (needs FSPS and SPS_HOME; skipped without). Its data are noise: a test of time only.
Output: tests/misc/profile_sweep_<device>.json and .png. A few minutes, most of it compiling.
"""
import argparse
import contextlib
import json
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
warnings.filterwarnings("ignore")
import scipy.optimize, scipy.sparse.csgraph, scipy.cluster.vq, scipy.special  # noqa: E401,F401  (before jax: scripts/cells/README.md)
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "tests" / "mock_galaxy")]
import jax
import jax.numpy as jnp
import bench_fast_emulator as bench
from spased.dev.lean_kernel import make_lean_kernel
from spased.fitting import load_result
from spased.inference import nrpt, physical_kernel as pk, scalable_metric as sc
from spased.inference.target import scene_target

CHAINS = 16
SHORT, LONG, REPEATS = (2, 34, 5) if jax.default_backend() == "gpu" else (2, 10, 2)            # steps timed; a CPU step at TNG's size takes 0.5 s


@contextlib.contextmanager
def no_random_numbers():
    real = jax.random.normal
    jax.random.normal = lambda key, shape=(), dtype=jnp.float32: jnp.full(shape, 0.5, dtype)
    try:
        yield
    finally:
        jax.random.normal = real


def step_ms(call):
    """ms per leapfrog step: the difference of a long and a short trajectory, so that set-up and the final evaluation drop out."""
    call(SHORT), call(LONG)
    t = {n: [] for n in (SHORT, LONG)}
    for _ in range(REPEATS):
        for n in t:
            t0 = time.perf_counter()
            call(n)
            t[n].append(time.perf_counter() - t0)
    return 1e3 * (np.min(t[LONG]) - np.min(t[SHORT])) / (LONG - SHORT)


def pipeline_step(space, ops, M, c, X):
    kern = pk.make_affine_kernel(space, 1000.0, 100, per_chain_metric=True, per_chain_beta=True, ops_fn=ops, fill=True)
    keys, one = jax.random.split(jax.random.PRNGKey(0), CHAINS), jnp.ones(CHAINS, X.dtype)
    return step_ms(lambda n: jax.block_until_ready(kern(keys, X, 1e-3 * one, jnp.full(CHAINS, n, jnp.int32), jnp.int32(n), one, M, c, jnp.zeros(1, X.dtype))))


def lean_step(space, ops, M, X):
    kern = make_lean_kernel(space, ops, max_collisions=100)
    keys, one = jax.random.split(jax.random.PRNGKey(0), CHAINS), jnp.ones(CHAINS, X.dtype)
    return step_ms(lambda n: jax.block_until_ready(kern(keys, X, 1e-3 * one, jnp.full(CHAINS, n, jnp.int32), jnp.int32(n), one, M)))


def host_ms(target, X, N=98):
    """What the driver does on the CPU once per sweep, for N temperatures."""
    th, V, rep, betas = np.repeat(X[:1], N, 0), np.zeros(N), np.arange(N), np.linspace(0, 1, N)
    out = {}
    for name, f in {"quantities": lambda: nrpt._quantities(target, th), "summaries": lambda: nrpt._summaries(target, th),
                    "swaps": lambda: nrpt._swap(th, V, rep, betas, 0, np.random.default_rng(0)),
                    "prior draw": lambda: target["sample_reference"](np.random.default_rng(0), 1)}.items():
        if name == "quantities" and target.get("quantity_fn") is None:
            continue
        f()
        t0 = time.perf_counter()
        f()
        out[name] = 1e3 * (time.perf_counter() - t0)
    return out


def profile(label, model, observations):
    lo, hi = (np.asarray(b, float) for b in model.layout.bounds())
    x0 = np.clip(np.asarray(model.theta, float), lo + 0.1 * (hi - lo), hi - 0.1 * (hi - lo))
    target = scene_target(model, observations, x0, verbose=0)
    space = nrpt.physical_space(target, False, "declared")
    X = jnp.asarray(np.repeat(x0[None], CHAINS, 0), jnp.float32)
    print(f"\n{label}: {model.layout.grid_shape[0]} x {model.layout.grid_shape[1]}, {model.ndim} parameters", flush=True)
    res = {"ndim": int(model.ndim)}

    def metrics(patch):
        s = nrpt.NRPTSettings(patch=patch, batch_size=CHAINS)
        slots = nrpt._Metrics(space, s, np.array([1.0]), np.array([0]), [("start", x0)], verbose=False)
        M, c = slots.get(np.zeros(CHAINS, int))
        return sc.make_structured_ops(space["metric_parts"]["structure"], s.kind, patch), M, c, slots.nbytes_per_metric / 1e6

    for fine in (2, 3, 4):                                                           # the finest metric that fits in memory
        try:
            ops, M, c, mb = metrics(fine)
            total = pipeline_step(space, ops, M, c, X)
            break
        except Exception as err:
            print(f"  patch {fine} does not run here ({type(err).__name__}); trying a coarser one", flush=True)
            ops = M = c = None
    else:
        raise RuntimeError("no metric fits in memory")
    res.update(metric_MB=mb, patch=fine)
    free = dict(space, V=lambda th: 0.0 * jnp.sum(th))                               # no likelihood
    empty = dict(free, log_q=lambda th: 0.0 * jnp.sum(th))                           # and no prior
    tiny = lambda _: {"apply": lambda z: 1e-3 * z, "solve": lambda w: 1e3 * w, "row": lambda i: jnp.zeros(model.ndim, X.dtype).at[i].set(1e-3)}
    t = {"all": total}
    with bench.no_emulator():
        t["emulator"] = pipeline_step(space, ops, M, c, X)
    t["PSF, pixels, chi2"] = pipeline_step(free, ops, M, c, X)
    t["priors"] = pipeline_step(empty, ops, M, c, X)
    t["metric"] = pipeline_step(empty, tiny, M, c, X)
    with no_random_numbers():
        t["random numbers"] = pipeline_step(empty, tiny, M, c, X)
    names, times = list(t), list(t.values())
    parts = {n: max(a - b, 0.0) for n, a, b in zip(names[1:], times[:-1], times[1:])}
    parts["bookkeeping"] = times[-1]
    res.update(total=times[0], parts=parts)
    print(f"  pipeline kernel, patch {fine} (one metric {mb:.0f} MB): {times[0]:8.2f} ms per step of {CHAINS} chains")
    for n, v in sorted(parts.items(), key=lambda kv: -kv[1]):
        print(f"      {n:20s} {v:8.2f} ms  {100 * v / times[0]:4.0f}%", flush=True)
    first = lambda M: jax.tree_util.tree_map(lambda a: a[:1], M)
    res["lean"] = {}
    for patch in [p for p in (2, 3, 4, 6) if p >= fine]:
        if patch > fine:
            ops, M, c, mb = metrics(patch)
        for name, m in ((f"patch {patch}, a metric per chain", M), (f"patch {patch}, one for all", first(M))):
            res["lean"][name] = lean_step(space, ops, m, X)
            print(f"  leaner kernel, {name:32s} {res['lean'][name]:8.2f} ms   (x{times[0] / res['lean'][name]:.1f}; metric {mb:.0f} MB)", flush=True)
    res["host"] = host_ms(target, np.asarray(X))
    print("  driver on the CPU, per sweep of 98 temperatures: " + ", ".join(f"{k} {v:.1f} ms" for k, v in res["host"].items()), flush=True)
    return res


def binned_scene(n=69, scale=0.04998241614119807, nbins=4):
    """TNG's grid with maps of mass, dust and ``nbins - 1`` SFR ratios, one metallicity, made-up data."""
    import fit_setup as fs
    from spased import priors
    from spased.models import Model, PixelGrid
    from spased.models.photometry_emulator import build_photometry_emulator
    from spased.observation import ImageObservation
    from spased.priors import ContinuityPrior
    from spased.spectral import ModelComponents, SSPStars, NebularLines, NebularContinuum, DustAttenuation, IGMAbsorption
    from spased.spectral.sfh import ContinuityBins
    from spased.utils.cosmology import age_of_universe_yr
    z, T = fs.gm.ZRED, lambda lo, hi: priors.TopHat(mini=lo, maxi=hi)
    edges = np.r_[0.0, np.linspace(7.5, np.log10(age_of_universe_yr(z)), nbins)]
    stars = SSPStars(basis="bins", sfh=ContinuityBins(nbins), agebins=np.stack([edges[:-1], edges[1:]], 1), zred=z)
    parts = ModelComponents([stars, NebularLines(exclude=list(fs.gm.NEBULAR_EXCLUDE) or None), NebularContinuum(), DustAttenuation("calzetti", birth="ratio"),
                             IGMAbsorption()], param_ties={"gas_logz": "logzsol"})
    params = {"shared": {"zred": {"init": z}, "logzsol": {"free": True, "init": -0.3, "prior": T(-1.98, 0.19)}, "dust_ratio": {"init": fs.gm.SHARED["dust_ratio"]},
                         "gas_logu": {"init": fs.gm.GAS_LOGU}, "igm_factor": {"init": 1.0}},
              "spatial": {"logmass": {"free": True, "init": 7.0, "prior": T(4.0, 12.0)}, "dust2": {"free": True, "init": 0.3, "prior": T(0.0, 8.0)},
                          "logsfr_ratios": {"free": True, "init": np.zeros(nbins - 1), "prior": T(-5.0, 5.0)}}}
    model = Model(parts, params, PixelGrid(n_x=n, n_y=n, pixel_scale=scale), verbose=False,
                  spatial_priors=[ContinuityPrior(pixel_sigma={"logmass": 0.44, "dust2": 0.25, "logsfr_ratios": 0.3})])
    y, x = np.mgrid[-10:11, -10:11]
    psf, rng = np.exp(-(x ** 2 + y ** 2) / 8.0), np.random.default_rng(1)
    obs = [ImageObservation(flux=1e-10 * rng.normal(1, 0.1, (n, n)), uncertainty=np.full((n, n), 1e-11), mask=np.zeros((n, n), bool), filter_name=o._filter,
                            psf=psf / psf.sum(), pixel_scale=scale, model_pixel_scale=scale) for o in fs.load_observations().prepare(fs.build_fit_model().pixel_grid)]
    for o in obs:
        o.rectify()
    model.emulator = build_photometry_emulator(model, obs, parts, verbose=False)
    return model, obs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenes", nargs="+", default=["quasar", "tng", "bins"], choices=["quasar", "tng", "bins"])
    ap.add_argument("--fit", nargs="+", default=[], help="folders with a finished stage 1, instead of the scenes")
    a = ap.parse_args()
    print(f"{jax.devices()[0].device_kind}, JAX {jax.__version__}; one leapfrog step of {CHAINS} chains")
    out, first = {}, lambda folders: next((d for d in folders if (d / "01_model.h5").exists()), None)

    def one(label, make):
        try:
            out[label] = profile(label, *make())
        except Exception as err:                                                     # the other scenes are still worth having
            print(f"\n{label}: skipped ({type(err).__name__}: {str(err)[:300]})", flush=True)

    stage1 = lambda d: (lambda p: (p.model, p.observations))(load_result(str(d), 1))
    if a.fit:
        for d in a.fit:
            one(Path(d).name, lambda d=d: stage1(d))
    else:
        if "quasar" in a.scenes:
            one("Mock quasar", lambda: stage1(first(bench.QUASAR)))
        if "tng" in a.scenes:
            one("TNG's size, delayed tau (5 maps)", lambda: bench.tng_like(load_result(str(first(bench.GALAXY)), 1), ()))
        if "bins" in a.scenes:
            one("TNG's size, 4 age bins (5 maps)", binned_scene)
    path = ROOT / "tests" / "misc" / f"profile_sweep_{jax.default_backend()}"
    path.with_suffix(".json").write_text(json.dumps(out, indent=1))
    if out:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(9, 1.4 + 0.7 * len(out)), layout="constrained")
        colors = dict(zip(["emulator", "PSF, pixels, chi2", "priors", "metric", "random numbers", "bookkeeping"],
                          ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#9a9a9a"]))
        for i, (label, r) in enumerate(out.items()):
            left = 0.0
            for n, v in r["parts"].items():
                ax.barh(i, 100 * v / sum(r["parts"].values()), 0.6, left=left, color=colors[n], edgecolor="w", linewidth=2, label=n if i == 0 else None)
                left += 100 * v / sum(r["parts"].values())
        ax.set(yticks=range(len(out)), yticklabels=[f"{k}\n{r['total']:.1f} ms per step" for k, r in out.items()], xlabel="% of a leapfrog step", xlim=(0, 100))
        ax.invert_yaxis()
        ax.legend(ncol=6, fontsize=8, frameon=False, loc="lower center", bbox_to_anchor=(0.45, 1.0))
        ax.spines[["top", "right"]].set_visible(False)
        fig.savefig(path.with_suffix(".png"), dpi=130)
        print(f"\nfigure: {path.with_suffix('.png')}")


if __name__ == "__main__":
    main()
