"""Do slides (spased/dev/slides.py) give more independent draws per hour at beta = 1? On the GPU, from a finished ladder; the ladder is only read.

    python scripts/slides_test.py galaxy                 # mock galaxy 18 x 18, tests/mock_galaxy/fitting_repeat/nrpt_start0_seed1_log.pkl
    python scripts/slides_test.py quasar                 # mock quasar, tests/mock_quasar/overnight/ladder_start0.pkl
    options: --minutes 15 (per arm), --ladder FILE, --start I
    python scripts/slides_test.py agn --results tests/agn_host_science/FOLDER       # a finished fit of agn_host_science.py: "HMC" is then that fit's own sampler
    python scripts/slides_test.py galaxy --report        # seconds, no sampling: the saved run again, with errors from the scatter of the 16 chains' means

Two arms from the same 16 cold states of the ladder, with the ladder's metric and step distribution, the leaner kernel and one metric for all chains (the same
transitions as the pipeline's): HMC alone, and HMC with ROUNDS slides of every galaxy-wide quantity after each sweep, learned from the ladder's cold states.

READING, fixed beforehand. Sweeps per draw are compared over windows of equal length: short runs look faster than they are.
  works      the slowest quantity gets at least 1.5 times more independent draws per hour, and every quantity agrees between the arms
  no gain    less than that. Then slides are not worth their complexity here.
  WRONG      a quantity whose centres differ by more than 3 of their errors, or widths by more than 30%: stop and look, slides must not change the posterior. These errors
             miss drifts slower than a quantity's own memory: the report at the end repeats the comparison with errors that hold them, and against the ladders.
Output: tests/misc/slides_test_<scene>.png, .npz and a table. Test code: ROUNDS is not derived.
"""
import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "tests" / "mock_galaxy")]
CHAINS, ROUNDS, DROP = 16, 3, 0.1                                                            # DROP: the first part of each arm, not scored


def tag(a):
    """Names the run's files: the scene, the folder of an AGN host fit, and the start if it is not the first."""
    return a.scene + (f"_{Path(a.results).resolve().name}" if a.scene == "agn" else "") + (f"_start{a.start}" if a.start else "")


def agn_ladder(folder):
    path = next((folder / n for n in ("ladder_light1.pkl", "ladder_log1.pkl") if (folder / n).exists()), None)
    return path, folder / "stages" if (folder / "stages").exists() else folder.parent / "stages"


def settled(st):
    """The cold states of an AGN host ladder without the first quarter, as agn_host_science.py reads them."""
    cold = st["prod"]["cold"]
    return cold[len(cold) // 4:]


def load(a):
    """(model, observations, target, ladder)"""
    from spased.dev import nrpt_physical as nr, smc_mutation as smc
    if a.scene == "agn":
        import agn_host_light  # noqa: F401  registers the arm of those fits
        import agn_host_arms as aha
        from spased.fitting import load_result
        path, stages = agn_ladder(Path(a.results).resolve())
        if path is None:
            sys.exit(f"no finished ladder in {a.results}")
        prepared, init = load_result(str(stages), 1), load_result(str(stages), 3)
        aha.log_times(prepared.model)
        target, st = aha.make_target(prepared, np.asarray(init.best_start, float)), nr.load_checkpoint(str(path))
        st["prod"]["cold"] = settled(st)
        print(f"[slides] ladder {path}: {len(st['prod']['cold'])} cold states without the first quarter", flush=True)
        return prepared.model, prepared.observations, target, st
    if a.scene == "quasar":
        import quasar_overnight as q
        prepared, starts, _ = q.stages(q.ROOT / "tests" / "mock_quasar" / "overnight")
        path, target = ROOT / "tests/mock_quasar/overnight" / f"ladder_start{a.start}.pkl", q.make_target(prepared, starts[a.start])
    else:
        import repeat_runs as rr
        from spased.fitting import load_result
        if a.mock:
            rr.use_mock(Path(a.mock).resolve())
        prepared, init = load_result(str(rr.WD), 1), load_result(str(rr.WD), 3)
        rr.declare_coordinates(prepared.model.components)
        prepared.model.set_parameters(np.asarray(init.starts, float)[a.start])
        path = rr.run_path(a.start, 1 + 2 * a.start, "log")
        target = smc.scene_target(prepared.observations, prepared.model, prepared.model.components, prepared.model.spatial_priors, preconditioners="identity",
                                  slices=False, verbose=0)
    path = Path(a.ladder) if a.ladder else path
    print(f"[slides] ladder {path}", flush=True)
    return prepared.model, prepared.observations, target, nr.load_checkpoint(str(path))


def ladder_kernel(a, space, s, st, target, model, observations):
    """The ladder's own kernel at beta = 1, one metric for all chains: ``kern(keys, theta, eps, L, L_cap, beta, M)`` and ``M``."""
    from spased.dev import nrpt_physical as nr, patch_light, scalable_metric as sc
    from spased.dev.lean_kernel import make_lean_kernel
    slot = int(st["slot_of"][len(st["betas"]) - 1])
    metric = lambda: nr._Metrics(space, s, st["betas"], np.array([int(st["slot_rung"][slot])]), [st["sources"][slot]], verbose=False).get(np.zeros(1, int))[0]
    if a.scene == "agn" and agn_ladder(Path(a.results).resolve())[0].name == "ladder_light1.pkl":   # those ladders sampled summed light
        with patch_light.in_driver(observations, model, patch=3):
            M, (full, _) = metric(), nr._compiled(target, s, space)
        return (lambda keys, th, eps, L, L_cap, beta, M: full(keys, th, eps, L, L_cap, beta, M, None, None)), M
    return make_lean_kernel(space, sc.make_structured_ops(space["metric_parts"]["structure"], s.kind, int(s.patch)), s.divergence_threshold, s.max_collisions), metric()


def quantities(model):
    """Galaxy-wide values, and each map's mean over the 16 pixels nearest the centre; masses and times in logs."""
    index, (ny, nx) = np.arange(model.ndim), model.layout.grid_shape
    centre = np.argsort(np.hypot(*(np.mgrid[:ny, :nx] - np.array([(ny - 1) / 2, (nx - 1) / 2])[:, None, None])).ravel(), kind="stable")[:16]
    f = {}
    for name in model.theta_index:
        i = index[model.theta_index[name]]
        log = np.log if name in ("tage", "tau") else (lambda x: x)
        if name in model.layout.spatial_names:
            i = i.reshape(ny * nx, -1)
            for j in range(i.shape[1]):
                tag = name + (f"[{j}]" if i.shape[1] > 1 else "")
                f[f"{tag}, level"] = lambda x, i=i[:, j], log=log: log(x[:, i]).mean(1)
                f[f"{tag}, centre"] = lambda x, i=i[centre, j], log=log: log(x[:, i]).mean(1)
        else:
            for j, k in enumerate(i.ravel()):
                f[name + (f"[{j}]" if i.size > 1 else "")] = lambda x, k=int(k), log=log: log(x[:, k])
    return f


def draws_apart(x):
    """Sweeps per independent draw of ``x`` (sweeps, chains): autocorrelation about the common mean, window 6 times the result."""
    x = x - x.mean()
    n = len(x)
    f = np.fft.rfft(x, 2 * n, 0)
    c = np.fft.irfft((f * f.conj()).real, 2 * n, 0)[:n].mean(1) / np.arange(n, 0, -1)
    t = 1.0
    for i in range(1, n // 2):
        t += 2 * c[i] / c[0]
        if i >= 6 * t:
            break
    return max(t, 1.0)


def ladders(a, names):
    """The scene's finished ladders, an answer from another sampler run: mean and sd of every quantity over all their cold states, and the error of the mean."""
    from spased.dev import nrpt_physical as nr
    from spased.fitting import load_result
    if a.scene == "agn":
        here = Path(a.results).resolve()
        folders = [f for f in (here, here.with_name(here.name + "_run2"), here.with_name(here.name.removesuffix("_run2"))) if agn_ladder(f)[0] is not None]
        paths, stage = list(dict.fromkeys(agn_ladder(f)[0] for f in folders)), agn_ladder(here)[1]
    elif a.scene == "quasar":
        folder, pattern, stage = ROOT / "tests/mock_quasar/overnight", "ladder_start*.pkl", ROOT / "tests/mock_quasar/overnight/stages"
    else:
        import repeat_runs as rr
        if a.mock:
            rr.use_mock(Path(a.mock).resolve())
        folder, pattern, stage = rr.WD, "nrpt_start*_seed*_log.pkl", rr.WD
    f, x, n = quantities(load_result(str(stage), 1).model), [], 0.0
    for path in (paths if a.scene == "agn" else sorted(folder.glob(pattern))):
        st = nr.load_checkpoint(str(path))
        cold = np.stack(settled(st) if a.scene == "agn" else st["prod"]["cold"]).astype(float)
        x.append(np.stack([f[k](cold) for k in names], 1))
        n = n + np.array([len(cold) / draws_apart(x[-1][:, [j]]) for j in range(len(names))])
    if not x:
        return None
    y = np.concatenate(x)
    return y.mean(0), y.std(0), y.std(0) / np.sqrt(n), len(x), len(y)


def report(path, reference=None):
    """Do the arms differ? Errors from the scatter of the chains' means, which hold any slow drift, also one that a quantity shares with a slower one and that its own
    autocorrelation window is too short to see. ``follows``: the shift expected if the only difference were the one in the slowest quantity."""
    z = np.load(path, allow_pickle=True)
    names, h, w = [str(n) for n in z["names"]], z["hmc"], z["slides"]
    slow = int(np.argmax([draws_apart(h[..., j]) for j in range(len(names))]))
    means = lambda x: x.mean(0)                                                              # (chain, quantity)
    sd = h.std((0, 1))
    shift = (means(w).mean(0) - means(h).mean(0)) / sd
    err = np.sqrt(means(h).var(0, ddof=1) / h.shape[1] + means(w).var(0, ddof=1) / w.shape[1]) / sd
    flat = h.reshape(-1, len(names))
    c = np.array([np.corrcoef(flat[:, slow], flat[:, j])[0, 1] for j in range(len(names))])
    rest = means(h) - c * sd / sd[slow] * means(h)[:, [slow]], means(w) - c * sd / sd[slow] * means(w)[:, [slow]]
    left = (rest[1].mean(0) - rest[0].mean(0)) / sd
    left_err = np.sqrt(rest[0].var(0, ddof=1) / h.shape[1] + rest[1].var(0, ddof=1) / w.shape[1]) / sd
    print(f"{path.name}: {len(h)} and {len(w)} sweeps, {h.shape[1]} chains; slowest with HMC alone: {names[slow]}\n{'':20s} shift (sd)   error: own window, chain means   shift / error   "
          f"correlation with {names[slow]}, follows   what is left (sd / its error)")
    for j, n in enumerate(names):
        own = np.sqrt(sum(x[..., j].var() * draws_apart(x[..., j]) / x[..., j].size for x in (h, w))) / sd[j]
        print(f"{n:20s} {shift[j]:+8.3f}   {own:16.3f} {err[j]:12.3f}   {shift[j] / err[j]:+13.1f}   {c[j]:+16.2f} {c[j] * shift[slow]:+17.3f}   "
              + ("" if j == slow else f"{left[j]:+14.3f} / {left[j] / left_err[j]:+.1f}"))
    if reference is not None:
        m, s, e, runs, states = reference
        print(f"\nagainst {runs} finished ladders ({states} cold states): shift of the centre in sd (in errors), and width\n{'':20s}        HMC alone                HMC + slides")
        for j, n in enumerate(names):
            line = ""
            for x in (h, w):
                y, own = x[..., j], means(x)[:, j].std(ddof=1) / np.sqrt(x.shape[1])
                line += f"   {(y.mean() - m[j]) / s[j]:+7.3f} ({(y.mean() - m[j]) / np.hypot(e[j], own):+.1f})  x{y.std() / s[j]:.2f}"
            print(f"{n:20s}{line}")
    if "quasar" in path.name and "tau" in names:                                             # the plan's active question (2026-12-23): Gaussian approximation 16.4% and 4.8%
        for edge, expected in ((2.2, 16.4), (1.0, 4.8)):
            low = [100 * (x[..., names.index("tau")] < np.log(edge)).mean(0) for x in (h, w)]
            print(f"\nshare of the posterior below tau = {edge} Gyr: " + ", ".join(f"{k} {v.mean():.1f} +- {v.std(ddof=1) / np.sqrt(len(v)):.1f}%" for k, v in zip(("HMC alone", "HMC + slides"), low))
                  + f"; expected about {expected}%", end="")
        print()
    worst = np.max(np.abs(shift / err))
    print(f"\nLargest shift: {worst:.1f} errors among {len(names)} related quantities (15 + 15 degrees of freedom: above about 3.5 would be a real difference)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene", choices=["galaxy", "quasar", "agn"])
    ap.add_argument("--results", help="agn: the folder of a finished fit of agn_host_science.py")
    ap.add_argument("--minutes", type=float, default=15.0)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--ladder", help="another finished ladder of the same scene and start")
    ap.add_argument("--mock", help="galaxy: another folder made by repeat_runs.py")
    ap.add_argument("--report", action="store_true", help="score the saved run again")
    a = ap.parse_args()
    if a.report:
        path = ROOT / "tests" / "misc" / f"slides_test_{tag(a)}.npz"
        return report(path, ladders(a, [str(n) for n in np.load(path, allow_pickle=True)["names"]]))
    import jax
    import jax.numpy as jnp
    from spased.dev import nrpt_physical as nr, smc_mutation as smc
    from spased.dev.slides import Slides
    from spased.utils.progress import tqdm
    model, observations, target, st = load(a)
    s, top = nr._run_settings(st), len(st["betas"]) - 1
    space = smc._space(target, False, s.coordinates)
    kern, M = ladder_kernel(a, space, s, st, target, model, observations)
    cold, dist, one = np.stack(st["prod"]["cold"]), st["dist"][top], jnp.ones(CHAINS, jnp.float32)
    start = jnp.asarray(cold[np.linspace(0, len(cold) - 1, CHAINS).astype(int)], jnp.float32)
    slides, t0 = Slides(space, model, observations), time.time()
    table = slides.learn(cold[:: max(1, len(cold) // 2048)])
    print(f"[slides] learned from {min(len(cold), 2048)} cold states in {time.time() - t0:.0f} s; noise x sd: " + ", ".join(f"{k} {v[0]:.0f} -> {v[1]:.1f}" for k, v in table.items()), flush=True)
    f, runs = quantities(model), {}
    for arm in ("HMC", "HMC + slides"):
        rng, key, th, rows, used, taken, q = np.random.default_rng(0), jax.random.PRNGKey(0), start, [], np.zeros(2), [], 0
        bar, t_end = tqdm(total=round(60 * a.minutes), desc=f"[slides] {arm}", unit="s"), None
        while t_end is None or time.time() < t_end:
            i = rng.choice(len(dist["p"]), p=dist["p"])
            L, t0 = int(dist["L"][i]), time.perf_counter()
            th = kern(jax.random.split(jax.random.fold_in(key, 2 * q), CHAINS), th, jnp.full(CHAINS, dist["eps"][i], jnp.float32), jnp.full(CHAINS, L, jnp.int32), jnp.int32(L), one, M)[0]
            th.block_until_ready()
            t1 = time.perf_counter()
            if arm != "HMC":
                th, ok = slides.move(jax.random.split(jax.random.fold_in(key, 2 * q + 1), CHAINS), th, ROUNDS)
                th.block_until_ready()
                taken.append(np.asarray(ok).mean(0))
            if t_end is None:                                                                # the first sweep compiles
                t_end = time.time() + 60 * a.minutes
            else:
                used += t1 - t0, time.perf_counter() - t1
                bar.update(min(time.perf_counter() - t0, bar.total - bar.n))
            x = np.asarray(th, float)
            rows.append([g(x) for g in f.values()])                                          # (quantity, chain)
            q += 1
        bar.close()
        runs[arm] = dict(x=np.moveaxis(np.asarray(rows), 1, 2)[int(DROP * len(rows)):], sweep=used.sum() / max(q - 1, 1))
        print(f"[slides] {arm}: {q} sweeps, {used[0] / max(q - 1, 1):.3f} s HMC and {used[1] / max(q - 1, 1):.3f} s slides per sweep"
              + ("; accepted " + ", ".join(f"{k} {v:.2f}" for k, v in zip(slides.names, np.mean(taken, 0))) if taken else ""), flush=True)
    h, w = runs["HMC"], runs["HMC + slides"]                                                 # x: (sweep, chain, quantity)
    n = min(len(h["x"]), len(w["x"]))
    windows = lambda x: [x[s0:s0 + n] for s0 in np.unique(np.linspace(0, len(x) - n, 5).astype(int))]
    print(f"\nwindows of {n} sweeps{'':12s} sweeps per draw       draws per hour, 16 chains      with - without slides\n{'':28s}  HMC   + slides       HMC   + slides   gain     centre (errors)   width")
    res, wrong = {}, []
    for j, name in enumerate(f):
        t = [np.mean([draws_apart(y) for y in windows(r["x"][..., j])]) for r in (h, w)]
        rate = [CHAINS * 3600 / (r["sweep"] * tt) for r, tt in zip((h, w), t)]
        x, y = h["x"][..., j], w["x"][..., j]
        err = np.sqrt(x.var() * t[0] / x.size + y.var() * t[1] / y.size)
        d, ratio = y.mean() - x.mean(), y.std() / x.std()
        res[name] = (*t, *rate, d / x.std(), d / err, ratio)
        if abs(d) > 3 * err or not 1 / 1.3 < ratio < 1.3:
            wrong.append(name)
        print(f"{name:28s}{t[0]:5.0f} {t[1]:10.0f} {rate[0]:9.0f} {rate[1]:10.0f}   x{rate[1] / rate[0]:4.1f}   {d / x.std():+6.2f} sd ({d / err:+.1f})   x{ratio:.2f}")
    slow = [min(r[2] for r in res.values()), min(r[3] for r in res.values())]
    verdict = f"WRONG: {', '.join(wrong)} differ between the arms" if wrong else ("works" if slow[1] >= 1.5 * slow[0] else "no gain")
    print(f"\nVERDICT: {verdict}. Slowest quantity: {slow[0]:.0f} draws per hour with HMC alone, {slow[1]:.0f} with slides (x{slow[1] / slow[0]:.1f})")
    out = ROOT / "tests" / "misc" / f"slides_test_{tag(a)}"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out.with_suffix(".npz"), names=list(f), hmc=h["x"], slides=w["x"], seconds=[h["sweep"], w["sweep"]])
    import matplotlib.pyplot as plt
    order = sorted(res, key=lambda k: res[k][2])[::-1]
    fig, ax = plt.subplots(figsize=(8, 1.2 + 0.32 * len(order)), layout="constrained")
    for c, i, label in (("#257de0", 2, "HMC"), ("#f47230", 3, "HMC + slides")):
        ax.plot([res[k][i] for k in order], range(len(order)), "o", ms=8, c=c, mec="w", label=label)
    ax.set(xscale="log", yticks=range(len(order)), yticklabels=order, xlabel="independent draws per hour of sampling, 16 chains", title=f"{a.scene}: {verdict}")
    ax.grid(axis="x", c="#e7e7e7")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.savefig(out.with_suffix(".png"), dpi=130)
    print(f"figure: {out.with_suffix('.png')}\n")
    report(out.with_suffix(".npz"), ladders(a, list(f)))


if __name__ == "__main__":
    if "agn" in sys.argv:                                                                    # as those fits ran: summed light needs the emulator that shares look-ups
        from spased.dev import fast_emulator
        with fast_emulator.enabled(shared=True):
            main()
    else:
        main()
