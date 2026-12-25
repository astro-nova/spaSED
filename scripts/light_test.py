"""HMC in summed light, with a metric averaged over the posterior, plus slides: how many independent draws per hour at beta = 1? On the GPU, from a finished ladder (only read).

    python scripts/light_test.py galaxy                  # after slides_test.py galaxy, whose two arms it is compared with
    python scripts/light_test.py quasar
    python scripts/light_test.py agn --results tests/agn_host_science/FOLDER
    options: --minutes 15, --ladder FILE, --start I, --patch 3 (summed light), --cell 6 (coarse cells)
             --coordinate flux: every pixel above the noise in flux instead of the summed light of patches (spased/dev/flux_coordinate.py, 2026-12-25)
             --stages auto: leapfrog or a three-stage integrator, whichever moves the chains further per gradient in the pilot (expected: three stages at TNG's size,
             leapfrog on small scenes)

The new sampler: the coordinates of spased/dev/patch_light.py, the metric of spased/dev/light_metric.py from 16 cold states of the ladder, steps from the library's pilot rule (three
rounds of 12 sweeps), then the frozen kernel with three rounds of slides after each sweep. Same 16 starting states as slides_test.py.

READING, fixed beforehand. Against the saved arm "HMC + slides" and against the ladders, errors from the scatter of the 16 chains' means:
  works      the slowest quantity gets at least 1.5 times more independent draws per hour than with HMC + slides, and no centre is more than 3.5 errors from the ladders'
  no gain    less than that
  LOOK       a centre more than 3.5 errors away. A width that is larger than the ladders' in the bright centre is expected: log mass was found to miss a tail there (four age
             bins, 2026-12-24); a narrower one is not.
Slope check (spased/dev/slope_check.py): an exact identity that draws of the posterior obey, for the new chains and for the ladder's own cold states. "fails" means that those draws
do not follow the posterior; "passes" proves nothing.
Output: tests/misc/light_test_<scene>.npz and the table.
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
import slides_test as other

CHAINS, ROUNDS = other.CHAINS, other.ROUNDS


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene", choices=["galaxy", "quasar", "agn"])
    ap.add_argument("--results", help="agn: the folder of a finished fit of agn_host_science.py")
    ap.add_argument("--max-single", type=int, default=3000, help="at most this many (pixel, map) pairs resolved singly: a memory setting")
    ap.add_argument("--minutes", type=float, default=15.0)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--ladder")
    ap.add_argument("--mock")
    ap.add_argument("--patch", type=int, default=3)
    ap.add_argument("--cell", type=int, default=6)
    ap.add_argument("--no-slides", action="store_true")
    ap.add_argument("--coordinate", choices=["light", "flux"], default="light")
    ap.add_argument("--stages", choices=["1", "2", "3", "auto"], default="1", help="1: leapfrog; auto: the pilot picks 1 or 3")
    a = ap.parse_args()
    import jax
    import jax.numpy as jnp
    from spased.dev import nrpt_physical as nr, smc_mutation as smc
    from spased.dev.lean_kernel import make_lean_kernel
    from spased.dev.light_metric import build_light_metric, light_ops
    from spased.dev.scalable_metric import make_structured_ops
    from spased.dev.slides import Slides
    from spased.dev.slope_check import map_levels, slope_check
    from spased.utils.progress import tqdm
    model, observations, target, st = other.load(a)
    s = nr._run_settings(st)
    space = smc._space(target, False, s.coordinates)
    cold = np.stack(st["prod"]["cold"])
    spaced = lambda n: cold[np.linspace(0, len(cold) - 1, n).astype(int)]
    t0 = time.time()
    M, shift, report = build_light_metric(space, model, observations, spaced(CHAINS), patch=a.patch, cell=a.cell, max_single=a.max_single, coordinate=a.coordinate,
                                          draws=cold[:: max(1, len(cold) // 2048)] if a.coordinate == "flux" else None)
    print(f"[light] metric in {time.time() - t0:.0f} s: dense factor {report['coarse']}^2 ({report['MB']:.0f} MB), pixels of their own per map {report['single']}, "
          f"{100 * report['shifted']:.0f}% of the pixels in {'flux' if a.coordinate == 'flux' else 'summed light'}", flush=True)
    M = {k: v[None] for k, v in M.items()}
    slides = None if a.no_slides else Slides(space, model, observations)
    if slides is not None:
        slides.learn(cold[:: max(1, len(cold) // 2048)])
    rng, key, th, one, q = np.random.default_rng(0), jax.random.PRNGKey(0), jnp.asarray(spaced(CHAINS), jnp.float32), jnp.ones(CHAINS, jnp.float32), 0

    def sweep(kern, th, eps, L):
        nonlocal q
        out = kern(jax.random.split(jax.random.fold_in(key, 2 * q), CHAINS), th, jnp.asarray(eps, jnp.float32), jnp.asarray(L, jnp.int32), jnp.int32(int(np.max(L))), one, M)
        q += 1
        return out

    def pilot(stages, th):
        """Step sizes and lengths by the driver's pilot rule, starting well above and below what is likely, then 12 sweeps with them: ``(movement per gradient, kernel, steps, states)``"""
        kern = make_lean_kernel(space, light_ops(report), s.divergence_threshold, s.max_collisions, shift=shift, stages=stages)
        eps_max, L_max, rule = 0.5, 20, nr._pilot_settings()
        for _ in range(3):
            rows = []
            for _ in range(12):
                eps, L = rng.uniform(0, eps_max, CHAINS), stages * rng.integers(1, max(L_max // stages, 1) + 1, CHAINS)           # whole steps of the integrator
                out = sweep(kern, th, eps, L)
                th = out[0]
                rows.append([eps, L] + [np.asarray(out[k]) for k in (2, 3, 4)])
            dist, info = smc.pretune_update(*(np.concatenate([r[k] for r in rows]) for k in range(5)), L_max, rule)
            eps_max, L_max = info["eps_next"], info["L_max_next"]
        moved, spent = 0.0, 0
        for i in rng.choice(len(dist["p"]), p=dist["p"], size=12):
            out = sweep(kern, th, np.full(CHAINS, dist["eps"][i]), np.full(CHAINS, int(dist["L"][i])))
            th, moved, spent = out[0], moved + float(np.mean(np.asarray(out[15]))), spent + int(dist["L"][i])                    # 15: acceptance x squared jump, in the metric's units
        return moved / spent, kern, dist, th
    pilots = {k: pilot(k, th) for k in ((1, 3) if a.stages == "auto" else (int(a.stages),))}
    stages = max(pilots, key=lambda k: pilots[k][0])
    _, kern, dist, th = pilots[stages]
    if len(pilots) > 1:
        print("[light] movement per gradient: " + ", ".join(f"{ {1: 'leapfrog', 3: 'three stages'}[k]} {v[0]:.1f}" for k, v in pilots.items()), flush=True)
    print(f"[light] steps {dist['p'] @ dist['eps']:.3f} on average, {dist['p'] @ dist['L']:.0f} per trajectory (the ladder's own kernel: {st['dist'][-1]['p'] @ st['dist'][-1]['eps']:.3f}, "
          f"{st['dist'][-1]['p'] @ st['dist'][-1]['L']:.0f})", flush=True)
    f, rows, used, accepted, t_end = other.quantities(model), [], np.zeros(2), [], None
    kept, every = [], 1                                                                      # 50 to 100 sweeps spread over the run, for the slope check
    bar = tqdm(total=round(60 * a.minutes), desc="[light] sampling", unit="s")
    while t_end is None or time.time() < t_end:
        i = rng.choice(len(dist["p"]), p=dist["p"])
        t0 = time.perf_counter()
        out = sweep(kern, th, np.full(CHAINS, dist["eps"][i]), np.full(CHAINS, int(dist["L"][i])))
        th = jax.block_until_ready(out[0])
        t1 = time.perf_counter()
        if slides is not None:
            th, _ = slides.move(jax.random.split(jax.random.fold_in(key, 2 * q + 1), CHAINS), th, ROUNDS)
            th.block_until_ready()
        if t_end is None:
            t_end = time.time() + 60 * a.minutes
        else:
            used += t1 - t0, time.perf_counter() - t1
            bar.update(min(time.perf_counter() - t0, bar.total - bar.n))
        accepted.append(float(np.mean(np.asarray(out[3]))))
        x = np.asarray(th, float)
        if len(rows) % every == 0:
            kept.append(np.asarray(th))
            if len(kept) == 100:
                kept, every = kept[::2], 2 * every
        rows.append([g(x) for g in f.values()])                                              # (quantity, chain)
    bar.close()
    n, names = max(len(rows) - 1, 1), list(f)
    x, seconds = np.moveaxis(np.asarray(rows), 1, 2)[int(other.DROP * len(rows)):], used.sum() / n
    print(f"[light] {len(rows)} sweeps, {used[0] / n:.3f} s HMC and {used[1] / n:.3f} s slides per sweep, acceptance {np.mean(accepted):.2f}", flush=True)
    kind = ("" if a.coordinate == "light" else f"_{a.coordinate}") + ("" if a.stages == "1" else f"_{a.stages}stages")
    path = ROOT / "tests" / "misc" / f"light_test_{other.tag(a)}{kind}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, names=names, light=x, seconds=seconds)
    slot = int(st["slot_of"][len(st["betas"]) - 1])
    M1 = nr._Metrics(space, s, st["betas"], np.array([int(st["slot_rung"][slot])]), [st["sources"][slot]], verbose=False).get(np.zeros(1, int))[0]
    ops = make_structured_ops(space["metric_parts"]["structure"], s.kind, int(s.patch))({k: v[0] for k, v in M1.items()})
    m = min(len(cold) // CHAINS, 100)
    blocks = cold[len(cold) % CHAINS:].reshape(CHAINS, -1, cold.shape[-1])                    # the ladder's one cold sequence, in consecutive blocks
    for label, draws in (("the new chains", np.stack(kept[max(1, int(other.DROP * len(kept))):])), ("the ladder's cold states", blocks[:, np.linspace(0, blocks.shape[1] - 1, m).astype(int)].swapaxes(0, 1))):
        p, table = slope_check(space, draws, map_levels(model), ops["apply"], ops["apply_T"])
        worst = max(table, key=lambda k: abs(table[k][1]))
        print(f"[light] slope check, {label}: {'FAILS' if p < 0.01 else 'passes'} (p = {p:.1g}); largest deviation {worst}, {table[worst][0]:+.2f} sd, {table[worst][1]:+.1f} errors", flush=True)
    arms = {}
    saved = ROOT / "tests" / "misc" / f"slides_test_{other.tag(a)}.npz"
    if saved.exists():
        z = np.load(saved, allow_pickle=True)
        assert [str(k) for k in z["names"]] == names, "slides_test.py recorded other quantities"
        arms = {"HMC": (z["hmc"], float(z["seconds"][0])), "HMC + slides": (z["slides"], float(z["seconds"][1]))}
    earlier = ROOT / "tests" / "misc" / f"light_test_{other.tag(a)}.npz"
    if kind and earlier.exists():                                                            # the run with this script's defaults: summed light, leapfrog
        z = np.load(earlier, allow_pickle=True)
        if [str(k) for k in z["names"]] == names:
            arms["light + slides"] = (z["light"], float(z["seconds"]))
    arms[a.coordinate + (f" {stages} st." if stages > 1 else "") + (" + slides" if slides is not None else "")] = (x, seconds)
    reference = other.ladders(a, names)
    length = min(len(y) for y, _ in arms.values())
    rate = {k: [CHAINS * 3600 / (sec * np.mean([other.draws_apart(y[s0:s0 + length, :, j]) for s0 in np.unique(np.linspace(0, len(y) - length, 5).astype(int))])) for j in range(len(names))]
            for k, (y, sec) in arms.items()}
    last = list(arms)[-1]
    print(f"\nindependent draws per hour, 16 chains (windows of {length} sweeps)" + (f"; centre and width against {reference[3]} ladders" if reference else "") + f"\n{'':20s}" + "".join(f"{k:>16s}" for k in arms))
    away = []
    for j, name in enumerate(names):
        line = f"{name:20s}" + "".join(f"{rate[k][j]:16.0f}" for k in arms)
        if reference:
            m, sd, e, *_ = reference
            own = x[:, :, j].mean(0).std(ddof=1) / np.sqrt(CHAINS)
            z = (x[..., j].mean() - m[j]) / np.hypot(e[j], own)
            away += [name] if abs(z) > 3.5 else []
            line += f"      {(x[..., j].mean() - m[j]) / sd[j]:+.3f} sd ({z:+.1f} errors), x{x[..., j].std() / sd[j]:.2f}"
        print(line)
    if a.scene == "quasar" and "tau" in names:                                               # the plan's active question (2026-12-23): Gaussian approximation 16.4% and 4.8%
        for edge, expected in ((2.2, 16.4), (1.0, 4.8)):
            low = {k: 100 * (y[..., names.index("tau")] < np.log(edge)).mean(0) for k, (y, _) in arms.items()}
            print(f"share of the posterior below tau = {edge} Gyr: " + ", ".join(f"{k} {v.mean():.1f} +- {v.std(ddof=1) / np.sqrt(CHAINS):.1f}%" for k, v in low.items()) + f"; expected about {expected}%")
    if "HMC + slides" in arms and last != "HMC + slides":
        gain = min(rate[last]) / min(rate["HMC + slides"])
        print(f"\nVERDICT: " + (f"LOOK at {', '.join(away)}" if away else "works" if gain >= 1.5 else "no gain")
              + f". Slowest quantity: " + ", ".join(f"{k} {min(v):.0f}" for k, v in rate.items()) + f" draws per hour (x{gain:.1f} on HMC + slides, x{min(rate[last]) / min(rate['HMC']):.1f} on HMC alone)")


if __name__ == "__main__":
    from spased.dev import fast_emulator
    # the coordinates and the likelihood read the same tables; only this version of the emulator lets them share one look-up (patch_light.one_lookup)
    with fast_emulator.enabled(shared=True):
        main()
