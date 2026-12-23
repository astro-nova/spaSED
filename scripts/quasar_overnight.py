"""Mock quasar overnight: does "explore, then sample" work where beta = 1 chains failed before log sampling? (todo/new_plan.md)

Run on the GPU server from the repository root; the same command continues a stopped run:

    python scripts/quasar_overnight.py --check       # a few minutes: everything runs, and the time per sweep
    python scripts/quasar_overnight.py --hours 9     # the night
    python scripts/quasar_overnight.py --report      # only the report and the figure of what is finished

For each of two starts (draws of the integrated fit): (1) explore: full NRPT, log tage and tau, warmup rounds of at least 32
sweeps, a short production; (2) sample: 16 chains at beta = 1 from the ladder's cold states, evenly spaced over its
production, with its frozen kernel and no swaps. Time left over extends the chains, then the ladders, for a fairer comparison.
The truth only scores. A diagnostic of the idea; it adopts nothing. Output: tests/mock_quasar/overnight/ (report.txt, chains.png).

READING, fixed beforehand. The idea passes here if the two starts' chains agree in every quantity (centres within 0.5
posterior sd, R-hat over the 32 chains below 1.05) and give more independent draws per hour than the ladders. If the chains
of one start stay apart from the other's, it fails, however good each start looks alone.
"""
import argparse
import contextlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "tests" / "mock_galaxy")]
CHAINS = 16


def stages(out):
    """Stages 1-3 with the settings of tests/mock_quasar/nbs/02 Fitting and two dispersed starts; read back when they exist."""
    from compare_init import quasar
    from spased.fitting import (FitConfig, ScienceConfig, InferenceConfig, ExecutionConfig, prepare_model, fit_integrated,
                                initialize_model, load_result)
    model, obs, science, stage3, truth = quasar()
    wd = out / "stages"
    if not (wd / "03_initialization.h5").exists():
        cfg = FitConfig(science=ScienceConfig(**science),
                        inference=InferenceConfig.from_dict({"initialization": {"n_seeds": 2}}, seed=0, source="quasar_overnight.py"),
                        execution=ExecutionConfig(workdir=str(wd), max_call_minutes=120, max_total_hours=6))
        prepared = prepare_model(obs, model=model, emulator="build", config=cfg)
        initialize_model(prepared, fit_integrated(prepared), method="dynesty_dispersed", refine="amplitudes", config=cfg, **stage3)
    prepared, initial = load_result(str(wd), 1), load_result(str(wd), 3)
    return prepared, np.asarray(initial.starts, float), truth


def make_target(prepared, start):
    from spased.dev import smc_mutation as sm
    model = prepared.model
    model.set_parameters(start)
    return sm.scene_target(prepared.observations, model, model.components, model.spatial_priors, preconditioners="identity",
                           slices=False, verbose=0)


def faster_gradient(prepared, start):
    """Time the likelihood's gradient for 16 chains as it is and with spased.dev.fast_emulator; use the faster one."""
    import jax
    import jax.numpy as jnp
    from spased.dev import fast_emulator as fe
    target = make_target(prepared, start)
    X = jnp.asarray(np.tile(start, (CHAINS, 1)), jnp.float32)
    ms, g = {}, {}
    for name, ctx in (("present", contextlib.nullcontext), ("forward", fe.enabled)):
        with ctx():
            f = jax.jit(jax.vmap(jax.grad(target["V_theta"])))
            f(X).block_until_ready()
            t = time.perf_counter()
            for _ in range(20):
                f(X).block_until_ready()
            ms[name], g[name] = (time.perf_counter() - t) * 50, np.asarray(f(X), float)
    diff = np.max(np.abs(g["forward"] - g["present"])) / np.sqrt(np.mean(g["present"] ** 2))
    use = ms["forward"] < ms["present"] and diff < 1e-2
    print(f"[gradient] 16 chains: {ms['present']:.2f} ms now, {ms['forward']:.2f} ms with slopes carried forward (difference "
          f"{diff:.1e}): using the {'forward' if use else 'present'} one", flush=True)
    return fe.enabled if use else contextlib.nullcontext


def settings(seed, sweeps, check):
    from spased.dev import nrpt_physical as nr
    return nr.NRPTSettings(n_rounds=2 if check else 10, n_chains_initial=10, max_collisions=100, kind="m1", patch=2, batch_size=16,
                           resident=True, rungs_per_band=3, record_warmup=False, keep_every=1, n_production=int(sweeps),
                           seed=int(seed), coordinates="declared", min_round_sweeps=4 if check else 32)


def ladder(out, prepared, starts, i, sweeps, t_end, check):
    from spased.dev import nrpt_physical as nr
    path = out / f"ladder_start{i}.pkl"
    if path.exists():
        st = nr.load_checkpoint(str(path))
        if st["status"] == "done" and len(st["prod"]["V"]) >= sweeps:
            return st
    print(f"[ladder] start {i}: up to {sweeps} production sweeps, {(t_end - time.time()) / 3600:.1f} h left", flush=True)
    return nr.run_nrpt(make_target(prepared, starts[i]), settings(i + 1, sweeps, check), init_theta=starts[i].astype(np.float32),
                       checkpoint_path=str(path), time_budget=t_end - time.time())


def chains(out, prepared, starts, i, st, explore, sweeps, t_end):
    """``explore``: the production sweeps the starts are taken from; fixed, so that a longer ladder does not change them."""
    from spased.dev import nrpt_physical as nr
    cold = np.stack(st["prod"]["cold"][:explore])
    th0 = cold[np.linspace(0, len(cold) - 1, CHAINS).astype(int)]
    path = out / f"chains_start{i}.pkl"
    if path.exists() and nr.load_checkpoint(str(path))["sweep"] >= sweeps:
        return
    print(f"[chains] start {i}: up to {sweeps} sweeps, {(t_end - time.time()) / 3600:.1f} h left", flush=True)
    nr.run_fixed_beta(make_target(prepared, starts[i]), st, np.full(CHAINS, len(st["betas"]) - 1), th0, sweeps, seed=i + 1,
                      checkpoint_path=str(path), time_budget=t_end - time.time())


def report(out, prepared, starts, truth, burn=0.25):
    import matplotlib.pyplot as plt
    from spased.dev import nrpt_physical as nr
    names = list(nr.summary_names(make_target(prepared, starts[0])))
    lay, p = prepared.model.layout, {}
    for n in lay.free_names:
        p[n] = np.broadcast_to(np.asarray(truth[n], float) if np.size(truth[n]) > 1 else np.ravel(truth[n])[0], lay.spec(n).shape)
    true = nr._summaries(make_target(prepared, starts[0]), lay.pack(p)[None])[0]
    keep = [k for k, n in enumerate(names) if n.startswith("mean ")]        # shared values and map means; the rest repeats them
    lad, cha = {}, {}
    for i in (0, 1):
        f, g = out / f"ladder_start{i}.pkl", out / f"chains_start{i}.pkl"
        if f.exists():
            st = nr.load_checkpoint(str(f))
            if st.get("prod") and len(st["prod"]["V"]):
                S = np.stack(st["prod"]["S"])[:, -1].astype(float)
                trips = nr.round_trips(np.stack(st["prod"]["rep"]), len(st["betas"]))[0]
                warm = sum(r["seconds"] + r.get("build_seconds", 0) for r in st["rounds"]) / 3600
                lad[i] = S
                print(f"ladder, start {i}: {len(S)} production sweeps, {len(st['betas'])} temperatures, {trips} round trips, "
                      f"{st['seconds'] / 3600:.2f} h of which warmup {warm:.2f}; coldest acceptance "
                      f"{np.stack(st['prod']['acc'])[:, -1].mean():.2f}, divergent {np.stack(st['prod']['ediv'])[:, -1].mean():.3f}")
                lad[i, "h"] = max(st["seconds"] / 3600 - warm, 1e-9)
        if g.exists():
            fx = nr.load_checkpoint(str(g))
            S = np.stack(fx["rec"]["S"]).astype(float)
            cha[i], cha[i, "h"] = S, fx["seconds"] / 3600
            print(f"chains, start {i}: {len(S)} sweeps x {S.shape[1]}, {fx['seconds'] / 3600:.2f} h; acceptance "
                  f"{np.stack(fx['rec']['accp']).mean():.2f}, divergent {np.stack(fx['rec']['ediv']).mean():.3f}, longest-divergent "
                  f"chain {np.stack(fx['rec']['ediv']).mean(0).max():.3f}")
    if 0 not in cha or 1 not in cha:
        print("the chains of both starts are needed for the comparison")
        return
    n = min(len(cha[0]), len(cha[1]))
    b = int(burn * n)
    A = [cha[i][b:n] for i in (0, 1)]
    hours = sum(cha[i, "h"] * n / len(cha[i]) for i in (0, 1))
    print(f"\nchains: first {b} of {n} sweeps dropped; mean +- sd per start; gap in posterior sd; R-hat over the 32 chains; independent "
          "draws per hour of sampling, chains | ladders")
    ok, gains = True, []
    for k in keep:
        a, c = A[0][..., k], A[1][..., k]
        X = np.concatenate([a, c], 1)
        m, v, T = X.mean(0), X.var(0, ddof=1), len(X)
        sd = X.std()
        if not sd > 0:
            continue
        rhat = np.sqrt((T - 1) / T + m.var(ddof=1) / v.mean())
        gap = abs(a.mean() - c.mean()) / sd
        rate = X.var() / max(m.var(ddof=1) / X.shape[1], 1e-30) / hours       # from the spread of whole chains, not their own series
        rl = np.nan
        if 0 in lad and 1 in lad:
            rl = sum(len(lad[i]) / (2 * max(nr.tau_profile(lad[i][:, k])["tau_max"], 0.5)) for i in (0, 1)) / (lad[0, "h"] + lad[1, "h"])
        good = gap < 0.5 and rhat < 1.05
        ok &= good
        gains.append(rate / rl)
        print(f"  {names[k][5:]:20s} truth {true[k]:8.3f}   {a.mean():8.3f} +- {a.std():.3f} | {c.mean():8.3f} +- {c.std():.3f}   gap {gap:5.2f}   "
              f"R-hat {rhat:5.2f}   {rate:7.0f} | {rl:6.0f}" + ("" if good else "   <-- not agreed"))
    print("VERDICT: " + ("the two starts' chains agree" if ok else "the two starts' chains do NOT agree yet")
          + f"; median gain in independent draws per hour x{np.nanmedian(gains):.1f}, worst x{np.nanmin(gains):.1f}"
          + ("" if ok else " (rates mean little while the chains disagree)"))
    fig, ax = plt.subplots(2, len(keep), figsize=(3.1 * len(keep), 5.6), squeeze=False, layout="constrained")
    for j, k in enumerate(keep):
        for i in (0, 1):
            ax[0, j].plot(cha[i][:, :4, k], lw=0.4, c=f"C{i}")
            ax[1, j].hist(A[i][..., k].ravel(), 50, density=True, histtype="step", color=f"C{i}", label=f"chains, start {i}")
            if i in lad:
                ax[1, j].hist(lad[i][:, k], 30, density=True, histtype="step", color=f"C{i}", ls=":", label=f"ladder, start {i}")
        ax[0, j].set_title(names[k][5:], fontsize=9)
        for q in (0, 1):
            (ax[q, j].axhline if q == 0 else ax[q, j].axvline)(true[k], c="k", ls="--", lw=0.8)
    ax[1, 0].legend(fontsize=6)
    fig.savefig(out / "chains.png", dpi=120)
    print(f"figure: {out / 'chains.png'}")


class Tee:
    """Print to the screen and to a file."""
    def __init__(self, path):
        self.f, self.o = open(path, "w"), sys.stdout

    def write(self, s):
        self.o.write(s), self.f.write(s)

    def flush(self):
        self.o.flush(), self.f.flush()


def main():
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("--hours", type=float, default=9.0, help="stop starting or continuing work after this long")
    a.add_argument("--explore", type=int, default=1024, help="production sweeps of each ladder before its chains start")
    a.add_argument("--sample", type=int, default=2048, help="sweeps of the beta = 1 chains")
    a.add_argument("--check", action="store_true", help="a very short run of every step, in its own folder")
    a.add_argument("--report", action="store_true")
    a = a.parse_args()
    out = ROOT / "tests" / "mock_quasar" / "overnight"
    explore, sample = (16, 8) if a.check else (a.explore, a.sample)
    t0 = time.time()
    t_end = t0 + 3600 * a.hours
    prepared, starts, truth = stages(out)                          # shared by --check and the night
    out = out / "check" if a.check else out
    out.mkdir(parents=True, exist_ok=True)
    print("starts, shared values: " + "; ".join(
        ", ".join(f"{n} {np.ravel(prepared.model.layout.unpack(s, xp=np)[n])[0]:.3f}" for n in prepared.model.layout.free_names
                  if not prepared.model.layout.spec(n).spatial) for s in starts), flush=True)
    if not a.report:
        failed = []

        def attempt(label, f):
            """One failing step must not end the night."""
            if t_end - time.time() < 120:
                return None
            try:
                return f()
            except Exception:
                failed.append(label)
                print(f"[FAILED] {label}\n{traceback.format_exc()}", flush=True)
        with faster_gradient(prepared, starts[0])():
            # 1: both starts, explore then sample; 2: longer chains; 3: longer ladders
            for k_l, k_c in ((1, 1),) if a.check else ((1, 1), (1, 4), (4, 4)):
                for i in (0, 1):
                    st = attempt(f"ladder, start {i}", lambda: ladder(out, prepared, starts, i, k_l * explore, t_end, a.check))
                    if st is not None and st["status"] == "done":
                        attempt(f"chains, start {i}", lambda: chains(out, prepared, starts, i, st, explore, k_c * sample, t_end))
        print(f"\n{(time.time() - t0) / 3600:.2f} h in this call" + (f"; FAILED steps: {failed}" if failed else ""))
    sys.stdout = Tee(out / "report.txt")
    if a.check:
        print("(--check: too short for its verdict to mean anything)")
        from spased.dev import nrpt_physical as nr
        for f, what in (("ladder_start0.pkl", "ladder"), ("chains_start0.pkl", "16 chains")):
            if (out / f).exists():
                z = nr.load_checkpoint(str(out / f))
                print(f"{what}: {z['seconds'] / max(z.get('gsweep') or z['sweep'], 1):.2f} s per sweep, compilation included")
    report(out, prepared, starts, truth)


if __name__ == "__main__":
    main()
