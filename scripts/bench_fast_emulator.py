"""How much faster is the emulator's gradient with slopes carried forward (spased/dev/fast_emulator.py)? No sampling, ~2 minutes.

    python scripts/bench_fast_emulator.py [WORKDIR]      # a fit's folder with stage 1 (default: the mock galaxy's fitting/)

For the grid of that fit and for 80 x 80 pixels, at 1 and 16 chains: time per gradient of the emulator alone, both ways, and
of the fit's whole likelihood. Prints one table; the two gradients must agree to float32 rounding (last column).
"""
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests" / "mock_galaxy")]
import jax
import jax.numpy as jnp
from spased.dev import fast_emulator as fe
from spased.dev import smc_mutation as smc
from spased.fitting import load_result
from spased.models import photometry_emulator as pe


def ms(f, X, n=20):
    f(X).block_until_ready()
    t0 = time.perf_counter()
    for _ in range(n):
        f(X).block_until_ready()
    return (time.perf_counter() - t0) / n * 1e3


def compare(label, make, X):
    old = jax.jit(jax.vmap(jax.grad(make)))
    a = ms(old, X)
    with fe.enabled():
        new = jax.jit(jax.vmap(jax.grad(make)))
        b = ms(new, X)
    g0, g1 = np.asarray(old(X), float), np.asarray(new(X), float)
    print(f"{label:44s} {a:9.2f} {b:9.2f}   x{a / b:4.1f}   {np.max(np.abs(g1 - g0)) / np.sqrt(np.mean(g0 ** 2)):.1e}", flush=True)


wd = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "tests" / "mock_galaxy" / "fitting"
prepared = load_result(str(wd), 1)
model, rng = prepared.model, np.random.default_rng(0)
print(f"{jax.devices()[0].device_kind}; ms per call{'':22s} {'now':>9s} {'forward':>9s}   gain   gradient difference")
for i, (t, dev) in enumerate(zip(model.emulator.terms, model.emulator._device())):
    if dev["table"] is None or not t["axes"]:
        print(f"term {i} ({t['name']}): depends on shared parameters or has no axes, unchanged")
        continue
    lo, hi = np.array([[a["nodes"][0], a["nodes"][-1]] for a in t["axes"]], float).T
    n_j = dev["table"].shape[-2]
    for n_pix in (int(np.prod(model.layout.grid_shape)), 6400):
        for chains in (1, 16):
            u = lo + (hi - lo) * rng.uniform(0.05, 0.95, (chains, n_pix, len(lo)))
            for k, a in enumerate(t["axes"]):                    # nodes are stored in the axis' transformed units
                if a["transform"] in ("log", "logoff"):
                    u[..., k] = np.exp(u[..., k]) - (a["offset"] if a["transform"] == "logoff" else 0.0)
            A = jnp.ones((n_pix, n_j), jnp.float32)
            compare(f"term {i}, {n_pix} pixels, {chains} chains",
                    lambda x: jnp.sum(pe._term_flux(dev, t["axes"], x, A, 1 << 24) / dev["scale"]), jnp.asarray(u, jnp.float32))
target = smc.scene_target(prepared.observations, model, model.components, model.spatial_priors, preconditioners="identity",
                          slices=False, verbose=0)
space = smc._space(target, False, "physical")
lo, hi = (np.asarray(b, float) for b in model.layout.bounds())
x0 = np.clip(np.asarray(model.theta, float), lo + 0.02 * (hi - lo), hi - 0.02 * (hi - lo))
X = np.clip(x0 + 0.02 * (hi - lo) * rng.standard_normal((16, len(lo))), lo + 1e-3 * (hi - lo), hi - 1e-3 * (hi - lo))
for chains in (1, 16):
    compare(f"whole likelihood of this fit, {chains} chains", space["V"], jnp.asarray(X[:chains], jnp.float32))
