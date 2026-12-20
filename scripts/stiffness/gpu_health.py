"""GPU health and reproducibility check, independent of spaSED (2026-12-20: library handle failures and
non-reproducible runs on the server with unchanged software).

    python scripts/stiffness/gpu_health.py

For a few operations (matmul, QR, Cholesky, eigh, a 2-D convolution, a long chaotic float32 iteration) on fixed
inputs: whether each runs at all on the GPU, whether 20 repeats are bitwise identical, and the largest relative
difference from the same operation on the CPU. A healthy GPU runs everything, repeats bitwise (cuDNN / atomics aside),
and agrees with the CPU to float32 rounding (~1e-6 relative; the chaotic iteration may differ from the CPU but must
repeat). Also prints the JAX / XLA environment variables.
"""
import os

import numpy as np


def main():
    print({k: v for k, v in os.environ.items() if any(t in k for t in ("XLA", "JAX", "CUDA", "TF_", "NVIDIA"))})
    import jax
    import jax.numpy as jnp
    gpu, cpu = jax.devices()[0], jax.devices("cpu")[0]
    print(f"jax {jax.__version__}; default device {gpu}")
    rng = np.random.default_rng(0)
    A = rng.standard_normal((256, 256)).astype(np.float32)
    S = (A @ A.T / 256 + np.eye(256)).astype(np.float32)
    img = rng.standard_normal((64, 64)).astype(np.float32)
    ker = np.array([[0.05, 0.1, 0.05], [0.1, 0.4, 0.1], [0.05, 0.1, 0.05]], np.float32)
    x0 = rng.uniform(0.1, 0.9, 4096).astype(np.float32)

    def chaos(x):
        return jax.lax.fori_loop(0, 2000, lambda i, y: 3.9 * y * (1 - y), x)

    ops = {
        "matmul": (lambda a: a @ a, (A,)),
        "qr": (lambda a: jnp.linalg.qr(a)[1], (A,)),
        "cholesky": (lambda s: jnp.linalg.cholesky(s), (S,)),
        "eigh": (lambda s: jnp.linalg.eigh(s)[0], (S,)),
        "conv2d": (lambda m, k: jax.scipy.signal.convolve2d(m, k, mode="same"), (img, ker)),
        "chaotic map": (chaos, (x0,)),
        "grad of a sum": (jax.grad(lambda a: jnp.sum(jnp.sin(a @ a))), (A,)),
    }
    bad = []
    for name, (f, args) in ops.items():
        try:
            fg = jax.jit(f)                                        # runs where its inputs live
            outs = [np.asarray(fg(*[jax.device_put(a, gpu) for a in args])) for _ in range(20)]
            rep = all(np.array_equal(outs[0], o) for o in outs[1:])
            with jax.default_device(cpu):
                ref = np.asarray(jax.jit(f)(*[jax.device_put(a, cpu) for a in args]))
            rel = float(np.max(np.abs(outs[0] - ref)) / max(np.max(np.abs(ref)), 1e-30))
            ok = rep and (rel < 1e-4 or name == "chaotic map")
            print(f"  {name:14s} runs; 20 repeats bitwise identical: {rep}; max rel diff vs CPU {rel:.2e}"
                  + ("" if ok else "   <-- PROBLEM"))
            if not ok:
                bad.append(name)
        except Exception as e:
            print(f"  {name:14s} FAILED to run: {type(e).__name__}: {str(e).splitlines()[0][:160]}")
            bad.append(name)
    print("\nreading: " + ("GPU healthy and reproducible on these operations" if not bad else
                           f"problems in {bad}: the GPU / CUDA state is not trustworthy; restart the container (or "
                           "reset the GPU / reboot the host) and rerun; if it persists, suspect the card"))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
