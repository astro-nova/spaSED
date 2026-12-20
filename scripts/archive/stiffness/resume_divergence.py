"""Why does test_resume_inside_validation_and_extension_equal_uninterrupted fail on the GPU (passes on CPU)?
Separates the two explanations the test cannot: (a) two identical uninterrupted runs already differ (device
nondeterminism; then the test's premise of bitwise equality fails on this device, not the resume), (b) identical
uninterrupted runs agree but the run resumed inside the validation window does not (a resume bug).

    python scripts/stiffness/resume_divergence.py [--mode capped|retry]        # ~2-3 min on the GPU

Same toy, settings and stop point as the test. Prints, for R1 vs R2 (uninterrupted twice) and R1 vs M (stopped at
warmup + 7 sweeps, resumed): ladder, step ceiling, frozen distributions, validation summary, DEO parity, and the first
production sweep / rung where V differs.
"""
import argparse
import dataclasses
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tests" / "dev")]


def compare(lab, a, b):
    print(f"\n--- {lab}")
    same = lambda x, y: np.array_equal(np.asarray(x, float), np.asarray(y, float), equal_nan=True)
    print(f"  betas equal: {same(a['betas'], b['betas'])} (N {len(a['betas'])} / {len(b['betas'])})")
    if len(a["betas"]) != len(b["betas"]):
        print("  the ladders differ in size: the runs diverged during warmup, before any production sweep; "
              "per-rung comparisons skipped")
        return False
    ca, cb = a.get("ceiling") or {}, b.get("ceiling") or {}
    if ca:
        print(f"  ceiling eps_cap equal: {same(ca['eps_cap'], cb['eps_cap'])}; max |diff| "
              f"{np.nanmax(np.abs(np.asarray(ca['eps_cap'], float) - np.asarray(cb['eps_cap'], float))):.3g}; "
              f"status equal: {ca['status'] == cb['status']}")
        print(f"  calibration lambda max |rel diff| "
              f"{max(np.nanmax(np.abs(np.asarray(x, float) / np.asarray(y, float) - 1)) for x, y in zip(ca['lambda'][1:], cb['lambda'][1:])):.3g}")
    da, db = a["dist"], b["dist"]
    eq = [same(x["eps"], y["eps"]) and same(x["L"], y["L"]) and same(x["p"], y["p"])
          for x, y in zip(da[1:], db[1:]) if x is not None and y is not None]
    print(f"  frozen distributions equal per rung: {eq}")
    va, vb = a.get("validation") or {}, b.get("validation") or {}
    if va:
        print(f"  validation n {va.get('n')} / {vb.get('n')}; held-out n {va['held_out'].get('n')} / "
              f"{vb['held_out'].get('n')}; held-out k {[int(x) for x in va['held_out']['k_runaway']]} / {[int(x) for x in vb['held_out']['k_runaway']]}")
    print(f"  parity0 {a.get('parity0')} / {b.get('parity0')}; production sweeps {len(a['prod']['V'])} / {len(b['prod']['V'])}")
    Va, Vb = np.stack(a["prod"]["V"]), np.stack(b["prod"]["V"])
    d = np.abs(Va - Vb)
    bad = np.argwhere(d > 1e-5 * (1 + np.abs(Vb)))
    if not len(bad):
        print("  production V identical within 1e-5")
    else:
        i = bad[0][0]
        print(f"  first differing production sweep {i}, rungs {sorted(set(bad[bad[:, 0] == i][:, 1].tolist()))}; "
              f"max |diff| at that sweep {d[i].max():.3g}; overall {d.max():.3g}")
        print(f"    R row {np.round(Vb[i], 4).tolist()}\n    X row {np.round(Va[i], 4).tolist()}")
    Ca, Cb = np.stack(a["prod"]["cold"]), np.stack(b["prod"]["cold"])
    print(f"  first cold state max |diff| {np.abs(Ca[0] - Cb[0]).max():.3g}")
    return not len(bad)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", default="capped", choices=["capped", "retry"])
    a = p.parse_args()
    import jax
    from spased.dev import nrpt_physical as nr
    from nrpt_targets import funnel_target
    print(f"devices {jax.devices()}; driver {nr.VERSION}")
    t = funnel_target(tag=f"funnel_resume_{a.mode}", n=3)
    s = nr.NRPTSettings(n_rounds=5, n_chains_initial=5, n_production=24, n_reference=256, batch_size=8,
                        max_collisions=100, keep_every=1, checkpoint_every=10, seed=4, step_ceiling=a.mode,
                        calibration_every=2, validation_sweeps=16, calibration_on_fail="warn")
    x0 = t["truth"]["reference_draws"](np.random.default_rng(0), 1)[0][0].astype(np.float32)
    r1 = nr.run_nrpt(t, s, init_theta=x0, verbose=0, progress=False)
    r2 = nr.run_nrpt(t, s, init_theta=x0, verbose=0, progress=False)
    n_warm = sum(2 ** r for r in range(1, 5)) + 2 ** 5 // 2
    with tempfile.TemporaryDirectory() as td:
        ck = str(Path(td) / "mid.pkl")
        mid = nr.run_nrpt(t, s, init_theta=x0, checkpoint_path=ck, verbose=0, progress=False,
                          stop_after_sweeps=n_warm + 7)
        print(f"mid: phase {mid['phase']}, sweep {mid['sweep']}, validated {mid.get('validated')}")
        m = nr.run_nrpt(t, s, init_theta=x0, checkpoint_path=ck, verbose=0, progress=False)
    det = compare("R2 vs R1 (two uninterrupted runs: device determinism)", r2, r1)
    res = compare("M vs R1 (resumed inside validation vs uninterrupted)", m, r1)
    print("\nreading: " + ("deterministic and resume exact" if det and res else
                           "RESUME BUG (identical runs agree, the resumed one does not)" if det else
                           "the device is not bit-reproducible between identical runs: the test's premise fails here; "
                           "rerun with XLA_FLAGS=--xla_gpu_deterministic_ops=true"))


if __name__ == "__main__":
    main()
