"""The pass rule of scripts/small_mocks.py on chains whose quality is known (numpy / scipy; no model)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import small_mocks as sk
from spased.dev.nrpt_physical import tau_profile


def ar1(rng, n, rho, shift=0.0):
    x = np.empty(n)
    x[0] = rng.standard_normal()
    e = rng.standard_normal(n) * np.sqrt(1 - rho ** 2)
    for i in range(1, n):
        x[i] = rho * x[i - 1] + e[i]
    return x + shift


def setup(rng, shift=0.0, n=4096, rho=0.8, names=6):
    ref = [{f"s{j}": (rng.standard_normal(4000), np.ones(4000)) for j in range(names)} for _ in range(6)]
    ch = {k: {f"s{j}": ar1(rng, n, rho, shift if (k, j) == (2, 1) else 0.0) for j in range(names)} for k in range(1, 5)}
    return ref, ch


def test_correct_chains_are_never_called_wrong_and_wrong_ones_are():
    rng = np.random.default_rng(0)
    false_alarms = 0
    for _ in range(40):
        rows, _, ref_ok = sk.judge(*setup(rng), tau_profile)
        false_alarms += any(r["verdict"] == "DISAGREES" for r in rows)
    assert false_alarms <= 1
    rows, _, ref_ok = sk.judge(*setup(rng, shift=0.5), tau_profile)
    bad = [(r["run"], r["summary"]) for r in rows if r["verdict"] == "DISAGREES"]
    assert ref_ok and bad == [(2, "s1")] and sk.arm_verdict(rows, True) == "FAILS"


def test_short_or_stuck_chains_are_unresolved_not_passed():
    rng = np.random.default_rng(1)
    rows, _, _ = sk.judge(*setup(rng, n=300, rho=0.97), tau_profile)
    assert sk.arm_verdict(rows, True) != "PASSES"
    ref, ch = setup(rng)
    ch[1]["s0"] = np.full(4096, 9.0)                                # never moved
    rows, _, _ = sk.judge(ref, ch, tau_profile)
    assert next(r for r in rows if (r["run"], r["summary"]) == (1, "s0"))["verdict"] == "UNRESOLVED"
    assert sk.arm_verdict(rows, False) == "INCOMPLETE"


def test_a_reference_that_disagrees_with_itself_is_flagged():
    rng = np.random.default_rng(2)
    ref, ch = setup(rng)
    ref[1]["s0"] = (ref[1]["s0"][0] + 1.0, ref[1]["s0"][1])
    assert not sk.judge(ref, ch, tau_profile)[2]
