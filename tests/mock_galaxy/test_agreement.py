"""The agreement rule on simulated runs whose quality is known (numpy / scipy; no model)."""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.signal import lfilter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agreement as ag


def runs(rng, draws, R=4, K=16, n=4096):
    """K quantities of R correct runs with ``draws`` independent draws each."""
    tau = n / (2 * draws)
    r = (2 * tau - 1) / (2 * tau + 1)
    e = rng.standard_normal((K, R, n)) * np.sqrt(1 - r * r)
    e[..., 0] /= np.sqrt(1 - r * r)
    return lfilter([1.0], [1.0, -r], e, axis=-1)


def verdict(x):
    return ag.judge({str(k): v for k, v in enumerate(x)})


@pytest.mark.parametrize("R", [2, 4])
def test_correct_runs_agree_when_long_and_are_never_called_wrong(R):
    rng = np.random.default_rng(0)
    long = [verdict(runs(rng, 600, R))[0] for _ in range(20)]
    short = [verdict(runs(rng, d, R))[0] for d in (4, 50) for _ in range(20)]
    assert long.count("agree") >= 16 and "DISAGREE" not in long
    assert short.count("DISAGREE") <= 1 and "agree" not in short


@pytest.mark.parametrize("fault", ["centre", "width", "stuck", "frozen", "one solution"])
def test_one_bad_run_never_passes(fault):
    rng = np.random.default_rng(1)
    for _ in range(10):
        x = runs(rng, 400)
        if fault == "centre":
            x[3, 0] += 1.0
        elif fault == "width":
            x[3, 0] *= 0.5
        elif fault == "stuck":
            x[:, 0, 2048:] = x[:, 0, 2048:2049] + 0.3 * x[:, 0, 2048:]
        elif fault == "frozen":
            x[:, 0] = x[:, 0, :1]
        else:
            second = runs(rng, 400) < -0.52                       # 30% of the posterior, which run 0 never finds
            second[:, 0] = False
            x = 0.5 * x + 2.5 * second
        v, table = verdict(x)
        assert v != "agree"
        if fault in ("centre", "width"):
            assert v == "DISAGREE" and [k for k, c in table.items() if c["reading"] == "DISAGREE"] == ["3"]


def test_a_difference_too_small_to_matter_is_not_a_failure():
    """With 20,000 draws an offset of 0.2 sd is 15 sigma from zero; it must still read agree. Monotone transforms change nothing."""
    rng = np.random.default_rng(2)
    x = rng.standard_normal((2, 4, 20000))
    x[0, 0] += 0.2
    v, table = verdict(x)
    assert v == "agree" and table["0"]["centre"].max() > 0.15
    np.testing.assert_allclose(ag.compare(np.exp(x[0]))["centre"], table["0"]["centre"])
