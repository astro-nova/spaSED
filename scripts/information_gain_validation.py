"""CPU check of prior–posterior KS distances against SciPy, including MCMC repeats.

Run with python scripts/information_gain_validation.py. The independent and
retained-state chains have the same uniform marginal as the prior. Their
distances illustrate sampling noise, not thresholds for real fits.
"""
import importlib.util
from pathlib import Path
import sys

import numpy as np
from scipy.stats import ks_2samp


def main():
    # Load only the NumPy statistic on a machine without the JAX model stack.
    path = Path(__file__).resolve().parents[1] / "spased/fitting/information.py"
    spec = importlib.util.spec_from_file_location("information", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    rng = np.random.default_rng(20261217)
    print("Hold probability | Mean empirical D under identical marginals")
    for hold in (0., 0.5, 0.8):
        distances = []
        for _ in range(50):
            x, y = rng.uniform(size=4096), rng.uniform(size=10000)
            keep = rng.random(len(x)) < hold
            x = x[np.maximum.accumulate(np.where(keep, 0, np.arange(len(x))))]
            d = module.ks_distance(x, y)
            np.testing.assert_allclose(d, ks_2samp(x, y, method="asymp").statistic)
            values, counts = np.unique(x, return_counts=True)
            np.testing.assert_allclose(d, module.ks_distance(values, y, weights=counts))
            distances.append(d)
        print(f"{hold:16.1f} | {np.mean(distances):.4f}")


if __name__ == "__main__":
    main()
