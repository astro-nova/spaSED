"""Finite-run DEO baseline using edge acceptances printed in a run log.

This is an illustrative independent-swap model, not a posterior simulation.
It follows jax_pt.py's fresh-round endpoint bookkeeping, including its
definition of the counter called 'round_trips'. Rounded held-out acceptance
rates are treated as fixed; their estimation uncertainty is not modeled.
"""
import argparse
from pathlib import Path
import re

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log")
    parser.add_argument("--replicates", type=int, default=20000)
    parser.add_argument("--sweeps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=512)
    args = parser.parse_args()
    text = Path(args.log).read_text()
    acc = np.array([float(x) for x in re.findall(
        r"beta [^\n]+: ([0-9.]+) ->", text)])
    if not len(acc) or not np.all((acc > 0) & (acc <= 1)):
        raise ValueError("Expected printed edge acceptances in (0, 1].")
    n = len(acc) + 1
    rng = np.random.default_rng(args.seed)
    identities = np.tile(np.arange(n), (args.replicates, 1))
    last_endpoint = np.full_like(identities, -1)
    count = np.zeros(args.replicates, dtype=int)
    row = np.arange(args.replicates)
    for sweep in range(args.sweeps):
        pairs = np.arange(sweep % 2, n - 1, 2)
        accept = rng.random((args.replicates, len(pairs))) < acc[pairs]
        left = identities[:, pairs].copy()
        right = identities[:, pairs + 1].copy()
        identities[:, pairs] = np.where(accept, right, left)
        identities[:, pairs + 1] = np.where(accept, left, right)
        bottom, top = identities[:, 0], identities[:, -1]
        count += last_endpoint[row, bottom] == 1
        last_endpoint[row, bottom] = 0
        last_endpoint[row, top] = 1
    print(f"{n} replicas; {args.replicates} simulations; {args.sweeps} sweeps")
    print(f"Summed rejection: {(1 - acc).sum():.4f}")
    print(f"Ideal steady-state aggregate spacing: {2 + 2 * ((1 - acc) / acc).sum():.4f} sweeps")
    print(f"Fresh-round zero-count fraction: {(count == 0).mean():.5f}")
    print(f"Fresh-round mean count: {count.mean():.5f}")


if __name__ == "__main__":
    main()
