"""Toy check: mode masses of tempered SMC across seeds and move variants.

Temporary diagnostic for tests/test_smc.py::test_mode_masses_with_prior_moves
_and_basis_metric. Prior N(0, 4^2 I) in 4 dims, likelihood a 3-component
mixture with unequal weights and widths; exact posterior mode masses known.
Runs 5 seeds x 4 variants (base / prior moves / basis metric / both) and
prints the estimated masses, log Z, and their mean and scatter per variant.

    python scripts/smc_toy_variants.py
"""
import numpy as np
import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp

from spased.fitting.jax_smc import tempered_smc

D = 4
PRIOR_SD = 4.0
A = np.array([0.6, 0.3, 0.1])
MU = 4.0 * np.eye(D)[:3]
SIG = np.array([0.4, 0.7, 1.0])


def log_base(x):
    return -0.5 * jnp.sum(x ** 2) / PRIOR_SD ** 2


def log_like(x):
    d2 = jnp.sum((x[None, :] - jnp.asarray(MU, x.dtype)) ** 2, axis=1)
    sig = jnp.asarray(SIG, x.dtype)
    comp = (jnp.log(jnp.asarray(A, x.dtype)) - 0.5 * d2 / sig ** 2
            - D * jnp.log(sig) - 0.5 * D * jnp.log(2 * jnp.pi))
    return logsumexp(comp)


def exact():
    v = PRIOR_SD ** 2 + SIG ** 2
    log_m = (np.log(A) - 0.5 * np.sum(MU ** 2, axis=1) / v
             - 0.5 * D * np.log(2 * np.pi * v))
    log_z = np.logaddexp.reduce(log_m)
    return np.exp(log_m - log_z), log_z


def labels(P):
    P = np.asarray(P)
    return np.argmin(((P[:, None, :] - MU[None]) ** 2).sum(-1), axis=1)


VARIANTS = {
    "base (lowrank)": {},
    "prior moves": {"prior_proposal_fn":
                    lambda rng, n: PRIOR_SD * rng.standard_normal((n, D))},
    "basis metric": {"mass": "basis", "mass_basis": np.eye(D)[:, :2]},
    "both": {"mass": "basis", "mass_basis": np.eye(D)[:, :2],
             "prior_proposal_fn":
             lambda rng, n: PRIOR_SD * rng.standard_normal((n, D))},
}

if __name__ == "__main__":
    p_true, lz_true = exact()
    print(f"exact: masses {np.round(p_true, 3)}, log Z {lz_true:.3f}\n")
    for name, kw in VARIANTS.items():
        rows = []
        for seed in range(5):
            x0 = PRIOR_SD * jax.random.normal(jax.random.PRNGKey(100 + seed), (2000, D))
            r = tempered_smc(log_base, log_like, x0, target_ess=0.8,
                             num_moves=5, num_leapfrog=10, step_size=0.3,
                             batch_size=2000, rng_seed=seed,
                             observe_fn=lambda P: {"labels": labels(P)},
                             region_names=["a", "b", "c"], verbose=0, **kw)
            pr = r["final"]["region_probabilities"]
            m = [pr.get(k, 0.0) for k in "abc"]
            acc = np.mean([h["acceptance_mean"] for h in r["history"]])
            rows.append(m + [r["log_z"], r["n_temperatures"], acc])
            print(f"{name:15s} seed {seed}: masses {np.round(m, 3)}  "
                  f"log Z {r['log_z']:.3f}  T {r['n_temperatures']}  "
                  f"mean HMC acc {acc:.2f}")
        rows = np.array(rows)
        print(f"{name:15s} MEAN masses {np.round(rows[:, :3].mean(0), 3)} "
              f"(sd {np.round(rows[:, :3].std(0, ddof=1), 3)})  "
              f"log Z {rows[:, 3].mean():.3f} (sd {rows[:, 3].std(ddof=1):.3f})\n")
