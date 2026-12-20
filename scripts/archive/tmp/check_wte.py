"""Check 2: does a well-tempered-ensemble (WTE) bias on V shorten a temperature ladder?

Gaussian-energy model of a data-dominated posterior with d_eff constrained
directions: under pi_beta, V ~ N(mu_b, sig_b^2), mu_b = d/(2b), sig_b = sqrt(d/2)/b.
WTE bias B_b(V) = (1 - 1/g) (V - mu_b)^2 / (2 sig_b^2), so V ~ N(mu_b, g sig_b^2).
Swap log-acceptance between b1 < b2 for energies V1 (from b1), V2 (from b2):
  (b2 - b1)(V2 - V1) + B_1(V2) - B_1(V1) + B_2(V1) - B_2(V2).
Lambda estimated as the sum of rejection rates over a fine geometric ladder.
"""
import numpy as np

rng = np.random.default_rng(1)
d = 2000.0
bmin, nlev, nmc = 1e-3, 3000, 20000
bs = np.geomspace(bmin, 1.0, nlev)
mu = d / (2 * bs)
sig = np.sqrt(d / 2) / bs


def Lambda(g):
    tot = 0.0
    for k in range(nlev - 1):
        b1, b2 = bs[k], bs[k + 1]
        V1 = mu[k] + np.sqrt(g) * sig[k] * rng.standard_normal(nmc)
        V2 = mu[k + 1] + np.sqrt(g) * sig[k + 1] * rng.standard_normal(nmc)
        c = 1.0 - 1.0 / g
        B1 = lambda V: c * (V - mu[k]) ** 2 / (2 * sig[k] ** 2)
        B2 = lambda V: c * (V - mu[k + 1]) ** 2 / (2 * sig[k + 1] ** 2)
        la = (b2 - b1) * (V2 - V1) + B1(V2) - B1(V1) + B2(V1) - B2(V2)
        tot += np.mean(1.0 - np.minimum(1.0, np.exp(la)))
    return tot


L1 = Lambda(1.0)
ana = np.sqrt(d / (2 * np.pi)) * np.log(1 / bmin)
print(f"unbiased: Lambda {L1:6.2f}  (analytic sqrt(d/2pi) ln(1/bmin) = {ana:6.2f})")
for g in (4, 9, 16, 25):
    Lg = Lambda(float(g))
    ess = np.sqrt(2 * g - 1) / g  # reweighting N(0, g s^2) -> N(0, s^2)
    print(f"gamma {g:3d}: Lambda {Lg:6.2f}  ratio {L1 / Lg:4.2f}  sqrt(gamma) {np.sqrt(g):4.2f}"
          f"  ESS fraction if beta=1 is reweighted {ess:4.2f}")
