"""Check 2b: best achievable WTE shortening as a function of d_eff (Gaussian-energy model)."""
import numpy as np
rng = np.random.default_rng(2)
bmin, nlev, nmc = 1e-3, 1500, 10000
bs = np.geomspace(bmin, 1.0, nlev)

def Lam(d, g):
    mu = d / (2 * bs); sig = np.sqrt(d / 2) / bs; c = 1 - 1 / g; tot = 0.0
    for k in range(nlev - 1):
        V1 = mu[k] + np.sqrt(g) * sig[k] * rng.standard_normal(nmc)
        V2 = mu[k+1] + np.sqrt(g) * sig[k+1] * rng.standard_normal(nmc)
        B1 = lambda V: c * (V - mu[k])**2 / (2 * sig[k]**2)
        B2 = lambda V: c * (V - mu[k+1])**2 / (2 * sig[k+1]**2)
        la = (bs[k+1] - bs[k]) * (V2 - V1) + B1(V2) - B1(V1) + B2(V1) - B2(V2)
        tot += np.mean(1 - np.minimum(1, np.exp(la)))
    return tot

for d in (225, 2000, 20000):
    L1 = Lam(d, 1.0)
    row = []
    for g in (2, 3, 4, 6, 9, 14, 20):
        row.append((g, L1 / Lam(d, float(g))))
    best = max(row, key=lambda t: t[1])
    print(f"d_eff {d:6d}: unbiased Lambda {L1:6.1f}; gain by gamma "
          + ", ".join(f"{g}:{r:.2f}" for g, r in row)
          + f"; best {best[1]:.2f} at gamma {best[0]} (cube-root rule {(d/8)**(1/3):.1f})")
