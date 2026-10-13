"""Check 3: barrier of a PRODUCT Gaussian reference q (moment-matched per
coordinate) when the true coordinates are independent with mildly
non-Gaussian marginals.

Independent coordinates; geometric path pi_b ~ q^(1-b) pi^b per coordinate.
v(b) = Var_{pi_b}[log pi - log q] per coordinate; lambda(b) = sqrt(d v(b) / pi)
(CLT over d coordinates), Lambda = int lambda db.

Scenario only, NOT a lower bound for V2 (corrected 2026-10-09 after review):
dependence adds covariance terms of either sign, and a q with level-coupled
Gaussian conditionals (a scale/location mixture) can itself have heavy-tailed
or skewed marginals.  Shapes matched to D0b's Var(z^2)/2 (median 1.5-1.9).
"""
import numpy as np
from scipy import stats

z = np.linspace(-30, 30, 120001)
dz = z[1] - z[0]
lq = stats.norm.logpdf(z)


def std_logpdf(dist):
    m, v = dist.stats(moments="mv")
    s = np.sqrt(v)
    return dist.logpdf(m + s * z) + np.log(s)


def v_of_b(lp, b):
    lw = (1 - b) * lq + b * lp
    w = np.exp(lw - lw.max())
    w /= w.sum()
    r = lp - lq
    m = np.sum(w * r)
    return np.sum(w * (r - m) ** 2)


def summary(name, lp):
    p = np.exp(lp)
    k = np.sum(p * z**4) * dz
    kl = np.sum(p * (lp - lq)) * dz
    bs = np.linspace(0, 1, 201)
    sv = np.sqrt([v_of_b(lp, b) for b in bs])
    I = np.trapezoid(sv, bs)
    return name, (k - 1) / 2, kl, sv[-1], I


shapes = [
    summary("t, nu=10", std_logpdf(stats.t(10))),
    summary("t, nu=7.5", std_logpdf(stats.t(7.5))),
    summary("t, nu=6", std_logpdf(stats.t(6))),
    summary("Gumbel (one-sided tail)", std_logpdf(stats.gumbel_l())),
    summary("skew-normal a=4", std_logpdf(stats.skewnorm(4))),
]
print("shape                     Var(z^2)/2   KL/coord   sqrt v(1)   int sqrt v")
for n, a, kl, s1, I in shapes:
    print(f"{n:25s} {a:9.2f} {kl:10.4f} {s1:10.3f} {I:11.3f}")

for d, img in ((16393, "AGN host"), (23805, "TNG galaxy")):
    print(f"\n{img}: d = {d}")
    for n, a, kl, s1, I in shapes:
        for f in (0.4, 1.0):
            L = np.sqrt(d * f / np.pi) * I
            lam1 = np.sqrt(d * f / np.pi) * s1
            print(f"  {n:25s} fraction {f:3.1f}: lambda(1) {lam1:5.1f}  Lambda_q {L:5.1f}")
