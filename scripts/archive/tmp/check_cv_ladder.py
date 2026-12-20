"""Check 1: communication barrier of a CV-bias ladder (RECT-like) at beta = 1.

Replica k targets pi(x) * exp((1 - b_k) F(s(x))), F = CV free energy under pi.
Swap log-acceptance = (b_{k+1} - b_k) (F(s_y) - F(s_x)), and the CV marginal
under replica k is exp(-b_k F(s)).  So the ladder is exactly tempering of the
m-dimensional "energy" F(s) with inverse temperature b in [1/gamma_max, 1].
Lambda = int lambda(b) db, lambda(b) = 1/2 E|F - F'| (Syed et al. 2022).

Idealized (corrected 2026-10-09 after review): assumes the bias equals the
exact JOINT free energy of the CV vector and, for m > 1, independent CVs.
With an estimated or additive 1-D bias B the level marginal is
p(s) exp[(1-b) B(s)], not exp(-b F).  Lambda here ignores conditional
relaxation of the other coordinates, which sets the real tour rate.
"""
import numpy as np

s = np.linspace(-4.0, 4.0, 40001)


def dist_F(F, b):
    lw = -b * F
    w = np.exp(lw - lw.max())
    return w / w.sum()


def half_mean_abs_diff(x, w):
    # 1/2 E|X - X'| for a discrete distribution, by sorting
    o = np.argsort(x)
    x, w = x[o], w[o]
    C = np.cumsum(w)
    Cm = C - w
    return np.sum(w * x * (C + Cm - 1.0))  # = 1/2 * 2 sum w x (C + Cm - 1)


def var_F(F, b):
    w = dist_F(F, b)
    m = np.sum(w * F)
    return np.sum(w * (F - m) ** 2)


def Lambda(F, gmax, m_cv=1, nb=400):
    bs = np.geomspace(1.0 / gmax, 1.0, nb)
    lam = []
    for b in bs:
        if m_cv == 1:
            lam.append(half_mean_abs_diff(F, dist_F(F, b)))
        else:  # m iid CVs: CLT for the summed F
            lam.append(np.sqrt(m_cv * var_F(F, b) / np.pi))
    return np.trapezoid(lam, bs)


print("harmonic F = s^2/2 (Gaussian CV marginal); analytic sqrt(m/2pi) ln(gmax)")
F_h = 0.5 * (s / 0.25) ** 2  # width irrelevant
for m in (1, 5, 10, 30):
    for g in (10, 30):
        num = Lambda(F_h, g, m)
        ana = np.sqrt(m / (2 * np.pi)) * np.log(g)
        print(f"  m={m:3d} gmax={g:3d}  Lambda num {num:5.2f}  analytic {ana:5.2f}")

print("\ndouble well F = h (s^2-1)^2 + a s  (barrier h, asymmetry ~2a nats)")
for h in (10, 20, 40):
    for a in (0.0, 2.5):
        F = h * (s**2 - 1.0) ** 2 + a * s
        F = F - F.min()
        g = max(10, int(np.ceil(h / 2.0)))  # top replica sees a ~2-nat barrier
        out = [f"{Lambda(F, g, m):5.2f}" for m in (1, 5, 10, 30)]
        print(f"  h={h:3d} a={a:3.1f} gmax={g:3d}  Lambda for m=1,5,10,30: {', '.join(out)}")

print("\nreference: temperature ladders measured on the pilots: TNG 51, AGN 23")
