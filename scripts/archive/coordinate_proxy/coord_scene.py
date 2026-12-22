"""Linear against log SFH times on the real 3 x 3 reduced mock: FSPS spectra, PSFs, 10 bands, spaSED's reflective HMC
kernel. No tempering, exact photometry. CPU, x64, minutes. Stages (each prints one block):

    python coord_scene.py draws  DATA OUT [seconds]      # reference draws: differential-evolution MCMC, two halves
    python coord_scene.py curv   DATA OUT                # curvature spread over the draws, by coordinates
    python coord_scene.py hmc    DATA OUT lin|log|logtau EPS    # the kernel from the reference draws with a dense metric
"""
import sys, time, os
from pathlib import Path
import numpy as np
import jax; jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
stage, DATA, OUT = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]); OUT.mkdir(exist_ok=True, parents=True)
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT / "tests" / "mock_galaxy"))
import fit_setup as fs
from astropy.io import fits
from spased.utils.observations import image_observations
from spased.inference import physical_kernel as pk

model = fs.build_fit_model(grid_n=3, pixel_scale=0.6); sps = model.components; lay = model.layout
obs = fs.gm.load_observations(obs_dir=DATA / "observations", error_floor=fs.ERROR_FLOOR); obs.zred = fs.gm.ZRED
im = image_observations(obs, model.pixel_grid)
idx = {k: np.arange(model.ndim)[model.theta_index[k]].reshape(-1) for k in ("logmass", "tage", "dust2", "tau", "logzsol")}
truth = np.zeros(model.ndim)
with fits.open(DATA / "truth.fits") as h:
    for k in ("logmass", "tage", "dust2"): truth[idx[k]] = np.asarray(h[k.upper()].data, float).ravel()
truth[idx["tau"]], truth[idx["logzsol"]] = fs.gm.SHARED["tau"], fs.gm.SHARED["logzsol"]
model.set_parameters(truth)
lp, _, uncon = model.build_log_posterior_fn(im, sps, spatial_priors=model.spatial_priors, u_ref="init")
lnL, lnP = lp.physical.log_likelihood, lp.physical.log_prior
lo, hi = (np.asarray(b, float) for b in lay.bounds()); d = model.ndim
lpost = lambda t: lnL(t) + lnP(t)
summ = lambda D: np.c_[D[:, idx["tau"][0]], D[:, idx["logzsol"][0]], D[:, idx["tage"]].mean(1), D[:, idx["dust2"]].mean(1)]
NM = ["tau", "logzsol", "mean tage", "mean dust2"]

if stage == "draws":
    budget = float(sys.argv[4]) if len(sys.argv) > 4 else 200.
    M = 512; half = M // 2; T0 = time.time()
    vl = jax.vmap(lpost)
    @jax.jit
    def block(key, X, l):
        def step(c, k):
            X, l = c
            def upd(X, l, k, g0):
                ks = jax.random.split(k, 6); me = jnp.arange(half) + g0 * half; ot = (1 - g0) * half
                i, j = jax.random.randint(ks[0], (2, half), 0, half) + ot
                g = jax.random.choice(ks[1], jnp.array([1., .5, .25])) * 2.38 / jnp.sqrt(2 * d)
                g = jnp.where(jax.random.uniform(ks[2]) < .1, 1., g)
                m = jax.random.uniform(ks[3], (half, d)) < jax.random.choice(ks[3], jnp.array([.1, .4, 1.]))
                P = X[me] + m * (g * (X[i] - X[j]) + 1e-4 * jax.random.normal(ks[4], (half, d)))
                ok = jnp.all((P > lo) & (P < hi), 1); lq = jnp.where(ok, vl(jnp.clip(P, lo, hi)), -jnp.inf)
                a = jnp.log(jax.random.uniform(ks[5], (half,))) < lq - l[me]
                return X.at[me].set(jnp.where(a[:, None], P, X[me])), l.at[me].set(jnp.where(a, lq, l[me])), a.mean()
            k0, k1 = jax.random.split(k); X, l, a0 = upd(X, l, k0, 0); X, l, a1 = upd(X, l, k1, 1)
            return (X, l), (a0 + a1) / 2
        (X, l), a = jax.lax.scan(step, (X, l), jax.random.split(key, 50)); return X, l, a.mean()
    r = np.random.default_rng(1); sc = np.zeros(d)
    for k, s in (("logmass", .1), ("tage", .5), ("dust2", .1), ("tau", .2), ("logzsol", .15)): sc[idx[k]] = s
    X = jnp.asarray(np.clip(truth + sc * r.standard_normal((M, d)), lo + 1e-3, hi - 1e-3)); l = jax.jit(vl)(X)
    # (starts near the truth only to find the mode quickly in a REFERENCE run; the first half is discarded)
    keep = []; key = jax.random.PRNGKey(0); n = 0; pass
    if len(sys.argv) > 5:                                      # continue an earlier call from its last population
        _S = np.load(OUT / os.environ.get("START", "draws.npz"))["D"]; X = jnp.asarray(_S[np.random.default_rng(9).choice(len(_S), M, replace=False)] if "START" in os.environ else _S[-M:]); l = jax.jit(vl)(X); key = jax.random.PRNGKey(int(sys.argv[5]))
    while time.time() - T0 < budget:
        key, k = jax.random.split(key); X, l, a = block(k, X, l); keep.append(np.asarray(X)); n += 50
    keep = keep[len(keep) // 2:]; D = np.concatenate(keep); np.savez(OUT / ("draws.npz" if len(sys.argv) < 6 else f"draws_more{sys.argv[5]}.npz"), D=D)
    h = len(keep) // 2; a_, b_ = np.concatenate(keep[:h]), np.concatenate(keep[h:])
    print(f"{n} DE steps of {M} chains, {time.time()-T0:.0f} s, acceptance {float(a):.2f}, kept {len(D)}")
    for j, nm in enumerate(NM):
        s, t = summ(D)[:, j], summ(truth[None])[0, j]
        print(f"  {nm:10s} truth {t:6.2f}  16/50/84 {np.percentile(s,[16,50,84]).round(3)}  halves' medians {np.median(summ(a_)[:,j]):.3f} {np.median(summ(b_)[:,j]):.3f}")
    raise SystemExit

D = np.concatenate([np.load(OUT / f)["D"] for f in os.environ.get("REF", "draws.npz").split(",")]); r = np.random.default_rng(3)
def coords(log):
    i = np.concatenate([idx[k] for k in log]).astype(int) if log else np.zeros(0, int)
    f = lambda y: y.at[i].set(jnp.exp(y[i])) if len(i) else y
    def g(t): y = np.array(t, float); y[..., i] = np.log(y[..., i]); return y
    return i, f, g
if stage == "curv":
    wp = lambda t: jnp.concatenate([jnp.ravel(x) for x in lp.weighted_predictions(uncon(t))])
    J = jax.jit(jax.jacfwd(wp)); sel = D[r.choice(len(D), 400, replace=False)]
    Q = -np.asarray(jax.hessian(lnP)(jnp.asarray(np.clip(D.mean(0), lo + 1e-3, hi - 1e-3))))
    Js = [np.asarray(J(jnp.asarray(t))) for t in sel]
    for nm, log in (("linear (current)", ()), ("log tau", ("tau",)), ("log tage", ("tage",)), ("log tage + tau", ("tage", "tau"))):
        i, f, g = coords(log); Y = g(D); c = Y.mean(0); C = np.linalg.cholesky(np.cov(Y.T))
        def H(t, Jt): s = np.ones(d); s[i] = t[i]; Js_ = Jt * s; return Js_.T @ Js_ + Q * np.outer(s, s)
        tc = np.asarray(f(jnp.asarray(c))); H0 = H(tc, np.asarray(J(jnp.asarray(tc)))) + np.diag(12. / (g(hi) - g(lo)) ** 2)
        B = np.linalg.cholesky(np.linalg.inv(H0)); out = []
        for A in (C, B):
            q = np.percentile([np.linalg.eigvalsh(A.T @ H(t, Jt) @ A)[-1] for t, Jt in zip(sel, Js)], [1, 50, 99]); out.append(f"{q[0]:8.3g} {q[1]:8.3g} {q[2]:8.3g} | 99/1 {q[2]/q[0]:6.1f}")
        print(f"{nm:18s} posterior-covariance metric {out[0]}   curvature-at-mean metric {out[1]}")
else:
    log = {"lin": (), "log": ("tage", "tau"), "logtau": ("tau",)}[sys.argv[4]]; eps = float(sys.argv[5]); nC, nT, Ttot = int(os.environ.get('NC', 64)), int(os.environ.get('NT', 120)), 1.5
    i, f, g = coords(log); Y = g(D); c = Y.mean(0); A = np.linalg.cholesky(np.cov(Y.T))
    lq = lambda y: lnP(f(y)) + (jnp.sum(y[i]) if len(i) else 0.)            # the exact Jacobian of the log coordinates
    space = pk.make_space(lq, lambda y: lnL(f(y)), g(lo) if log else lo, g(hi) if log else hi, d)
    kern = pk.make_affine_kernel(space, max_collisions=100); L = max(1, round(Ttot / eps))
    y = jnp.asarray(g(D[r.choice(len(D), nC, replace=False)])); R = []; TH = []; st = np.zeros(4); key = jax.random.PRNGKey(7); t0 = time.time()
    for it in range(nT):
        key, k1 = jax.random.split(key); e = eps * r.uniform(.8, 1.2, nC)
        o = kern(jax.random.split(k1, nC), y, jnp.asarray(e), jnp.full(nC, L), jnp.int32(L), 1.0, jnp.asarray(A), jnp.asarray(c), jnp.zeros(1))
        y = o[0]; TH.append(np.asarray(jax.vmap(f)(y))); R.append(summ(TH[-1])); st += [np.asarray(o[3]).mean(), pk.energy_divergent(o).mean(), np.asarray(o[10]).mean(), np.asarray(o[5]).mean()]
    np.savez(OUT / f"hmc_{sys.argv[4]}_{sys.argv[5]}{os.environ.get('TAG','')}.npz", D=np.concatenate(TH[nT // 2:]))
    R = np.array(R); ref = summ(D); tau = []
    for j in range(4):
        x = R[:, :, j] - ref[:, j].mean(); s = 1.
        for k in range(1, nT // 2):
            rho = (x[k:] * x[:-k]).mean() / ref[:, j].var()
            if rho < .05: break
            s += 2 * rho
        tau.append(s * L)
    stuck = ((np.diff(R[:, :, 1], axis=0) == 0).mean(0) > .9).mean(); st /= nT
    print(f"{sys.argv[4]} eps {eps:.2f} L {L:3d}: accept {st[0]:.2f}, divergent {st[1]:.3f}, capped {st[2]:.3f}, chains >90% stuck {stuck:.2f}; "
          "gradients per independent draw " + ", ".join(f"{n} {t:.0f}" for n, t in zip(NM, tau)) + f"; mean shift from reference [sd] " + " ".join(f"{(R[nT//3:,:,j].mean()-ref[:,j].mean())/ref[:,j].std():+.2f}" for j in range(4)) + "; 16/50/84 tau " + "/".join(f"{v:.2f}" for v in np.percentile(R[nT//2:,:,0],[16,50,84])) + " tage " + "/".join(f"{v:.2f}" for v in np.percentile(R[nT//2:,:,2],[16,50,84])) + f"  [{time.time()-t0:.0f} s]")
