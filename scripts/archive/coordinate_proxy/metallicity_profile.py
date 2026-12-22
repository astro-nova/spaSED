"""Record of the 2026-12-22 profile of the 3 x 3 posterior in logzsol (history). It reads scratch files of that session
(mock3/, q3/, dt_3x3_*.npz) and hard-coded paths: adapt them before rerunning."""
import sys, os, time; os.environ["JAX_ENABLE_X64"]="1"
sys.path[:0]=["/Users/saifa/work/projects/spaSED/scripts","/Users/saifa/work/projects/spaSED/tests/mock_galaxy"]
import numpy as np, jax, jax.numpy as jnp
from pathlib import Path
from scipy.optimize import minimize
import fit_setup as fs
from spased.utils.observations import image_observations
which=sys.argv[1]; S=Path(".").resolve(); model=fs.build_fit_model(3,.6)
if which=="untied":                                   # nebular emission at the true gas metallicity, whatever the stars'
    from spased import priors
    from spased.models import Model, PixelGrid
    from spased.priors import ContinuityPrior
    from spased.spectral import ModelComponents, SSPStars, DelayedTauSFH, NebularLines, NebularContinuum, DustAttenuation, IGMAbsorption
    gm=fs.gm; b=fs.prior_bounds(); T=lambda n: priors.TopHat(mini=b[n][0],maxi=b[n][1])
    c=ModelComponents([SSPStars(basis="ssp",sfh=DelayedTauSFH()),NebularLines(exclude=list(gm.NEBULAR_EXCLUDE) or None),NebularContinuum(),DustAttenuation("calzetti",birth="ratio"),IGMAbsorption()])
    ini=dict(fs.INIT,tage=2.5)
    model=Model(c,{"shared":{"zred":{"init":gm.ZRED},"tau":{"free":True,"init":1.,"prior":T("tau")},"logzsol":{"free":True,"init":-.5,"prior":T("logzsol")},"dust_ratio":{"init":0.},"gas_logu":{"init":gm.GAS_LOGU},"gas_logz":{"init":gm.SHARED["logzsol"]},"igm_factor":{"init":1.}},
        "spatial":{k:{"free":True,"init":ini[k],"prior":T(k)} for k in fs.MAPS}},PixelGrid(n_x=3,n_y=3,pixel_scale=.6),spatial_priors=[ContinuityPrior(pixel_sigma=dict(fs.CONTINUITY))])
obs=fs.gm.load_observations(obs_dir=S/"mock3/observations",error_floor=.02); obs.zred=fs.gm.ZRED; im=image_observations(obs,model.pixel_grid)
d=model.ndim; iz=int(np.arange(d)[model.theta_index["logzsol"]].reshape(-1)[0]); lo,hi=(np.asarray(b_,float) for b_ in model.layout.bounds())
R=np.load("q3/quick/reference_3x3.npz")["kept"].reshape(-1,d); q=np.load("dt_3x3_100_rwalk150_1.npz"); x=q["samples"]; lw=x[x[:,iz]<-.7]
sH,sL=R[R[:,iz]>-.7][::4000],lw[np.linspace(len(lw)*.8,len(lw)-1,3).astype(int)]
model.set_parameters(sH[0].astype(float)); lp,_,_=model.build_log_posterior_fn(im,model.components,spatial_priors=model.spatial_priors,u_ref="init")
f=lambda t: -(lp.physical.log_likelihood(t)+lp.physical.log_prior(t)); vg=jax.jit(jax.value_and_grad(f)); ll=jax.jit(lp.physical.log_likelihood); w=hi-lo; fr=np.arange(d)!=iz
def fit(z,t0):
    t=t0.copy(); t[iz]=z
    def g(u): t[fr]=lo[fr]+u*w[fr]; v,G=vg(jnp.asarray(t)); return float(v),np.asarray(G)[fr]*w[fr]
    r=minimize(g,np.clip((t0[fr]-lo[fr])/w[fr],1e-4,1-1e-4),jac=True,method="L-BFGS-B",bounds=[(1e-5,1-1e-5)]*(d-1),options=dict(maxiter=250)); t[fr]=lo[fr]+r.x*w[fr]; return -r.fun,t.copy()
Z=np.round(np.arange(-1.7,.16,.1),2); best={z:(-np.inf,None) for z in Z}
for zs,s0 in ((Z[::-1],np.median(R[R[:,iz]>-.7],0)),(Z,np.median(lw[-3000:],0))):   # walk down from the high solution, up from the low one
    t=s0.astype(float)
    for z in zs:
        v,t=fit(z,t)
        if v>best[z][0]: best[z]=(v,t.copy())
m=max(v for v,_ in best.values()); l0=max(float(ll(jnp.asarray(t))) for _,t in best.values())
ia,iu,it=(np.arange(d)[model.theta_index[k]].reshape(-1) for k in ("tage","dust2","tau"))
print("##",which); [print(f"## {z:5.1f}  best ln(post) {v-m:6.2f}  delta chi2 {-2*(float(ll(jnp.asarray(t)))-l0):6.2f}  <tage> {t[ia].mean():.2f} tau {t[it][0]:.2f} <dust2> {t[iu].mean():.2f}") for z,(v,t) in best.items()]
