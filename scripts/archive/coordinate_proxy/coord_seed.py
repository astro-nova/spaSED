"""Proxy: how state-dependent is the curvature of a delayed-tau pixel fit in linear vs log time coordinates?
3x3 pixels (logmass, tage, dust2 maps + shared tau, logzsol; 29-d), the mock's priors / continuity widths / 2% floor,
no PSF. SSPs are an ANALYTIC approximation (turn-off + giant blackbodies, L/M ~ t^-0.8), not FSPS."""
import numpy as np, sys
SEED=int(sys.argv[2]); rng = np.random.default_rng(SEED)
lam = np.array([.36,.48,.62,.75,.87,.97,.72,1.08,1.37,1.77])/2.0          # rest micron (z=1): ugrizy VIS Y J H
TU = 5.92
ages = np.logspace(-3, np.log10(TU), 160)                                  # Gyr
def bb(T):                                                                 # L_nu shape, unit bolometric
    x = 14388./(lam[None]*np.atleast_1d(T)[:,None]); nu = 1/lam[None]
    return nu**3/np.expm1(np.clip(x,1e-6,600))/(np.atleast_1d(T)[:,None]/1e4)**4
def ssp(z):                                                                # (n_age, n_band)
    T = np.clip(9000.*(ages/1.0)**-0.28*10**(-0.05*z), 4500, 35000)
    Tg = 4600.*10**(-0.04*z); fg = np.clip(0.25+0.25*np.log10(ages/0.1),0.05,0.65)[:,None]
    return (ages**-0.8)[:,None]*((1-fg)*bb(T)+fg*bb(np.full_like(ages,Tg)))
Z = np.linspace(-1.98,.19,24); S = np.stack([ssp(z) for z in Z])
kcal = 4.05*0+ (2.659*(-2.156+1.509/lam-.198/lam**2+.011/lam**3)+4.05)/4.05  # Calzetti, tau_V units
def frac(tage, tau):                                                       # smooth mass fractions, (m,n_age)
    e = np.concatenate([[0],np.sqrt(ages[1:]*ages[:-1]),[TU]])
    def cum(t): x=np.clip(t,0,None)/tau[:,None]; return 1-np.exp(-x)*(1+x)
    c = cum(tage[:,None]-e[None])                                          # mass formed before lookback e
    w = c[:,:-1]-c[:,1:]; return w/np.maximum(w.sum(1,keepdims=True),1e-300)
def flux(lm, ta, du, tau, z):
    w = frac(ta,tau); i = np.clip(((z-Z[0])/(Z[1]-Z[0])).astype(int),0,len(Z)-2); f=(z-Z[i])/(Z[1]-Z[0])
    s = np.einsum('ma,mab->mb', w, S[i])*(1-f)[:,None]+np.einsum('ma,mab->mb', w, S[i+1])*f[:,None]
    return 10**lm[:,None]*s*np.exp(-du[:,None]*kcal)
N=9; d=3*N+2; yy,xx=np.mgrid[:3,:3]; r=np.hypot(yy-1,xx-1).ravel()/0.8
tr=np.concatenate([1.2-0.55*r, 2+3*np.exp(-r), .1+.5*np.exp(-r),[1.0,-.3]])
lo=np.concatenate([np.full(N,-6.),np.full(N,.05),np.zeros(N),[.1,-1.98]]); hi=np.concatenate([np.full(N,2.5),np.full(N,TU),np.full(N,8.),[10.,.19]])
L=np.zeros((N,N))
for a in range(N):
    for b in range(N):
        if abs(yy.ravel()[a]-yy.ravel()[b])+abs(xx.ravel()[a]-xx.ravel()[b])==1: L[a,a]+=1; L[a,b]-=1
Q=np.zeros((d,d))
for k,s in enumerate((1.,1.,.5)): Q[k*N:(k+1)*N,k*N:(k+1)*N]=L/s**2
def model(th):
    m=len(th); f=flux(th[:,:N].ravel(),th[:,N:2*N].ravel(),th[:,2*N:3*N].ravel(),np.repeat(th[:,-2],N),np.repeat(th[:,-1],N))
    return f.reshape(m,-1)
f0=model(tr[None])[0]; sky=np.tile(np.array([4,1.2,1.2,1.7,3,7,2.5,2.5,2.5,2.5]),N)*np.median(f0)*0.03
sig=np.hypot(sky,.02*f0); y=f0+sig*rng.standard_normal(f0.size)
print("S/N per pixel-band 5/50/95%:",np.percentile(f0/sig,[5,50,95]).round(1))
def lp(th):
    ok=np.all((th>=lo)&(th<=hi),1); out=np.full(len(th),-np.inf)
    if ok.any():
        t=th[ok]; out[ok]=-.5*np.sum(((model(t)-y)/sig)**2,1)-.5*np.einsum('mi,ij,mj->m',t,Q,t)
    return out
M=800                                                                      # DE-MC population, snooker-free
X=np.clip(tr+rng.standard_normal((M,d))*np.concatenate([np.full(N,.1),np.full(N,.4),np.full(N,.1),[.2,.1]]),lo+1e-3,hi-1e-3); l=lp(X)
keep=[]
import sys
T=int(sys.argv[1]) if len(sys.argv)>1 else 12000
for it in range(T):
    h=rng.permutation(M); A,B=h[:M//2],h[M//2:]
    for G,O in ((A,B),(B,A)):
        i,j=rng.integers(0,len(O),(2,len(G))); g=1.0 if it%10==0 else rng.choice([1,.5,.25])*2.38/np.sqrt(2*d)
        mask=rng.random((len(G),d))<rng.choice([.15,.4,1.]); 
        P=X[G]+mask*g*(X[O[i]]-X[O[j]])+1e-4*rng.standard_normal((len(G),d))
        lq=lp(P); acc=np.log(rng.random(len(G)))<lq-l[G]; X[G[acc]]=P[acc]; l[G[acc]]=lq[acc]
    if it>=T//2 and it%(T//20)==0: keep.append(X.copy())
D=np.concatenate(keep); h1,h2=np.concatenate(keep[:5]),np.concatenate(keep[5:])
for nm,c in (("tage centre",N+4),("tage corner",N),("tau",-2),("logzsol",-1),("dust2 centre",2*N+4)):
    print(f"{nm:13s} truth {tr[c]:6.2f}  16/50/84 {np.percentile(D[:,c],[16,50,84]).round(2)}  halves' medians {np.median(h1[:,c]):.2f} {np.median(h2[:,c]):.2f}")
np.savez(f"draws_s{SEED}.npz",D=D)
sel=D[rng.choice(len(D),500,replace=False)]
def jac(t):
    h=np.concatenate([np.full(N,1e-4),1e-4*t[N:2*N],np.full(N,1e-4),[1e-4*t[-2],1e-4]]); E=np.diag(h)
    return ((model(t+E)-model(t-E))/sig/(2*h[:,None])).T
Js=np.stack([jac(t) for t in sel])
def report(name, idx_log):
    lams=[];Hs=[]
    Yall=D.copy(); Yall[:,idx_log]=np.log(Yall[:,idx_log]); 
    for t,J in zip(sel,Js):
        T_=np.ones(d); T_[idx_log]=t[idx_log]; Jt=J*T_; Hs.append(Jt.T@Jt+Q*np.outer(T_,T_))
    C=np.cov(Yall.T); ch=np.linalg.cholesky(C+1e-10*np.eye(d))              # best fixed metric: posterior covariance
    lams=np.array([np.linalg.eigvalsh(ch.T@H@ch)[-1] for H in Hs])
    # curvature-at-mean metric (as M1's per-pixel part)
    c=Yall.mean(0); t=c.copy(); t[idx_log]=np.exp(t[idx_log]); T_=np.ones(d); T_[idx_log]=t[idx_log]
    J=jac(t)*T_; H0=J.T@J+Q*np.outer(T_,T_)+1e-2*np.eye(d); chb=np.linalg.cholesky(np.linalg.inv(H0))
    lb=np.array([np.linalg.eigvalsh(chb.T@H@chb)[-1] for H in Hs])
    for lab,v in (("posterior-covariance metric",lams),("curvature-at-mean metric",lb)):
        q=np.percentile(v,[1,50,99]); print(f"{name:22s} {lab:28s} lambda_max 1/50/99%: {q[0]:9.3g} {q[1]:9.3g} {q[2]:9.3g}  99/1 {q[2]/q[0]:8.1f}  99/50 {q[2]/q[1]:7.1f}")
ta=list(range(N,2*N)); it=[d-2]
report("linear (current)",[]); report("log tau only",it); report("log tage only",ta); report("log tage + log tau",ta+it)
