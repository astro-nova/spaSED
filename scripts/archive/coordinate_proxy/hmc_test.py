"""HMC on the proxy posterior in linear vs log time coordinates: same dense metric recipe (posterior covariance),
exact Metropolis, walls by exact reflection in the metric, as the driver, chains started from the DE-MC reference draws."""
import sys, re, time, numpy as np
src=open("coord_proxy.py").read().split("def lp(th):")[0]; exec(src)       # seed 0: same scene and data
coord,eps=sys.argv[1],float(sys.argv[2]); nC,nT,Ttot=48,120,1.5
D=np.load("draws.npz")["D"]; il=np.array(list(range(N,2*N))+[d-2]) if coord=="log" else np.array([],int)
Y=D.copy(); Y[:,il]=np.log(Y[:,il]); C=np.cov(Y.T); A=np.linalg.cholesky(C); c=Y.mean(0)
r2=np.random.default_rng(5)
def phys(z):
    th=c+z@A.T; th=th.copy(); th[:,il]=np.exp(np.clip(th[:,il],-50,50)); return th
def lg(z):
    th=phys(z); bad=~np.all((th>=lo)&(th<=hi),1); t=np.clip(th,lo,hi); m=len(t)
    F=model(t).reshape(m,N,-1); R=(F-y.reshape(N,-1))/sig.reshape(N,-1); W=R/sig.reshape(N,-1); g=np.zeros((m,d))
    g[:,:N]=-(W*F).sum(2)*np.log(10); g[:,2*N:3*N]=(W*F*kcal).sum(2)
    def cd(cols,h):
        a=t.copy();b=t.copy();a[:,cols]+=h;b[:,cols]-=h; return (model(a)-model(b)).reshape(m,N,-1)
    h=1e-4*t[:,N:2*N]; g[:,N:2*N]=-(W*cd(slice(N,2*N),h)/(2*h[...,None])).sum(2)
    h=1e-4*t[:,-2:-1]; g[:,-2]=-(W*cd([d-2],h)).sum((1,2))/(2*h[:,0]); g[:,-1]=-(W*cd([d-1],1e-4)).sum((1,2))/2e-4
    l=-.5*(R**2).sum((1,2))-.5*np.einsum('mi,ij,mj->m',t,Q,t); g-=t@Q
    if len(il): g[:,il]=g[:,il]*t[:,il]+1; l=l+np.log(t[:,il]).sum(1)
    return l,g@A,bad
z=np.linalg.solve(A,(Y[r2.choice(len(Y),nC,replace=False)]-c).T).T; L=max(1,round(Ttot/eps)); l,g,_=lg(z)
ylo,yhi=lo.copy(),hi.copy(); ylo[il]=np.log(lo[il]); yhi[il]=np.log(hi[il])
def drift(q,p,e):
    x=c+q@A.T; trem=np.full(nC,e); q=q.copy(); p=p.copy(); cap=np.zeros(nC,bool); ix=np.arange(nC)
    for n in range(101):
        v=p@A.T; t=np.where(v>0,(yhi-x)/np.where(v>0,v,1),np.where(v<0,(ylo-x)/np.where(v<0,v,-1),np.inf)); t=np.maximum(t,0)
        i=t.argmin(1); tm=t[ix,i]; hit=tm<trem; st=np.where(hit,tm,trem); q+=st[:,None]*p; x+=st[:,None]*v
        row=A[i]; pr=p-2*((row*p).sum(1)/(row*row).sum(1))[:,None]*row; p=np.where(hit[:,None],pr,p)
        x[ix[hit],i[hit]]=np.where(v[ix,i]>0,yhi[i],ylo[i])[hit]; trem=trem-st
        if not hit.any(): return q,p,cap
    return q,p,hit
REC=[];acc=div=out=0;t0=time.time()
for it in range(nT):
    e=eps*r2.uniform(.8,1.2); p=r2.standard_normal(z.shape); H0=-l+.5*(p**2).sum(1); q,gq=z.copy(),g.copy(); bad=np.zeros(nC,bool)
    for _k in range(L):
        p=p+.5*e*gq; q,p,b=drift(q,p,e); bad|=b; lq,gq,_=lg(q); p=p+.5*e*gq
    dH=-lq+.5*(p**2).sum(1)-H0; dH=np.where(np.isfinite(dH),dH,np.inf); div+=((dH>1000)&~bad).sum(); out+=bad.sum()
    a=(np.log(r2.random(nC))<-dH)&~bad; z[a],l[a],g[a]=q[a],lq[a],gq[a]; acc+=a.sum()
    th=phys(z); REC.append(np.c_[th[:,-2],th[:,-1],th[:,N:2*N].mean(1),th[:,2*N:3*N].mean(1)])
REC=np.array(REC); ref=np.c_[D[:,-2],D[:,-1],D[:,N:2*N].mean(1),D[:,2*N:3*N].mean(1)]; taus=[]
for j in range(4):
    x=(REC[:,:,j]-ref[:,j].mean()); v=ref[:,j].var(); s=1.
    for k in range(1,nT//2):
        rho=(x[k:]*x[:-k]).mean()/v
        if rho<.05: break
        s+=2*rho
    taus.append(s)
stuck=np.mean((np.diff(REC[:,:,1],axis=0)==0).mean(0)>.9)
print(f"{coord:6s} eps {eps:.2f} L {L:3d}: accept {acc/nC/nT:.2f}, divergent {div/nC/nT:.3f}, capped {out/nC/nT:.2f}, chains >90% stuck {stuck:.2f}; "
      f"IACT x L (gradients per indep. draw) tau/logZ/<tage>/<dust2>: "+" / ".join(f"{t*L:.0f}" for t in taus)+f"  [{time.time()-t0:.0f}s]")
