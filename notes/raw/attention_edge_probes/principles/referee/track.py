# Flux tracking, unknown drifting rates, noisy repeated label readout. No networks: how much is knowing the rates worth?
import numpy as np,time
from scipy.optimize import linear_sum_assignment as lsa
rng=np.random.default_rng(0); L=16; T=24; unit=lambda x:x/np.linalg.norm(x,axis=-1,keepdims=True); t0=time.time()
def logp_hop(lam):   # log pmf of the displacement after Poisson(lam) nearest-neighbour hops, exact via FFT
    k=2*np.pi*np.fft.fftfreq(L); c=(np.cos(k)[:,None]+np.cos(k)[None])/2; return np.log(np.maximum(np.fft.ifft2(np.exp(lam*(c-1))).real,1e-12))
grid=np.exp(np.linspace(np.log(.1),np.log(12),25)); tab=np.array([logp_hop(l) for l in grid]); kg=np.exp(np.linspace(np.log(1.),np.log(60),25))
lk=lambda k,c:k*c+np.log(k/(1-np.exp(-2*k)))-k         # vMF on S2, up to a constant
def sim(N,amp):
    a=np.zeros((T,2)); a[0]=rng.normal(size=2)*amp/np.sqrt(1-.9**2)*.5
    for t in range(1,T): a[t]=.9*a[t-1]+amp*rng.normal(size=2)
    lam=np.clip(2*np.exp(a[:,0]),.1,12); kap=np.clip(8*np.exp(a[:,1]),1,60); return lam,kap
def track(x,n,perm,mode,lam,kap):
    N=x.shape[1]; idt=np.arange(N); m=n[0][perm[0]]*kap[0]; pos=x[0][perm[0]]; wl=np.zeros(25); wk=np.zeros(25); i1=i2=12
    for t in range(1,T):
        X=x[t][perm[t]]; Y=n[t][perm[t]]; d=(X[None]-pos[:,None])%L; nm=np.linalg.norm(m,axis=1); C=(m/nm[:,None])@Y.T
        def cost(a,b):  k=kg[b] if mode!='oracle' else kap[t]; ke=k*nm/(k+nm); return (tab[a] if mode!='oracle' else logp_hop(lam[t]))[d[...,0],d[...,1]]+lk(ke[:,None],C)
        if mode=='fixed': i1=np.abs(grid-2).argmin(); i2=np.abs(kg-8).argmin()
        i,j=lsa(-cost(i1,i2))
        if mode=='adapt':
            for _ in range(3):   # hard EM on this frame, plus a decaying memory of past frames
                sl=tab[:,d[i,j,0],d[i,j,1]].sum(1); ke=kg[:,None]*nm/(kg[:,None]+nm); sk=lk(ke,C[i,j][None]).sum(1)
                i1=(sl+.5*wl).argmax(); i2=(sk+.5*wk).argmax(); i,j=lsa(-cost(i1,i2))
            wl=.5*wl+sl; wk=.5*wk+sk
        k=kap[t] if mode=='oracle' else kg[i2]; m=m+k*Y[j]; pos=X[j]; last=perm[t][j]
    return np.mean(last==perm[0])
for N in (12,24):
  for amp in (.3,.7):
    res={k:[] for k in('oracle','adapt','fixed')}
    for _ in range(120):
        lam,kap=sim(N,amp); x=np.zeros((T,N,2),int); x[0]=rng.integers(0,L,(N,2)); true=unit(rng.normal(size=(N,3))); n=np.zeros((T,N,3))
        for t in range(T):
            if t:
                h=rng.poisson(lam[t],N); s=np.array([[1,0],[-1,0],[0,1],[0,-1]])
                x[t]=(x[t-1]+np.array([s[rng.integers(0,4,q)].sum(0) if q else [0,0] for q in h]))%L
            w=1+np.log(rng.random(N)*(1-np.exp(-2*kap[t]))+np.exp(-2*kap[t]))/kap[t]; o=unit(np.cross(true,rng.normal(size=(N,3)))); n[t]=w[:,None]*true+np.sqrt(np.maximum(1-w*w,0))[:,None]*o
        perm=np.array([rng.permutation(N) for _ in range(T)])
        for k in res: res[k].append(track(x,n,perm,k,lam,kap))
    r={k:np.array(v) for k,v in res.items()}; e=lambda z:f'{z.mean():.3f}+-{z.std()/len(z)**.5:.3f}'
    print(f'N {N} drift {amp}: right identity after {T} frames: oracle rates {e(r["oracle"])} adaptive {e(r["adapt"])} fixed {e(r["fixed"])} | oracle-adaptive {e(r["oracle"]-r["adapt"])} adaptive-fixed {e(r["adapt"]-r["fixed"])} [{time.time()-t0:.0f}s]',flush=True)
