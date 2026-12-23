# Far + collective gate: triples a b c = 1 (SU(2), noise sigma), diffused apart. Pairwise label information is exactly zero.
import numpy as np, itertools, time, sys
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import csr_matrix
rng=np.random.default_rng(0); L=16; R=6; N=10
def qm(a,b):
    w=a[...,0]*b[...,0]-(a[...,1:]*b[...,1:]).sum(-1)
    v=a[...,:1]*b[...,1:]+b[...,:1]*a[...,1:]+np.cross(a[...,1:],b[...,1:]); return np.concatenate([w[...,None],v],-1)
conj=lambda q:q*np.array([1,-1,-1,-1])
def haar(n): q=rng.normal(size=(n,4)); return q/np.linalg.norm(q,axis=1,keepdims=True)
def noise(n,s):
    x=rng.normal(size=(n,3))*s; t=np.linalg.norm(x,axis=1,keepdims=True); return np.concatenate([np.cos(t),np.sin(t)*x/t],1)
ball=np.array([(i,j) for i in range(-R,R+1) for j in range(-R,R+1) if abs(i)+abs(j)<=R])
# exact log prob of relative positions of a triple: sum over centres
g=np.zeros((L,L))
for i,j in ball: g[i%L,j%L]+=1/len(ball)
F=np.fft.fft2(g)
def make(s):
    c=rng.integers(0,L,size=(N,2)); a,b=haar(N),haar(N); q=qm(conj(qm(a,b)),noise(N,s))
    P=[(c+ball[rng.integers(len(ball),size=N)])%L for _ in range(3)]
    p=np.stack(P,1).reshape(-1,2); Q=np.stack([a,b,q],1).reshape(-1,4); return p,Q     # triple t = tokens 3t..3t+2
T=np.array(list(itertools.combinations(range(3*N),3)))
A=csr_matrix((np.ones(3*len(T)),(T.ravel(),np.repeat(np.arange(len(T)),3))),shape=(3*N,len(T)))
G2=np.array([[ (np.roll(g,(0,0),(0,1))*0).sum() for _ in range(1)]])
def posscore(p):
    # sum over centres of g(x1-c)g(x2-c)g(x3-c) * L^4  (relative to independent uniform tokens)
    gg=np.stack([np.roll(g,(x,y),(0,1)).ravel() for x,y in p]);  # g(c-x), ball symmetric
    return (gg[T[:,0]]*gg[T[:,1]]*gg[T[:,2]]).sum(1)*L**4
def ang(Q):
    ab=qm(Q[T[:,0]],Q[T[:,1]]); ba=qm(Q[T[:,1]],Q[T[:,0]]); return np.stack([qm(ab,Q[T[:,2]])[:,0],qm(ba,Q[T[:,2]])[:,0]],1)
def llr(w,s):  # density of the angle vs Haar: gaussian in x (|x|=t, 3d) over Haar measure sin^2 t/(2pi^2)*...
    t=np.arccos(np.clip(w,-1,1)); return -t*t/(2*s*s)-1.5*np.log(2*np.pi*s*s)+np.log(2*np.pi**2)+2*np.log(np.maximum(t,1e-9)/np.maximum(np.sin(t),1e-9))
def solve(w):
    k=np.isfinite(w)&(w>-1e8); r=milp(-w[k],constraints=LinearConstraint(A[:,np.where(k)[0]],1,1),bounds=Bounds(0,1),integrality=np.ones(k.sum()),options=dict(time_limit=2))
    return None if r.x is None else T[np.where(k)[0][r.x>.5]]
def score(sol): return 0. if sol is None else np.mean((sol//3==sol[:,:1]//3).all(1))
true=(T//3==T[:,:1]//3).all(1)
bins=np.linspace(-1,1,401); 
t0=time.time()
for s in [0.05,0.1,0.2,0.3]:
    # law fitted by histogram from 300 labelled configurations, sigma never told
    h1=np.zeros(400);h0=np.zeros(400)
    for _ in range(300):
        p,Q=make(s); m=ang(Q).max(1); h1+=np.histogram(m[true],bins)[0]; h0+=np.histogram(m[~true],bins)[0]
    fit=np.log((h1+.05)/(h1.sum()+20))-np.log((h0+1)/(h0.sum()+400))
    res={k:[] for k in['pos','exact','fit','top_pos','top_exact','top_blind1','top_blind8']}; tm=0; nc=40
    for _ in range(nc):
        p,Q=make(s); ps=posscore(p); lp=np.where(ps>0,np.log(np.maximum(ps,1e-300)),-1e9); w=ang(Q); m=w.max(1)
        lab=np.logaddexp(llr(w[:,0],s),llr(w[:,1],s))-np.log(2)
        t1=time.time(); e=solve(lp+lab); tm+=time.time()-t1
        res['pos'].append(score(solve(lp))); res['exact'].append(score(e)); res['fit'].append(score(solve(lp+fit[np.clip(np.digitize(m,bins)-1,0,399)])))
        # per-token "who is with me": marginal scores from triples (arity-3 rule, no global constraint), from positions, and from a blind first hop
        n=3*N; D=(p[None]-p[:,None]+L//2)%L-L//2; r=np.abs(D).sum(-1); cand=(r<=2*R)&~np.eye(n,dtype=bool)
        def top(M): M=np.where(cand,M,-1e9); j=M.argmax(1); return np.mean(j//3==np.arange(n)//3)
        for key,sc in(('top_pos',ps),('top_exact',np.exp(np.clip(np.where(ps>0,lp+lab,-700),-700,700)))):
            M=np.zeros((n,n)); 
            for a,b in((0,1),(0,2),(1,2)): np.add.at(M,(T[:,a],T[:,b]),sc); np.add.at(M,(T[:,b],T[:,a]),sc)
            res[key].append(top(M))
        # two-layer attention/static: hop 1 sums W_x W_y over y in sector h (blind to content), hop 2 scores z
        pair=qm(Q[:,None],Q[None]);    # W_x W_y
        for H in(1,8):
            sec=(np.floor((np.arctan2(D[...,1],D[...,0])+np.pi)/(2*np.pi)*H).astype(int))%H; best=np.full((n,n),-1e9)
            for h in range(H):
                C=(pair*(cand&(sec==h))[...,None]).sum(1); best=np.maximum(best,qm(C[:,None],Q[None])[...,0])
            res[f'top_blind{H}'].append(top(best))
    ncand=cand.sum(1).mean()
    print(f"sigma {s}: cand {ncand:.1f} | triples right: positions(=best pairwise) {np.mean(res['pos']):.3f}  known law {np.mean(res['exact']):.3f}  fitted law {np.mean(res['fit']):.3f} | configs decoded {np.mean(np.array(res['pos'])==1):.2f} {np.mean(np.array(res['exact'])==1):.2f} {np.mean(np.array(res['fit'])==1):.2f} | partner top1: pos {np.mean(res['top_pos']):.3f} triple rule {np.mean(res['top_exact']):.3f} blind-hop H=1 {np.mean(res['top_blind1']):.3f} H=8 {np.mean(res['top_blind8']):.3f} | ILP {1e3*tm/nc:.0f} ms [{time.time()-t0:.0f}s]",flush=True)
