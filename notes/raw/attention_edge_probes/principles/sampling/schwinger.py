# 2D U(1)+Wilson: what does a topology-changing local move need to know?
# exact quenched torus sampling; insertion of one unit of flux spread on l x l at x; exact dets.
import numpy as np, time, sys
L=12; V=L*L; beta=float(sys.argv[1]); m0=float(sys.argv[2]); l=int(sys.argv[3]); ncfg=int(sys.argv[4]); tmax=float(sys.argv[5])
rng=np.random.default_rng(1); t0=time.time()
I=np.arange(V).reshape(L,L)
def poisson(phi): # links A(mu,x) with curl A = phi (sum phi=0): A0=-d1^dag psi, A1=d0^dag psi
    k=2*np.pi*np.fft.fftfreq(L); lam=(2-2*np.cos(k))[:,None]+(2-2*np.cos(k))[None,:]; lam[0,0]=1
    f=np.fft.fft2(phi); f[0,0]=0; psi=np.real(np.fft.ifft2(f/lam))
    # plaq = A0(x)+A1(x+0)-A0(x+1)-A1(x)
    A0=-(np.roll(psi,1,1)-psi)*-1; A0=(psi-np.roll(psi,1,1)); A1=-(psi-np.roll(psi,1,0))
    c=A0+np.roll(A1,-1,0)-np.roll(A0,-1,1)-A1
    s=-1 if np.abs(c-(phi-phi.mean())).max()>1e-9 else 1
    A0,A1=s*A0,s*A1; c=A0+np.roll(A1,-1,0)-np.roll(A0,-1,1)-A1
    assert np.abs(c-(phi-phi.mean())).max()<1e-8
    return np.stack([A0,A1])
def sample():
    while True:
        th=rng.vonmises(0,beta,V); s=th[:-1].sum(); th[-1]=-s
        if rng.random()<np.exp(beta*(np.cos(s)-1)): break
    th=rng.permutation(th).reshape(L,L)   # sums to 0 exactly as real numbers (last one unwrapped)
    A=poisson(th); A[0]+=rng.uniform(0,2*np.pi)/L; A[1]+=rng.uniform(0,2*np.pi)/L
    return A
s1=np.array([[0,1],[1,0]],complex); s2=np.array([[0,-1j],[1j,0]]); one=np.eye(2)
def D(A):
    U=np.exp(1j*A); M=np.zeros((V,2,V,2),complex); x=I.ravel()
    for a in range(2):
        M[x,a,x,a]+=m0+2
        y=np.roll(I,-1,a).ravel(); g=[s1,s2][a]; u=U[a].ravel().copy()
        sg=np.ones(V)
        if a==0: sg=np.where(np.indices((L,L))[0].ravel()==L-1,-1,1)
        for i in range(2):
            for j in range(2):
                M[x,i,y,j]-=.5*(one-g)[i,j]*u*sg; M[y,i,x,j]-=.5*(one+g)[i,j]*u.conj()*sg
    return M.reshape(2*V,2*V)
def ld(A): return np.linalg.slogdet(D(A))[1]
def plaq(A): 
    p=A[0]+np.roll(A[1],-1,0)-np.roll(A[0],-1,1)-A[1]; return (p+np.pi)%(2*np.pi)-np.pi
base=np.zeros((L,L)); base[:l,:l]=2*np.pi/l**2; base[l//2,l//2]-=2*np.pi
dA=poisson(base)
sh=lambda x:np.roll(dA,tuple(x),(1,2))
def Sg(A): return -beta*np.cos(plaq(A)).sum()
Rg=[];Rf=[];feat=[];C=[];Qs=[]
n=0
off=[(i,j) for i in range(0,L//2+1) for j in range(0,i+1)]
while n<ncfg and time.time()-t0<tmax:
    A=sample(); l0=ld(A); S0=Sg(A); F=plaq(A); Qs.append(F.sum()/2/np.pi)
    f1={}; 
    xs=[(i,j) for i in range(0,L,2) for j in range(0,L,2)]
    sF=np.sin(F)
    def win(X,w): 
        o=(l-w)//2; return sum(np.roll(X,(-(i+o),-(j+o)),(0,1)) for i in range(w) for j in range(w))
    fs=[win(sF,w) for w in (l-2,l,l+2,l+4)]+[win(1-np.cos(F),w) for w in (l,l+4)]
    fs+= [fs[1]**2,fs[2]**2,fs[3]**2]
    g=[];f=[];ft=[]
    for x in xs:
        B=A+sh(x); g.append(-(Sg(B)-S0)); v=ld(B)-l0; f1[x]=v; f.append(v); ft.append([q[x] for q in fs])
    Rg.append(g);Rf.append(f);feat.append(ft)
    x0=(0,0); row=[]
    for o in off:
        vA=ld(A-sh(o))-l0; vb=ld(A+sh(x0)-sh(o))-l0; row.append(vb-f1[x0]-vA)
    C.append(row); n+=1
Rg=np.array(Rg);Rf=np.array(Rf);feat=np.array(feat);C=np.array(C);Qs=np.array(Qs)
print(f"L={L} beta={beta} m0={m0} l={l} cfg={n} t={time.time()-t0:.0f}s Q={np.round(Qs).astype(int)}")
print("gauge  dlogw mean %.2f sd over x %.2f"%(Rg.mean(),Rg.std(1).mean()))
print("logdet ratio mean %.2f, sd over x (within cfg) %.2f, sd across cfg means %.2f"%(Rf.mean(),Rf.std(1).mean(),Rf.mean(1).std()))
# regression within config, cross validated by config
X=feat-feat.mean(1,keepdims=True); y=Rf-Rf.mean(1,keepdims=True); p=np.zeros_like(y)
idx=np.arange(n)%5
for k in range(5):
    tr=idx!=k; Xt=X[tr].reshape(-1,X.shape[-1]); sc=Xt.std(0)
    w=np.linalg.lstsq(np.vstack([Xt/sc,0.3*np.eye(X.shape[-1])]),np.r_[y[tr].ravel(),np.zeros(X.shape[-1])],rcond=None)[0]
    p[~tr]=X[~tr]/sc@w
print("CV R2 of logdet ratio (within cfg) from 9 LOCAL features: %.3f"%(1-((y-p)**2).sum()/(y**2).sum()))
for Nf in (2,):
    lw=Rg+Nf*Rf; w=np.exp(np.minimum(lw,30)); print(" mean min(1,w) blind %.3g ; mean over cfg of max_x min(1,w) %.3g"%(np.minimum(1,w).mean(),np.minimum(1,w).max(1).mean()))
    # informed balanced choice sqrt(w): rate bound ~ Z = mean_x sqrt(w)
    print(" sd over x of total logw %.2f"%lw.std(1).mean())
r=np.array([np.hypot(*o) for o in off])
print(" pair cumulant C(I at 0, A at r): r mean sd_over_configs")
for a in np.argsort(r)[::3]: print("  %.2f %+.3f %.3f"%(r[a],C[:,a].mean(),C[:,a].std()))
