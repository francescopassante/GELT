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

# locally balanced choice of (x, sign): q(x,s|U) ~ sqrt(w). Compare: blind, gauge-informed (closed form), full oracle (gauge+det)
Nf=2; allx=[(i,j) for i in range(L) for j in range(L)]
G=np.stack([sh(x) for x in allx])
def pl(A): 
    return A[...,0,:,:]+np.roll(A[...,1,:,:],-1,-2)-np.roll(A[...,0,:,:],-1,-1)-A[...,1,:,:]
def gw(A):
    c0=np.cos(pl(A)).sum(); return np.stack([beta*(np.cos(pl(A[None]+s*G)).sum((1,2))-c0) for s in (1,-1)])
sub=int(sys.argv[6])
subx=[k for k,x in enumerate(allx) if x[0]%sub==0 and x[1]%sub==0]
def fw(A,l0): return np.array([[Nf*(ld(A+s*G[k])-l0) for k in subx] for s in (1,-1)])
out={'blind':[], 'gauge':[], 'oracle':[], 'gauge_noferm':[]}; W=[];n=0; sdg=[];sdf=[]
while n<ncfg and time.time()-t0<tmax:
    # Nf=2 importance: resample from a small pool of quenched configs
    pool=[sample() for _ in range(24)]; lw=np.array([Nf*ld(a) for a in pool]); p=np.exp(lw-lw.max()); W.append(p.sum()**2/(p**2).sum()); A=pool[rng.choice(24,p=p/p.sum())]
    l0=ld(A); g=gw(A)[:,subx]; f=fw(A,l0); t=g+f; sdg.append(g.std(1).mean()); sdf.append(f.std(1).mean())
    out['blind'].append(np.minimum(1,np.exp(t)).mean())
    for name,h in (('gauge',g),('oracle',t),('gauge_noferm',g)):
        q=np.exp(h/2); Z=q.sum(); k=rng.choice(q.size,p=(q/Z).ravel()); s,kk=np.unravel_index(k,q.shape)
        B=A+(1,-1)[s]*G[subx[kk]]; gB=gw(B)[:,subx]
        if name=='oracle': gB=gB+fw(B,ld(B))
        ZB=np.exp(gB/2).sum()
        la=np.log(Z/ZB)
        if name=='gauge': la+=f[s,kk]
        out[name].append(min(1,np.exp(la)))
    n+=1
print(f"L={L} beta={beta} m0={m0} l={l} n={n} t={time.time()-t0:.0f}s ESS of 24-pool {np.mean(W):.1f}; sd over x: gauge {np.mean(sdg):.2f} fermion(Nf=2) {np.mean(sdf):.2f}")
for k,v in out.items(): print("  acceptance %-13s %.3f +- %.3f"%(k,np.mean(v),np.std(v)/np.sqrt(n)))
