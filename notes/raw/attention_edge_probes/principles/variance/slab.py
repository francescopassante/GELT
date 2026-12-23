# 3D U(1), slab-restricted Stein control variates vs the exact conditional expectation (amortised multilevel).
# frozen: spatial links of slices t=0 and t=4 (Lt=8). B(t)=sum_x cos(spatial plaq) at t=2 and t=6 (depth 2).
import numpy as np, time, sys
rng=np.random.default_rng(1); beta=float(sys.argv[1]); N=int(sys.argv[2]); L=6; T=8
th=np.zeros((3,N,T,L,L),dtype=np.float32)   # dir 0=time
R=lambda a,mu,s=1: np.roll(a,-s,axis=1+mu)  # value at x+s mu
def staple(mu):   # complex A with S_link=-beta Re(e^{i th} A)
    A=0
    for nu in range(3):
        if nu==mu: continue
        A=A+np.exp(1j*(R(th[nu],mu)-R(th[mu],nu)-th[nu]))
        A=A+R(np.exp(1j*(-R(th[nu],mu)-th[mu]+th[nu])),nu,-1)
    return A
g=np.indices((T,L,L)); par=g.sum(0)%2
def sweep(frozen):
    for mu in range(3):
        for p in (0,1):
            A=staple(mu); m=(par==p)
            if frozen and mu>0: m=m&(g[0]%4!=0)
            m=np.broadcast_to(m,(N,T,L,L)); a=A[m]
            th[mu][m]=rng.vonmises(-np.angle(a),beta*np.abs(a)).astype(np.float32)
def plaq(mu,nu): return th[mu]+R(th[nu],mu)-R(th[mu],nu)-th[nu]
def Bop(): return np.cos(plaq(1,2)).sum((2,3))   # (N,T)
t0=time.time()
for _ in range(110): sweep(False)
B=Bop()
# --- Stein features
def gradS():
    s={(m,n):np.sin(plaq(m,n)) for m in range(3) for n in range(m+1,3)}
    G=np.zeros_like(th)
    for (m,n),v in s.items():
        G[m]+=v-R(v,n,-1); G[n]+=R(v,m,-1)-v
    return beta*G
G=gradS(); interior=np.ones((3,T),bool); interior[1:,0]=interior[1:,4]=False
def rect(mu,nu,a,b,w=1):  # integer 1-form
    J={}
    def add(mu,off,s): J[(mu,off)]=J.get((mu,off),0)+s
    e=np.eye(3,dtype=int)
    for i in range(a): add(mu,tuple(i*e[mu]),w); add(mu,tuple(i*e[mu]+b*e[nu]),-w)
    for i in range(b): add(nu,tuple(a*e[mu]+i*e[nu]),w); add(nu,tuple(i*e[nu]),-w)
    return J
def shift(J,off): return {(m,tuple(np.add(o,off))):s for (m,o),s in J.items()}
def comb(J,K,s):
    r=dict(J)
    for k,v in K.items(): r[k]=r.get(k,0)+s*v
    return {k:v for k,v in r.items() if v}
def at(a,off):
    return np.roll(a,(-off[0],-off[1],-off[2]),axis=(1,2,3))
def feat(J,ts): # restricted generator on Re e^{iJ th}, summed over space, basepoint time ts -> (N,)
    phi=0; dot=0; J2=0
    for (m,o),s in J.items():
        a=at(th[m],o)[:,ts]; phi=phi+s*a
        if interior[m,(ts+o[0])%T]: J2+=s*s; dot=dot+s*at(G[m],o)[:,ts]
    return (-J2*np.cos(phi)+dot*np.sin(phi)).sum((1,2))
def val(J,ts):
    phi=0
    for (m,o),s in J.items(): phi=phi+s*at(th[m],o)[:,ts]
    return np.cos(phi).sum((1,2))
sp=[rect(1,2,1,1)]; tp=[rect(0,1,1,1),rect(0,2,1,1)]
def sym(Js,t): return sum(feat(J,t) for J in Js)
def slabfeats(t1): # slab between t1 and t1+4
    f1=[sym(sp,t1+k) for k in (1,2,3)]+[sym(tp,t1+k) for k in (0,1,2,3)]
    big=[]
    big+=[[rect(1,2,1,2),rect(1,2,2,1)],[rect(1,2,2,2)],[rect(1,2,1,1,2)]]
    f2=[sym(J,t1+k) for J in big for k in (1,2,3)]
    f2+=[sym([rect(0,1,1,1,2),rect(0,2,1,1,2)],t1+k) for k in range(4)]
    f2+=[sym([rect(0,1,1,2),rect(0,2,1,2)],t1+k) for k in range(4)]
    f2+=[sym([rect(0,1,2,1),rect(0,2,2,1)],t1+k) for k in range(3)]
    # products of two spatial plaquettes at time separation 0,1,2 (cos*cos and sin*sin), transverse offset 0 / 1
    P=rect(1,2,1,1); f3=[]
    for dt in (0,1,2):
        offs=[[(dt,0,0)]] if dt else []
        offs+=[[(dt,1,0),(dt,-1,0),(dt,0,1),(dt,0,-1)]]
        for o in offs:
            for s in (1,-1):
                for k in range(1 if dt else 1,4-dt+ (0)):
                    f3.append(sym([comb(P,shift(P,q),s) for q in o],t1+k))
    return f1,f2,f3
F=[slabfeats(0),slabfeats(4)]
y=np.stack([B[:,2],B[:,6]]) ; y=y-y.mean()
print('beta',beta,'plaq',np.cos(plaq(1,2)).mean(),'gen+feat %.1fs'%(time.time()-t0))
X1=[np.stack(f[0],1) for f in F]; X2=[np.stack(f[0]+f[1],1) for f in F]; X3=[np.stack(f[0]+f[1]+f[2],1) for f in F]
print('Stein mean check, max |z| over features: %.2f'%max(abs(x.mean(0)/(x.std(0)/np.sqrt(N))).max() for x in X3))
tr=np.arange(N)<N//2; te=~tr
Bc=B.copy(); t1=time.time()
nsub=int(sys.argv[3]); reps=[]
for i in range(nsub): 
    sweep(True); reps.append(Bop())
tsw=(time.time()-t1)/nsub
c=np.mean([np.mean((Bc[:,t]-Bc[:,t].mean())*(reps[-1][:,t]-reps[-1][:,t].mean())) for t in (2,6)])
cond=c/y.var()
print('Var(E[B|bdry])/Var(B) = %.3f +- %.3f  (floor of any slab CV)'%(cond,1/np.sqrt(2*N)))
for n in (1,3,10,nsub): 
    m=np.mean(reps[:n],0); print(' multilevel, %d sub-sweeps: Var ratio %.3f'%(n,np.mean([m[:,t].var() for t in (2,6)])/y.var()))
for nm,X in (('plaquettes',X1),('+rects,windings',X2),('+pairs of plaq',X3)):
    A=np.concatenate([x[tr] for x in X]); b=np.concatenate([y[i][tr] for i in (0,1)])
    w=np.linalg.lstsq(np.c_[A,np.ones(len(A))],b,rcond=None)[0][:-1]
    r=[y[i][te]-X[i][te]@w for i in (0,1)]
    v=np.concatenate(r).var()/y[:,te].var()
    raw=(y[0]-y[0].mean())[te]*(y[1]-y[1].mean())[te]; imp=(r[0]-r[0].mean())*(r[1]-r[1].mean())
    print('Stein %-16s nfeat %3d  Var ratio %.3f | <B2 B6>c raw %.3f+-%.3f  improved %.3f+-%.3f (units Var B)'%(nm,A.shape[1],v,raw.mean()/y.var(),raw.std()/len(raw)**.5/y.var(),imp.mean()/y.var(),imp.std()/len(imp)**.5/y.var()))
print('total %.1fs, one sub-sweep %.3fs'%(time.time()-t0,tsw))
