"""Large-N two-matrix model S=tr(A^2/2+g A^4/4+B^2/2+g B^4/4 - h[A,B]^2/2) (Kazakov-Zheng 2108.04830).
At fixed t2 the loop equations up to moment length 10 are linear. Pool: words of length<=5, sectors ee, oo, oe (eo equal by A<->B)."""
import numpy as np, itertools, time
from functools import lru_cache
SW=str.maketrans('AB','BA')
@lru_cache(None)
def can(w):
    c=[]
    for v in (w,w[::-1]):
        for u in (v,v.translate(SW)):
            c+=[u[i:]+u[:i] for i in range(max(1,len(u)))]
    return min(c)
def odd(w): return w.count('A')%2 or w.count('B')%2
LM=10
MOM=sorted({can(''.join(p)) for n in range(0,LM+1,2) for p in itertools.product('AB',repeat=n) if not odd(''.join(p))},key=lambda w:(-len(w),w))
ID={m:i for i,m in enumerate(MOM)}
def sector(w): return (w.count('A')%2,w.count('B')%2)
POOL=[''.join(p) for n in range(0,6) for p in itertools.product('AB',repeat=n) if sector(''.join(p)) in ((0,0),(1,1),(1,0))]
SEC=np.array([{(0,0):0,(1,1):1,(1,0):2}[sector(w)] for w in POOL])
def system(g,h,t2):
    rows=[];nM=len(MOM)
    def add(r,w,c):
        if odd(w): return
        r[ID[can(w)]]+=c
    for n in range(1,LM-2,2):
        for p in itertools.product('AB',repeat=n):
            w=''.join(p)
            if w.count('A')%2==0 or w.count('B')%2: continue
            r=np.zeros(nM+1)
            add(r,w+'A',1);add(r,w+'AAA',g);add(r,w+'BAB',-2*h);add(r,w+'ABB',h);add(r,w+'BBA',h)
            for i,ch in enumerate(w):
                if ch=='A':
                    u,v=w[:i],w[i+1:]
                    if odd(u) or odd(v): continue
                    if len(u)>len(v): u,v=v,u
                    if len(u)==0: add(r,v,-1)
                    elif len(u)==2: add(r,v,-t2)
                    else: raise ValueError
            rows.append(r)
    for w,val in (('',1.),('AA',t2)):
        r=np.zeros(nM+1);r[ID[can(w)]]=1;r[-1]-=val;rows.append(r)
    A=np.array(rows);piv=[];r0=0
    for c in range(nM):
        k=r0+np.argmax(abs(A[r0:,c])) if r0<len(A) else r0
        if r0>=len(A) or abs(A[k,c])<1e-9: continue
        A[[r0,k]]=A[[k,r0]];A[r0]/=A[r0,c]
        m=np.arange(len(A))!=r0;A[m]-=np.outer(A[m,c],A[r0]);piv.append(c);r0+=1
    inc=abs(A[r0:,-1]).max() if r0<len(A) else 0
    free=[c for c in range(nM) if c not in piv]
    c0=np.zeros(nM);F=np.zeros((nM,len(free)))
    for i,c in enumerate(piv): c0[c]=-A[i,-1];F[c]=-A[i,free]
    for j,c in enumerate(free):F[c,j]=1
    return c0,F,[MOM[c] for c in free],inc
P=len(POOL)
IDX=np.array([[ID[can(a[::-1]+b)] if sector(a)==sector(b) else -1 for b in POOL] for a in POOL])
class Prob:
    def __init__(s,g,h,t2):
        s.c0,s.F,s.free,s.inc=system(g,h,t2)
        s.M0=np.where(IDX>=0,s.c0[IDX],0.);s.MF=np.where((IDX>=0)[...,None],s.F[IDX],0.).transpose(2,0,1)
        s.nz=len(s.free);s.obj=s.F[ID[can('AAAA')]];s.o0=s.c0[ID[can('AAAA')]];s.z0=None
    def phase1(s,it=200):
        # max lambda: M(z)-lam*D>=0
        D=np.eye(P);z=np.zeros(s.nz);lam=np.linalg.eigvalsh(s.M0)[0]-1.
        BF=np.concatenate([s.MF,-D[None]]);mu=1.
        x=np.r_[z,lam]
        for t in range(it):
            M=s.M0+np.tensordot(x,BF,1);W=np.linalg.inv(M)
            WF=np.einsum('ab,ibc->iac',W,BF)
            gr=-np.einsum('iaa->i',WF);H=np.einsum('iab,jba->ij',WF,WF)+1e-13*np.eye(len(x))
            gr[-1]-=1/mu; gr[:-1]+=1e-10*x[:-1]; H[:-1,:-1]+=1e-10*np.eye(s.nz)
            dx=-np.linalg.solve(H,gr);dec=np.sqrt(max(0,-gr@dx));st=1/(1+dec) if dec>.25 else 1.
            x=x+st*dx
            if dec<.25:
                if mu<1e-9: break
                mu*=.3
        return x[-1],x[:-1]
    def solve(s,S,sgn,tol=1e-3,R=30.,full=False):
        """min sgn*t4 on the subset S; returns the value (barrier, duality gap ~ tol*width)"""
        S=np.asarray(S);M0=s.M0[np.ix_(S,S)];MF=s.MF[:,S[:,None],S[None,:]]
        z=s.z0.copy();mu=1.;k=len(S)+2*s.nz;tl=[]
        for t in range(150):
            M=M0+np.tensordot(z,MF,1);W=np.linalg.inv(M);WF=W@MF
            d=z-s.z0;a,b=1/(R-d),1/(R+d)
            gr=sgn*s.obj/mu-np.trace(WF,axis1=1,axis2=2)+a-b
            V=WF.reshape(s.nz,-1);V2=WF.transpose(0,2,1).reshape(s.nz,-1)
            H=V@V2.T+np.diag(a*a+b*b)
            dx=-np.linalg.solve(H,gr);dec=np.sqrt(max(0,-gr@dx))
            z=z+(1/(1+dec) if dec>.3 else 1.)*dx
            if dec<.3:
                v=s.obj@(z-s.z0)
                if k*mu<tol*max(abs(v),1e-9): break
                mu*=.15
        return (s.obj@z+s.o0-sgn*k*mu,z) if full else s.obj@z+s.o0-sgn*k*mu
    def width(s,S,**k): return s.solve(S,-1.,**k)-s.solve(S,1.,**k)
def make(g,h,t2=None):
    if t2 is None:
        lo,hi=.05,1.2;f=lambda t:Prob(g,h,t).phase1()[0]
        gr=(5**.5-1)/2;a,b=lo,hi;c,d=b-gr*(b-a),a+gr*(b-a);fc,fd=f(c),f(d)
        for _ in range(26):
            if fc>fd: b,d,fd=d,c,fc;c=b-gr*(b-a);fc=f(c)
            else: a,c,fc=c,d,fd;d=a+gr*(b-a);fd=f(d)
        t2=(a+b)/2
    p=Prob(g,h,t2);lam,z=p.phase1();p.z0=z;p.lam=lam;p.t2=t2
    return p
def bylen(k): return list(range(P))[:0]+sorted(range(P),key=lambda i:(len(POOL[i]),POOL[i]))[:k]
if __name__=='__main__':
    t=time.time();p=make(1.,1.,0.4217841)
    print('pool',P,np.bincount(SEC),'moments',len(MOM),'free',p.nz,p.free,'inconsistency',p.inc,'lam',p.lam,time.time()-t,flush=True)
    for k in (8,11,16,20,26,P):
        S=bylen(k);t=time.time();lo=p.solve(S,1.);hi=p.solve(S,-1.);print(k,[POOL[i] for i in S][-1],lo,hi,'w %.2e'%(hi-lo),'%.1f ms'%((time.time()-t)*1e3),flush=True)
