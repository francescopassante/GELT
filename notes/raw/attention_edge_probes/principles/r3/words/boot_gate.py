import numpy as np, time, pickle, sys
from boot import *
rng=np.random.default_rng(0)
TR=[(1.,1.),(.3,1.),(1.,.3),(3.,1.),(1.,3.)];TE=[(.5,.5),(2.,2.),(.2,2.),(2.,.1),(5.,.5)]
T0=time.time();PR={c:make(*c) for c in TR+TE}
for c,p in PR.items(): print(c,'t2 %.5f lam %.1e full width %.2e'%(p.t2,p.lam,p.width(range(P))),flush=True)
print('setup',time.time()-T0)
NE=[0]
def L(p,S):
    NE[0]+=1
    try:
        w=p.width(list(S)); return np.log10(max(w,1e-9)) if np.isfinite(w) else 9.
    except np.linalg.LinAlgError: return 9.
def dual(p,k,norm=True):
    S=[0]
    while len(S)<k:
        sc=np.full(P,0.)
        for sg in (1.,-1.):
            _,z=p.solve(S,sg,full=True);NE[0]+=.5
            M=p.M0+np.tensordot(z,p.MF,1);Mz=p.M0+np.tensordot(p.z0,p.MF,1)
            s=np.diag(M)-np.einsum('ij,ij->j',M[S],np.linalg.solve(M[np.ix_(S,S)],M[S]))
            if norm: s=s/np.diag(Mz)
            sc=np.minimum(sc,s) if len(S)>1 or sg<0 else s
        sc[S]=np.inf;S.append(int(np.argmin(sc)))
    return S
def look(f,k,S=(0,)):
    S=list(S)
    while len(S)<k:
        r=[(f(S+[j]),j) for j in range(P) if j not in S];S.append(min(r)[1])
    return S
def back(f,k):
    S=list(range(P))
    while len(S)>k:
        r=[(f([i for i in S if i!=j]),j) for j in S if j];S.remove(min(r)[1])
    return S
def anneal(f,S,n,T=(.15,.005)):
    S=list(S);e=f(S);b,eb=list(S),e
    for t in range(n):
        out=[j for j in range(P) if j not in S];U=list(S);U[rng.integers(1,len(S))]=out[rng.integers(len(out))]
        eu=f(U)
        if eu<e or rng.random()<np.exp((e-eu)/(T[0]*(T[1]/T[0])**(t/n))): S,e=U,eu
        if e<eb: b,eb=list(S),e
    return b
def tm(fn):
    NE[0]=0;t=time.time();S=fn();return S,time.time()-t,NE[0]
if __name__=='__main__':
    out={}
    p=PR[(1.,1.)];f=lambda S:L(p,S)
    for k in (8,12,16,20):
        rnd=[f([0]+list(1+rng.permutation(P-1)[:k-1])) for _ in range(60)]
        line='k %d  random med %.2f best60 %.2f | '%(k,np.median(rnd),min(rnd))
        S0=bylen(k);line+='length %.2f | '%f(S0)
        for nm,fn in (('dual',lambda:dual(p,k)),('dual_un',lambda:dual(p,k,False)),('look',lambda:look(f,k)),('back',lambda:back(f,k))):
            S,t,n=tm(fn);out[k,nm]=S;line+='%s %.2f [%.2fs]  '%(nm,f(S),t)
        S,t,n=tm(lambda:min([anneal(f,out[k,'look'],600),anneal(f,out[k,'back'],600)],key=f));out[k,'ann']=S
        print(line+'| anneal %.2f [%.1fs]'%(f(S),t),' '.join(POOL[i] or '1' for i in sorted(S)),flush=True)
    pickle.dump(out,open('gate1.pkl','wb'));print('total',time.time()-T0)
