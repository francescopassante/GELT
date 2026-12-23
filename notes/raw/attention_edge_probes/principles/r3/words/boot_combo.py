"""Strong classical arm: instead of k words, k linear combinations = top dual eigenvectors (near-null vectors of M at the optimum)
of the full-pool solution at OTHER couplings (the training ones). Same matrix size k."""
import numpy as np, time
from boot import *
TR=[(1.,1.),(.3,1.),(1.,.3),(3.,1.),(1.,3.)];TE=[(.5,.5),(2.,2.),(.2,2.),(2.,.1),(5.,.5)]
class PC(Prob): pass
def sub(p,V):
    q=object.__new__(Prob);q.__dict__.update(p.__dict__)
    q.M0=V.T@p.M0@V;q.MF=np.einsum('ka,ikl,lb->iab',V,p.MF,V,optimize=True);return q
def dualmat(p):
    Z=0
    for sg in (1.,-1.):
        _,z=p.solve(range(P),sg,full=True);W=np.linalg.inv(p.M0+np.tensordot(z,p.MF,1));Z=Z+W/np.trace(W)
    return Z
def basis(Z,k):
    e,U=np.linalg.eigh(Z);return U[:,::-1][:,:k]
t=time.time();PR={c:make(*c) for c in TR+TE};D={c:dualmat(p) for c,p in PR.items()}
print('setup %.0fs'%(time.time()-t))
lw=lambda p,V:np.log10(sub(p,V).width(range(V.shape[1])))
for k in (6,10,14):
    R=[]
    for c in TE:
        p=PR[c];near=min(TR,key=lambda q:np.hypot(np.log(q[0]/c[0]),np.log(q[1]/c[1])))
        r=[lw(p,basis(D[c],k)),lw(p,basis(D[near],k)),lw(p,basis(sum(D[q] for q in TR),k)),np.log10(p.width(range(P)))]
        R.append(r);print(k,c,'near',near,'own dual %.2f  nearest-coupling dual %.2f  pooled training duals %.2f | full %.2f'%tuple(r))
    print('  mean',np.round(np.mean(R,0),2),flush=True)
