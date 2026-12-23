from boot_gate import *
import boot_gate as G
def dualw(p,k,S0):
    """dual-guided greedy from a warm start, up to 4 words per solve"""
    S=list(S0)
    while len(S)<k:
        sc=np.full(P,np.inf);Mz=p.M0+np.tensordot(p.z0,p.MF,1)
        for sg in (1.,-1.):
            _,z=p.solve(S,sg,full=True);NE[0]+=.5
            M=p.M0+np.tensordot(z,p.MF,1)
            sc=np.minimum(sc,(np.diag(M)-np.einsum('ij,ij->j',M[S],np.linalg.solve(M[np.ix_(S,S)],M[S])))/np.diag(Mz))
        sc[S]=np.inf;S.append(int(np.argmin(sc)))
    return S
oe=sorted(np.where(SEC==2)[0],key=lambda i:(len(POOL[i]),POOL[i]))
def swap(f,S,n):   # exhaustive-ish local descent from S, n evaluations
    return anneal(f,S,n,(.03,.003))
t0=time.time()
for k in (10,14):
    ftr=lambda S:np.mean([L(PR[c],S) for c in TR])
    st=anneal(ftr,anneal(ftr,[0]+list(oe[:k-1]),250),100,(.03,.003))
    print('k',k,'static table (mean log-width over 5 training couplings)',' '.join(POOL[i] or '1' for i in sorted(st)),'%.0fs'%(time.time()-t0),flush=True)
    acc=[]
    for c in TE:
        p=PR[c];f=lambda S:L(p,S)
        warm=[0]+list(oe[:5])
        d=min((dualw(p,k,w) for w in (warm,bylen(6),bylen(8))),key=f)
        t=time.time();b=min((anneal(f,s,250) for s in (st,back(f,k),d)),key=f)
        r=[f(bylen(k)),f([0]+list(oe[:k-1])),f(d),f(st),f(b),f(range(P))];acc.append(r)
        print('  ',c,'length %.2f  odd-sector-by-length %.2f  dual(best of 3 warm) %.2f  static table %.2f  per-instance anneal %.2f | full pool %.2f'%tuple(r),'%.0fs'%(time.time()-t0),flush=True)
    print('   mean',np.round(np.mean(acc,0),2))
