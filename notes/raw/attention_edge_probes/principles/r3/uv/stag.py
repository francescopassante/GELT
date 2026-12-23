# staggered SU(2) spectrum: D^+D on even sites, Kramers doublets -> continuum quartets show up as pairs of distinct doublets
import sys,time,numpy as np,scipy.sparse as sp
from scipy.sparse.linalg import eigsh,LinearOperator
from arms import *
torch.set_num_threads(2)
def q2m(q):
    q=q.double().numpy(); a,b,c,d=[q[...,i] for i in range(4)]
    return np.stack([np.stack([a+1j*d,1j*b+c],-1),np.stack([1j*b-c,a-1j*d],-1)],-2)
def spec(V,k=40):
    L=V[0].shape[:-1];N=int(np.prod(L));idx=np.arange(N).reshape(L);x=np.indices(L); D=0
    for m in range(4):
        eta=(-1.)**(x[:m].sum(0) if m else np.zeros(L)); 
        if m==0: eta=eta*np.where(x[0]==L[0]-1,-1.,1.)          # antiperiodic time
        M=q2m(V[m]).reshape(N,2,2)*eta.reshape(N,1,1); nb=np.roll(idx,-1,axis=m).ravel()
        T=sp.bsr_matrix((M,nb,np.arange(N+1)),shape=(2*N,2*N)).tocsr(); D=D+.5*(T-T.conj().T)
    ev=np.repeat((x.sum(0)%2==0).ravel(),2); B=D.tocsr()[ev][:,~ev]; Bh=B.conj().T.tocsr(); n=B.shape[0]
    w=eigsh(LinearOperator((n,n),matvec=lambda v:B@(Bh@v),dtype=complex),k=k,which='SA',ncv=100,tol=1e-6,return_eigenvectors=False)
    w=np.sqrt(np.sort(np.abs(w))); u=[w[0]]
    for z in w[1:]:
        if z-u[-1]>1e-5*max(z,.02): u.append(z)       # one per Kramers doublet
    return np.array(u)
if __name__=='__main__':
    b=float(sys.argv[1]); names=sys.argv[2].split(','); U=torch.load(f'U_te_{b}.pt'); t=time.time()
    for nm in names:
        with torch.no_grad(): V=load(b,nm)(U)
        r=[spec([v[c] for v in V]) for c in range(int(sys.argv[3]))]; n=min(len(x) for x in r); r=np.array([x[:n] for x in r]); np.save(f'stag_{b}_{nm}.npy',r)
        # pairing offset nu chosen per cfg as the best one (0..3) over the first 6 pairs: same freedom for every arm
        def ts(x,nu): y=x[nu:nu+12]; return np.mean(y[1::2]-y[::2])/np.mean(np.diff((y[1::2]+y[::2])/2))
        s=np.array([min(ts(x,nu) for nu in range(4)) for x in r]); 
        print(b,f'{nm:8s} n {n} lam1 {r[:,0].mean():.4f} lam12 {r[:,11].mean():.4f} splitting/spacing {np.mean(s):.3f} +- {s.std()/len(s)**.5:.3f}  {time.time()-t:.0f}s',flush=True)
