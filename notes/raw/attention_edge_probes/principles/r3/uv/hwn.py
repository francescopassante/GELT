# number of modes of H_W in windows, 6^4, paired
import sys,time; from hwlib import *
torch.set_num_threads(1); b=float(sys.argv[1]); B=int(sys.argv[2]); names=sys.argv[3].split(','); seed=int(sys.argv[4]); lim=float(sys.argv[5]); M0=1.6
U=ens(b,L=(6,)*4,B=B,n=40,seed=seed); N=6**4; t=time.time(); R={k:[] for k in names}; F={k:load(b,k) for k in names}
with torch.no_grad(): V={k:F[k](U) for k in names}
for c in range(B):
    if time.time()-t>lim: break
    for k in names:
        H=(hop([v[c] for v in V[k]])+(4-M0)*sp.kron(sp.identity(2*N),g5,format='csr')).astype(np.complex64).tocsr()
        op=sp.linalg.LinearOperator(H.shape,matvec=lambda v:H@(H@v),dtype=np.complex64)
        w=eigsh(op,k=12,which='SA',ncv=36,tol=2e-3,return_eigenvectors=False); R[k].append(np.sqrt(np.sort(np.abs(w))))
np.savez(f'hwn_{b}_{seed}.npz',**{k:np.array(v) for k,v in R.items()}); n=len(R[names[-1]]); print('cfg',n,f'{time.time()-t:.0f}s')
h=np.array(R['hyp_0'])[:n]
for k in names:
    r=np.array(R[k])[:n]; o=[]
    for w in (.1,.2,.3):
        a=(r<w).sum(1); d=a-(h<w).sum(1); o.append(f'n<{w}: {a.mean():.2f} (d {d.mean():+.2f}+-{d.std()/n**.5:.2f})')
    d=np.log(r[:,0]/h[:,0]); print(b,f'{k:8s}',' '.join(o),f'dlog lam1 {d.mean():+.2f}+-{d.std()/n**.5:.2f}  lam12 {r[:,11].mean():.3f}')
