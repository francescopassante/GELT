import sys,time,numpy as np,scipy.sparse as sp
from scipy.sparse.linalg import eigsh
from hyp import *
torch.set_num_threads(1)
s0=np.eye(2);sx=np.array([[0,1],[1,0]],complex);sy=np.array([[0,-1j],[1j,0]]);sz=np.diag([1,-1]).astype(complex)
g=[np.kron(sy,s) for s in (sx,sy,sz)]+[np.kron(sx,s0)]; g5=np.kron(sz,s0)
def quat2mat(q):   # a0 + i a.sigma
    q=q.double().numpy(); a,b,c,d=[q[...,i] for i in range(4)]
    return np.stack([np.stack([a+1j*d,1j*b+c],-1),np.stack([1j*b-c,a-1j*d],-1)],-2)
def hop(V):        # list of 4 (L,L,L,L,4) -> hopping part of gamma5 D_W
    L=V[0].shape[:-1]; N=int(np.prod(L)); idx=np.arange(N).reshape(L); H=0
    for m in range(4):
        M=quat2mat(V[m]).reshape(N,2,2); nb=np.roll(idx,-1,axis=m).ravel()
        T=sp.bsr_matrix((M,nb,np.arange(N+1)),shape=(2*N,2*N)).tocsr()       # x -> x+mu
        for P,TT in ((np.eye(4)-g[m],T),(np.eye(4)+g[m],T.conj().T.tocsr())):
            H=H-0.5*sp.kron(TT,g5@P,format='csr')
    return H
def low(H0,N,M0,k=6):
    H=(H0+(4-M0)*sp.kron(sp.identity(2*N),g5,format='csr')).astype(np.complex64)
    op=sp.linalg.LinearOperator(H.shape,matvec=lambda v:H@(H@v),dtype=np.complex64)
    w=eigsh(op,k=k,which='SA',ncv=48,tol=1e-3,return_eigenvectors=False)
    return np.sqrt(np.sort(np.abs(w)))
if __name__=='__main__':
    b=float(sys.argv[1]); sd=sys.argv[2]; mode=sys.argv[3]; ncf=int(sys.argv[4]); Ms=[float(x) for x in sys.argv[5].split(',')]
    te=[u[:ncf] for u in torch.load(f'U_{b}.pt')]
    if mode!='thin':
        m=Smear('static' if mode=='hyp' else mode)
        if mode!='hyp': m.load_state_dict(torch.load(f'm_{b}_{mode}_{sd}.pt'))
        with torch.no_grad(): te=m(te)
    t=time.time()
    for M0 in Ms:
        r=np.array([low(hop([u[c] for u in te]),te[0][0,...,0].numel(),M0) for c in range(ncf)])
        np.save(f'hw_{b}_{mode}_{sd}_{M0}.npy',r)
        print(b,mode,sd,'M0',M0,'lam_min per cfg',np.round(r[:,0],3),'mean',r[:,0].mean().round(3),'n(|lam|<0.1)/cfg',(r<.1).sum(1).mean().round(2),f'{time.time()-t:.0f}s',flush=True)
