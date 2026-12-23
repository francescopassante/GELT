import numpy as np,scipy.sparse as sp
from scipy.sparse.linalg import eigsh
from arms import *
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
