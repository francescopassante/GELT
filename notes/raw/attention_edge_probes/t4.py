# train the smearing directly on the low spectrum of H_W (Hellmann-Feynman); same support, same M0 for every arm
import sys,time
from hyp import *
from hw import *
torch.set_num_threads(1)
mode,b=sys.argv[1],float(sys.argv[2]); M0=1.6; w0=0.15; T0=time.time()
U=ens(b,L=(6,6,6,6),B=10,n=40,seed=11)
sig=np.stack([s0,1j*sx,1j*sy,1j*sz])
def lowvec(H0,N,k):
    H=(H0+(4-M0)*sp.kron(sp.identity(2*N),g5,format='csr')).astype(np.complex64)
    op=sp.linalg.LinearOperator(H.shape,matvec=lambda v:H@(H@v),dtype=np.complex64)
    w,v=eigsh(op,k=k,which='SA',ncv=32,tol=1e-2); q,_=np.linalg.qr(v); h=q.conj().T@(H@q); e,r=np.linalg.eigh(h); return e,q@r
def grad_coef(V,k=4):                                   # d(sum phi(lam_i))/dV as 4 arrays
    L=V[0].shape[:-1];N=int(np.prod(L)); e,v=lowvec(hop(V),N,k); idx=np.arange(N).reshape(L); G=[]
    dphi=-np.sign(e)*np.exp(-np.abs(e)/w0)/w0; phi=np.exp(-np.abs(e)/w0).sum()
    psi=v.reshape(N,2,4,k)
    for m in range(4):
        nb=np.roll(idx,-1,axis=m).ravel(); A=g5@(np.eye(4)-g[m])
        c=np.einsum('xasi,qab,st,xbti,i->xq',psi.conj(),sig,A,psi[nb],dphi,optimize=True)
        G.append(torch.tensor((-0.5*2*c.real).reshape(L+(4,)),dtype=torch.float32))
    return phi,G,np.abs(e).min()
m=Smear(mode); op=torch.optim.Adam(m.parameters(),lr=.1); n=0; tr=[]
while time.time()-T0<float(sys.argv[3]):
    c=n%10; V=m([u[c:c+1] for u in U]); phi,G,lm=grad_coef([v[0].detach() for v in V])
    l=sum((v[0]*q).sum() for v,q in zip(V,G)); op.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.); op.step(); tr.append(phi); n+=1
torch.save(m.state_dict(),f'm_{b}_{mode}_HW.pt')
print(mode,b,'steps',n,'phi first10 %.3f last10 %.3f'%(np.mean(tr[:10]),np.mean(tr[-10:])),[round(x,2) for x in torch.sigmoid(m.a).tolist()],[[round(y,1) for y in x] for x in m.g.tolist()])
