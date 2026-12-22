import sys,time,numpy as np,torch,core; core.D=2
from core import *
torch.set_num_threads(3); b=float(sys.argv[1]); L=8; N=1500; t=time.time()
gen=torch.Generator().manual_seed(1); U=[torch.zeros((N//3,L,L,4)) for _ in range(2)]
for u in U: u[...,0]=1
out=[]
for i in range(60): U=sweep(U,b,gen)
for k in range(3):
    for i in range(20): U=sweep(U,b,gen)
    out.append(torch.stack(U,1).clone())
Uq=torch.cat(out)                                   # (N,2,L,L,4)
s=torch.tensor([[[1,0],[0,1]],[[0,1j],[1j,0]],[[0,1],[-1,0]],[[1j,0],[0,-1j]]],dtype=torch.complex64)
M=torch.einsum('...q,qab->...ab',Uq.to(torch.complex64),s)      # links as matrices
sx=torch.tensor([[0,1],[1,0]],dtype=torch.complex64); sy=torch.tensor([[0,-1j],[1j,0]],dtype=torch.complex64); I=torch.eye(2,dtype=torch.complex64); g5=torch.diag(torch.tensor([1.,-1])).to(torch.complex64)
idx=torch.arange(L*L).reshape(L,L)
def dirac(M,m0):
    B=len(M); D=torch.zeros(B,L*L,2,2,L*L,2,2,dtype=torch.complex64); x=torch.arange(L*L)
    for mu,G in ((0,sx),(1,sy)):
        nb=torch.roll(idx,-1,mu).ravel(); sg=torch.ones(L,L); 
        if mu==0: sg[-1]=-1                         # antiperiodic in time
        V=M[:,mu].reshape(B,L*L,2,2)*sg.ravel()[None,:,None,None]
        D[:,x,:,:,nb]=D[:,x,:,:,nb]-0.5*torch.einsum('st,bxac->xbsatc',I-G,V)
        D[:,nb,:,:,x]=D[:,nb,:,:,x]-0.5*torch.einsum('st,bxca->xbsatc',I+G,V.conj())
    D=D.reshape(B,L*L*4,L*L*4); return D+(2+m0)*torch.eye(L*L*4)
G5=torch.kron(torch.eye(L*L).to(torch.complex64),torch.kron(g5,I))
def loops(Uq):
    f=[]; Us=[Uq[:,0],Uq[:,1]]
    def line(m,n):
        T=Us[m]
        for k in range(1,n): T=mul(T,sh(Us[m],m,k))
        return T
    for a in range(1,5):
        for c in range(1,5):
            A,B=line(0,a),line(1,c); f.append(mul(mul(A,sh(B,0,a)),dag(mul(B,sh(A,1,c))))[...,0].mean((1,2)))
    for m in (0,1): p=line(m,L)[...,0]; f+= [p.mean((1,2)),(p*p).mean((1,2))]
    return torch.stack(f,1)
F=loops(Uq); print('plaq',F[:,0].mean().item(),'t',time.time()-t)
Fq=torch.cat([F,F[:,:4]**2],1)
for m0 in [float(x) for x in sys.argv[2].split(',')]:
    ys=[]; mn=[]
    for i in range(0,N,100):
        H=G5@dirac(M[i:i+100],m0); e,v=torch.linalg.eigh(H); w=torch.log(e**2); d=(v.abs()**2*w[:,None,:]).sum(-1).reshape(-1,L,L,4).sum(-1); ys.append(d); mn.append(e.abs().min(1)[0])
    y=torch.cat(ys); mn=torch.cat(mn); S=y.sum((1,2)); a,b2=slice(0,1100),slice(1100,N)
    X=torch.cat([torch.ones(N,1),(Fq-Fq[a].mean(0))/Fq[a].std(0)],1).double(); c=torch.linalg.lstsq(X[a],S[a].double()[:,None]).solution; r=S[b2]-(X[b2]@c)[:,0]; p=torch.linalg.lstsq(X[a][:,:2],S[a].double()[:,None]).solution; r1=S[b2]-(X[b2][:,:2]@p)[:,0]
    ess=lambda r:(torch.softmax(r,0)**2).sum().reciprocal().item()/len(r)
    print(f'beta {b} m0 {m0}: |lam|min median {mn.median():.3f}  sd logdet {S.std():.3f}  residual sd plaq {r1.std():.3f}  20 loops {r.std():.3f}  ESS loops {ess(r):.2f}',round(time.time()-t,1),flush=True)
    torch.save(dict(M=M,y=y,F=Fq,m0=m0),f'det_{b}_{m0}.pt')
