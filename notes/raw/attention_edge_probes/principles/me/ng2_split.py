# Relational information in GELT's score vs distance, SU(2) 4D at equilibrium.
# n_x = traceless plaquette direction (adjoint unit vector). For an SO(3)-invariant joint law,
# I(n_x ; Ad(T) n_y) = KL( p(cos) || uniform[-1,1] ), in bits.
import torch, time, math, sys
from gelt.lattice import SU, plaquette_tensor, random_links
from gelt.sampler import heatbath_overrelaxation_sweep
from gelt.glueball import ape_smear
torch.set_num_threads(2); torch.manual_seed(0)
g=SU(2); L=8; beta=float(sys.argv[1]) if len(sys.argv)>1 else 2.4; ncfg=int(sys.argv[2]) if len(sys.argv)>2 else 4
t0=time.time()
U=random_links(L,4,g,torch.float32)
for i in range(60): U=heatbath_overrelaxation_sweep(U,g,beta,n_or=3)[0]
print('therm',time.time()-t0)
cf=[]
for c in range(ncfg):
    for i in range(8): U=heatbath_overrelaxation_sweep(U,g,beta,n_or=3)[0]
    cf.append(U.clone())
print('gen',time.time()-t0)
pauli=torch.tensor([[[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]],dtype=torch.complex64)
def adj(P): # -> (...,3) unit vector and norm
    v=torch.einsum('aij,...ji->...a',pauli,P).imag/2
    n=v.norm(dim=-1,keepdim=True); return v/n.clamp_min(1e-9), n[...,0]
def kl_uniform(c,nb=20):
    h=torch.histc(c.clamp(-1,1),nb,-1,1); p=h/h.sum(); N=h.sum().item()
    kl=(p[p>0]*(p[p>0]*nb).log2()).sum().item(); return kl-(nb-1)/(2*N*math.log(2)), N
for name,ns in (('thin',0),('ape2',2),('ape6',6)):
    acc={(g_,r):[] for g_ in ('in-plane','transverse') for r in range(1,5)}
    for U in cf:
        V=ape_smear(U[None],g,0.5,ns)[0] if ns else U
        P=plaquette_tensor(V[None],g)[0]            # (6,L,L,L,L,2,2)
        n,_=adj(P[3])                      # plane (1,2), spatial
        for mu in (1,2,3):
            T=torch.eye(2,dtype=torch.complex64).expand(L,L,L,L,2,2).clone()
            W=P[3]
            for r in range(1,5):
                Ush=torch.roll(V[mu],-(r-1),dims=mu); T=T@Ush
                Wr=torch.roll(W,-r,dims=mu); m,_=adj(T@Wr@T.conj().transpose(-1,-2))
                acc[('transverse' if mu==3 else 'in-plane'),r].append((n*m).sum(-1).flatten())
    for g_ in ('in-plane','transverse'):
        out=[]
        for r in range(1,5):
            c=torch.cat(acc[g_,r]); k,N=kl_uniform(c); out.append(f'r{r}: <cos>={c.mean():+.4f} MI={k:.4f}')
        print(beta,name,g_,' | '.join(out))
print('tot',time.time()-t0)
