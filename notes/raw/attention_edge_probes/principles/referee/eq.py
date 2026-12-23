# What KL(p(cos)||uniform) misses: split by geometry (in-plane / transverse separation), and the COLLECTIVE linear information of the far slab.
import torch,sys,time,math
sys.path.insert(0,'/Users/francescopassante/Desktop/Tesi/GELT')
from gelt.lattice import SU,plaquette_tensor,random_links
from gelt.sampler import heatbath_overrelaxation_sweep as hb
from gelt.glueball import ape_smear
torch.set_num_threads(2); torch.manual_seed(1); g=SU(2); L=8; t0=time.time()
pauli=torch.tensor([[[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]],dtype=torch.complex64)
adj=lambda P:torch.einsum('aij,...ji->...a',pauli,P).imag/2
dag=lambda A:A.conj().transpose(-1,-2)
def kl(c,nb=20):
    h=torch.histc(c.clamp(-1,1),nb,-1,1);p=h/h.sum();return (p[p>0]*(p[p>0]*nb).log2()).sum().item()-(nb-1)/(2*h.sum().item()*math.log(2))
sh=lambda A,mu,s:torch.roll(A,-s,dims=mu)
for beta in (0.0001,2.4):
    U=random_links(L,4,g,torch.float32)
    for i in range(60): U=hb(U,g,beta,n_or=3)[0]
    cf=[]
    for c in range(6):
        for i in range(8): U=hb(U,g,beta,n_or=3)[0]
        cf.append(U.clone())
    for name,ns in (('thin',0),('ape2',2)):
        cos={}; Xs={}; 
        for ic,U in enumerate(cf):
            V=ape_smear(U[None],g,0.5,ns)[0] if ns else U
            P=plaquette_tensor(V[None],g)[0]; W=P[3]; y=adj(W)      # plane (1,2)
            for lab,mu in (('in-plane',1),('transverse',3)):
                T=torch.eye(2,dtype=torch.complex64).expand(L,L,L,L,2,2).clone()
                for r in range(1,4):
                    T=T@sh(V[mu],mu,r-1)
                    feats=[]
                    for nu in [None]+[(n,s) for n in range(4) if n!=mu for s in (1,-1)]:   # far site and its 6 transverse neighbours
                        if nu is None: T2=T; Q=[sh(p,mu,r) for p in P]
                        else:
                            n,s=nu; link=sh(V[n],mu,r) if s>0 else dag(sh(sh(V[n],n,-1),mu,r)); T2=T@link; Q=[sh(sh(p,mu,r),n,s) for p in P]
                        feats+=[adj(T2@q@dag(T2)) for q in Q]
                    m=feats[3]; k=(lab,r); cos.setdefault(k,[]).append((torch.nn.functional.normalize(y,dim=-1)*torch.nn.functional.normalize(m,dim=-1)).sum(-1).flatten())
                    X=torch.stack(feats,-1).reshape(-1,42).double(); Y=y.reshape(-1).double()
                    h='tr' if ic<3 else 'te'; a=Xs.setdefault((k,h),[0,0,0]); a[0]+=X.T@X; a[1]+=X.T@Y; a[2]+=(Y@Y)
        for k in cos:
            c=torch.cat(cos[k]); A,b,_=Xs[(k,'tr')]; w=torch.linalg.solve(A,b); A2,b2,yy=Xs[(k,'te')]; r2=((2*w@b2-w@A2@w)/yy).item()
            print(f'beta {beta:.1f} {name} {k[0]:10s} r{k[1]} <cos> {c.mean():+.4f} MI {kl(c):.4f} bit | held-out R2 of the adjoint vector from 42 far plaquettes {r2:+.4f} (~{-1.5*math.log2(max(1-r2,1e-9)):.4f} bit)',flush=True)
print('t',time.time()-t0)
