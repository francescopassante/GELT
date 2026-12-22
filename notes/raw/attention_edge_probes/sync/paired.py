# paired on 256 fresh graphs: attention (two trainings) against the tuned robust classical solver, one start and twelve starts picked by the robust objective
import sys
from classical import *
import hard
torch.set_num_threads(1); p=float(sys.argv[1]); g=torch.Generator().manual_seed(98765); R=[]
nets=[]
for s in (0,1): n=hard.Net('attn'); n.load_state_dict(torch.load(f'hard_uniform_attn_{s}.pt')); nets.append(n)
lp=hard.Net('loops'); lp.load_state_dict(torch.load('hard_uniform_loops_0.pt')); sch=lambda a,b,k:[a*(b/a)**(j/(k-1)) for j in range(k)]
for b in range(8):
    U,A,Om,_=graphs(32,40,g,'uniform',16,p,.1); s2,_,_=cemp(U,A,(1,2,4)); I=[lap(U,A.float()),lap(U,A*torch.exp(-8*s2)+1e-6*A)]
    C=[irls(U,A,i,kd,sch(x,y,10),4) for i in I[::-1] for kd in('welsch','gm') for x,y in((1.4,.35),(2.,.35),(3.,.2))]; O=torch.stack([(A*torch.exp(-(2*torch.arccos((mul(U,c[:,None].expand_as(U))*c[:,:,None]).sum(-1).clamp(-1,1))/.35)**2/2)).sum((1,2)) for c in C]); E=torch.stack([err(c,Om)[0] for c in C])
    with torch.no_grad(): ph,K=hard.prep(U,A); a=[err(torch.cat([n(U[i:i+16],A[i:i+16],ph[i:i+16],K[i:i+16])[-1][:,:,0] for i in (0,16)]),Om)[0] for n in nets+[lp]]
    R.append(torch.stack([E[0],E[O.argmax(0),torch.arange(32)]]+a))
R=torch.cat(R,1); m=R.mean(1); d=lambda i,j:'%+.1f +- %.1f'%((R[i]-R[j]).mean(),(R[i]-R[j]).std()/16)
print(f'p {p}, 256 graphs: IRLS {m[0]:.1f} | 12 starts {m[1]:.1f} | attention {m[2]:.1f}, {m[3]:.1f} | loop-gated {m[4]:.1f} || attention - IRLS {d(2,0)}, {d(3,0)} | attention - 12 starts {d(2,1)}, {d(3,1)} | attention - loop-gated {d(2,4)}',flush=True)
