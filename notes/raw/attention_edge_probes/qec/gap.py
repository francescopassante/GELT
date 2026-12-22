# Is the gap real? Equilibrium check: truth-started chains of growing length, and the number of bad links found by annealing against the true one.
import sys,time
from zd import *
from zmc import mc
from expert import hide
torch.set_num_threads(1); L,d,p=int(sys.argv[1]),int(sys.argv[2]),float(sys.argv[3]); g=torch.Generator().manual_seed(3); N=200; e,f=zsample(N,L,d,p,torch.Generator().manual_seed(9)); lg=lambda P:torch.logit(P.clamp(1e-3,1-1e-3)); nb=lambda x:(x!=0).sum((1,2,3)).float(); out=[]
for sw in (300,2000,6000): P,_=mc(e,f,d,p,sw,g,T0=1.); out.append(f'{sw}: {decode_all(lg(P),e,d):.3f}')
print(f'Z{d} L{L} p{p} started at the truth, sweeps ->',' '.join(out),flush=True); a=hide(e,L,d,g); t=time.time()
for sw in (1000,6000):
    P,x=mc(a,f,d,p,sw,g,T0=3.); dE=nb(x)-nb(e); print(f'   annealed {sw} sweeps ({(time.time()-t)/N*1000:.0f} ms/conf): DECODED {decode_all(lg(P),e,d):.3f} | bad links minus true: mean {dE.mean():+.1f}, worse by >2 in {(dE>2).float().mean():.2f}, better by >2 in {(dE<-2).float().mean():.2f}',flush=True); t=time.time()
