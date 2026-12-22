import sys,time
from hyp import *
torch.set_num_threads(2)
b=float(sys.argv[1]); seed=int(sys.argv[2])
U=ens(b,L=(6,6,6,6),B=20,n=60,seed=100+seed)
te=torch.load(f'U_{b}.pt')     # 8 independent 8^4 configurations, never trained on
def ev(m):
    P=plaq(m(te)).flatten(1); mn=P.min(1)[0]
    return mn, dict(minP=round(mn.mean().item(),3),err=round((mn.std()/8**.5).item(),3),mean1mP=round((1-P).mean().item(),4),n_lt_half=round((P<.5).float().sum(1).mean().item(),1),n_lt_0=round((P<0).float().sum(1).mean().item(),2))
base,s=ev(Smear('static')); print(b,seed,'HYP   ',s,flush=True)
for mode in ('static','gate1','gate2','attn'):
    torch.manual_seed(seed); t=time.time(); m=Smear(mode); N=70
    op=torch.optim.Adam(m.parameters(),lr=0.1); sc=torch.optim.lr_scheduler.CosineAnnealingLR(op,N)
    for i in range(N):
        j=torch.randint(20,(3,)); l=loss(m([u[j] for u in U]),'min'); op.zero_grad(); l.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.); op.step(); sc.step()
    with torch.no_grad(): mn,s=ev(m)
    d=mn-base
    print(b,seed,f'{mode:6s}',s,f'paired-HYP {d.mean():+.3f}+-{d.std()/8**.5:.3f}',f'{time.time()-t:.0f}s',flush=True)
    torch.save(m.state_dict(),f'm_{b}_{mode}_{seed}.pt')
