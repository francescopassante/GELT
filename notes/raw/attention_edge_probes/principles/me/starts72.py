# Post hoc: does more classical search (all 72 start/kernel/schedule variants instead of the tuned 12, plus restarts from perturbed solutions) close the gap?
import sys, time, torch
sys.path.insert(0,'/Users/francescopassante/Desktop/Tesi/GELT/scripts'); sys.path.insert(0,'/Users/francescopassante/Desktop/Tesi/GELT')
from sync_common import *; from gelt.sync import starts, rotation, metropolis
torch.set_num_threads(2); p=float(sys.argv[1]); N=int(sys.argv[2]); t0=time.time()
with torch.no_grad():
    geo,U,Om,_,dig=held_out('graph40','test',p,2000,'cpu'); s=slice(0,N); geo,U,Om=geo[s],U[s],Om[s]; print('test digest',dig,f'{time.time()-t0:.0f}s',flush=True)
    G=starts(U,geo); cf=[(i,k,a,b) for i in range(G.shape[2]) for k,a,b in GRID]
    R=torch.stack([run_irls(U,geo,G,c) for c in cf]); E=torch.stack([angles(r,Om) for r in R]); A=torch.stack([agreement(U,geo,r) for r in R]); print(f'{time.time()-t0:.0f}s',flush=True)
    h=N//2; I=torch.arange(N); s12=torch.zeros(N)
    for tr,te in ((slice(0,h),slice(h,N)),(slice(h,N),slice(0,h))):   # the 12 best variants chosen on the other half
        top=E[:,tr].mean(1).argsort()[:12]; b=A[top][:,te].argmax(0); s12[te]=E[top][:,te][b,torch.arange(b.numel())]
    b=A.argmax(0); s72=E[b,I]; phi=R[b,I]; best=A[b,I]; g=torch.Generator().manual_seed(5)
    f=lambda x,y:f'{(x-y).mean():+.1f}±{(x-y).std()/N**.5:.1f}'
    print(f'p {p} N {N}: starts12 {s12.mean():.1f}±{s12.std()/N**.5:.1f} | all 72 {s72.mean():.1f} ({f(s72,s12)}) | best of 72 by truth {E.min(0).values.mean():.1f}  [{time.time()-t0:.0f}s]',flush=True)
    from gelt.sync import haar_q
    cur,obj=phi.clone(),best.clone()
    for it in range(1,41):   # iterated local search: re-randomise 30% of the sites, refine, keep if the robust objective rises (needs neither truth nor noise law)
        m=(torch.rand(N,cur.shape[1],1,generator=g)<.3); new=torch.where(m,haar_q((N,cur.shape[1]),g),cur)
        r=irls(U,new,geo,'welsch',schedule(1.4,.35)); a=agreement(U,geo,r); up=a>obj; cur[up]=r[up]; obj=torch.maximum(obj,a)
        if it in (10,40): e=angles(cur,Om); print(f'   + {it} perturbed restarts {e.mean():.1f} ({f(e,s12)} against starts12)  [{time.time()-t0:.0f}s]',flush=True)
