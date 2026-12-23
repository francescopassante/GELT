import sys,time,torch
from core import *
torch.set_num_threads(2)
for b,L,B,n,seed,name in [(2.3,8,12,70,1,'te'),(2.4,8,12,70,2,'te'),(2.3,6,16,60,3,'tr'),(2.4,6,16,60,4,'tr')]:
    t=time.time(); U=ens(b,L=(L,)*4,B=B,n=n,seed=seed); torch.save(U,f'U_{name}_{b}.pt'); print(b,name,plaq(U).mean().item(),f'{time.time()-t:.0f}s',flush=True)
