import sys,time
from classical import *
import mc2
from tri import tri_solver
torch.set_num_threads(1); n,p,B=int(sys.argv[1]),float(sys.argv[2]),32; mc2.n=n
U,A,Om,o=graphs(B,n,torch.Generator().manual_seed(1),'uniform',16,p,.1); c=mc2.start(U,A); f=lambda e:'%.1f/%.1f'%tuple(x.mean().item() for x in e)
r=[f'IRLS {f(err(c,Om))}',f'loops {f(err(tri_solver(U,A,.3,5,.25),Om))}',f'spectral {f(err(lap(U,A.float(),200),Om))}']
for sw in (100,300): t=time.time(); e=err(mc2.chain(U,A,Om,c,p,.1,sw),Om); r.append(f'MCMC{sw} {f(e)} ({(time.time()-t)/B*1000:.0f} ms/graph)')
r.append(f'MCMC from truth {f(err(mc2.chain(U,A,Om,Om,p,.1,100,anneal=False),Om))}'); print(f'n {n} p {p}:',' | '.join(r),flush=True)
