import numpy as np, time
from braid_gate import lib,ann
lib.seed(7);T0=time.time()
for n,L0 in ((4,400),(6,400),(4,1000)):
    rng=np.random.default_rng(5);I=[[int(rng.integers(1,n)*rng.choice([-1,1])) for _ in range(L0)] for _ in range(3)]
    R={}
    for nm in (10**5,10**6,10**7,10**8):
        t=time.time();R[nm]=(np.array([len(ann(s,n,nm,.1,.0005)[0]) for s in I]),(time.time()-t)/3)
    rs=np.array([min(len(ann(s,n,10**6,.1,.0005)[0]) for _ in range(10)) for s in I])
    b=np.minimum(rs,np.min([v[0] for v in R.values()],0))
    print(n,L0,'best',b,' | '.join('%.0e: +%.2f%% %.3fs'%(k,100*(v[0]/b-1).mean(),v[1]) for k,v in R.items()),'| best of 10x1e6 +%.2f%%'%(100*(rs/b-1).mean()),'t %.0f'%(time.time()-T0),flush=True)
