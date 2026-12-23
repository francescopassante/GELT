import random,numpy as np,gen,torch
from gen import *
for t in (0.25,1.0,2.0):
    gen.T=t; gen.w.cache_clear(); gen.memo.clear(); rng=random.Random(1)
    for n in (12,16,20,24):
        X,Y,H,bad=label(sample(n,1200,rng),4)
        ab=np.prod([gen.w(k+1)**H[:,k] for k in range(5)],0); d=Y-ab; nz=np.abs(d)>1e-10
        print(f"t={t} n={n} N={len(Y)} skip {bad} frac non-product {nz.mean():.4f} R2(winding product) {1-(d**2).mean()/Y.var():.4f}; rms d on nonzero {np.sqrt((d[nz]**2).mean()) if nz.any() else 0:.4f}; sd W {Y.std():.4f}; max|w|={max([k+1 for k in range(5) if H[:,k].any()])}")
        if t==1.0 and n==12:
            for i in np.where(nz)[0][:4]: print("   ",X[i],"W",round(Y[i],4),"prod",round(ab[i],4),"H",H[i])
