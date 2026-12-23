# Capacity of a ONE-layer static bank: V=84 offsets, Nc occupied, labels on S^2, partner = -q. K static vector channels (random signs).
import numpy as np
rng=np.random.default_rng(0); V=84; B=1500
unit=lambda x:x/np.linalg.norm(x,axis=-1,keepdims=True)
print('top-1 on the partner offset; readouts: MF = matched filter, LS = invert on the occupied sites, HASH = one-hot buckets')
for Nc in (5,11,22):
    for K in (2,4,Nc//2+1,Nc-1,Nc,Nc+2,2*Nc,3*Nc,84):
        r=[0,0,0]
        w=rng.choice([-1.,1.],size=(V,K)); h=np.zeros((V,K)); h[np.arange(V),rng.permutation(V)%K]=1
        for _ in range(B):
            S=rng.choice(V,Nc,replace=False); q=unit(rng.normal(size=3)); X=unit(rng.normal(size=(Nc,3))); X[0]=-q
            X=X+0.02*rng.normal(size=X.shape)
            Z=w[S].T@X; r[0]+=(w[S]@Z@q).argmin()==0; r[1]+=(np.linalg.pinv(w[S].T)@Z@q).argmin()==0
            r[2]+=(h[S]@(h[S].T@X)@q).argmin()==0
        print(f'Nc {Nc:2d} K {K:2d} vector channels: MF {r[0]/B:.2f} LS {r[1]/B:.2f} HASH {r[2]/B:.2f}')
