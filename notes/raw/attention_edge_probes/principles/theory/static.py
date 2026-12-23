# Channels a static aggregator needs: labels on S^2 (adjoint SU(2)), Nc candidates at random offsets, partner = opposite vector.
# Aggregator z_{lm} = sum_y Y_lm(n_y) v_y (one static channel per (l,m)), decoder = best zonal kernel; payload v = +-1 of the partner.
import numpy as np
from numpy.polynomial.legendre import legval
rng=np.random.default_rng(0)
print('accuracy of a sign payload; static channels C=(lmax+1)^2; attention head (3-dim key) = 1.00 without noise')
for sig in (0.0,0.1):
  for Nc in (4,8,16,32,64,128):
    row=[]
    B=4000
    q=rng.normal(size=(B,3));q/=np.linalg.norm(q,axis=1,keepdims=True)
    y=rng.normal(size=(B,Nc,3));y[:,0]=q+sig*rng.normal(size=(B,3));y/=np.linalg.norm(y,axis=2,keepdims=True)
    v=rng.choice([-1,1],size=(B,Nc)); c=np.einsum('bi,bni->bn',q,y)
    att=np.mean(np.sign(v[np.arange(B),c.argmax(1)])==v[:,0])
    need=None
    for l in range(1,41):
        k=np.arange(l+1); co=(2*k+1)*np.exp(-0.5*sig**2*k*(k+1))   # optimal linear (reproducing kernel of band-limit l)
        o=(legval(c,co)*v).sum(1); acc=np.mean(np.sign(o)==v[:,0])
        if need is None and acc>=0.95: need=(l+1)**2
        if l in(1,3,7,15): row.append('C=%d:%.2f'%((l+1)**2,acc))
    print('sig',sig,'Nc',Nc,'attn %.2f'%att,' '.join(row),'C(95%)=',need, 'C/Nc=',None if need is None else round(need/Nc,1))
from math import comb
print('L1 ball sizes', {(D,R):sum(2**k*comb(D,k)*comb(R,k) for k in range(1,D+1)) for D in(2,3,4) for R in(2,4,6,8)})
