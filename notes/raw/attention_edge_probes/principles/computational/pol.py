import numpy as np
z=np.load('modes_L16_b9.0.npz');U=z['U'];P=U[:,0,0]
for t in range(1,4):P=P@U[:,0,t]
p=P.trace(axis1=-2,axis2=-1).real/2;m=p.mean((1,2));print('mean P by config quantiles',np.quantile(m,[0,.1,.3,.5,.7,.9,1]))
r=z['rho'][:,0].sum(1);pn=1/(r**2).sum((1,2));l=z['lam'][:,0]
for s in(1,-1):
    k=np.sign(m)==s;print(s,k.sum(),'lam0',l[k].mean(),l[k].std(),'PN',np.median(pn[k]),'P seen by mode',(r*p).sum((1,2))[k].mean(),'avg P',m[k].mean())
print(np.corrcoef(l,m))
