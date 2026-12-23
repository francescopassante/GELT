# the formula arm on the same splits: ridge on 79 hand terms fitted on train, ridge strength chosen on val, errors on test saved
import numpy as np
from common import load
F,P,Q,y,X,g,tr,va,te=load(); n,L,_=F.shape; F=F.astype(float); Q=Q.astype(float)
def pairs(G):
    f=np.fft.fft2(G); ac=np.fft.ifft2(abs(f)**2).real; return [ac[:,i,j]+ac[:,j,i]+ac[:,i,-j]+ac[:,j,-i] for i in range(L//2+1) for j in range(i+1) if (i,j)!=(0,0)]
loc=[np.cos(k*F).sum((1,2)) for k in (1,2,3)]; sp=pairs(np.sin(F)); cp=pairs(np.cos(F)-np.cos(F).mean((1,2),keepdims=True))
th=P[:,0,0].astype(float),P[:,1,0].astype(float)
hol=[f(k*t) for t in th for k in (1,2,3) for f in (np.cos,np.sin)]+[np.cos(th[0])*np.cos(th[1]),np.cos(2*th[0])*np.cos(2*th[1]),np.cos(th[0])*np.cos(2*th[1]),np.cos(2*th[0])*np.cos(th[1])]
qq=[abs(Q),Q**2]; holq=[h*abs(Q) for h in hol[:4]]
Xf=np.stack(loc+sp+cp+qq+hol+holq,1); m,s=Xf[tr].mean(0),Xf[tr].std(0)+1e-12; Xf=np.c_[np.ones(n),(Xf-m)/s]
best=None
for lam in (1e-6,1e-5,1e-4,1e-3,1e-2):
    R=lam*len(tr)*np.eye(Xf.shape[1]); R[0,0]=0; w=np.linalg.solve(Xf[tr].T@Xf[tr]+R,Xf[tr].T@y[tr]); v=((Xf[va]@w-y[va])**2).mean()
    if best is None or v<best[0]: best=(v,lam,w)
e=(Xf[te]@best[2]-y[te])**2; np.save('err_formula.npy',e)
print(f'formula: {Xf.shape[1]-1} terms, lambda {best[1]:g}, val MSE {best[0]:.4f}, TEST MSE {e.mean():.4f} R2 {1-e.mean()/y[te].var():.4f}')
