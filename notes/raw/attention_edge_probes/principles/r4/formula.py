# The classical arm: ridge on a hand basis, 5-fold cross-validated. Does the holonomy explain the residual?
import numpy as np, sys
d=np.load(sys.argv[1]); F,P,Q,Y=d['F'].astype(float),d['P'].astype(float),d['Q'].astype(float),d['Y']; n,L,_=F.shape
def pairs(G):
    f=np.fft.fft2(G); ac=np.fft.ifft2(abs(f)**2).real; return [ac[:,i,j]+ac[:,j,i]+ac[:,i,-j]+ac[:,j,-i] for i in range(L//2+1) for j in range(i+1) if (i,j)!=(0,0)]
loc=[np.cos(F).sum((1,2)),np.cos(2*F).sum((1,2)),np.cos(3*F).sum((1,2))]
sp=pairs(np.sin(F)); cp=pairs(np.cos(F)-np.cos(F).mean((1,2),keepdims=True))
c=[[np.cos(k*P[:,d]).mean(1) for k in (1,2,3)] for d in (0,1)]
hol=[x for d in (0,1) for x in c[d]]+[c[0][a]*c[1][b] for a in range(3) for b in range(3)]
# check: neighbouring Polyakov loops differ by the flux of the strip between them
print('Polyakov check, max |P0(x1+1)-P0(x1) - flux| mod 2pi:', float(np.abs(((np.roll(P[:,0],-1,1)-P[:,0]) + F.sum(1) + np.pi)%(2*np.pi)-np.pi).max()), float(np.abs(((np.roll(P[:,0],-1,1)-P[:,0]) - F.sum(1) + np.pi)%(2*np.pi)-np.pi).max()))
# holonomies mixed with the charge: the zero-mode sector depends on both
qq=[abs(Q),Q**2]; holq=[h*a for h in hol[:4] for a in (abs(Q),)]
def cv(cols,lam=1e-3):
    X=np.stack(cols,1); X=(X-X.mean(0))/(X.std(0)+1e-12); y=Y-Y.mean(); p=np.zeros(n); k=np.arange(n)%5
    for f in range(5):
        a=k!=f; XX=np.c_[np.ones(n),X]; R=lam*a.sum()*np.eye(XX.shape[1]); R[0,0]=0
        p[~a]=XX[~a]@np.linalg.solve(XX[a].T@XX[a]+R,XX[a].T@y[a])
    return 1-((y-p)**2).mean()/y.var(), np.sqrt(((y-p)**2).mean())
print('sd logdet',Y.std().round(3))
for name,cols in [('plaquettes',loc),('+ sin pairs (previous formula)',loc+sp+qq),('+ holonomies',loc+sp+qq+hol),('+ holonomy x |Q|',loc+sp+qq+hol+holq),('+ cos pairs',loc+sp+cp+qq+hol+holq)]:
    r2,rm=cv(cols); print(f'  {name:34s} R2 {r2:.4f}  residual sd {rm:.4f}  ({len(cols)} terms)')
