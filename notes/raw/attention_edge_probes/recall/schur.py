# No training. Payload recall: a site with colour key n must return the +-1 tag of the one partner (same key) among N
# transported candidates. Best LINEAR-in-the-pooled-message read-out (what one static aggregation gives) vs softmax.
# Prediction (Schur): R2_static = 1/(1+(N-1)/d_A), d_A = nc^2-1, for any orbit with one adjoint invariant.
import numpy as np
rng=np.random.default_rng(0); B=20000
def cos(nc,B,N):   # overlap of Haar-random CP^{nc-1} orientations with a fixed one
    z=rng.normal(size=(B,N,nc))+1j*rng.normal(size=(B,N,nc)); z/=np.linalg.norm(z,axis=-1,keepdims=True)
    return (nc*abs(z[...,0])**2-1)/(nc-1)
print(' nc  N | static: measured  predicted | softmax, clean keys (best slope)')
for nc in (2,3,4):
    for N in (2,4,8,16,32,64):
        c=cos(nc,B,N); c[:,0]=1.0; s=rng.choice([-1.,1.],size=(B,N))
        z=(c*s).sum(1); y=s[:,0]; r=1-((y-z*(y@z)/(z@z))**2).mean()
        best=max(1-((y-((np.exp(t*(c-1))*s).sum(1)/np.exp(t*(c-1)).sum(1)))**2).mean() for t in (1,3,10,30,100,300,1000))
        print(f'{nc:3d} {N:3d} |   {r:.3f}     {1/(1+(N-1)/(nc*nc-1)):.3f}   |  {best:.3f}')
