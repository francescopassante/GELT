import sys
from dg import *
name,b=sys.argv[1],float(sys.argv[2]); U=run(name,b,L=16,B=3,n=90,start='cold',seed=3)
W=P(U,1,2); dens=(W[...,0]<1-1e-3); out=[]
T=None; Wy=W; Ts=None
tr=U[1].clone(); y=W
base=None
import torch
# excess probability that a flux at distance r along axis 1 is the inverse of the one at x (transported along the straight path)
T=U[1].clone()
for r in range(1,7):
    Wy=shift(W,1,r); f=dens&shift(dens,1,r)
    K=mul(mul(T,Wy),dag(T)); m=((K-dag(W)).abs().amax(-1)<1e-2)
    # chance level: same pair, label of the partner taken from another configuration of the batch
    Kr=mul(mul(T,torch.roll(Wy,1,0)),dag(T)); fr=dens&torch.roll(shift(dens,1,r),1,0); mr=((Kr-dag(W)).abs().amax(-1)<1e-2)
    out.append('r%d g=%.2f match %.2f (chance %.2f)'%(r,(f.float().mean()/dens.float().mean()**2).item(),m[f].float().mean().item(),mr[fr].float().mean().item()))
    T=mul(T,shift(U[1],1,r))
print(name,b,'density %.3f'%dens.float().mean().item(),' | '.join(out))
