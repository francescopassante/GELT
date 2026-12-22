import torch,sys
torch.manual_seed(0)
# 1. smearing arms: V -> Om V Om^dag, plaquettes invariant (4D)
from hyp import *
U=[nrm(torch.randn(1,4,4,4,4,4)).double() for _ in range(4)]; O=nrm(torch.randn(1,4,4,4,4,4)).double()
Ug=[mul(mul(O,U[m]),dag(sh(O,m))) for m in range(4)]
for mode in ('static','gate2','attn'):
    s=Smear(mode).double(); s.g.data.normal_(); print('smear',mode,'max |dP| %.1e'%(plaq(s(U))-plaq(s(Ug))).abs().max().item())
# 2. determinant nets: per-site output and exact target invariant under a gauge transformation (2D)
import qnet
from gelt.lattice import SU,link_gauge_transformation
d=torch.load('det_4.0_-0.1.pt'); M=d['M'][:4]; Om=SU(2).project(torch.randn(8,8,2,2,dtype=torch.complex64)) if hasattr(SU(2),'project') else None
Mg=torch.stack([Om@M[:,m]@torch.roll(Om,-1,m).conj().transpose(-1,-2) for m in (0,1)],1)
torch.save(dict(d,M=M,y=d['y'][:4],F=d['F'][:4]),'det_ckA.pt'); torch.save(dict(d,M=Mg,y=d['y'][:4],F=d['F'][:4]),'det_ckB.pt')
a,b=qnet.prep('ckA'),qnet.prep('ckB')
for arm in ('static','attn','hybrid','attn_frozen'):
    net=qnet.Net(arm,8,a[4]); print('net',arm,'max |dy| %.1e  scale %.2f'%((net(*a[:4])-net(*b[:4])).abs().max().item(),net(*a[:4]).std().item()))
x,y2=a[0][:,0],b[0][:,0]; print('inputs do change: |dW| %.2f'%(x-y2).abs().max().item())
