import sys
from hyp import *
torch.set_num_threads(1)
b=float(sys.argv[1]); U=ens(b,L=(6,6,6,6),B=24,n=40,seed=7); tr=[u[:12] for u in U]; te=[u[12:] for u in U]; out=[]
for mode in ('static','gate2','attn'):
    m=Smear(mode); op=torch.optim.Adam(m.parameters(),lr=.1); N=60; sc=torch.optim.lr_scheduler.CosineAnnealingLR(op,N)
    for i in range(N):
        j=torch.randint(12,(2,)); l=loss(m([u[j] for u in tr]),'mean'); op.zero_grad(); l.backward(); op.step(); sc.step()
    with torch.no_grad(): out.append((1-plaq(m(te))).flatten(1).mean(1))
with torch.no_grad(): h=(1-plaq(Smear('static')(te))).mean().item()
print(b,'thin',round((1-plaq(te)).mean().item(),3),'HYP',round(h,4),'static %.4f gate2 %.4f attn %.4f'%tuple(o.mean().item() for o in out),'attn/static-1 = %.1f%%'%(100*(out[2]/out[0]-1).mean().item()),'gate2/static-1 = %.1f%%'%(100*(out[1]/out[0]-1).mean().item()))
