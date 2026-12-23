# every arm: minimise HYP's criterion (smooth max of 1-P) at FIXED mean plaquette = that of published HYP
import sys,time
from lib import *
torch.set_num_threads(2); b=float(sys.argv[1]); seeds=[int(x) for x in sys.argv[2].split(',')]; modes=sys.argv[3].split(',')
U=torch.load(f'U_tr_{b}.pt'); te=torch.load(f'U_te_{b}.pt')
h=Smear('static').eval()
with torch.no_grad(): tgt=(1-plaq(h(U))).mean().item()
def ev(m):
    with torch.no_grad(): P=plaq(m(te)).flatten(1)
    return P.min(1)[0],(1-P).mean().item(),(P<0).float().sum(1),(P<.5).float().sum(1)
base,mm,n0,n5=ev(h); print(b,'HYP target',round(tgt,4),'test mean1-P %.4f minP %.3f n<0 %.2f n<.5 %.1f'%(mm,base.mean(),n0.mean(),n5.mean()),flush=True)
torch.save(h.state_dict(),f'm_{b}_hyp_0.pt')
for sd in seeds:
    for mode in modes:
        torch.manual_seed(sd); t=time.time(); m=Smear(mode); N=80
        op=torch.optim.Adam(m.parameters(),lr=.08); sc=torch.optim.lr_scheduler.CosineAnnealingLR(op,N)
        for i in range(N):
            j=torch.randint(16,(3,)); P=plaq(m([u[j] for u in U])); l=smax(P)+30*torch.log((1-P).mean()/tgt)**2
            op.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.); op.step(); sc.step()
        m.eval(); mn,mm,n0,n5=ev(m); d=mn-base
        print(b,sd,f'{mode:6s} mean1-P {mm:.4f} minP {mn.mean():+.3f} (-HYP {d.mean():+.3f}+-{d.std()/len(d)**.5:.3f}) n<0 {n0.mean():.2f} n<.5 {n5.mean():.1f}',[round(x,2) for x in torch.sigmoid(m.a).tolist()],round(m.k.item(),2) if hasattr(m,'k') else '',f'{time.time()-t:.0f}s',flush=True)
        torch.save(m.state_dict(),f'm_{b}_{mode}_{sd}.pt')
