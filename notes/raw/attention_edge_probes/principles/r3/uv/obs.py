# topology, force spikes, loop noise; every arm at the same mean plaquette
import sys,time
from arms import *
torch.set_num_threads(2); b=float(sys.argv[1]); names=sys.argv[2].split(','); U=torch.load(f'U_te_{b}.pt')
T0=time.time()
if not os.path.exists(f'Qref_{b}.pt'):
    with torch.no_grad():
        V=stout(U,.08,45); q1=cloverQ(V); V=stout(V,.08,15); q2=cloverQ(V); torch.save((q1,q2),f'Qref_{b}.pt')
        for n in range(1,16):       # flow steps of 0.05 whose mean plaquette matches HYP
            m=(1-plaq(stout(U,.05,n))).mean().item(); print('stout .05 x',n,round(m,4),end=' | ')
            if m<.045: break
        print()
q1,q2=torch.load(f'Qref_{b}.pt'); print(b,'Q flow t=3.6',[round(x,2) for x in q1.tolist()],'t=4.8',[round(x,2) for x in q2.tolist()],f'{time.time()-T0:.0f}s',flush=True); Qr=q2.round()
base=None
for nm in names:
    f=load(b,nm); u=[x.clone().requires_grad_() for x in U]; V=f(u); P=plaq(V)
    s=(1-P).flatten(1).sum(1); g=torch.autograd.grad(s.sum(),u)
    F=torch.stack([mul(gg,dag(x))[...,1:].norm(dim=-1).flatten(1) for gg,x in zip(g,u)],1).flatten(1)   # left Lie gradient on the thin links
    mn=torch.stack(f.minnorm).min(0)[0].mean().item() if hasattr(f,'minnorm') and f.minnorm else float('nan')
    with torch.no_grad():
        V=[v.detach() for v in V]; q=cloverQ(V); Z=(q*q2).sum()/(q*q).sum(); r=(Z*q-q2); 
        qs=cloverQ(stout(V,.08,6)); W=loops(V,4); w=lambda a,c:W[a,c].mean(1)
        cr=lambda R,T:-(torch.log(W[R,T].mean()*W[R-1,T-1].mean()/W[min(R-1,T),max(R-1,T)].mean()/W[min(R,T-1),max(R,T-1)].mean())).item()
        ns={k:(W[k].std()/W[k].mean()).item() for k in ((1,4),(2,4),(3,4),(4,4))}
    print(b,f'{nm:8s} 1-P {(1-P).mean():.4f} n<0 {(P<0).float().flatten(1).sum(1).mean():5.2f} | F rms {F.pow(2).mean().sqrt():.4f} max/rms(med,max cfg) {(F.max(1)[0]/F.pow(2).mean(1).sqrt()).median():.1f} {(F.max(1)[0]/F.pow(2).mean(1).sqrt()).max():.1f} minnorm {mn:.3f} | Z {Z:.2f} rmsQ {r.pow(2).mean().sqrt():.3f} wrong {(( Z*q).round()!=Qr).float().mean():.2f} +6 steps: rms {(qs-q2).pow(2).mean().sqrt():.3f} | chi22 {cr(2,2):.4f} chi23 {cr(2,3):.4f} chi33 {cr(3,3):.4f} | noise/sig',{k:round(v,2) for k,v in ns.items()},f'{time.time()-T0:.0f}s',flush=True)
