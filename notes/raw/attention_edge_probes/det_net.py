import sys,time,torch,math
sys.path.insert(0,'.')
from gelt.lattice import SU,build_transport_average,plaquette_tensor
from gelt.blocks import GELT
from gelt.lcnn import LCNN,build_axis_transports
torch.set_num_threads(2)
arm,f,seed,steps=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]); lr=float(sys.argv[5]) if len(sys.argv)>5 else 3e-3
dev=torch.device('cpu')
G=SU(2); d=torch.load(f'det_{f}.pt'); U=d['M']; y=d['y']; N,_,L,_=U.shape[:4]
W=plaquette_tensor(U,G)
def poly(U,m):
    P=U[:,m]; T=P
    for k in range(1,L): T=T@torch.roll(P,-k,1+m)
    return T
W=torch.cat([W,poly(U,0)[:,None],poly(U,1)[:,None]],1)
torch.manual_seed(seed)
if arm.startswith('gelt'):
    mk=lambda u:build_transport_average(u,3,G); m=GELT(G,L,2,3,nhead=2,gemhsa_layers=3,d_qkv=4,d_model=12,mlp_hidden=32,in_channels=3,reduction='none',alpha_mode='frozen' if arm=='gelt_frozen' else 'softmax')
else:
    mk=lambda u:build_axis_transports(u,2,G); m=LCNN(G,L,2,K=2,c_hidden=int(arm[5:] or 7) if arm!='lcnn' else 7,n_layers=3,mlp_hidden=32,in_channels=3,reduction='none')
np_=sum(p.numel()*(2 if p.is_complex() else 1) for p in m.parameters())
T=mk(U).to(dev); W=W.to(dev); m=m.to(dev); y=y.to(dev); tr=1100; mu=y[:tr].mean(); sd=y[:tr].std(); z=(y-mu)/sd
op=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=1e-4); sc=torch.optim.lr_scheduler.OneCycleLR(op,lr,total_steps=steps,pct_start=.15); t=time.time()
for i in range(steps):
    j=torch.randint(tr,(24,),device=dev); e=m(W[j],T[j])-z[j]; l=(e**2).mean()+ (e.mean((1,2))**2).mean()*8
    op.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.); op.step(); sc.step()
m.eval()
with torch.no_grad(): p=torch.cat([m(W[i:i+50],T[i:i+50]) for i in range(0,N,50)])
y=y.cpu();p=p.cpu();z=z.cpu();sd=sd.cpu()
S=y.sum((1,2)); P=p.sum((1,2))*sd; a,b=slice(0,tr),slice(tr,N); F=d['F']
def fit(X):
    X=torch.cat([torch.ones(N,1),(X-X[a].mean(0))/X[a].std(0)],1).double(); c=torch.linalg.lstsq(X[a],S[a].double()[:,None]).solution; r=S[b]-(X[b]@c)[:,0]; return r.std().item(),((torch.softmax(r,0)**2).sum().reciprocal()/len(r)).item()
r2=1-((p[b]-z[b])**2).mean()/z[b].var(); o=[fit(X) for X in (P[:,None],F,torch.cat([F,P[:,None]],1))]
print(f'{f} {arm:11s} s{seed} par {np_} lr {lr} steps {steps} {time.time()-t:.0f}s | site R2 {r2:.3f} | sd resid: net {o[0][0]:.3f} loops {o[1][0]:.3f} loops+net {o[2][0]:.3f} | ESS net {o[0][1]:.2f} loops {o[1][1]:.2f} loops+net {o[2][1]:.2f}',flush=True)
torch.save(dict(p=p,m=m.state_dict()),f'net_{f}_{arm}_{seed}.pt')
