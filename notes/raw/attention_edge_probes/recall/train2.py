# Trained pilot, flat gauge (equivariant nets: identical to any Haar-transformed flat field). SU(2): keys on S^2.
# One query, V offsets, N occupied; the partner has the query's key; target = its +-1 tag. Tags and keys of the others are random.
# static C: C free offset kernels pool key*tag, key, tag, occupancy (all an L-CNN can carry: Schur) -> MLP on ALL invariants of (q, pooled).
# attn: one score slope + offset bias, softmax, same MLP on the pooled value. --held: partner never at the last V/4 offsets in training.
import torch, torch.nn as nn, sys, time, math
arm=sys.argv[1]; N=int(sys.argv[2]); T=float(sys.argv[3]); held=int(sys.argv[4]); seed=int(sys.argv[5]); V=40; B=512; sg=0.05
torch.set_num_threads(1); torch.manual_seed(seed)
def batch(B,where,N=N):
    n=torch.randn(B,N,3); n=n/n.norm(dim=-1,keepdim=True); q=n[:,0]+sg*torch.randn(B,3); q=q/q.norm(dim=-1,keepdim=True)
    s=torch.randint(2,(B,N)).float()*2-1; r=torch.rand(B,V)
    if where=='seen': r[:,V-V//4:]+=0; first=torch.randint(V-V//4,(B,1))
    elif where=='held': first=torch.randint(V-V//4,V,(B,1))
    else: first=torch.randint(V,(B,1))
    r.scatter_(1,first,-1.); pos=r.argsort(1)[:,:N]
    x=torch.zeros(B,V,8); x.scatter_(1,pos[...,None].expand(-1,-1,8),torch.cat([n*s[...,None],n,s[...,None],torch.ones(B,N,1)],-1))
    return q,x,s[:,0]
class Static(nn.Module):
    def __init__(s,C):
        super().__init__(); s.w=nn.Parameter(torch.randn(C,V,2)/math.sqrt(N)); s.u=nn.Parameter(torch.randn(C,V,2)/math.sqrt(N))
        s.f=nn.Sequential(nn.Linear(5*C,256),nn.GELU(),nn.Linear(256,256),nn.GELU(),nn.Linear(256,1)); s.l=nn.Linear(C,1)
    def forward(s,q,x):
        if arm=='uni': s_w,s_u=s.w.mean(1,keepdim=True).expand(-1,V,-1),s.u.mean(1,keepdim=True).expand(-1,V,-1)
        else: s_w,s_u=s.w,s.u
        A=torch.einsum('bvk,cv->bck',x[...,:3],s_w[...,0]); K=torch.einsum('bvk,cv->bck',x[...,3:6],s_w[...,1])
        a=torch.einsum('bck,bk->bc',A,q); k=torch.einsum('bck,bk->bc',K,q)
        S=torch.einsum('bv,cv->bc',x[...,6],s_u[...,0]); O=torch.einsum('bv,cv->bc',x[...,7],s_u[...,1])
        return s.f(torch.cat([a,k,S,O,(A*K).sum(-1)],1))[:,0]+s.l(a)[:,0]
class Attn(nn.Module):
    def __init__(s): super().__init__(); s.t=nn.Parameter(torch.tensor(1.)); s.b=nn.Parameter(torch.zeros(V)); s.f=nn.Sequential(nn.Linear(2,32),nn.GELU(),nn.Linear(32,1)); s.g=nn.Parameter(torch.tensor(1.))
    def forward(s,q,x):
        c=(x[...,3:6]*q[:,None]).sum(-1); a=(s.t*10*c+(0 if arm=='attnc' else s.b)).masked_fill(x[...,7]==0,-1e4).softmax(1)
        p=(a*x[...,6]).sum(1); m=(a*c).sum(1); return s.g*p+s.f(torch.stack([p,m],1))[:,0]
net=Attn() if arm[:4]=='attn' else Static(16 if arm=='uni' else int(arm)); opt=torch.optim.AdamW(net.parameters(),lr=3e-3,weight_decay=1e-4); t0=time.time(); k=0
while time.time()-t0<T:
    fr=(time.time()-t0)/T
    for g in opt.param_groups: g['lr']=3e-3*min(1,(k+1)/50)*max(.02,.5*(1+math.cos(math.pi*fr)))
    q,x,y=batch(B,'seen' if held else 'all'); l=((net(q,x)-y)**2).mean(); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(),1.); opt.step(); k+=1
def r2(w,N=N):
    with torch.no_grad(): return sum((1-((net(q,x)-y)**2).mean()).item() for q,x,y in (batch(4096,w,N) for _ in range(5)))/5
np_=sum(p.numel() for p in net.parameters())
print(f'N {N:2d} {arm:>5s} seed {seed} par {np_:7d} steps {k:5d} linear-law {1/(1+(N-1)/3):.3f} | '+(f"R2 trained distances {r2('seen'):.3f}  NEVER-SEEN distances {r2('held'):+.3f}" if held else f"R2 {r2('all'):.3f}  at 2N {r2('all',2*N if 2*N<=V else V):+.3f}"),flush=True)
