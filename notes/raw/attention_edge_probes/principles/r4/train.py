import sys, time, math, numpy as np, torch, torch.nn as nn
from common import load
arm=sys.argv[1]; seed=int(sys.argv[2]); T=float(sys.argv[3]); torch.set_num_threads(2); torch.manual_seed(seed); np.random.seed(seed)
F,P,Q,y,X,g,tr,va,te=load(); L=X.shape[-1]; V=L*L
X=torch.tensor(X); g=torch.tensor(g); y=torch.tensor(y)
C=24; H=4; DK=C//H
def conv(i,o,d=1): return nn.Conv2d(i,o,3,padding=d,dilation=d,padding_mode='circular')
class Block(nn.Module):
    def __init__(s,d): super().__init__(); s.c1=conv(C,C,d); s.c2=conv(C,C,1)
    def forward(s,x): return x+s.c2(nn.functional.gelu(s.c1(nn.functional.gelu(x))))
# relative displacement on the torus for every pair of sites
ii=torch.arange(V); dx=((ii[:,None]//L-ii[None]//L)%L); dy=((ii[:,None]%L-ii[None]%L)%L); REL=(dx*L+dy)
class Glob(nn.Module):     # self-attention over tokens with a learned bias per torus displacement; frozen = bias only
    def __init__(s,frozen):
        super().__init__(); s.frozen=frozen; s.b=nn.Parameter(torch.zeros(H,V)); s.v=nn.Linear(C,C); s.o=nn.Linear(C,C)
        if not frozen: s.qk=nn.Linear(C,2*C)
        s.n1=nn.LayerNorm(C); s.n2=nn.LayerNorm(C); s.m=nn.Sequential(nn.Linear(C,2*C),nn.GELU(),nn.Linear(2*C,C))
    def forward(s,t,rel):    # t (B,N,C), rel (B|1,N,N) displacement index
        B,N,_=t.shape; h=s.n1(t); bias=s.b[:,rel].permute(1,0,2,3) if rel.dim()==3 else s.b[:,rel][None]
        lo=bias.expand(B,H,N,N)
        if not s.frozen:
            q,k=s.qk(h).view(B,N,2,H,DK).unbind(2); lo=lo+torch.einsum('bnhd,bmhd->bhnm',q,k)/math.sqrt(DK)
        a=lo.softmax(-1); v=s.v(h).view(B,N,H,DK); t=t+s.o(torch.einsum('bhnm,bmhd->bnhd',a,v).reshape(B,N,C))
        return t+s.m(s.n2(t))
class Net(nn.Module):
    def __init__(s,arm):
        super().__init__(); s.arm=arm
        s.stem=nn.Sequential(conv(2,C),nn.GELU(),conv(C,C))
        nb=6 if arm in ('C','CL') else 3
        s.blocks=nn.Sequential(*[Block(d) for d in (1,2,4,1,2,4)[:nb]])
        if arm in ('GA','GF'): s.att=nn.ModuleList([Glob(arm=='GF') for _ in range(3)])
        if arm=='SEL': s.score=nn.Linear(C,1); s.att=nn.ModuleList([Glob(False) for _ in range(3)]); s.K=16
        if arm=='CL': s.pw=nn.Linear(C,H); s.pv=nn.Linear(C,C)
        s.site=nn.Linear(C,1); np_=C+(C if arm in ('CL','SEL') else 0)
        s.head=nn.Sequential(nn.Linear(np_+g.shape[1],64),nn.GELU(),nn.Linear(64,1))
    def forward(s,x,gg):
        B=x.shape[0]; f=s.blocks(s.stem(x)); t=f.flatten(2).transpose(1,2)        # (B,V,C)
        pooled=[t.mean(1)]
        if s.arm in ('GA','GF'):
            for a in s.att: t=a(t,REL)
            pooled=[t.mean(1)]
        if s.arm=='CL':
            w=s.pw(t).softmax(1); v=s.pv(t).view(B,V,H,DK); pooled.append(torch.einsum('bvh,bvhd->bhd',w,v).reshape(B,C))
        if s.arm=='SEL':
            sc=s.score(t)[...,0]; idx=sc.topk(s.K,1).indices; tok=t.gather(1,idx[...,None].expand(-1,-1,C))*torch.sigmoid(sc.gather(1,idx))[...,None]
            rel=REL[idx[:,:,None],idx[:,None,:]]
            for a in s.att: tok=a(tok,rel)
            pooled.append(tok.mean(1))
        return s.site(t).mean((1,2))*V**0.5/V**0.5+s.head(torch.cat(pooled+[gg],1))[:,0]
net=Net(arm); npar=sum(p.numel() for p in net.parameters())
opt=torch.optim.AdamW(net.parameters(),lr=2e-3,weight_decay=1e-4); t0=time.time(); step=0; best=(1e9,None); B=128
def evaluate(ix):
    net.eval(); out=[]
    with torch.no_grad():
        for i in range(0,len(ix),1000): j=torch.tensor(ix[i:i+1000]); out.append((net(X[j],g[j])-y[j])**2)
    net.train(); return torch.cat(out)
while time.time()-t0<T:
    fr=(time.time()-t0)/T
    for p_ in opt.param_groups: p_['lr']=2e-3*min(1,(step+1)/100)*(0.5*(1+math.cos(math.pi*fr))+0.02)
    j=torch.tensor(np.random.choice(tr,B)); l=((net(X[j],g[j])-y[j])**2).mean(); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(),1.0); opt.step(); step+=1
    if step%150==0:
        v=evaluate(va[:2000]).mean().item()
        if v<best[0]: best=(v,{k:w.clone() for k,w in net.state_dict().items()})
v=evaluate(va[:2000]).mean().item()
if v<best[0]: best=(v,{k:w.clone() for k,w in net.state_dict().items()})
net.load_state_dict(best[1]); e=evaluate(te).numpy(); np.save(f'err_{arm}_s{seed}.npy',e)
print(f'{arm:4s} s{seed} par {npar:6d} steps {step:5d} ({1000*(time.time()-t0)/step:.0f} ms/step)  val {best[0]:.4f}  TEST MSE {e.mean():.4f} R2 {1-e.mean()/y[te].var().item():.4f}',flush=True)
