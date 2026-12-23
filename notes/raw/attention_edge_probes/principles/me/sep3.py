# Trained pilot of the separation law. One query token with an SU(2) label; Nc occupied sites among M offsets, each with a label and a 1-bit payload.
# arity 2: exactly one candidate has label g_q^{-1} (partner). arity 3: two candidates b, c have g_q g_b g_c = 1; the target is the payload of b (tagged type 0; c is type 1).
# static(C): learned pointwise features -> C channels with free weight per (channel, offset, feature) summed over offsets -> MLP decoder that also sees the query.
# attn(H): H heads, learned keys/queries/values + offset bias -> same decoder. attn2: one self-attention layer among candidates first (bilinear value), then attn.
import torch, torch.nn as nn, sys, time, math
Nc=int(sys.argv[1]); arity=int(sys.argv[2]); budget=float(sys.argv[3]); arms=sys.argv[4].split(','); seed=int(sys.argv[5]) if len(sys.argv)>5 else 0
torch.set_num_threads(1); torch.manual_seed(seed)
M=max(64,Nc); B=512; sig=float(sys.argv[6])   # label noise: half-angle vector ~ N(0, sig^2) per component
def qmul(a,b):
    w,x,y,z=a.unbind(-1); W,X,Y,Z=b.unbind(-1)
    return torch.stack([w*W-x*X-y*Y-z*Z, w*X+x*W+y*Z-z*Y, w*Y-x*Z+y*W+z*X, w*Z+x*Y-y*X+z*W],-1)
def conj(a): return a*torch.tensor([1.,-1,-1,-1])
def qexp(v): n=v.norm(dim=-1,keepdim=True).clamp_min(1e-9); return torch.cat([n.cos(),v/n*n.sin()],-1)
def loglr(c):  # log p(label | partner)/Haar as a function of the scalar part of q*label, wrapped Gaussian on the algebra
    h=torch.acos(c.clamp(-1+1e-6,1-1e-6)).double(); t=0
    for k in range(-3,4):
        u=h+2*math.pi*k; t=t+torch.exp(-u*u/(2*sig**2))*(u/torch.sin(h))*1.0
    return (t.abs().clamp_min(1e-300)*0+ (sum(torch.exp(-(h+2*math.pi*k)**2/(2*sig**2))*((h+2*math.pi*k)/torch.sin(h))**2 for k in range(-3,4))).clamp_min(1e-300)).log()+math.log(2*math.pi**2)-1.5*math.log(2*math.pi*sig**2)
def rq(*s): v=torch.randn(*s,4); return v/v.norm(dim=-1,keepdim=True)
def batch(B):
    q=rq(B); lab=rq(B,Nc); typ=(torch.rand(B,Nc)<.5).float()
    if arity==2: lab[:,0]=qmul(conj(q),qexp(sig*torch.randn(B,3)))
    else:
        lab[:,1]=qmul(conj(lab[:,0]),conj(q))  # g_q g_b g_c = 1 up to cyclic order: g_c = g_b^-1 g_q^-1
        typ[:,0]=0.; typ[:,1]=1.
    pay=(torch.rand(B,Nc)<.5).float()*2-1
    pos=torch.rand(B,M).argsort(1)[:,:Nc]
    x=torch.zeros(B,M,7); f=torch.cat([lab,pay[...,None],typ[...,None],torch.ones(B,Nc,1)],-1)
    x.scatter_(1,pos[...,None].expand(-1,-1,7),f)
    return q,x,pay[:,0]
class Dec(nn.Module):
    def __init__(s,n): super().__init__(); s.f=nn.Sequential(nn.Linear(n+4,256),nn.GELU(),nn.Linear(256,256),nn.GELU(),nn.Linear(256,1))
    def forward(s,a,q): return s.f(torch.cat([a,q],-1))[:,0]
class Static(nn.Module):
    def __init__(s,C,F=16):
        super().__init__(); s.phi=nn.Sequential(nn.Linear(7,64),nn.GELU(),nn.Linear(64,F)); s.w=nn.Parameter(torch.randn(C,M,F)/math.sqrt(F*Nc)); s.b=nn.Parameter(torch.randn(C,F)/math.sqrt(F*Nc)); s.d=Dec(C); s.n=nn.LayerNorm(C)
    def forward(s,q,x):
        p=s.phi(x)*x[...,6:7]; return s.d(s.n(torch.einsum('bmf,cmf->bc',p,s.w)+torch.einsum('bmf,cf->bc',p,s.b)),q)
class Attn(nn.Module):
    def __init__(s,H=2,dk=8,two=False):
        super().__init__(); s.H,s.dk,s.two=H,dk,two; s.k=nn.Sequential(nn.Linear(7,32),nn.GELU(),nn.Linear(32,H*dk)); s.k0=nn.Linear(7,H*dk)
        s.q=nn.Linear(4,H*dk); s.v=nn.Linear(7,H*8); s.b=nn.Parameter(torch.zeros(H,M)); s.d=Dec(H*8); D=24
        if two: s.e=nn.Linear(7,D); s.Q=nn.Linear(D+4,2*dk); s.K=nn.Linear(D,2*dk); s.V=nn.Linear(D,D); s.o=nn.Sequential(nn.Linear(3*D+4,64),nn.GELU(),nn.Linear(64,7))
    def forward(s,q,x):
        B=x.shape[0]; occ=x[...,6]
        if s.two:
            e=s.e(x); Q=s.Q(torch.cat([e,q[:,None].expand(-1,M,-1)],-1)).view(B,M,2,s.dk); K=s.K(e).view(B,M,2,s.dk)
            a=torch.einsum('bmhd,bnhd->bhmn',Q,K).masked_fill(occ[:,None,None]==0,-1e4).softmax(-1).mean(1); v=a@s.V(e)
            x=x+s.o(torch.cat([e,v,e*v,q[:,None].expand(-1,M,-1)],-1))*occ[...,None]
        k=(s.k(x)+s.k0(x)).view(B,M,s.H,s.dk); u=s.q(q).view(B,s.H,s.dk)
        a=(torch.einsum('bhd,bmhd->bhm',u,k)+s.b).masked_fill(occ[:,None]==0,-1e4).softmax(-1)
        return s.d(torch.einsum('bhm,bmhv->bhv',a,s.v(x).view(B,M,s.H,8)).flatten(1),q)
class Pair(nn.Module):  # positive control: attention whose tokens are pairs of candidates (arity 3 evidence made pairwise)
    def __init__(s): super().__init__(); s.f=nn.Sequential(nn.Linear(4+2,64),nn.GELU(),nn.Linear(64,1))
    def forward(s,q,x):
        lab,pay,typ,occ=x[...,:4],x[...,4],x[...,5],x[...,6]; i=occ.argsort(1,descending=True)[:,:Nc]; g=lambda t:t.gather(1,i)
        L=lab.gather(1,i[...,None].expand(-1,-1,4)); p,t=g(pay),g(typ)
        z=qmul(qmul(q[:,None,None],L[:,:,None]),L[:,None]) ; f=torch.cat([z,t[:,:,None,None].expand(-1,-1,Nc,1),t[:,None,:,None].expand(-1,Nc,-1,1)],-1)
        a=s.f(4*f)[...,0]; a=a-1e4*torch.eye(Nc); a=a.flatten(1).softmax(-1).view(-1,Nc,Nc); m=(a.sum(2)*p).sum(1); return 6*m
class Full(nn.Module):  # strong static arm: one channel set per offset (offset-resolved), pair invariants with the query given, then a wide MLP
    def __init__(s,h=512): super().__init__(); s.f=nn.Sequential(nn.Linear(M*9+4,h),nn.GELU(),nn.Linear(h,h),nn.GELU(),nn.Linear(h,1))
    def forward(s,q,x):
        r=qmul(q[:,None].expand(-1,M,-1),x[...,:4]); return s.f(torch.cat([torch.cat([x,r[...,:1],r[...,:1]*x[...,4:5]],-1).flatten(1),q],1))[:,0]
with torch.no_grad():
    q,x,y=batch(20000 if M<=64 else 4000); c=qmul(q[:,None].expand(-1,M,-1),x[...,:4])[...,0]; lr=loglr(c); lr=torch.where(x[...,6]>0,lr,torch.full_like(lr,-1e9)); w=lr.softmax(1); m=(w*x[...,4]).sum(1)
    # information of one pair in bits: E over true partners of log2 LR
    q2=rq(200000); z=qexp(sig*torch.randn(200000,3)); I=loglr(z[:,0]).mean().item()/math.log(2)
    print(f'sig {sig:.2f} I(pair) = {I:.2f} bit (log2 Nc = {math.log2(Nc):.1f})  BAYES acc {((m>0)==(y>0)).float().mean():.3f}',flush=True)
for arm in arms:
    torch.manual_seed(seed+1)
    net=Pair() if arm=='pair' else Full() if arm=='full' else Static(int(arm[1:])) if arm[0]=='s' else Attn(two=(arm=='attn2'))
    np_=sum(p.numel() for p in net.parameters()); opt=torch.optim.AdamW(net.parameters(),lr=3e-3,weight_decay=1e-4); t0=time.time(); n=0; T=budget
    while time.time()-t0<T:
        for g in opt.param_groups: g['lr']=3e-3*max(.02,.5*(1+math.cos(math.pi*(time.time()-t0)/T)))*min(1,(n+1)/50)
        q,x,y=batch(B); l=nn.functional.softplus(-y*net(q,x)).mean(); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(),1.); opt.step(); n+=1
    with torch.no_grad():
        acc=sum(((net(*(z:=batch(1024))[:2])>0).float()*2-1==z[2]).float().mean().item() for _ in range(8))/8
    print(f'arity {arity} Nc {Nc:3d} {arm:6s} par {np_:7d} steps {n:5d} loss {l.item():.3f} ACC {acc:.3f}',flush=True)
