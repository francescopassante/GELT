# Toric code = Z2 gauge theory with quenched disorder, depolarising noise (X and Z sectors correlated through Y).
# Label: parity of the error across every reference line j (L lines x 2 directions x 2 sectors); at test the L views of one logical bit are averaged with the
# sign fixed by the defects in between (Egorov et al. twisted pooling), so the network can be exactly translation equivariant.
import sys,time,torch,math,torch.nn as nn,torch.nn.functional as F
def sample(B,L,p,g):
    r=torch.rand(B,2,L,L,generator=g); X=(r<2*p/3); Z=(r>=p/3)&(r<p)                  # X or Y ; Y or Z.  link (mu,x)
    ex,ez=X.long(),Z.long(); R=lambda a,m:torch.roll(a,-1,1+m); S=lambda a,m:torch.roll(a,1,1+m)
    pl=(ex[:,0]+R(ex[:,1],0)+R(ex[:,0],1)+ex[:,1])%2; st=(ez[:,0]+S(ez[:,0],0)+ez[:,1]+S(ez[:,1],1))%2
    # parity across each line: X sector uses the dual loops, Z sector the direct loops
    lab=torch.stack((ex[:,0].sum(1)%2, ex[:,1].sum(2)%2, ez[:,0].sum(2)%2, ez[:,1].sum(1)%2),1)   # B,4,L
    return torch.stack((pl,st),1).float(),lab
def signs(s):                                                                      # parity of line j relative to line 0 from the syndrome
    pl,st=s[:,0].long(),s[:,1].long(); L=s.shape[-1]; z=torch.zeros_like(pl[:,0,:1])
    a=torch.cat((z,pl.sum(1).cumsum(1)[:,:-1]),1)%2; b=torch.cat((z,pl.sum(2).cumsum(1)[:,:-1]),1)%2; c=torch.cat((z,st.sum(2).cumsum(1)[:,1:]-st.sum(2)[:,:1]),1)%2; d=torch.cat((z,st.sum(1).cumsum(1)[:,1:]-st.sum(1)[:,:1]),1)%2
    return torch.stack((a,b,c,d),1)
class Conv(nn.Module):
    def __init__(s,C,D): super().__init__(); s.i=nn.Conv2d(2,C,3,padding=1,padding_mode='circular'); s.b=nn.ModuleList(nn.Sequential(nn.GroupNorm(4,C),nn.GELU(),nn.Conv2d(C,C,3,padding=1,padding_mode='circular'),nn.GroupNorm(4,C),nn.GELU(),nn.Conv2d(C,C,3,padding=1,padding_mode='circular')) for _ in range(D)); s.o=nn.Conv2d(C,4,1)
    def forward(s,x):
        x=s.i(x)
        for b in s.b: x=x+b(x)
        return s.o(F.gelu(x))
class Attn(nn.Module):
    def __init__(s,C,D,L,H=4,local=True):
        super().__init__(); s.L,s.H=L,H; s.i=nn.Conv2d(2,C,3,padding=1,padding_mode='circular'); g=torch.stack(torch.meshgrid(torch.arange(L),torch.arange(L),indexing='ij'),-1).reshape(-1,2); d=(g[:,None]-g[None])%L; s.register_buffer('idx',d[...,0]*L+d[...,1])
        s.q=nn.ModuleList(nn.Linear(C,3*C) for _ in range(D)); s.p=nn.ModuleList(nn.Linear(C,C) for _ in range(D)); s.n=nn.ModuleList(nn.LayerNorm(C) for _ in range(2*D)); s.m=nn.ModuleList(nn.Sequential(nn.Linear(C,2*C),nn.GELU(),nn.Linear(2*C,C)) for _ in range(D)); s.r=nn.Parameter(torch.randn(D,H,L*L)*.02)
        s.c=nn.ModuleList(nn.Conv2d(C,C,3,padding=1,padding_mode='circular',groups=C) for _ in range(D)) if local else None; s.o=nn.Linear(C,4)
    def forward(s,x):
        B,L=len(x),s.L; x=s.i(x).flatten(2).transpose(1,2)
        for k in range(len(s.q)):
            y=s.n[2*k](x); q,K,v=s.q[k](y).reshape(B,L*L,3,s.H,-1).permute(2,0,3,1,4); x=x+s.p[k](F.scaled_dot_product_attention(q,K,v,attn_mask=s.r[k][:,s.idx][None]).transpose(1,2).reshape(B,L*L,-1))
            if s.c is not None: x=x+s.c[k](x.transpose(1,2).reshape(B,-1,L,L)).flatten(2).transpose(1,2)
            x=x+s.m[k](s.n[2*k+1](x))
        return s.o(F.gelu(x)).transpose(1,2).reshape(B,4,L,L)
def lines(o): return torch.stack((o[:,0].sum(1),o[:,1].sum(2),o[:,2].sum(2),o[:,3].sum(1)),1)      # per-site votes -> per-line logit
def decode(net,s): o=lines(net(s)); sg=1-2*signs(s); return (o*sg).mean(-1)                           # logit of parity of line 0
def evaluate(net,L,p,N=20000,seed=9):
    g=torch.Generator().manual_seed(seed); ok=0
    with torch.no_grad():
        for _ in range(N//1000): s,l=sample(1000,L,p,g); ok+=((decode(net,s)>0).long()==l[...,0]).all(1).sum().item()
    return 1-ok/N
if __name__=='__main__':
    torch.set_num_threads(int(sys.argv[7]) if len(sys.argv)>7 else 1); arm,L,p,seed,secs,lr=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4]),float(sys.argv[5]),float(sys.argv[6]); torch.manual_seed(seed)
    net={'conv':lambda:Conv(32,5),'attn':lambda:Attn(48,5,L,local=False),'hybrid':lambda:Attn(48,5,L)}[arm](); g=torch.Generator().manual_seed(100+seed); op=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=1e-4); t=time.time(); i=0
    s,l=sample(500,L,p,g); assert ((signs(s)+l[...,:1])%2==l).all()                    # the sign rule is exact
    while time.time()-t<secs:
        fr=(time.time()-t)/secs; op.param_groups[0]['lr']=lr*min(1,(i+1)/100)*(.5*(1+math.cos(math.pi*fr))+.01); s,l=sample(128,L,p,g); o=net(s); loss=F.binary_cross_entropy_with_logits(lines(o),l.float())+F.binary_cross_entropy_with_logits((lines(o)*(1-2*signs(s))).mean(-1),l[...,0].float()); op.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),1.); op.step(); i+=1
    print(f'L{L} p{p} {arm:6s} s{seed} par {sum(x.numel() for x in net.parameters())} steps {i} lr {lr} loss {loss.item():.3f} LOGICAL ERROR {evaluate(net,L,p):.4f}',flush=True); torch.save(net.state_dict(),f'tc_{arm}_{L}_{p}_{seed}.pt')
