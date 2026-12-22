# L-CNN and GELT at nc = 1 on fluxes: complex channels, multiplicative value path (flux fusion). Arms differ in the neighbour weights only.
from zd import *
def cm(a,b): a1,a2=a.chunk(2,1); b1,b2=b.chunk(2,1); return torch.cat((a1*b1-a2*b2,a1*b2+a2*b1),1)
class Block(nn.Module):
    def __init__(s,C,arm,L,R=2,H=4,S=32):
        super().__init__(); s.arm,s.H,s.L=arm,H,L; off=[(a,b) for a in range(-R,R+1) for b in range(-R,R+1) if abs(a)+abs(b)<=R]; s.off=off; idx=torch.arange(L*L).reshape(L,L); s.register_buffer('nb',torch.stack([torch.roll(idx,(-a,-b),(0,1)).ravel() for a,b in off]))
        s.n=nn.GroupNorm(1,2*C+S); s.A=nn.Conv2d(2*C+S,2*C,1); s.up=nn.Conv2d(4*C+S,2*C,1); s.sc=nn.Sequential(nn.Conv2d(6*C+S,2*S,1),nn.GELU(),nn.Conv2d(2*S,S,1)); s.C,s.S=C,S; ks=2*R+1
        if arm in('static','hybrid'):
            mask=torch.tensor([[float(abs(a)+abs(b)<=R) for b in range(-R,R+1)] for a in range(-R,R+1)]); s.register_buffer('mask',mask); s.w=nn.Conv2d(2*C+S,(2*C if arm=='static' else C),ks,padding=R,padding_mode='circular'); s.ws=nn.Conv2d(2*C+S,S,3,padding=1,padding_mode='circular')
        else: s.ws=nn.Conv2d(2*C+S,S,3,padding=1,padding_mode='circular')
        if arm in('attn','hybrid'):
            m=2*C if arm=='attn' else C; s.m=m; s.q=nn.Conv2d(2*C+S,H*24,1); s.k=nn.Conv2d(2*C+S,H*24,1); s.v=nn.Conv2d(2*C+S,m,1); s.b=nn.Parameter(torch.randn(H,len(off))*.3)
    def forward(s,x):
        B,L=len(x),s.L; y=s.n(x); parts=[]
        if s.arm in('static','hybrid'): s.w.weight.data*=s.mask; parts.append(s.w(y))
        if s.arm in('attn','hybrid'):
            q=s.q(y).reshape(B,s.H,24,-1); k=s.k(y).reshape(B,s.H,24,-1)[...,s.nb]; v=s.v(y).reshape(B,s.H,-1,L*L)[...,s.nb]; a=torch.softmax(torch.einsum('bhcn,bhcon->bhon',q,k)/5+s.b[None,:,:,None],2); parts.append(torch.einsum('bhon,bhcon->bhcn',a,v).reshape(B,s.m,L,L))
        V=torch.cat(parts,1); Z=cm(s.A(y),V); loc=s.ws(y); c,h=x[:,:2*s.C],x[:,2*s.C:]; c=c+s.up(torch.cat((Z,V,loc),1)); h=h+s.sc(torch.cat((c,Z,V,loc),1)); return torch.cat((c,h),1)
class Net(nn.Module):
    def __init__(s,arm,L,C,D=5,nin=31,S=32,R=2): super().__init__(); s.i=nn.Conv2d(nin,2*C+S,3,padding=1,padding_mode='circular'); s.bl=nn.ModuleList(Block(C,arm,L,R,S=S) for _ in range(D)); s.o=nn.Sequential(nn.GroupNorm(1,2*C+S),nn.Conv2d(2*C+S,2,1))
    def forward(s,x):
        x=s.i(x)
        for b in s.bl: x=x+0*x if False else b(x)
        return s.o(x)
WID={'static':16,'attn':24,'hybrid':20}
if __name__=='__main__':
    torch.set_num_threads(1); arm,L,d,p,seed,secs,lr=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4]),int(sys.argv[5]),float(sys.argv[6]),float(sys.argv[7]); K=(d-1)//2; torch.manual_seed(seed); net=Net(arm,L,WID[arm],nin=2*K+1); par=sum(q.numel() for q in net.parameters()); g=torch.Generator().manual_seed(50+seed); op=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=1e-4); t=time.time(); i=0; te,ft=zsample(400,L,d,p,torch.Generator().manual_seed(9)); Xt=feat(ft,d,K); cur=[]
    def ev():
        with torch.no_grad(): return torch.cat([net(Xt[k:k+100]) for k in range(0,400,100)])
    nx=1
    while time.time()-t<secs:
        fr=(time.time()-t)/secs; op.param_groups[0]['lr']=lr*min(1,(i+1)/60)*(.5*(1+math.cos(math.pi*fr))+.01); e,f=zsample(48,L,d,p,g); l=F.binary_cross_entropy_with_logits(net(feat(f,d,K)),(e==0).float()); op.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),1.); op.step(); i+=1
        if fr>nx/4: cur.append(round(F.binary_cross_entropy_with_logits(ev(),(te==0).float()).item(),3)); nx+=1
    lo=ev(); print(f'Z{d} L{L} p{p} {arm:6s} s{seed} par {par} steps {i} lr {lr} CE curve {cur} link CE {F.binary_cross_entropy_with_logits(lo,(te==0).float()).item():.4f} DECODED {decode_all(lo,te,d):.3f}',flush=True); torch.save(net.state_dict(),f'bil_{arm}_{d}_{p}_{seed}.pt')
