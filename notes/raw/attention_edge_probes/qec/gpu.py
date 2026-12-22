# Same nets as bil.py with a dense, fast attention; equal number of training samples for every arm; mps.
from zd import *
def cm(a,b): a1,a2=a.chunk(2,1); b1,b2=b.chunk(2,1); return torch.cat((a1*b1-a2*b2,a1*b2+a2*b1),1)
class Block(nn.Module):
    def __init__(s,C,arm,L,R,H,S):
        super().__init__(); s.arm,s.H,s.L,s.R=arm,H,L,R; I=2*C+S; s.C,s.S=C,S; s.n=nn.GroupNorm(1,I); s.A=nn.Conv2d(I,2*C,1); s.up=nn.Conv2d(4*C+S,2*C,1); s.sc=nn.Sequential(nn.Conv2d(6*C+S,2*S,1),nn.GELU(),nn.Conv2d(2*S,S,1)); s.ws=nn.Conv2d(I,S,3,padding=1,padding_mode='circular')
        g=torch.stack(torch.meshgrid(torch.arange(L),torch.arange(L),indexing='ij'),-1).reshape(-1,2); d=(g[None]-g[:,None])%L; s.register_buffer('idx',d[...,0]*L+d[...,1]); w=torch.minimum(d,L-d).sum(-1)<=R; s.register_buffer('ball',torch.where(w,0.,-1e9))
        s.ms=2*C if arm=='static' else (C if arm=='hybrid' else 0); s.ma=2*C-s.ms
        if s.ms: s.w=nn.Conv2d(I,s.ms,2*R+1,padding=R,padding_mode='circular'); s.register_buffer('mask',torch.tensor([[float(abs(a)+abs(b)<=R) for b in range(-R,R+1)] for a in range(-R,R+1)]))
        if s.ma: s.q=nn.Linear(I,H*24); s.k=nn.Linear(I,H*24); s.v=nn.Linear(I,s.ma); s.b=nn.Parameter(torch.randn(H,L*L)*.3); s.tau=nn.Parameter(torch.ones(H)*1.5)
    def forward(s,x):
        B,L=len(x),s.L; y=s.n(x); P=[]
        if s.ms: P.append(F.conv2d(F.pad(y,(s.R,)*4,mode='circular'),s.w.weight*s.mask,s.w.bias))
        if s.ma:
            z=y.flatten(2).transpose(1,2); f=lambda t:t.reshape(B,L*L,s.H,-1).transpose(1,2); P.append(F.scaled_dot_product_attention(f(s.q(z))*s.tau[None,:,None,None],f(s.k(z)),f(s.v(z)),attn_mask=(s.b[:,s.idx]+s.ball)[None]).transpose(1,2).reshape(B,L*L,-1).transpose(1,2).reshape(B,s.ma,L,L))
        V=torch.cat(P,1); Z=cm(s.A(y),V); loc=s.ws(y); c=x[:,:2*s.C]+s.up(torch.cat((Z,V,loc),1)); return torch.cat((c,x[:,2*s.C:]+s.sc(torch.cat((c,Z,V,loc),1))),1)
class Net(nn.Module):
    def __init__(s,arm,L,C,D=5,nin=31,S=32,R=3,H=4): super().__init__(); s.i=nn.Conv2d(nin,2*C+S,3,padding=1,padding_mode='circular'); s.bl=nn.ModuleList(Block(C,arm,L,R,H,S) for _ in range(D)); s.o=nn.Sequential(nn.GroupNorm(1,2*C+S),nn.Conv2d(2*C+S,2,1))
    def forward(s,x):
        x=s.i(x)
        for b in s.bl: x=b(x)
        return s.o(x)
WID={'static':10,'attn':24,'hybrid':16}
if __name__=='__main__':
    arm,L,d,p,seed,N,lr=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4]),int(sys.argv[5]),int(sys.argv[6]),float(sys.argv[7]); K=(d-1)//2; dev='mps'; torch.manual_seed(seed); net=Net(arm,L,WID[arm],nin=2*K+1); par=sum(q.numel() for q in net.parameters()); net=net.to(dev); op=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=1e-4); te,ft=zsample(1000,L,d,p,torch.Generator().manual_seed(9)); Xt=feat(ft,d,K).to(dev); B=192; T=N//B; t=time.time(); cur=[]; g=torch.Generator().manual_seed(50+seed)
    def ev():
        with torch.no_grad(): return torch.cat([net(Xt[k:k+250]) for k in range(0,1000,250)]).cpu()
    for i in range(T):
        op.param_groups[0]['lr']=lr*min(1,(i+1)/200)*(.5*(1+math.cos(math.pi*i/T))+.01); e,f=zsample(B,L,d,p,g); e,f=e.to(dev),f.to(dev); a=2*math.pi*f[:,None]*torch.arange(1,K+1,device=dev)[None,:,None,None]/d; x=torch.cat(((f>0).float()[:,None],torch.cos(a),torch.sin(a)),1); l=F.binary_cross_entropy_with_logits(net(x),(e==0).float()); op.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),1.); op.step()
        if (i+1)%(T//5)==0: cur.append(round(F.binary_cross_entropy_with_logits(ev(),(te==0).float()).item(),4)); print(arm,i+1,cur,f'{time.time()-t:.0f}s',flush=True)
    lo=ev(); torch.save(net.state_dict(),f'gpu_{arm}_{d}_{p}_{seed}.pt'); print(f'RESULT Z{d} L{L} p{p} {arm:6s} s{seed} par {par} samples {T*B} lr {lr} link CE {cur[-1]:.4f} DECODED {decode_all(lo,te,d):.3f} [{time.time()-t:.0f}s]',flush=True)
