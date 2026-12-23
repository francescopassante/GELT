# arms: attn (softmax content + rel bias) | frozen (rel bias only) | conv (dilated gated) | graph (frozen + hand mask "same site") 
import sys,pickle,time,math,numpy as np,torch,torch.nn as nn,torch.nn.functional as F
torch.set_num_threads(2)
arm=sys.argv[1]; BUD=float(sys.argv[2]); seed=int(sys.argv[3]) if len(sys.argv)>3 else 0
torch.manual_seed(seed); np.random.seed(seed)
data=pickle.load(open("data.pkl","rb")); D=torch.tensor([[1,0],[0,1],[-1,0],[0,-1]])
def pts(X): return torch.cat([torch.zeros(len(X),1,2,dtype=torch.long),D[X].cumsum(1)[:,:-1]],1)
def revis(X):
    p=pts(X); c=((p[:,:,None]==p[:,None]).all(-1)).sum((1,2))-X.shape[1]; return c//2
P=16; ks=torch.arange(1,8)*2*math.pi/P
def feats(X,shift):
    p=pts(X); c=p.float().mean(1,keepdim=True); q=(p+shift)[...,None]*ks
    return torch.cat([F.one_hot(X,4).float(),(p-c)/3,torch.sin(q).flatten(2),torch.cos(q).flatten(2)],-1)
NF=4+2+28; RB=8
class Mix(nn.Module):
    def __init__(s,d,h):
        super().__init__(); s.h=h; s.d=d
        if arm=="conv":
            s.c=nn.ModuleList([nn.Conv1d(d,2*d,5,padding=2*q,dilation=q,padding_mode="circular") for q in (1,)]); return
        s.v=nn.Linear(d,2*d); s.o=nn.Linear(d,d); s.b=nn.Parameter(torch.randn(h,2*RB+1)*.5)
        if arm=="attn": s.q=nn.Linear(d,d); s.k=nn.Linear(d,d)
    def forward(s,x,same):
        B,n,d=x.shape
        if arm=="conv":
            return F.glu(s.c[0](x.transpose(1,2)),1).transpose(1,2)
        i=torch.arange(n); r=(i[None]-i[:,None]+n//2)%n-n//2; b=s.b[:,(r.clamp(-RB,RB)+RB)]
        a=b[None].expand(B,-1,-1,-1)
        if arm=="attn":
            q,k=(f(x).view(B,n,s.h,-1).transpose(1,2) for f in (s.q,s.k)); a=a+q@k.transpose(-1,-2)/math.sqrt(d/s.h)
        if arm=="graph":   # half of the heads see only the other strands at the same site
            m=torch.zeros(B,s.h,n,n,dtype=torch.bool); m[:,:s.h//2]=~same[:,None]; a=a.masked_fill(m,-1e9)
        a=a.softmax(-1); v=s.v(x).view(B,n,s.h,-1).transpose(1,2)
        return s.o(F.glu((a@v).transpose(1,2).reshape(B,n,-1),-1))
class Net(nn.Module):
    def __init__(s,d,L,h=4):
        super().__init__(); s.i=nn.Linear(NF,d)
        s.m=nn.ModuleList([Mix(d,h) for _ in range(L)]); s.f=nn.ModuleList([nn.Sequential(nn.LayerNorm(d),nn.Linear(d,2*d),nn.GELU(),nn.Linear(2*d,d)) for _ in range(L)])
        s.n=nn.ModuleList([nn.LayerNorm(d) for _ in range(L)]); s.r=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d),nn.GELU(),nn.Linear(d,1))
    def forward(s,X,shift):
        p=pts(X); eq=(p[:,:,None]==p[:,None]).all(-1); same=eq&~torch.eye(X.shape[1],dtype=torch.bool)
        same=same|(torch.eye(X.shape[1],dtype=torch.bool)&~same.any(-1,keepdim=True))
        x=s.i(feats(X,shift))
        for m,f,n in zip(s.m,s.f,s.n): x=x+m(n(x),same); x=x+f(x)
        return s.r(x.mean(1)*X.shape[1]/8)[:,0]      # extensive pooling, then log W
W={"attn":32,"frozen":36,"graph":36,"conv":24}; net=Net(W[arm],4)
np_=sum(p.numel() for p in net.parameters())
S={n:(torch.tensor(X),torch.tensor(Y,dtype=torch.float32),torch.tensor(H)) for n,(X,Y,H) in data.items()}
tr=[(S[n][0][:-1000],S[n][1][:-1000]) for n in (12,14,16)]; w_=np.array([len(t[1]) for t in tr],float); w_/=w_.sum()
lr=3e-3; opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=1e-3); t0=time.time(); st=0
mu,sd=tr[-1][1].mean(),tr[-1][1].std()
while time.time()-t0<BUD:
    fr=(time.time()-t0)/BUD
    for g in opt.param_groups: g["lr"]=lr*min(1,(st+1)/100)*.5*(1+math.cos(math.pi*fr))
    X,Y=tr[np.random.choice(3,p=w_)]; i=torch.randint(len(Y),(192,)); X=X[i]
    X=torch.roll(X,int(np.random.randint(X.shape[1])),1); X=(X+int(np.random.randint(4)))%4
    if np.random.rand()<.5: X=(-X)%4
    l=F.mse_loss(net(X,torch.randint(P,(len(X),1,2))),(Y[i]-mu)/sd); opt.zero_grad(); l.backward()
    nn.utils.clip_grad_norm_(net.parameters(),1.); opt.step(); st+=1
print(arm,"params",np_,"steps",st,"seed",seed)
net.eval()
with torch.no_grad():
    for n in (14,16,20,24):
        X,Y,H=S[n]; X,Y,H=X[-1000:],Y[-1000:],H[-1000:]
        pr=torch.stack([net(X,torch.randint(P,(len(X),1,2))) for _ in range(4)]).mean(0)*sd+mu
        rv=revis(X); hard=rv>=2
        # classical "abelian" baseline: exact function of the winding histogram = product of w_k^{N_k}
        from gen import w
        ab=torch.tensor(np.prod([w(k+1)**H[:,k].numpy() for k in range(5)],0),dtype=torch.float32)
        g=lambda p,m: 1-((p-Y)[m]**2).mean().item()/Y[m].var().item(); al=torch.ones_like(hard)
        print(f"n={n} R2 all {g(pr,al):.4f} hard {g(pr,hard):.4f} rmse {((pr-Y)**2).mean().sqrt():.4f} | winding-product R2 all {g(ab,al):.4f} hard {g(ab,hard):.4f} | frac hard {hard.float().mean():.2f}",flush=True)
