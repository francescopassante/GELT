# Z_d gauge theory with quenched disorder: each link carries a random non-trivial element with probability p. Per-link question: is this link good?
# Correction by the cheapest non-contractible loop in each direction under -log P(good); success when both loops carry no net error (exact, truth only).
import sys,time,heapq
from tc import *
def zsample(B,L,d,p,g):
    e=(torch.rand(B,2,L,L,generator=g)<p)*torch.randint(1,d,(B,2,L,L),generator=g); R=lambda a,m:torch.roll(a,-1,1+m)
    return e,(e[:,0]+R(e[:,1],0)-R(e[:,0],1)-e[:,1])%d
def feat(f,d,K=8): a=2*math.pi*f[:,None]*torch.arange(1,K+1)[None,:,None,None]/d; return torch.cat(((f>0).float()[:,None],torch.cos(a),torch.sin(a)),1)
def loops(cost,e,d):                            # cost,e: (2,L,L) numpy; min-cost loop winding once along each axis on the L x L torus
    L=e.shape[1]; ok=True
    for m in (0,1):
        best=(1e9,1)
        for s0 in range(L):
            src=(0,s0) if m==0 else (s0,0); D={(src,0):0.}; Q=[(0.,src,0,0)]                     # state: site, winding along m (0..1), accumulated error
            while Q:
                c,x,w,h=heapq.heappop(Q)
                if c>D.get((x,w),1e9)+1e-12: continue
                if c>=best[0]: break
                if x==src and w==1: best=(c,h%d); break
                for mu in (0,1):
                    for sg in (1,-1):
                        y=list(x); y[mu]=(y[mu]+sg)%L; y=tuple(y); lk=x if sg==1 else y; w2=w+(sg if (mu==m and ((sg==1 and y[mu]==0) or (sg==-1 and x[mu]==0))) else 0)
                        if w2<0 or w2>1: continue
                        c2=c+cost[mu][lk]; 
                        if c2<D.get((y,w2),1e9): D[y,w2]=c2; heapq.heappush(Q,(c2,y,w2,h+sg*int(e[mu][lk])))
        ok&=best[1]==0
    return ok
def decode_all(lo,e,d): import numpy as np; c=F.softplus(-lo).numpy()+1e-3; e=e.numpy(); return np.mean([loops(c[i],e[i],d) for i in range(len(e))])
class Wrap(nn.Module):
    def __init__(s,arm,L,nin,C=None):
        super().__init__(); s.net=Conv(C or 40,5) if arm=='conv' else Attn(C or 56,5,L,local=(arm=='hybrid')); s.net.i=nn.Conv2d(nin,C or (40 if arm=='conv' else 56),3,padding=1,padding_mode='circular')
        if arm=='conv': s.net.o=nn.Conv2d(C or 40,2,1)
        else: s.net.o=nn.Linear(C or 56,2)
        s.arm=arm
    def forward(s,x):
        if s.arm=='conv': return s.net(x)
        B,L=len(x),s.net.L; out=s.net.o; s.net.o=nn.Identity(); y=Attn.forward.__wrapped__(s.net,x) if hasattr(Attn.forward,'__wrapped__') else run(s.net,x); s.net.o=out; return out(F.gelu(y)).transpose(1,2).reshape(B,2,L,L)
def run(s,x):
    B,L=len(x),s.L; x=s.i(x).flatten(2).transpose(1,2)
    for k in range(len(s.q)):
        y=s.n[2*k](x); q,K,v=s.q[k](y).reshape(B,L*L,3,s.H,-1).permute(2,0,3,1,4); x=x+s.p[k](F.scaled_dot_product_attention(q,K,v,attn_mask=s.r[k][:,s.idx][None]).transpose(1,2).reshape(B,L*L,-1))
        if s.c is not None: x=x+s.c[k](x.transpose(1,2).reshape(B,-1,L,L)).flatten(2).transpose(1,2)
        x=x+s.m[k](s.n[2*k+1](x))
    return x
def certify(e,f,d):                              # simple rule: number of trivial loops (1x1,1x2,2x1,2x2) through each link -> logistic regression features
    R=lambda a,m,k=1:torch.roll(a,-k,1+m); S=lambda a,m,k=1:torch.roll(a,k,1+m); P=f; out=[]
    ones=(P==0).float(); a=(P+R(P,0))%d==0; b=(P+R(P,1))%d==0; c=(P+R(P,0)+R(P,1)+R(R(P,0),1))%d==0; a,b,c=a.float(),b.float(),c.float()
    l0=[ones+S(ones,1), a+S(a,0)+S(a,1)+S(S(a,0),1), b+S(b,1,2), c+S(c,0)+S(c,1,2)+S(S(c,0),1,2)]; l1=[ones+S(ones,0), b+S(b,1)+S(b,0)+S(S(b,1),0), a+S(a,0,2), c+S(c,1)+S(c,0,2)+S(S(c,1),0,2)]
    inner0=(b*((P!=0).float()))+S(b,1)*((P!=0).float()); inner1=(a*((P!=0).float()))+S(a,0)*((P!=0).float())       # adjacent fluxes that cancel across the link
    x0=((P+S(P,1))%d==0).float()*(P!=0); x1=((P+S(P,0))%d==0).float()*(P!=0); return torch.stack((torch.stack(l0+[x0],1),torch.stack(l1+[x1],1)),1)   # B,2,5,L,L
if __name__=='__main__':
    torch.set_num_threads(1); arm,L,d,p,seed,secs,lr=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4]),int(sys.argv[5]),float(sys.argv[6]),float(sys.argv[7]); torch.manual_seed(seed); g=torch.Generator().manual_seed(50+seed); te,ft=zsample(400,L,d,p,torch.Generator().manual_seed(9)); t=time.time(); i=0
    if arm=='rule':
        X,fx=zsample(4000,L,d,p,g); Q=F.one_hot(certify(X,fx,d).long().clamp(max=4),5)[...,1:].float().movedim(2,-1).flatten(-2); w=torch.zeros(Q.shape[-1]+1,requires_grad=True); y=(X==0).float(); op=torch.optim.LBFGS([w],max_iter=60)
        Qf=lambda q:q@w[:-1]+w[-1]
        def cl(): op.zero_grad(); l=F.binary_cross_entropy_with_logits(Qf(Q),y); l.backward(); return l
        Q=Q.movedim(-1,-1); op.step(cl); lo=Qf(F.one_hot(certify(te,ft,d).long().clamp(max=4),5)[...,1:].float().movedim(2,-1).flatten(-2)).detach(); par=len(w)
    elif arm=='oracle': lo=torch.where(te==0,8.,-8.); par=0
    else:
        net=Wrap(arm,L,17); par=sum(q.numel() for q in net.parameters()); op=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=1e-4)
        while time.time()-t<secs:
            fr=(time.time()-t)/secs; op.param_groups[0]['lr']=lr*min(1,(i+1)/100)*(.5*(1+math.cos(math.pi*fr))+.01); e,f=zsample(64,L,d,p,g); l=F.binary_cross_entropy_with_logits(net(feat(f,d)),(e==0).float()); op.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),1.); op.step(); i+=1
        with torch.no_grad(): lo=torch.cat([net(feat(ft[k:k+100],d)) for k in range(0,400,100)])
    ce=F.binary_cross_entropy_with_logits(lo,(te==0).float()).item(); print(f'Z{d} L{L} p{p} {arm:6s} s{seed} par {par} steps {i} link CE {ce:.4f} DECODED {decode_all(lo,te,d):.3f} [{time.time()-t:.0f}s]',flush=True)
