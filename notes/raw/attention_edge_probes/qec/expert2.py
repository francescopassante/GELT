# The expert's rule: for every link count ALL non-backtracking alternative paths (length 3,5,7) whose holonomy agrees with it, weighted by the current
# reliability of their links; logistic fit; iterate. Exact dynamic programming in the covering space (site, direction, group element).
import sys,time
from zd import *
from zmc import mc
def hide(e,L,d,g):
    B=len(e); h=torch.randint(d,(B,L,L),generator=g); a=torch.stack((e[:,0]+h-torch.roll(h,-1,1),e[:,1]+h-torch.roll(h,-1,2)),1); a[:,0,0,:]+=torch.randint(d,(B,1),generator=g); a[:,1,:,0]+=torch.randint(d,(B,1),generator=g); return a%d
def features(U,r,d,kmax=7):                      # U,r: (B,2,L,L) -> consistent and total weight per link and length
    B,_,L,_=U.shape; N=L*L; idx=torch.arange(N).reshape(L,L); nb=[torch.roll(idx,-1,0).ravel(),torch.roll(idx,-1,1).ravel(),torch.roll(idx,1,0).ravel(),torch.roll(idx,1,1).ravel()]
    u=U.reshape(B,2,N); w=r.reshape(B,2,N); hop=[u[:,0],u[:,1],(-u[:,0][:,nb[2]])%d,(-u[:,1][:,nb[3]])%d]; ww=[w[:,0],w[:,1],w[:,0][:,nb[2]],w[:,1][:,nb[3]]]      # step dir from y
    out=[]; ar=torch.arange(d)
    for m in (0,1):
        S=torch.zeros(B,N,4,N,d); x=torch.arange(N)                       # source x, last dir, site, holonomy
        for v in range(4):
            if v!=m: S[torch.arange(B)[:,None],x[None],v,nb[v][None].expand(B,N),hop[v]]=ww[v]
        F_=[]
        for k in range(2,kmax+1):
            T=torch.zeros_like(S); tot=S.sum(2)
            for v in range(4):
                a=(tot-S[:,:,(v+2)%4])*ww[v][:,None,:,None]; a=torch.gather(a,3,((ar[None,None]-hop[v][:,:,None])%d)[:,None].expand(B,N,N,d)); T[:,:,v]=a[:,:,nb[(v+2)%4]]
            S=T
            if k%2==1:
                e=S.sum(2)-S[:,:,m]; y=nb[m]; q=e[:,x,y]; F_+= [torch.gather(q,2,u[:,m][:,:,None])[:,:,0],q.sum(-1)]     # arrive at x+m not along the link itself
        out.append(torch.stack(F_,-1))
    return torch.stack(out,1).reshape(B,2,L,L,-1)
def design(X,d): c,t=X[...,0::2],X[...,1::2]; ex=t/d; return torch.cat((torch.log1p(5*c),torch.log1p(t),torch.log((c+.05)/(ex+.05)),(c>.02).float()),-1)
def fit(X,y):
    mu,sd=X.flatten(0,-2).mean(0),X.flatten(0,-2).std(0)+1e-6; q=(X-mu)/sd; net=nn.Sequential(nn.Linear(X.shape[-1],24),nn.GELU(),nn.Linear(24,1)); op=torch.optim.Adam(net.parameters(),lr=1e-2)
    for i in range(300): j=torch.randint(len(q),(64,)); l=F.binary_cross_entropy_with_logits(net(q[j])[...,0],y[j]); op.zero_grad(); l.backward(); op.step()
    return lambda Z:net((Z-mu)/sd)[...,0].detach()
if __name__=='__main__':
    torch.set_num_threads(2); NT,NE,BS=int(sys.argv[5]),int(sys.argv[6]),int(sys.argv[7]); L,d,p,its=int(sys.argv[1]),int(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4]); torch.manual_seed(0); g=torch.Generator().manual_seed(77); tr,_=zsample(NT,L,d,p,g); te,ft=zsample(NE,L,d,p,torch.Generator().manual_seed(9)); U,V=hide(tr,L,d,g),hide(te,L,d,g); r=torch.full(tr.shape,1-p); s=torch.full(te.shape,1-p); t=time.time()
    f=lambda A,q:torch.cat([features(A[i:i+BS],q[i:i+BS],d) for i in range(0,len(A),BS)])
    for it in range(its):
        X,Z=design(f(U,r),d),design(f(V,s),d); m=fit(X,(tr==0).float()); lr_,ls=m(X),m(Z); r,s=torch.sigmoid(lr_),torch.sigmoid(ls); print(f'Z{d} L{L} p{p} EXPERT pass {it+1}: link CE {F.binary_cross_entropy_with_logits(ls,(te==0).float()).item():.4f} DECODED {decode_all(ls,te,d):.3f} [{time.time()-t:.0f}s]',flush=True)
