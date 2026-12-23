# Real thermal 3D gauge fields (no net): colour pairs are created at one site and separated by a random walk of h hops in the
# thermal field; the reader transports with GELT's shortest-path average. N candidates per site. Gap softmax - static vs beta.
import torch, sys, time, itertools
from core import mul, dag
from dg import run, P
torch.set_num_threads(2); name=sys.argv[1]; betas=[float(b) for b in sys.argv[2].split(',')]; L=12; N=12; M=6000
gen=torch.Generator().manual_seed(1)
def hop(U,b,x,q,mu,s):      # q: transporter origin->x ; returns the one to x+s*mu
    y=x.clone(); y[:,mu]=(y[:,mu]+s)%L; UU=torch.stack(U)
    lk=UU[mu,b,x[:,0],x[:,1],x[:,2]] if s>0 else dag(UU[mu,b,y[:,0],y[:,1],y[:,2]])
    return y, mul(q,lk)
def ad(q,v):                # rotate v by the unit(ish) quaternion q: q v q^dag
    z=torch.zeros_like(v[...,:1]); return mul(mul(q,torch.cat([z,v],-1)),dag(q))[...,1:]
def walk(U,b,x,steps):
    q=torch.zeros(len(b),4); q[:,0]=1
    for mu,s,on in steps:
        y,q2=hop(U,b,x,q,mu,s); x=torch.where(on[:,None],y,x); q=torch.where(on[:,None],q2,q)
    return x,q
for beta in betas:
    t0=time.time(); U=[u.float() for u in run(name,beta,L=L,B=4,n=120,start='cold')]
    p=torch.stack([P(U,0,1),P(U,0,2),P(U,1,2)])[...,0]
    out=[]
    for h in (2,6):
        b=torch.randint(4,(M,),generator=gen); x0=torch.randint(L,(M,3),generator=gen)
        mus=torch.randint(3,(M,h),generator=gen); ss=torch.randint(2,(M,h),generator=gen)*2-1
        steps=[(m,s,(mus[:,k]==m)&(ss[:,k]==s)) for k in range(h) for m in range(3) for s in (1,-1)]
        x1,q=walk(U,b,x0.clone(),steps)
        d=torch.zeros(M,3,dtype=torch.long); d.scatter_add_(1,mus,ss)
        keep=d.abs().sum(1)>0; T=0       # shortest-path average over the axis orderings (a subset of GELT's DP)
        for perm in itertools.permutations(range(3)):
            st=[(m,s,(d[:,m]*s)>k) for m in perm for s in (1,-1) for k in range(h)]
            xe,t=walk(U,b,x0.clone(),st); T=T+t/6
        n=torch.randn(M,3,generator=gen); n=n/n.norm(dim=1,keepdim=True)
        ny=ad(dag(q),n); c=(n*ad(T,ny)).sum(1)[keep]          # partner's transported overlap; |T|^2 weights it
        m=len(c); w=(T**2).sum(1)[keep]                        # reliability of the averaged transporter
        cd=(2*torch.rand(m,N-1,generator=gen)-1)*w[torch.randint(m,(m,N-1),generator=gen)]
        C=torch.cat([c[:,None],cd],1); s=torch.randint(2,(m,N),generator=gen).float()*2-1; y=s[:,0]
        z=(C*s).sum(1); st=1-((y-z*(y@z)/(z@z))**2).mean()
        at=max((1-((y-g*((k*C).softmax(1)*s).sum(1))**2).mean()).item() for k in (0.,1,2,4,8,16,32,64) for g in (.3,.6,.8,1.))
        out.append(f'h={h}: overlap {c.mean():.2f} static {st:.2f} attention {at:.2f} gap {at-st:+.2f}')
    print(f'{name} beta {beta:5.2f} plaq {p.mean():.3f} flux density {(p<1-1e-3).float().mean():.3f} | '+' | '.join(out)+f'  [{time.time()-t0:.0f}s]',flush=True)
