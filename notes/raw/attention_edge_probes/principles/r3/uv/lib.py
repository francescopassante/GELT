import torch, math
from core import *
A0=(0.75,0.6,0.3)
class Smear(torch.nn.Module):
    """Same HYP support for all. static | gate2 | attn (yesterday's) | rob: one number kappa, staple weight ~ exp(kappa S.M/|M|) | gm: geometric median (IRLS), one number eps"""
    def __init__(s,mode,a=A0,k=None):
        super().__init__(); s.mode=mode
        s.a=torch.nn.Parameter(torch.logit(torch.tensor(a)))
        if mode in('gate2','attn'): s.g=torch.nn.Parameter(torch.zeros(3,6))
        if mode in('rob','gm'): s.k=torch.nn.Parameter(torch.tensor(k if k is not None else (1. if mode=='rob' else -1.)))
        s.minnorm=[]
    def out(s,X):
        if not s.training: s.minnorm.append(X.norm(dim=-1).flatten(1).min(1)[0].detach())
        return nrm(X)
    def comb(s,lev,U,S):
        n=S.shape[0]; al=torch.sigmoid(s.a[lev]); M=S.mean(0)
        if s.mode=='static': return s.out((1-al)*U+al*M)
        if s.mode=='rob':
            w=torch.softmax(s.k*(S*nrm(M)).sum(-1),0); return s.out((1-al)*U+al*(w[...,None]*S).sum(0))
        if s.mode=='gm':
            e=torch.exp(s.k); V=nrm((1-al)*U+al*M)
            for _ in range(4):
                w0=(1-al)/((U-V).norm(dim=-1)+e); w=al/n/((S-V).norm(dim=-1)+e); t=w0+w.sum(0)
                X=(w0/t)[...,None]*U+((w/t)[...,None]*S).sum(0); V=nrm(X)
            return s.out(X)
        g=s.g[lev]; su=(S*U).sum(-1); sm=(S*M).sum(-1); uu=(U*M).sum(-1); mm=(M*M).sum(-1)
        if s.mode=='attn':
            lo=torch.cat(((torch.log(1-al)+g[0]*uu+g[1]*mm)[None], torch.log(al/n)+g[2]*su+g[3]*sm),0)
            w=torch.softmax(lo,0); return s.out(w[0][...,None]*U+(w[1:][...,None]*S).sum(0))
        w0=(1-al)*(1+g[0]*uu+g[1]*mm); w=al/n*(1+g[2]*su+g[3]*sm+g[4]*su**2+g[5]*sm**2)
        return s.out(w0[...,None]*U+(w[...,None]*S).sum(0))
    def forward(s,U):
        A={};B={};R=range(D); s.minnorm=[]
        for m in R:
            for e in R:
                if e!=m: A[m,e]=s.comb(2,U[m],torch.stack(st(U[e],U[m],e,m)))
        for m in R:
            for n in R:
                if n!=m:
                    S=[]
                    for r in R:
                        if r not in (m,n):
                            e=6-m-n-r; S+=st(A[r,e],A[m,e],r,m)
                    B[m,n]=s.comb(1,U[m],torch.stack(S))
        return [s.comb(0,U[m],torch.stack(sum((st(B[n,m],B[m,n],n,m) for n in R if n!=m),()))) for m in R]
def ape(U,al,n):
    for _ in range(n): U=[nrm((1-al)*U[m]+al/6*staples(U,m)) for m in range(D)]
    return U
def qexp(v):
    t=v.norm(dim=-1,keepdim=True).clamp_min(1e-12); return torch.cat((torch.cos(t),torch.sin(t)*v/t),-1)
def stout(U,rho,n):       # also the Wilson flow by Euler steps, t = n rho
    for _ in range(n):
        N=[]
        for m in range(D):
            Om=mul(staples(U,m),dag(U[m])); N.append(nrm(mul(qexp(rho*Om[...,1:]),U[m])))
        U=N
    return U
def cloverQ(U):
    def lk(m,s): return U[m] if s>0 else dag(sh(U[m],m,-1))
    def leaf(m,a,n,b): # plaquette at x going a*m then b*n
        return mul(mul(lk(m,a),sh(lk(n,b),m,a)),dag(mul(lk(n,b),sh(lk(m,a),n,b))))
    f={}
    for m in range(D):
        for n in range(m+1,D):
            f[m,n]=(leaf(m,1,n,1)+leaf(n,1,m,-1)+leaf(m,-1,n,-1)+leaf(n,-1,m,1))[...,1:]/4
    q=(f[0,1]*f[2,3]).sum(-1)-(f[0,2]*f[1,3]).sum(-1)+(f[0,3]*f[1,2]).sum(-1)
    return q.flatten(1).sum(1)/(2*math.pi**2)
def smax(P,k=20.): return (torch.logsumexp(k*(1-P).flatten(1),1)/k).mean()
def loops(U,Rm=4):         # Re Tr W(R,T)/2 for R,T<=Rm, all planes: dict -> flat samples per cfg
    line={}
    for m in range(D):
        line[m,1]=U[m]
        for r in range(2,Rm+1): line[m,r]=mul(line[m,r-1],sh(U[m],m,r-1))
    W={}
    for R in range(1,Rm+1):
        for T in range(R,Rm+1):
            o=[]
            for m in range(D):
                for n in range(D):
                    if m!=n: o.append(mul(mul(line[m,R],sh(line[n,T],m,R)),dag(mul(line[n,T],sh(line[m,R],n,T))))[...,0].flatten(1))
            W[R,T]=torch.stack(o,1)
    return W
