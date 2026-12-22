import torch, math
from core import *
A0=(0.75,0.6,0.3)
class Smear(torch.nn.Module):
    """HYP block; mode: static | gate1 | gate2 (polynomial gates) | attn. Same support for all."""
    def __init__(s,mode,a=A0):
        super().__init__(); s.mode=mode
        s.a=torch.nn.Parameter(torch.logit(torch.tensor(a)))
        s.g=torch.nn.Parameter(torch.zeros(3,6))
    def comb(s,lev,U,S):              # S (n,...,4)
        n=S.shape[0]; al=torch.sigmoid(s.a[lev]); g=s.g[lev]
        if s.mode=='static': return nrm((1-al)*U+al*S.mean(0))
        M=S.mean(0)
        su=(S*U).sum(-1); sm=(S*M).sum(-1); uu=(U*M).sum(-1); mm=(M*M).sum(-1)
        if s.mode=='attn':
            lo=torch.cat(((torch.log(1-al)+g[0]*uu+g[1]*mm)[None], torch.log(al/n)+g[2]*su+g[3]*sm),0)
            w=torch.softmax(lo,0); return nrm(w[0][...,None]*U+(w[1:][...,None]*S).sum(0))
        w0=(1-al)*(1+g[0]*uu+g[1]*mm); w=al/n*(1+g[2]*su+g[3]*sm)
        if s.mode=='gate2': w=w+al/n*(g[4]*su**2+g[5]*sm**2)
        return nrm(w0[...,None]*U+(w[...,None]*S).sum(0))
    def forward(s,U):
        A={};B={};R=range(D)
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
def loss(V,obj):
    P=plaq(V)
    if obj=='mean': return (1-P).mean()
    if obj=='min':                      # smooth max of 1-P per configuration (HYP's own criterion)
        k=20.; return (torch.logsumexp(k*(1-P).flatten(1),1)/k).mean()
def stats(V):
    P=plaq(V); f=P.flatten(1)
    return dict(one_minus=(1-P).mean().item(),minP=f.min(1)[0].mean().item(),q001=f.quantile(0.001,dim=1).mean().item(),frac_half=(f<0.5).float().mean().item())
