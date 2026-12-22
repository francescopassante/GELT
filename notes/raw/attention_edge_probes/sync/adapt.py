# is there anything to gain from adapting to the graph's own noise law? sigma log-uniform in [.03,.4], p uniform in [.1,.6], unknown to every solver
from classical import *
torch.set_num_threads(1)
def D(seed,N):
    g=torch.Generator().manual_seed(seed); X=[]
    for b in range(N//8):
        s=.03*(.4/.03)**torch.rand((),generator=g).item(); p=.1+.5*torch.rand((),generator=g).item(); U,A,Om,o=graphs(8,40,g,'uniform',16,p,s); s2,_,_=cemp(U,A,(1,2,4)); X.append((U,A,Om,lap(U,A*torch.exp(-8*s2)+1e-6*A),torch.full((8,),s)))
    return [torch.cat(x) for x in zip(*X)]
def solve(U,A,phi,end,mad=None,true=None):
    sc=[1.6*(1/1.6)**0*(.9**0)]; 
    for k in range(8):
        m=mul(U,phi[:,None].expand_as(U)); r=2*torch.arccos((m*phi[:,:,None]).sum(-1).clamp(-1,1)); fr=(k+1)/8
        if true is not None: e=true*end
        elif mad is not None: q=torch.stack([torch.quantile(x[a],mad) for x,a in zip(r,A)]); e=(q*end).clamp(.03,1.5)
        else: e=torch.full((len(U),),end)
        s=(1.6**(1-fr))*(e**fr); 
        for _ in range(4): m=mul(U,phi[:,None].expand_as(U)); r=2*torch.arccos((m*phi[:,:,None]).sum(-1).clamp(-1,1)); w=A*torch.exp(-(r/s[:,None,None])**2/2); phi=nrm((w[...,None]*m).sum(2)+1e-9*phi)
    return phi
tr,te=D(777,128),D(1,256); sc=lambda d,**k:err(solve(d[0],d[1],d[3],k['end'],k.get('mad'),d[4] if 'true' in k else None),d[2])[0]
def best(L): v=[(torch.log(sc(tr,**k)).mean().item(),i) for i,k in enumerate(L)]; return L[min(v)[1]]
F=best([dict(end=e) for e in (.1,.15,.2,.3,.45,.6,.9)]); M=best([dict(end=e,mad=q) for e in (.5,1,1.5,2.5) for q in (.2,.3,.4)]); O=best([dict(end=e,true=1) for e in (1.5,2,2.5,3,4)])
g=lambda x:'mean %.2f geometric %.2f'%(x.mean(),torch.log(x).mean().exp()); print('fixed scale',F,g(sc(te,**F))); print('scale from the residuals',M,g(sc(te,**M))); print('true sigma known',O['end'],g(err(solve(te[0],te[1],te[3],end=O['end'],true=te[4]),te[2])[0]))
