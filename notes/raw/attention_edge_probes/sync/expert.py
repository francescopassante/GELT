# The expert's chain: hierarchical Monte Carlo that also learns the quality of every site and a two-scale inlier noise (Gibbs/EM inside the chain).
import sys,time
from classical import *
import mc2
from bayes_l import logl
def dens(d,sig): return torch.exp(logl(d,0.,sig))
def ledge(d,p,sig): g=.6*dens(d,sig*.75)+.4*dens(d,sig*2); return torch.log((1-p)*g+p),p/((1-p)*g+p)
def chain(U,A,Om,phi,sig,sweeps,seed=5):
    B,n=A.shape[:2]; phi=phi.clone(); acc=0; g=torch.Generator().manual_seed(seed); P=torch.full((B,n,n),.45); Af=A.float()
    for sw in range(sweeps):
        fr=min(1.,sw/(.6*sweeps)); T=1+3*(1-fr); ss=sig*(1+3*(1-fr))
        for i in range(n):
            m=mul(U[:,i],phi); mix=torch.rand(B,generator=g); pick=(torch.rand(B,n,generator=g)*A[:,i]).argmax(1); st=torch.where(mix<.4,sig/2,torch.full((B,),sig*1.5)); prop=torch.where((mix<.7)[:,None],nrm(mul(small(st,(B,),g),phi[:,i])),nrm(mul(small(torch.full((B,),sig),(B,),g),m[torch.arange(B),pick])))
            f=lambda q:(ledge((m*q[:,None]).sum(-1),P[:,i],ss)[0]*A[:,i]).sum(1)/T; ok=torch.log(torch.rand(B,generator=g))<f(prop)-f(phi[:,i]); phi[:,i]=torch.where(ok[:,None],prop,phi[:,i])
        if sw%3==0:
            d=(mul(U,phi[:,None].expand_as(U))*phi[:,:,None]).sum(-1); r=ledge(d,P,ss)[1]*Af; al=r.sum((1,2))/Af.sum((1,2)); b=(r.sum(2)+2*al[:,None])/(Af.sum(2)+2); P=(b[:,:,None]+b[:,None,:]-al[:,None,None]).clamp(.03,.97)
        if sw>=.75*sweeps: r=mul(dag(Om),phi); acc=acc+mul(phi,dag(nrm(r.sum(1)))[:,None])
    return nrm(acc)
if __name__=='__main__':
    torch.set_num_threads(1); kind,p,sig,sw=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4]); t=time.time(); U,A,Om,o=graphs(128,40,torch.Generator().manual_seed(1),kind,16,p,sig); c=mc2.start(U,A)
    a=err(chain(U,A,Om,c,sig,sw),Om); b=err(chain(U,A,Om,Om,sig,sw//2),Om); print(kind,p,sig,'EXPERT hierarchical MCMC',sw,'sweeps mean/median %.2f/%.2f'%(a[0].mean(),a[1].mean()),'| truth start %.2f/%.2f'%(b[0].mean(),b[1].mean()),f'[{time.time()-t:.0f}s]')
