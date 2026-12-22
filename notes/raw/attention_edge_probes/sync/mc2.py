# Classical adversary: Metropolis on the exact posterior (noise model known), annealed, from the classical start. Compared with the same chain started at the truth.
import sys,time
from classical import *
from bayes_l import logl
torch.set_num_threads(1); n=40; deg=16
def chain(U,A,Om,phi,p,sig,sweeps,anneal=True):
    B=U.shape[0]
    phi=phi.clone(); acc=0; g=torch.Generator().manual_seed(5)
    for sw in range(sweeps):
        fr=min(1.,sw/(.6*sweeps)); T=1+(3*(1-fr) if anneal else 0); ss=sig*(1+(4*(1-fr) if anneal else 0))
        for i in range(n):
            m=mul(U[:,i],phi); mix=torch.rand(B,generator=g); pick=(torch.rand(B,n,generator=g)*A[:,i]).argmax(1); st=torch.where(mix<.5,sig/2,torch.full((B,),sig*2)); prop=torch.where((mix<.75)[:,None],nrm(mul(small(st,(B,),g),phi[:,i])),nrm(mul(small(torch.full((B,),sig),(B,),g),m[torch.arange(B),pick])))   # local moves, or jump next to the frame a random neighbour proposes
            f=lambda q:(logl((m*q[:,None]).sum(-1),p,ss)*A[:,i]).sum(1)/T; ok=torch.log(torch.rand(B,generator=g))<f(prop)-f(phi[:,i]); phi[:,i]=torch.where(ok[:,None],prop,phi[:,i])
        if sw>=.75*sweeps: r=mul(dag(Om),phi); acc=acc+mul(phi,dag(nrm(r.sum(1)))[:,None])
    return nrm(acc)
def start(U,A): s2,_,_=cemp(U,A,(1,2,4)); return irls(U,A,lap(U,A*torch.exp(-8*s2)+1e-6*A),'welsch',[1.4*(.35/1.4)**(j/9) for j in range(10)],4)
if __name__=='__main__':
    kind,p0,s0=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]); t=time.time()
    if sys.argv[4]=='sweeps':
        U,A,Om,o=graphs(64,n,torch.Generator().manual_seed(1),kind,deg,p0,s0); c=start(U,A)
        print(kind,p0,'MCMC, true noise law: start %.1f'%err(c,Om)[0].mean(),' '.join('%d sweeps %.1f'%(k,err(chain(U,A,Om,c,p0,s0,k),Om)[0].mean()) for k in (12,25,50,100,200)),f'[{time.time()-t:.0f}s]')
    else:                       # noise law not known to the chain: best single (p, sigma) picked on tuning graphs
        U,A,Om,o=graphs(48,n,torch.Generator().manual_seed(777),kind,deg,p0,s0); c=start(U,A); R={(q,z):err(chain(U,A,Om,c,q,z,100),Om)[0].mean().item() for q in (.3,.45,.6) for z in (.12,.2,.3)}; q,z=min(R,key=R.get)
        U,A,Om,o=graphs(128,n,torch.Generator().manual_seed(1),kind,deg,p0,s0); c=start(U,A); a=err(chain(U,A,Om,c,q,z,400),Om); print(kind,p0,s0,'MCMC with one tuned law',(q,z),'400 sweeps TEST mean %.2f median %.2f'%(a[0].mean(),a[1].mean()),'start %.2f'%err(c,Om)[0].mean(),f'[{time.time()-t:.0f}s]')
