# Classical adversary: Metropolis on the exact posterior (noise model known), annealed, from the classical start. Compared with the same chain started at the truth.
import sys,time
from classical import *
from bayes_l import logl
torch.set_num_threads(1); p=float(sys.argv[1]); sig=.1; deg=16; n=40; B=64; sweeps=int(sys.argv[2])
g=torch.Generator().manual_seed(1); U,A,Om,out=graphs(B,n,g,'uniform',deg,p,sig); s2,_,_=cemp(U,A,(1,2,4)); c0=irls(U,A,lap(U,A*torch.exp(-8*s2)+1e-6*A),'welsch',[1.4*(.35/1.4)**(j/9) for j in range(10)],4)
def chain(phi,anneal):
    phi=phi.clone(); acc=0; g=torch.Generator().manual_seed(5)
    for sw in range(sweeps):
        fr=min(1.,sw/(.6*sweeps)); T=1+(3*(1-fr) if anneal else 0); ss=sig*(1+(4*(1-fr) if anneal else 0))
        for i in range(n):
            m=mul(U[:,i],phi); mix=torch.rand(B,generator=g); pick=(torch.rand(B,n,generator=g)*A[:,i]).argmax(1); st=torch.where(mix<.5,sig/2,torch.full((B,),sig*2)); prop=torch.where((mix<.75)[:,None],nrm(mul(small(st,(B,),g),phi[:,i])),nrm(mul(small(torch.full((B,),sig),(B,),g),m[torch.arange(B),pick])))   # local moves, or jump next to the frame a random neighbour proposes
            f=lambda q:(logl((m*q[:,None]).sum(-1),p,ss)*A[:,i]).sum(1)/T; ok=torch.log(torch.rand(B,generator=g))<f(prop)-f(phi[:,i]); phi[:,i]=torch.where(ok[:,None],prop,phi[:,i])
        if sw>=.75*sweeps: r=mul(dag(Om),phi); acc=acc+mul(phi,dag(nrm(r.sum(1)))[:,None])
    ll=(logl((mul(U,phi[:,None].expand_as(U))*phi[:,:,None]).sum(-1),p,sig)*A).sum((1,2))/2; return nrm(acc),ll
t=time.time(); a,la=chain(c0,True); ta=time.time()-t; b,lb=chain(Om,False)
print(f'p {p} sweeps {sweeps}: classical start {err(c0,Om)[0].mean():.1f} -> annealed MCMC {err(a,Om)[0].mean():.1f} (median {err(a,Om)[1].mean():.1f}) | truth start {err(b,Om)[0].mean():.1f} | log-posterior MCMC - truth chain {(la-lb).mean():.1f} (graphs below by >5: {((la-lb)<-5).float().mean():.2f}, above by >5: {((la-lb)>5).float().mean():.2f}) [{ta:.0f}s for 64 graphs]',flush=True)
