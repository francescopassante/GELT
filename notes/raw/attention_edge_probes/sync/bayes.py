# Bayes-optimal error by posterior sampling started at the truth (an exact posterior sample), against the tuned classical arms.
import sys,time
from classical import *
torch.set_num_threads(1); ps=[float(x) for x in sys.argv[1].split(',')]; sig=float(sys.argv[2]); deg=int(sys.argv[3]); n=40; B=64
def logl(d,p,sig):      # d=<phi_i,U_ij phi_j>; density w.r.t. Haar of (1-p) small(sig) + p Haar
    th=2*torch.arccos(d.clamp(-1+1e-7,1-1e-7)); g=math.sqrt(2/math.pi)*4*math.pi/ (sig**3) *torch.exp(-th**2/(2*sig**2))*(th/2/torch.sin(th/2).clamp_min(1e-4))**2 ; return torch.log((1-p)*g+p)
for p in ps:
    t=time.time(); g=torch.Generator().manual_seed(1); U,A,Om,out=graphs(B,n,g,'uniform',deg,p,sig); phi=Om.clone(); acc=torch.zeros_like(phi); num=0; ar=0
    for sw in range(260):
        for i in range(n):
            m=mul(U[:,i],phi); mix=torch.rand(B,generator=g); s=torch.where(mix<.5,sig/2,torch.where(mix<.8,sig*2,torch.full((B,),1.2))); prop=nrm(mul(small(s,(B,),g),phi[:,i]))
            f=lambda q:(logl((m*q[:,None]).sum(-1),p,sig)*A[:,i]).sum(1); ok=torch.log(torch.rand(B,generator=g))<f(prop)-f(phi[:,i]); phi[:,i]=torch.where(ok[:,None],prop,phi[:,i]); ar+=ok.float().mean().item()
        if sw>=60:       # align the sample globally to the truth (global rotation is unobservable), accumulate the posterior mean frame
            r=mul(dag(Om),phi); G=nrm(r.sum(1)); acc+=mul(phi,dag(G)[:,None]); num+=1
    est=nrm(acc); s2,_,_=cemp(U,A,(1,2,4)); I={'spec':lap(U,A.float()),'c8':lap(U,A*torch.exp(-8*s2)+1e-6*A)}
    sch=lambda a,b,k:[a*(b/a)**(j/(k-1)) for j in range(k)]; C=[irls(U,A,I[i],kd,sch(a,b,10),4) for i in I for kd in('welsch','gm') for a,b in((1.4,.35),(2.,.35),(3.,.2))]
    O=torch.stack([(A*torch.exp(-(2*torch.arccos((mul(U,c[:,None].expand_as(U))*c[:,:,None]).sum(-1).clamp(-1,1))/.35)**2/2)).sum((1,2)) for c in C]); E=torch.stack([err(c,Om)[0] for c in C]); pick=E[O.argmax(0),torch.arange(B)]
    print(f'deg {deg} sig {sig} p {p}: BAYES {err(est,Om)[0].mean():.1f}  best classical single {E.mean(1).min():.1f}  12 starts {pick.mean():.1f}  spectral {err(I["spec"],Om)[0].mean():.1f}  acc {ar/260/n:.2f} [{time.time()-t:.0f}s]',flush=True)
