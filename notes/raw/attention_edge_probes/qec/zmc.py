# Annealed Monte Carlo on the error field itself: vertex moves keep the fluxes, line moves change the homology class. Marginal P(link good) -> same decoder.
import sys,time
from zd import *
import numpy as np
def mc(e0,f,d,p,sweeps,g,T0=3.,avg=.4):
    B,_,L,_=e0.shape; e=e0.clone(); K=math.log((1-p)*(d-1)/p); par=(torch.arange(L)[:,None]+torch.arange(L)[None])%2; R=lambda a,m:torch.roll(a,1,1+m); acc=torch.zeros(e.shape); n=0
    for t in range(sweeps):
        fr=min(1.,t/((1-avg)*sweeps)); T=T0*(1-fr)+1*fr; b=K/T
        for q in (0,1):                                  # vertex x: out-links e_mu(x)+g, in-links e_mu(x-mu)-g
            o=torch.stack((e[:,0],e[:,1],-R(e[:,0],0),-R(e[:,1],1)),1)%d; cand=torch.cat((torch.zeros(B,1,L,L,dtype=torch.long),(-o)%d,torch.randint(0,d,(B,1,L,L),generator=g)),1)     # make one adjacent link good, stay, or random
            good=((o[:,None]+cand[:,:,None])%d==0).sum(2).float()*b; good[:,-1]-=math.log(4.)
            dup=(cand[:,:,None]==cand[:,None]).float().sum(2); lw=good-torch.log(dup); c=(lw-torch.log(-torch.log(torch.rand(lw.shape,generator=g).clamp(1e-9,1-1e-7)))).argmax(1); h=torch.gather(cand,1,c[:,None])[:,0]*(par==q)
            e=torch.stack(((e[:,0]+h-torch.roll(h,-1,1))%d,(e[:,1]+h-torch.roll(h,-1,2))%d),1)
        for m in (0,1):                                  # shift every m-link on one line x_m = c by g
            c=torch.randint(L,(1,)).item() if False else t%L; row=e[:,m,c,:] if m==0 else e[:,m,:,c]; pick=torch.randint(L,(B,1),generator=g); s=(-torch.gather(row,1,pick))%d; new=(row+s)%d; dl=((new==0).sum(1)-(row==0).sum(1)).float()*b; ac=(torch.rand(B,generator=g)<torch.exp(dl.clamp(max=0)))[:,None]; row=torch.where(ac,new,row)
            if m==0: e[:,m,c,:]=row
            else: e[:,m,:,c]=row
        if fr>=1: acc+=(e==0); n+=1
    return acc/n,e
if __name__=='__main__':
    torch.set_num_threads(1); L,d,p,sw=int(sys.argv[1]),int(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4]); g=torch.Generator().manual_seed(3); e,f=zsample(400,L,d,p,torch.Generator().manual_seed(9)); t=time.time()
    # hide the truth: random gauge shift and random homology, same fluxes
    h=torch.randint(d,(400,L,L),generator=g); e0=torch.stack((e[:,0]+h-torch.roll(h,-1,1),e[:,1]+h-torch.roll(h,-1,2)),1); e0[:,0,0,:]+=torch.randint(d,(400,1),generator=g); e0[:,1,:,0]+=torch.randint(d,(400,1),generator=g); e0%=d
    R=lambda a,m:torch.roll(a,-1,1+m); assert ((e0[:,0]+R(e0[:,1],0)-R(e0[:,0],1)-e0[:,1]-f)%d==0).all()
    P,_=mc(e0,f,d,p,sw,g); t1=time.time()-t; ce=F.binary_cross_entropy(P.clamp(.01,.99),(e==0).float()).item(); lo=torch.logit(P.clamp(1e-3,1-1e-3)); Pt,_=mc(e,f,d,p,sw,g,T0=1.); print(f'Z{d} L{L} p{p} MC {sw} sweeps: link CE {ce:.4f} DECODED {decode_all(lo,e,d):.3f} ({t1/400*1000:.0f} ms/conf) | started at the truth: CE {F.binary_cross_entropy(Pt.clamp(.01,.99),(e==0).float()).item():.4f} DECODED {decode_all(torch.logit(Pt.clamp(1e-3,1-1e-3)),e,d):.3f}',flush=True)
