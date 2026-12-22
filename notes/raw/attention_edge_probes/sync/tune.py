# strongest classical arm: graduated non-convexity IRLS, every knob tuned on its own 64 graphs, scored on the test graphs
import sys,time,itertools
from classical import *
torch.set_num_threads(2); kind,p,sig=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]); t=time.time()
def inits(seed,N):
    U,A,Om,out=graphs(N,40,torch.Generator().manual_seed(seed),kind,16,p,sig); s,_,_=cemp(U,A,(1,2,4,8,16)); s2,_,_=cemp(U,A,(1,2,4))
    I={'spec':lap(U,A.float()),'cemp20':lap(U,A*torch.exp(-20*s)+1e-6*A),'cemp8':lap(U,A*torch.exp(-8*s2)+1e-6*A)}; return U,A,Om,out,I
tr,te=inits(777,64),inits(1,128)
def sched(a,b,k): return [a*(b/a)**(i/(k-1)) for i in range(k)]
def run(D,i,kd,a,b,k,it): U,A,Om,out,I=D; return irls(U,A,I[i],kd,sched(a,b,k),it)
best={}
for i in ('spec','cemp20','cemp8'):
    for kd in ('welsch','gm'):
        for a in (3.,2.,1.4,1.):
            for b in (.2,.35,.5,.8):
                e=err(run(tr,i,kd,a,b,5,4),tr[2])[0].mean().item()
                if e<best.get((i,kd),(99,))[0]: best[i,kd]=(e,a,b)
top=min(best,key=lambda q:best[q][0]); e,a,b=best[top]
for k,it in ((5,4),(10,4),(10,10)): print(kind,p,sig,'tuned',top,'scales %.1f->%.2f'%(a,b),k,it,'TEST mean %.2f median %.2f'%tuple(x.mean().item() for x in err(run(te,*top,a,b,k,it),te[2])))
# best of all tuned starts per graph, picked by the robust objective (needs no truth)
U,A,Om,out,I=te; C=[run(te,*q,best[q][1],best[q][2],10,4) for q in best]
def obj(phi): r=2*torch.arccos((mul(U,phi[:,None].expand_as(U))*phi[:,:,None]).sum(-1).clamp(-1,1)); return (A*torch.exp(-(r/.35)**2/2)).sum((1,2))
O=torch.stack([obj(c) for c in C]); pick=O.argmax(0); E=torch.stack([err(c,Om)[0] for c in C]); M=torch.stack([err(c,Om)[1] for c in C]); j=torch.arange(E.shape[1])
print(kind,p,sig,'MULTI-START best by objective: mean %.2f median %.2f'%(E[pick,j].mean(),M[pick,j].mean()),'| spectral %.1f'%err(I['spec'],Om)[0].mean(),'| oracle %.2f'%err(irls(U,A&~out,lap(U,(A&~out).float()+1e-6),'l1',[0],20),Om)[0].mean(),f'[{time.time()-t:.0f}s]')
