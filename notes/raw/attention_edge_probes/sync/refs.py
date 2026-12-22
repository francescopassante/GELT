
# every classical reference on one disorder law, each tuned on its own graphs (seed 777), scored on the test graphs (seed 1)
import sys,time
from classical import *
from tri import tri_solver
import mc2
from bayes_l import logl
torch.set_num_threads(1); kind,p,sig=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]); what=sys.argv[4]; t=time.time(); n=40
def D(seed,N): U,A,Om,o=graphs(N,n,torch.Generator().manual_seed(seed),kind,16,p,sig); s2,_,_=cemp(U,A,(1,2,4)); return U,A,Om,o,{'spec':lap(U,A.float()),'cemp8':lap(U,A*torch.exp(-8*s2)+1e-6*A)}
tr,te=D(777,64),D(1,128); f=lambda e:'%.2f/%.2f'%tuple(x.mean().item() for x in e); sch=lambda a,b,k:[a*(b/a)**(j/(k-1)) for j in range(k)]
if what=='robust':
    G=[(i,kd,a,b) for i in tr[4] for kd in ('welsch','gm') for a in (3.,2.,1.4) for b in (.25,.35,.5,.7)]; run=lambda d,q:irls(d[0],d[1],d[4][q[0]],q[1],sch(q[2],q[3],8),4)
    E=[err(run(tr,q),tr[2])[0].mean().item() for q in G]; o=sorted(range(len(G)),key=lambda i:E[i]); C=[run(te,G[i]) for i in o[:12]]
    O=torch.stack([(te[1]*torch.exp(-(2*torch.arccos((mul(te[0],c[:,None].expand_as(te[0]))*c[:,:,None]).sum(-1).clamp(-1,1))/.35)**2/2)).sum((1,2)) for c in C]); pk=O.argmax(0); best=torch.stack(C)[pk,torch.arange(128)]
    L=[(s,it,e) for s in (.2,.3,.45) for it in (1,3,5) for e in (.25,.4)]; e2=[err(tri_solver(tr[0],tr[1],*q),tr[2])[0].mean().item() for q in L]; q=L[e2.index(min(e2))]
    print(kind,p,sig,'mean/median | tuned IRLS',G[o[0]],f(err(C[0],te[2])),'| 12 starts',f(err(best,te[2])),'| loop certification',f(err(tri_solver(te[0],te[1],*q),te[2])),'| static spectral',f(err(te[4]['spec'],te[2])),f'[{time.time()-t:.0f}s]')
else:
    c=mc2.start(tr[0],tr[1]); R={(q,z):err(mc2.chain(tr[0],tr[1],tr[2],c,q,z,150),tr[2])[0].mean().item() for q in (p-.15,p,p+.1) for z in (sig,sig*2)}; q=min(R,key=R.get); c=mc2.start(te[0],te[1])
    print(kind,p,sig,'mean/median | MCMC, best single law',tuple(round(x,2) for x in q),'600 sweeps',f(err(mc2.chain(te[0],te[1],te[2],c,*q,600),te[2])),'| oracle, bad links known',f(err(irls(te[0],te[1]&~te[3],lap(te[0],(te[1]&~te[3]).float()+1e-6),'l1',[0],20),te[2])),f'[{time.time()-t:.0f}s]')
