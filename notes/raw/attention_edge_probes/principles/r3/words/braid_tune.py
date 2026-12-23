import numpy as np, time, torch, torch.nn as nn
from braid_gate import lib,ann
torch.set_num_threads(2);lib.seed(11);T0=time.time()
def words(seed,N,n,L0):
    r=np.random.default_rng(seed);return [[int(r.integers(1,n)*r.choice([-1,1])) for _ in range(L0)] for _ in range(N)]
n=4
tune=words(100,12,n,400);test=words(200,8,n,400)
f=lambda W,nm,a,b:np.array([len(ann(s,n,nm,a,b)[0]) for s in W])
G=[(a,b) for a in (.1,.2,.35,.5) for b in (.0005,.005,.02,.05)]
r={g:f(tune,10**6,*g).mean() for g in G}
for a in (.1,.2,.35,.5): print('tune 1e6 p0 %.2f:'%a,' '.join('p1 %g: %.1f'%(b,r[a,b]) for b in (.0005,.005,.02,.05)))
g=min(r,key=r.get);print('chosen',g,'%.0fs'%(time.time()-T0),flush=True)
ref=np.min([f(test,3*10**7,*g),f(test,3*10**7,.1,.0005)],0);R={}
for nm in (10**5,10**6,10**7):
    for lab,q in (('default',(.1,.0005)),('tuned',g)):
        t=time.time();R[nm,lab]=(f(test,nm,*q),(time.time()-t)/len(test))
ref=np.minimum(ref,np.min([v[0] for v in R.values()],0))
print('test ref (best known) %.1f'%ref.mean())
for k,v in R.items(): print('  moves %.0e %s: +%.2f%% +- %.2f  %.1f ms'%(k[0],k[1],100*(v[0]/ref-1).mean(),100*(v[0]/ref-1).std()/len(test)**.5,1e3*v[1]))
net=nn.TransformerEncoder(nn.TransformerEncoderLayer(32,4,64,batch_first=True),2).eval()
x=torch.randn(16,400,32)
with torch.no_grad():
    net(x);t=time.time()
    for _ in range(5): net(x)
print('2-layer width-32 attention, 400 tokens: %.2f ms per word per forward (batch 16, 2 threads)'%((time.time()-t)/80*1e3),'total %.0fs'%(time.time()-T0))
