from lib import *
import sys
print('tuning of the peeling (tuning seeds 70000+): decoded/pairs/ms')
t00=time.time()
for N,sig,nc in ((24,0.03,100),(16,0.05,100),(16,0.1,100)):
    fs=[make(70000+s,16,N,sig) for s in range(nc)]
    base=dict(a=2,b=1.3,Hm=8,eps=1e-3,om=0.05,thr=0.9,cool1=5)
    for ch in ({},dict(Hm=10),dict(Hm=12) if N==16 else dict(Hm=11),dict(a=1.5,b=0.9),dict(a=3,b=2),dict(a=1,b=2),dict(eps=1e-2),dict(eps=3e-2),dict(om=0.5),dict(om=0.005),dict(thr=0.97),dict(cool1=20)):
        c={**base,**ch}
        if N==16 and c['Hm']==12 and sig==0.1: continue
        P=par(c['a']*sig**2,c['b']*sig**2,Hm=c['Hm'],cool0=20,cool1=c['cool1'],eps=c['eps']); t=time.time(); ok=np.array([(peel2(f,m,P,thr=c['thr'],om=c['om'])[1]==mt)[mt>=0].mean() for f,T,m,mt in fs])
        print(N,sig,ch,f'{(ok==1).mean():.2f}/{ok.mean():.3f}/{(time.time()-t)/nc*1e3:.1f}',flush=True)
print(time.time()-t00)
