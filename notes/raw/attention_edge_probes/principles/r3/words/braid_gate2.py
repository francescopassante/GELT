import numpy as np, ctypes as C, time
from braid_gate import lib,B,buf,ann,burau
lib.scramble2.argtypes=[B,C.c_int,C.c_int,C.c_int,C.c_double,C.c_long]
def scr2(w,n,target,pins=.9,mix=10**6):
    b=buf(w);m=lib.scramble2(b,len(w),n,target,pins,mix);return list(b[:m])
if __name__=='__main__':
    lib.seed(1);rng=np.random.default_rng(0);T0=time.time();N=6
    for fam,n,L0 in (('scr',4,60),('scr',6,150),('scr',10,150),('raw',4,400),('raw',6,400),('raw',10,400)):
        I=[]
        for i in range(N):
            w=[int(rng.integers(1,n)*rng.choice([-1,1])) for _ in range(L0)]
            if fam=='raw': I.append((None,w));continue
            pl=min((ann(w,n,10**6,.05,.0005)[0] for _ in range(3)),key=len);s=scr2(pl,n,3*len(pl));I.append((pl,s))
        if fam=='scr' and n==4: print('burau rel. err',max(abs(burau(p,n)-burau(s,n)).max()/abs(burau(p,n)).max() for p,s in I))
        res={}
        for nm in (10**4,10**5,10**6,5*10**6):
            for p0 in (0.,.02,.1):
                t=time.time();res[nm,p0]=(np.array([len(ann(s,n,nm,p0,.0005 if p0 else 0.)[0]) for _,s in I]),(time.time()-t)/N)
        best=np.min([v[0] for v in res.values()],0)
        if fam=='scr': best=np.minimum(best,[len(p) for p,_ in I])
        print(fam,'n',n,'start len %.1f planted %s best known %.1f'%(np.mean([len(s) for _,s in I]),'%.1f'%np.mean([len(p) for p,_ in I]) if fam=='scr' else '-',best.mean()),flush=True)
        for k,v in res.items(): print('    moves %.0e pins %.2f: excess +%.2f%% hit %d/%d  %.1f ms'%(k[0],k[1],100*(v[0]/best-1).mean(),(v[0]<=best).sum(),N,1e3*v[1]),flush=True)
        if time.time()-T0>50: print('time limit');break
    print('total %.0fs'%(time.time()-T0))
