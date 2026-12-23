from lib import *
# checks: flatness, truth residual clean
for N in (8,16,24,32):
    P=par(1e-6,0,Hm=12); r=[];ln=[];t=time.time();nd=0
    for s in range(6):
        f,T,m,mt=make(s,16,N,0.); fl=l.flat(f,m); sc,a,b=truth(f,m,P,T); r+=list(a); ln+=list(b)
    dt=time.time()-t; ln=np.array(ln)
    S,pt,nodes=onepass(f,m,P,2*N)
    print(N,'flat',fl,'max truth residual',max(r),'class len hist',np.bincount(np.minimum(ln,13)),'beyond',(ln==99).sum(),'nodes/source Hm12',nodes/2/N,f'{dt/6*1e3:.0f}ms',flush=True)
