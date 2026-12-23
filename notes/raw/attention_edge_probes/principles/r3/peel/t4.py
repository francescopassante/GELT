from lib import *
print('clean: one-pass with blind fallback, and adaptive-depth peeling')
for N,L,nc in ((8,16,200),(16,16,200),(24,16,100),(32,16,60),(64,24,30)):
    r={}
    fs=[make(1000+s,L,N,0.) for s in range(nc)]
    for Hm in (6,8):
        P=par(1e-8,1e-9,Hm=Hm); a=[];t0=0
        for f,T,m,mt in fs:
            t=time.time();S,pt,_=onepass(f,m,P,2*N);t0+=time.time()-t;S=np.logaddexp(S,np.log(blind(pt,L)));mo=match(S,pt);a.append((mo==mt)[mt>=0].mean())
        a=np.array(a);r[f'1pass{Hm}']=((a==1).mean(),a.mean(),t0/nc*1e3)
    for Hx in (8,10,12):
        if N>=32 and Hx==12: continue
        P=par(1e-8,1e-9,Hm=Hx);a=[];t=time.time()
        for f,T,m,mt in fs: _,mp,_=peel2(f,m,P);a.append((mp==mt)[mt>=0].mean())
        a=np.array(a);r[f'peel{Hx}']=((a==1).mean(),a.mean(),(time.time()-t)/nc*1e3)
    print(L,N,nc,' '.join(f'{k}: {v[0]:.2f}/{v[1]:.3f}/{v[2]:.1f}ms' for k,v in r.items()),flush=True)
