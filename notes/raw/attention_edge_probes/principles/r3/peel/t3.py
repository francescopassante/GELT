from lib import *
import sys
print('clean links, SU2c, L=16. nc configs; decoded / pairs correct / ms per config (single thread, C)')
for N,nc in ((8,100),(16,100),(24,60),(32,40)):
    for Hm in (6,8,10):
        if N==32 and Hm==10: nc=15
        P=par(1e-8,1e-9,Hm=Hm); dp=do=0; fp=fo=0; tp=to=0
        for s in range(nc):
            f,T,m,mt=make(1000+s,16,N,0.)
            t=time.time(); S,pt,_=onepass(f,m,P,2*N); to+=time.time()-t; mo=match(S,pt); ok=(mo==mt)[mt>=0].mean(); do+=ok==1; fo+=ok
            t=time.time(); sc,mp,_=peel(f,m,P); tp+=time.time()-t; ok=(mp==mt)[mt>=0].mean(); dp+=ok==1; fp+=ok
        print(f'N {N} Hm {Hm} n {nc} | one-pass all classes {do/nc:.2f} {fo/nc:.3f} {to/nc*1e3:.1f}ms(+matching) | peel {dp/nc:.2f} {fp/nc:.3f} {tp/nc*1e3:.1f}ms',flush=True)
