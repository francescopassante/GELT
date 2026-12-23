from lib import *
for sig in (0.02,0.05,0.1):
    P=par(2*sig**2,1.3*sig**2,Hm=10,cool0=20,cool1=5)
    for s in range(4):
        f,T,m,mt=make(s,16,16,sig); st,a,b=truth(f,m,P,T); o=getops(); t=time.time(); ev,E=evidence(f,o,sig); dt=time.time()-t
        sp,mp,_=peel2(f,m,P); o=getops(); ev2,E2=evidence(f,o,sig)
        print(sig,s,'truth: score %.1f evid %.1f E %.1f'%(st,ev,E),'expected E',(1536-768-32)/2,'| peel %s score %.1f evid %.1f E %.1f'%((mp==mt)[mt>=0].mean(),sp,ev2,E2),f'{dt*1e3:.0f}ms max res {a.max():.2f} n>9 {(b>9).sum()}')
