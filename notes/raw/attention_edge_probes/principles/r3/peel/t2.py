from lib import *
P=par(1e-6,0,Hm=12)
for N in (1,2,8,16):
    bad=tot=0; first=[]; 
    for s in range(60):
        f,T,m,mt=make(s,16,N,0.); sc,a,b=truth(f,m,P,T); bad+=(a>1e-6).sum(); tot+=N
        w=np.where(a[::-1]>1e-6)[0]; first.append(w[0] if len(w) else -1)
    print(N,'bad residual pairs',bad,tot,'configs with a bad',np.mean(np.array(first)>=0),'first bad stage',np.bincount(np.array(first)+1))
