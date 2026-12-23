from lib import *
import sys
N=int(sys.argv[1]);sig=float(sys.argv[2]);nc=int(sys.argv[3]);M=int(sys.argv[4]);K=int(sys.argv[5]);seed0=int(sys.argv[6]) if len(sys.argv)>6 else 20000
P=par(2*sig**2,1.3*sig**2,Hm=10,cool0=20,cool1=5);PT=par(2*sig**2,1.3*sig**2,Hm=12,cool0=20,cool1=5); R=[];t0=time.time()
for s in range(nc):
    f,T,m,mt=make(seed0+s,16,N,sig); c={}
    for k in range(M):
        a,mp,_=peel2(f,m,P,thr=0.9 if k%2==0 else 0.6,temp=0 if k==0 else (0.7 if k%3 else 1.5)); o=getops(); key=mp.tobytes()
        if k==0: g=(mp==mt)[mt>=0].mean()
        if key not in c or a>c[key][0]: c[key]=(a,mp,o,l.opprior())
    top=sorted(c.values(),key=lambda z:-z[0]); b=(top[0][1]==mt)[mt>=0].mean(); ev=[]
    for a,mp,o,pr in top[:K]:
        e,E=evidence(f,o,sig); ev.append((e+pr,E,(mp==mt)[mt>=0].mean(),a))
    st,_,ln=truth(f,m,PT,T); o=getops(); e,E=evidence(f,o,sig); tr=(e+l.opprior(),E)
    best=max(ev); right=max([z[0] for z in ev if z[2]==1]+[tr[0]]); wrong=max([z[0] for z in ev if z[2]<1]+[-1e18])
    R.append((g,b,best[2],right>=wrong,right>wrong+3 and best[2]<1,tr[1]>450,any(z[2]==1 for z in ev),best[1]>450,right-wrong))
R=np.array(R,float)
print(f'N {N} sig {sig} n {nc} M {M} K {K}: decoded peel {np.mean(R[:,0]==1):.2f}/{R[:,0].mean():.3f} | best-of-M score {np.mean(R[:,1]==1):.2f}/{R[:,1].mean():.3f} | exact-evidence rescoring {np.mean(R[:,2]==1):.2f}/{R[:,2].mean():.3f} | truth beats every candidate found (upper bound of MAP) {R[:,3].mean():.2f} | search-limited by >3 nats {R[:,4].mean():.2f} | truth fit failed and not already right {np.mean((R[:,5]==1)&(R[:,3]==0)):.2f}, best fit failed {R[:,7].mean():.2f}, truth among candidates {R[:,6].mean():.2f} [{(time.time()-t0):.0f}s]',flush=True)
