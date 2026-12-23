from lib import *
import sys
nc=int(sys.argv[1]); Ns=[int(x) for x in sys.argv[2].split(',')]; sigs=[float(x) for x in sys.argv[3].split(',')]; M=int(sys.argv[4])
print('noisy: decoded/pairs/ms. best-of-M = randomised peels, highest posterior score kept; S_true>S_best among failures = room for more search')
a_=lambda s:(2*s*s,1.3*s*s)
for N in Ns:
  for sig in sigs:
    fs=[make(20000+s,16,N,sig) for s in range(nc)]; r={}
    def add(k,ok,t): r[k]=(np.mean(np.array(ok)==1),np.mean(ok),t/nc*1e3)
    for name,kw in (('raw1pass6',dict(Hm=6)),('cool1pass6',dict(Hm=6,cool0=20)),('cool1pass8',dict(Hm=8,cool0=20))):
        P=par(*(a_(sig) if 'cool' in name else (8*sig**2,3*sig**2)),**kw); ok=[];tt=0
        for f,T,m,mt in fs:
            t=time.time();S,pt,_=onepass(f,m,P,2*N);tt+=time.time()-t;S=np.logaddexp(S,np.log(blind(pt,16)));ok.append((match(S,pt)==mt)[mt>=0].mean())
        add(name,ok,tt)
    P=par(*a_(sig),Hm=8,cool0=20,cool1=5)
    for thr in (0.9,0.7):
        ok=[];t=time.time()
        for f,T,m,mt in fs: ok.append((peel2(f,m,P,thr=thr)[1]==mt)[mt>=0].mean())
        add(f'peel.{int(10*thr)}',ok,time.time()-t)
    ok=[];okm=[];room=[];tt=0
    for f,T,m,mt in fs:
        t=time.time();c=[peel2(f,m,P,thr=0.9)[:2]]
        for k in range(M-1): c.append(peel2(f,m,P,thr=0.9 if k%2 else 0.6,temp=0.7 if k%3 else 1.5)[:2])
        tt+=time.time()-t; sb=max(x[0] for x in c); b=[x for x in c if x[0]==sb][0][1]; o=(b==mt)[mt>=0].mean(); ok.append(o); st=truth(f,m,P,T)[0]
        sc=np.array([x[0] for x in c]); w=np.exp(sc-sb); G=np.zeros((1024,1024)); 
        for x,ww in zip(*np.unique(np.array([x[1] for x in c]),axis=0,return_index=True)):
            s=np.where(x>=0)[0]; G[s,x[s]]+=w[ww]
        s=np.where(mt>=0)[0]; mg=match(np.log(G[np.ix_(s,s)]+1e-20),s); okm.append((mg==mt)[s].mean())
        room.append(o<1 and st>sb+0.5)
    add(f'best{M}',ok,tt); add('marg',okm,tt)
    print(f'N {N} sig {sig} n {nc}',' | '.join(f'{k} {v[0]:.2f}/{v[1]:.3f}/{v[2]:.1f}' for k,v in r.items()),f'| S_true>S_best+0.5 & wrong: {np.mean(room):.2f}',flush=True)
