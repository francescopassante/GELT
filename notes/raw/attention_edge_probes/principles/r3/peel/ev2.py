from ev import *
nc=300
for N,sig,S0,A,B in ((24,.03,700000,('a0.pt','a1.pt'),('s0.pt','s1.pt')),(16,.1,700000,('a10.pt','b10.pt'),('s10.pt','t10.pt'))):
    fs=[make(S0+s,16,N,sig) for s in range(nc)]; P=par(2*sig**2,1.3*sig**2,Hm=8,cool1=5)
    h,mh=run(None,fs,P,.8 if N==24 else .95,20); a=[run(load(p),fs,P,.9,20) for p in A]; b=[run(load(p),fs,P,.9,20) for p in B]
    pr=lambda n,x,y:print(f'N{N} sig{sig} {n}: pairs {(x-y).mean():+.4f} ± {(x-y).std()/nc**.5:.4f}',flush=True)
    for n,(o,ms) in [('hand',(h,mh))]+list(zip(A+B,a+b)): print(N,sig,n,f'decoded {(o==1).mean():.3f} pairs {o.mean():.4f} {ms:.1f} ms')
    ma=(a[0][0]+a[1][0])/2; mb=(b[0][0]+b[1][0])/2; pr('attention - static (2 seeds avg)',ma,mb); pr('attention - tuned hand recycling',ma,h); pr('static - tuned hand recycling',mb,h)
    dc=lambda q:((q[0][0]==1)*.5+(q[1][0]==1)*.5); d=dc(a)-dc(b); print('  decoded attention-static %+.3f ± %.3f'%(d.mean(),d.std()/nc**.5)); d=dc(a)-(h==1); print('  decoded attention-hand %+.3f ± %.3f'%(d.mean(),d.std()/nc**.5))
