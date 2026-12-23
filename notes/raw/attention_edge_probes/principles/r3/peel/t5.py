from lib import *
print('residual of the true pair along the true class, undone in reverse order: robust s2 per hop length; with/without cooling')
for N in (16,):
  for sig in (0.03,0.05,0.1):
    for c0,c1 in ((0,0),(10,0),(40,0),(40,5),(40,20),(150,60)):
        P=par(0.02,0.0,Hm=10,cool0=c0,cool1=c1); A=[];B=[];t=time.time()
        for s in range(40):
            f,T,m,mt=make(5000+s,16,N,sig); _,a,b=truth(f,m,P,T); A+=list(a);B+=list(b)
        dt=(time.time()-t)/40*1e3;A=np.array(A);B=np.array(B)
        # gaussian 2d: median theta^2 = 2 s2 ln2
        print(sig,(c0,c1),'s2/sig^2:',' '.join(f'l{h}:{np.median(A[B==h]**2)/(2*np.log(2))/sig**2:.1f}({(B==h).sum()})' for h in (2,4,6,8)),f'frac(theta^2>12 s2med) {np.mean(A[B<99]**2>12*np.median(A[B<99]**2)/1.386):.3f} {dt:.0f}ms')
f,T,m,mt=make(1,16,16,0.1)
for ns,om in ((5,1),(20,1),(40,1),(100,1),(10,1.6),(20,1.6),(40,1.6),(20,1.8)): 
    f,T,m,mt=make(1,16,16,0.1); t=time.time(); r=l.coolx(f,m,ns,C.c_double(om)); print(ns,om,r,l.flat(f,m),f'{(time.time()-t)*1e3:.2f}ms')
