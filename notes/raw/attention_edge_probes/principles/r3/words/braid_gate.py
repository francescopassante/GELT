import numpy as np, ctypes as C, time
lib=C.CDLL('./braid.so');B=C.c_byte*4096
lib.scramble.argtypes=[B,C.c_int,C.c_int,C.c_int,C.c_double,C.c_long]
lib.anneal.argtypes=[B,C.c_int,C.c_int,C.c_long,C.c_double,C.c_double,C.c_int,B,C.POINTER(C.c_long)];lib.seed.argtypes=[C.c_uint64]
def buf(w): b=B();b[:len(w)]=[int(x) for x in w];return b
def ann(w,n,nm,p0,p1,goal=0):
    b=buf(w);o=B();u=C.c_long();m=lib.anneal(b,len(w),n,nm,p0,p1,goal,o,C.byref(u));return list(o[:m]),u.value
def scr(w,n,target,pins=.3,mix=20000):
    b=buf(w);m=lib.scramble(b,len(w),n,target,pins,mix);return list(b[:m])
def burau(w,n,t=0.37):
    M=np.eye(n)
    for a in w:
        i=abs(a)-1;S=np.eye(n);S[i:i+2,i:i+2]=[[1-t,t],[1,0]]
        M=M@(S if a>0 else np.linalg.inv(S))
    return M
if __name__=='__main__':
    lib.seed(1);rng=np.random.default_rng(0);T0=time.time()
    w=[int(rng.integers(1,5)*rng.choice([-1,1])) for _ in range(12)];s=scr(w,5,40);r,_=ann(s,5,10**5,.05,.001);print('burau check',abs(burau(w,5)-burau(s,5)).max(),abs(burau(w,5)-burau(r,5)).max(),len(w),len(s),len(r))
    for n,L0 in ((4,60),(6,60),(6,150),(10,150)):
        N=8;I=[]
        for i in range(N):
            w=[int(rng.integers(1,n)*rng.choice([-1,1])) for _ in range(L0)]
            pl=min((ann(w,n,10**6,.05,.0005)[0] for _ in range(3)),key=len);I.append((pl,scr(pl,n,3*len(pl))))
        ref=np.array([len(p) for p,_ in I],float);res={}
        for nm in (10**4,10**5,10**6,5*10**6):
            for p0,p1 in ((0.,0.),(.02,.0005),(.1,.0005)):
                if nm>10**6 and p0==.1: continue
                t=time.time();res[nm,p0]=(np.array([len(ann(s,n,nm,p0,p1)[0]) for _,s in I]),(time.time()-t)/N)
        best=np.minimum(ref,np.min([v[0] for v in res.values()],0))
        print('n %d planted len %.1f scrambled %.1f best known %.1f'%(n,ref.mean(),np.mean([len(s) for _,s in I]),best.mean()),
          ' | '.join('%.0e p%.2f: +%.1f%% hit %d/%d %.0fms'%(k[0],k[1],100*(v[0]/best-1).mean(),(v[0]<=best).sum(),N,1e3*v[1]) for k,v in res.items()),'t %.0f'%(time.time()-T0),flush=True)
