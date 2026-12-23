# training / test features. pair tokens (n,n,F). Labels: partner index
from lib import *
import sys
NF=24
def feats(f,m,P,L=16):
    pt=(C.c_int*256)(); S=np.zeros(256*256); ft=np.zeros((256*256,12),np.float32)
    n=l.feats(f,m,C.byref(P),pt,S.ctypes.data_as(C.c_void_p),ft.ctypes.data_as(C.c_void_p)); pt=np.array(pt[:n])
    S=S[:n*n].reshape(n,n).copy(); ft=ft[:n*n].reshape(n,n,12).copy(); return pt,S,ft
def tokens(pt,S,ft,L=16):
    n=len(pt); i,j=pt//L,pt%L; a=np.abs(i[:,None]-i);a=np.minimum(a,L-a);b=np.abs(j[:,None]-j);b=np.minimum(b,L-b);r=a+b
    x=ft.copy(); x[...,0::4]=np.maximum(x[...,0::4],-20)/5; x[...,1::4]=np.minimum(x[...,1::4],30)/10; x[...,2::4]/=5; x[...,3::4]/=5
    Sy=np.logaddexp(np.logaddexp(S,S.T)-np.log(2),np.log(blind(pt,L)))
    base=np.stack([np.maximum(Sy,-25)/5,a/5,b/5,(r<=6)*(r%2==0)*(r>0)*1.0],-1)
    return np.concatenate([x+x.transpose(1,0,2),np.abs(x-x.transpose(1,0,2)),base],-1).astype(np.float32),Sy
def cooled(f,m): l.coolx(f,m,20,C.c_double(1.0))
if __name__=='__main__':
    sig=float(sys.argv[1]);Nmax=int(sys.argv[2]);nc=int(sys.argv[3]);seed0=int(sys.argv[4]);out=sys.argv[5];Hm=int(sys.argv[6])
    P=par(2*sig**2,1.3*sig**2,Hm=Hm,cool1=5); rng=np.random.default_rng(seed0); t=time.time(); X=[];Y=[]
    for s in range(nc):
        N=Nmax if s%2 else int(rng.integers(4,Nmax+1)); f,T,m,mt=make(seed0+s,16,N,sig); cooled(f,m); pt,S,ft=feats(f,m,P); x,_=tokens(pt,S,ft)
        inv=np.full(LM*LM,-1);inv[pt]=np.arange(len(pt)); X.append(x.astype(np.float16)); Y.append(inv[mt[pt]].astype(np.int16))
        if time.time()-t>55: break
    import pickle; pickle.dump((X,Y),open(out,'wb')); print(len(X),sum(x.nbytes for x in X)/1e6,'MB',time.time()-t)
