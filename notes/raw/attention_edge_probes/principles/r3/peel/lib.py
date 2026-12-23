import ctypes as C, numpy as np, time, os
D=os.path.dirname(os.path.abspath(__file__)); l=C.CDLL(D+'/peel.so')
LM=32
class Par(C.Structure): _fields_=[('s2a',C.c_double),('s2b',C.c_double),('eps',C.c_double),('Hm',C.c_int),('Hw',C.c_int),('cool0',C.c_int),('cool1',C.c_int),('mode',C.c_int),('temp',C.c_double),('thr',C.c_double)]
class Truth(C.Structure): _fields_=[('L',C.c_int),('N',C.c_int),('H',C.c_int),('x',C.c_int*256),('y',C.c_int*256),('st',C.c_byte*(256*64))]
for n in ('peel','truth','flat','coolx'): getattr(l,n).restype=C.c_double
def F(): return C.create_string_buffer(l.fsize())
def make(seed,L,N,sig,R=6,H=12):
    l.seed(C.c_uint64(seed)); f=F(); T=Truth(); l.gen(f,C.byref(T),L,N,R,H,C.c_double(sig)); m=C.create_string_buffer(LM*LM); l.mask(f,m,C.byref(T))
    mate=np.full(LM*LM,-1); x=np.array(T.x[:N]);y=np.array(T.y[:N]); mate[x]=y; mate[y]=x
    return f,T,m,mate
def par(s2a,s2b,Hm=8,Hw=12,eps=1e-3,cool0=0,cool1=0,temp=0.): return Par(s2a,s2b,eps,Hm,Hw,cool0,cool1,0,temp,0.)
def peel(f,m,P):
    mt=(C.c_int*(LM*LM))(*([-1]*(LM*LM))); nodes=C.c_double(0); s=l.peel(f,m,C.byref(P),mt,C.byref(nodes),C.c_double(-1e18)); return s,np.array(mt),nodes.value
def onepass(f,m,P,n):
    S=np.zeros(n*n); pt=(C.c_int*256)(); nodes=C.c_double(0); l.onepass(f,m,C.byref(P),S.ctypes.data_as(C.c_void_p),pt,C.byref(nodes)); return S.reshape(n,n),np.array(pt[:n]),nodes.value
def truth(f,m,P,T):
    r=(C.c_double*256)(); ln=(C.c_int*256)(); s=l.truth(f,m,C.byref(P),C.byref(T),r,ln); return s,np.array(r[:T.N]),np.array(ln[:T.N])
def match(S,pt):
    import networkx as nx
    n=len(pt); g=nx.Graph(); g.add_nodes_from(range(n)); g.add_edges_from((i,j,dict(weight=200+max(S[i,j],-150))) for i in range(n) for j in range(i) if S[i,j]>-59)
    mt=np.full(LM*LM,-1)
    for i,j in nx.max_weight_matching(g,maxcardinality=True): mt[pt[i]]=pt[j]; mt[pt[j]]=pt[i]
    return mt
l.peel2.restype=C.c_double
def peel2(f,m,P,H0=4,om=0.05,thr=0.9,temp=0.):
    P.thr=thr; P.temp=temp
    mt=(C.c_int*(LM*LM))(*([-1]*(LM*LM))); nodes=C.c_double(0); s=l.peel2(f,m,C.byref(P),H0,C.c_double(om),mt,C.byref(nodes)); return s,np.array(mt),nodes.value
def blind(pt,L,sc=1e-3):
    i,j=pt//L,pt%L; a=np.abs(i[:,None]-i);a=np.minimum(a,L-a);b=np.abs(j[:,None]-j);b=np.minimum(b,L-b);r=a+b
    return np.where((r>0)&(r%2==0)&(r<=6),sc*np.exp(-0.6*r),1e-26)
_G={}
def lapinv(L):
    if L not in _G:
        k=2*np.pi*np.arange(L)/L; e=4-2*np.cos(k)[:,None]-2*np.cos(k)[None]; e[0,0]=np.inf; _G[L]=1/e
    return _G[L]
def getops():
    n=C.c_int();x=(C.c_int*256)();y=(C.c_int*256)();ln=(C.c_int*256)();pa=C.create_string_buffer(24*256); l.getops(C.byref(n),x,y,ln,pa); return n.value,x,y,ln,pa
def evidence(f,ops,sig,L=16,it=3):
    """Laplace log evidence of a history (paths fixed): exact Gaussian link noise, labels integrated over the sphere."""
    n,x,y,ln,pa=ops; A0=(C.c_double*(3*n))(); d=np.zeros(2*n); K=lapinv(L)
    def F(d,init=0):
        out=np.zeros(3*L*L); l.chain2(f,n,x,ln,pa,A0,d.ctypes.data_as(C.c_void_p),init,out.ctypes.data_as(C.c_void_p)); return out
    F(d,1)
    def half(v): # apply L^{-1/2}
        v=v.reshape(-1,L,L,3); return np.fft.ifft2(np.fft.fft2(v,axes=(1,2))*np.sqrt(K)[None,:,:,None],axes=(1,2)).real.reshape(len(v),-1)
    h=1e-4
    for _ in range(it):
        F0=F(d); J=np.stack([(F(d+h*e)-F0)/h for e in np.eye(2*n)]); J=half(J); r=half(F0[None])[0]
        H=J@J.T; st=-np.linalg.solve(H+1e-9*np.eye(2*n),J@r); s=np.abs(st).max(); d=d+st*min(1,0.5/s); 
        if s<1e-3: break
    r=half(F(d)[None])[0]; E=(r@r)/(2*sig**2)
    return -E-0.5*np.linalg.slogdet(H/(2*np.pi*sig**2))[1]-n*np.log(4*np.pi), E
def qm(a,b):
    v=a[...,:1]*b[...,1:]+b[...,:1]*a[...,1:]-np.cross(a[...,1:],b[...,1:]); return np.concatenate([a[...,:1]*b[...,:1]-(a[...,1:]*b[...,1:]).sum(-1,keepdims=True),v],-1)
def qd(a): return a*np.array([1,-1,-1,-1.])
def adj(q): # matrix M with vec(q v q+)=M v
    e=np.eye(4)[1:]; return np.stack([qm(qm(q,np.broadcast_to(e[k],q.shape)),qd(q))[...,1:] for k in range(3)],-1)
def evidence(f,ops,sig,L=16,it=4):
    n,x,y,ln,pa=ops; V2=L*L; A0=(C.c_double*(3*n))(); d=np.zeros(2*n); ptr=lambda a:a.ctypes.data_as(C.c_void_p)
    U=np.zeros((2*V2,4)); l.links(f,ptr(U))
    def V(d,init=0):
        o=np.zeros((2*V2,4)); l.model(f,n,x,ln,pa,A0,ptr(d),init,ptr(o)); return o
    V(d,1); s=np.arange(V2); src=np.concatenate([s,s]); i,j=s//L,s%L; dst=np.concatenate([((i+1)%L)*L+j,i*L+(j+1)%L]); h=1e-5; prev=1e18
    def res(U,v):
        e=qm(U,qd(v)); e=e*np.sign(e[:,:1]+1e-300); th=np.arccos(np.clip(e[:,0],-1,1)); return e[:,1:]*(th/np.maximum(np.sin(th),1e-9))[:,None]
    for k in range(it):
        v=V(d); r=res(U,v); E=(r**2).sum()/(2*sig**2)
        if prev-E<0.02 and k>1: break
        prev=E
        JA=np.stack([(res(U,V(d+h*e))-r)/h for e in np.eye(2*n)],-1).reshape(-1,2*n)
        Ad=adj(v); M=3*V2; JG=np.zeros((6*V2,M)); rows=np.arange(2*V2)
        for a in range(3):
            JG[3*rows+a,3*src+a]-=1
            for b in range(3): JG[3*rows+a,3*dst+b]+=Ad[:,a,b]
        J=np.concatenate([JG,JA],1); H=J.T@J; st=-np.linalg.solve(H+1e-9*np.eye(M+2*n),J.T@r.reshape(-1))
        sc=min(1,0.7/np.abs(st).max()); st=st*sc; eps=st[:M].reshape(-1,3); d=d+st[M:]
        g=np.concatenate([np.sqrt(np.maximum(0,1-(eps**2).sum(-1,keepdims=True))),-eps],-1); g/=np.linalg.norm(g,axis=-1,keepdims=True)
        U=qm(qm(g[src],U),qd(g[dst]))
    return -E-0.5*np.linalg.slogdet(H/sig**2)[1]+n*np.log(2*np.pi/(4*np.pi)), E   # up to a constant common to all histories
l.opprior.restype=C.c_double
