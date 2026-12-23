from net import *
import os
def load(p): a,sd=torch.load(p); n=Net(a); n.load_state_dict(sd); n.eval(); return n
def pmat(o,J,ok,n): # log prob matrix symmetrised
    lp=o.log_softmax(-1).numpy(); M=np.full((n,n),-60.); r=np.arange(n)[:,None]; oo=ok.numpy(); a,b=np.where(oo); M[a,J.numpy()[a,b]]=lp[a,b]; return (M+M.T)/2
@torch.no_grad()
def scores(net,xs): # list of (x,Sy)
    if net is None: return [None]*len(xs)
    it=[sparse(x,S)+(np.zeros(len(S),int),) for x,S in xs]; b=batch(it); o=net(*b[:5]); return [pmat(o[i,:len(it[i][0])],b[1][i,:len(it[i][0])],b[3][i,:len(it[i][0])],len(it[i][0])) for i in range(len(it))]
def handmat(Sy):
    M=Sy.copy(); np.fill_diagonal(M,-99); a=M-np.logaddexp.reduce(np.logaddexp(M,-99),axis=1,keepdims=True); return (a+a.T)/2
def run(net,fs,P,thr,rounds,L=16):
    """recycle: score all (batched), fuse pairs above thr, recompute; the rest is decided by matching (rounds=1: one pass)"""
    B=len(fs); st=[]; t0=time.time()
    for f,T,m,mt in fs:
        g=C.create_string_buffer(f.raw,len(f)); fl=C.create_string_buffer(m.raw,LM*LM); cooled(g,fl); st.append([g,fl,np.full(LM*LM,-1),False])
    for r in range(rounds):
        act=[s for s in st if not s[3]]
        if not act: break
        X=[]
        for s in act: pt,S,ft=feats(s[0],s[1],P); x,Sy=tokens(pt,S,ft); cc=C.create_string_buffer(l.ccsize(len(pt))); l.getcc(len(pt),cc); X.append((pt,x,Sy,cc))
        O=scores(net,[(x,Sy) for _,x,Sy,_ in X])
        for s,(pt,x,Sy,cc),o in zip(act,X,O):
            M=handmat(Sy) if o is None else o; n=len(pt); done=False
            if r<rounds-1:
                iu=np.triu_indices(n,1); v=M[iu]; k=np.where(v>np.log(thr))[0]; k=k[np.argsort(-v[k])]
                if len(k):
                    ij=np.stack([iu[0][k],iu[1][k]],1).astype(np.int32).copy(); ok=np.zeros(len(k),np.int32); l.setcc(n,cc); l.fuselist(s[0],s[1],C.byref(P),n,ij.ctypes.data_as(C.c_void_p),len(k),ok.ctypes.data_as(C.c_void_p))
                    for (i,j),q in zip(ij,ok):
                        if q: s[2][pt[i]]=pt[j]; s[2][pt[j]]=pt[i]
                    done=ok.any()
                    if ok.sum()*2==n: s[3]=True; continue
            if not done: q=match(M,pt); s[2][pt]=q[pt]; s[3]=True
    ms=(time.time()-t0)/B*1e3
    return np.array([(s[2]==mt)[mt>=0].mean() for s,(f,T,m,mt) in zip(st,fs)]),ms
if __name__=='__main__':
    N,sig,nc,Hm=int(sys.argv[1]),float(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]); nets=sys.argv[5:]
    fs=[make(int(os.environ.get('S0',20000))+s,16,N,sig) for s in range(nc)]; P=par(2*sig**2,1.3*sig**2,Hm=Hm,cool1=5); R={}
    R['hand1']=run(None,fs,P,.9,1); R['handR']=run(None,fs,P,.9,20)
    P2=par(2*sig**2,1.3*sig**2,Hm=10,cool0=20,cool1=5)
    for M in (1,20):
        t=time.time();o=[]
        for f,T,m,mt in fs: c=[peel2(f,m,P2,thr=.9 if k%2==0 else .6,temp=0 if k==0 else (.7 if k%3 else 1.5))[:2] for k in range(M)]; b=max(c,key=lambda z:z[0])[1]; o.append((b==mt)[mt>=0].mean())
        R[f'peel10x{M}']=(np.array(o),(time.time()-t)/nc*1e3)
    for p in nets:
        net=load(p); R[p+'/1']=run(net,fs,P,.9,1); R[p+'/R']=run(net,fs,P,.9,20)
    ref=R['peel10x20'][0]
    for k,(o,ms) in R.items(): d=(o==1)*1.-(ref==1); print(f'N{N} sig{sig} n{nc} {k:14s} decoded {(o==1).mean():.3f} pairs {o.mean():.4f} {ms:6.1f} ms | minus peelx20: {d.mean():+.3f} ± {d.std()/nc**.5:.3f}, pairs {(o-ref).mean():+.4f} ± {(o-ref).std()/nc**.5:.4f}',flush=True)
