# full-sum variational test: configuration-dependent (attention) vs static mixing in a determinant+backflow NQS
import sys,time,itertools,math,numpy as np,torch,scipy.sparse as sp,scipy.sparse.linalg as sla
from torch.func import vmap,grad,functional_call
torch.set_default_dtype(torch.float64); torch.set_num_threads(2)
def z2(edges,S,N,t,h,J=0.,plaq=(),spin=None):
    """spinless fermions + Z2 links, electric basis; Gauss: n_x = parity of adjacent e."""
    nl=len(edges); st=[];nn=[]
    for c in range(1<<nl):
        n=[0]*S
        for l,(a,b) in enumerate(edges):
            if c>>l&1: n[a]^=1;n[b]^=1
        if sum(n)==N: st.append(c);nn.append(n)
    idx={c:i for i,c in enumerate(st)}; R=[];C=[];V=[]
    for i,(c,n) in enumerate(zip(st,nn)):
        R.append(i);C.append(i);V.append(2*h*bin(c).count('1'))   # -h sigma_x + const
        for l,(a,b) in enumerate(edges):
            if n[a]!=n[b]:
                lo,hi=min(a,b),max(a,b); s=(-1)**sum(n[lo+1:hi])
                R.append(idx[c^(1<<l)]);C.append(i);V.append(-t*s)
        for p in plaq:
            m=c
            for l in p:m^=1<<l
            R.append(idx[m]);C.append(i);V.append(-J)
    n=np.array(nn); e=np.array([[c>>l&1 for l in range(nl)] for c in st])
    return sp.csr_matrix((V,(R,C)),shape=(len(st),)*2),n,e
def chain(L,N,h):
    ed=[(i,(i+1)%L) for i in range(L)]
    H,n,e=z2(ed,L,N,1.,h)
    F=np.stack([n,e,np.roll(e,1,1)],-1); off=(np.arange(L)[None]-np.arange(L)[:,None])%L
    return H,F,off,np.stack([np.nonzero(r)[0] for r in n]),L
def ladder(L,N,h,J=0.):
    s=lambda x,y:2*(x%L)+y
    ed=[(s(x,y),s(x+1,y)) for x in range(L) for y in (0,1)]+[(s(x,0),s(x,1)) for x in range(L)]
    pl=[(2*x,2*x+1,2*L+x,2*L+(x+1)%L) for x in range(L)]
    H,n,e=z2(ed,2*L,N,1.,h,J,pl if J else ())
    leg=e[:,:2*L];r=np.repeat(e[:,2*L:],2,1); F=np.stack([n,leg,np.roll(leg,2,1),r],-1)
    X=np.arange(2*L);off=2*((X[None]//2-X[:,None]//2)%L)+((X[None]+X[:,None])%2)
    return H,F,off,np.stack([np.nonzero(q)[0] for q in n]),2*L
def trion(L,N,U,V=0.):
    """SU(3) attractive Hubbard ring, N per colour (strong-coupling cartoon of baryonic matter)"""
    cf=list(itertools.combinations(range(L),N));ix={c:i for i,c in enumerate(cf)};m=len(cf)
    T=sp.lil_matrix((m,m))
    for c in cf:
        for a in c:
            for b in((a+1)%L,(a-1)%L):
                if b not in c:
                    d=[b if q==a else q for q in c];inv=sum(d[i]>d[j] for i in range(N) for j in range(i+1,N))
                    T[ix[tuple(sorted(d))],ix[c]]+=-1.*(-1)**inv
    I=sp.identity(m);K=sp.kron(sp.kron(T,I),I)+sp.kron(sp.kron(I,T),I)+sp.kron(sp.kron(I,I),T)
    o=np.zeros((m,L));
    for c in cf:o[ix[c],list(c)]=1
    i,j,k=np.unravel_index(np.arange(m**3),(m,)*3);n=np.stack([o[i],o[j],o[k]],-1)
    D=-U*(n[...,0]*n[...,1]+n[...,0]*n[...,2]+n[...,1]*n[...,2]).sum(1)
    P=np.array(cf);pos=np.concatenate([P[i],P[j]+L,P[k]+2*L],1)
    off=(np.arange(L)[None]-np.arange(L)[:,None])%L
    return sp.csr_matrix(K+sp.diags(D)),n,off,pos,L
kind_rand=len(sys.argv)>7
class Net(torch.nn.Module):
    def __init__(s,arm,f,S,off,N,nsp,d,H=2,dq=4,nl=2):
        super().__init__();s.arm,s.H,s.nl=arm,H,nl;P=lambda *a,g=1.:torch.nn.Parameter(g*torch.randn(*a))
        s.register_buffer('off',torch.as_tensor(off));s.emb=P(f,d,g=.5);s.emb0=P(d,g=.3);q=d**-.5
        for l in range(nl):
            setattr(s,f'b{l}',P(H,S,g=.3 if arm!='conv' and arm!='gconv' else S**-.5))
            setattr(s,f'v{l}',P(H,d,d,g=q*.7))
            if arm=='attn': setattr(s,f'q{l}',P(H,d,dq,g=q));setattr(s,f'k{l}',P(H,d,dq,g=q))
            if arm=='gconv': setattr(s,f'g{l}',P(d,d,g=q))
            setattr(s,f'm{l}',P(d,d,g=q));setattr(s,f'c{l}',P(d,g=.3));setattr(s,f'n{l}',P(d,d,g=q*.5))
        s.orb=P(S*nsp,N,g=.02);s.out=P(d,nsp*N,g=.05*q);s.jas=P(d,g=.05*q);s.nsp=nsp;s.N=N
    def forward(s,F,pos):       # one configuration
        x=F@s.emb+s.emb0
        for l in range(s.nl):
            A=getattr(s,f'b{l}')[:,s.off]
            if s.arm=='attn':
                A=A+torch.einsum('xd,hdq,ye,heq->hxy',x,getattr(s,f'q{l}'),x,getattr(s,f'k{l}'))
            if s.arm in('attn','frozen'):A=torch.softmax(A,-1)
            z=torch.einsum('hxy,yd,hde->xe',A,x,getattr(s,f'v{l}'))
            if s.arm=='gconv':z=z*(1+x@getattr(s,f'g{l}'))
            x=x+z;x=x+torch.tanh(x@getattr(s,f'm{l}')+getattr(s,f'c{l}'))@getattr(s,f'n{l}')
        S=x.shape[0];B=(x@s.out).view(S,s.nsp,s.N).transpose(0,1).reshape(S*s.nsp,s.N)
        return torch.linalg.det((s.orb+B)[pos])*torch.exp((x@s.jas).sum())
def run(sys_,arm,d,seed,tmax,H,F,off,pos,S,nsp,E0,gap,orb0,steps=10**6):
    torch.manual_seed(seed);net=Net(arm,F.shape[-1],S,off,pos.shape[1],nsp,d,dq=2);net.orb.data*=(20 if kind_rand else 1);net.orb.data+=0 if kind_rand else orb0
    P0={k:v.detach() for k,v in net.named_parameters()};B={k:v for k,v in net.named_buffers()}
    keys=list(P0);sh=[P0[k].shape for k in keys];sz=[P0[k].numel() for k in keys]
    un=lambda v:{k:t.view(q) for k,t,q in zip(keys,v.split(sz),sh)}
    f=lambda v,F_,p_:functional_call(net,(un(v),B),(F_,p_))
    psi=vmap(f,(None,0,0));jac=vmap(grad(f),(None,0,0),chunk_size=700)
    th=torch.cat([P0[k].reshape(-1) for k in keys]);Hs=H
    def en(v):
        with torch.no_grad():p=psi(v,F,pos)
        nr=p.norm();p=p/nr;hp=torch.from_numpy(Hs@p.numpy());return float(p@hp),p,hp,nr
    E,p,hp,nr=en(th);lr,lam=.1,1e-3;t0=time.time();log=[];k=0
    while time.time()-t0<tmax and k<steps:
        J=jac(th,F,pos)/nr;J=J-p[:,None]*(p@J)[None];S_=J.T@J;g=J.T@(hp-E*p);dg=torch.diagonal(S_)
        best=None
        for lm in(lam/4,lam*2):
            dx=torch.linalg.solve(S_+torch.diag(lm*dg+lm*1e-3*dg.mean()),g)
            for r in(lr*.4,lr*1.6):
                e=en(th-r*dx)
                if math.isfinite(e[0]) and(best is None or e[0]<best[0][0]):best=(e,r,lm,dx)
        k+=1
        if best is None or best[0][0]>=E: lr*=.2;lam*=4
        else:(E,p,hp,nr),lr,lam,dx=best;th=th-lr*dx
        lr=min(lr,3.);lam=min(max(lam,1e-9),1.)
        if lr<1e-7:break
        if k in(20,40,80,120,160,240,320):log.append((k,float('%.2e'%((E-E0)/abs(E0)))))
    return len(th),k,(E-E0)/abs(E0),log
if __name__=='__main__':
    kind=sys.argv[1];a=[float(x) for x in sys.argv[2].split(',')];tm=float(sys.argv[3]);seeds=int(sys.argv[4]);arms=sys.argv[5].split(',')
    H,F,off,pos,S={'chain':lambda:chain(int(a[0]),int(a[1]),a[2]),'ladder':lambda:ladder(int(a[0]),int(a[1]),a[2],a[3]),'trion':lambda:trion(int(a[0]),int(a[1]),a[2])}[kind]()
    assert abs(H-H.T).max()<1e-12
    w,v=sla.eigsh(H,k=3,which='SA');w=np.sort(w);print(kind,a,'dim',H.shape[0],'E0',w,flush=True)
    F=torch.tensor(F,dtype=torch.float64);pos=torch.tensor(pos);nsp=3 if kind=='trion' else 1;N=pos.shape[1]
    # one-body start: lowest orbitals of the free hopping matrix
    ad=np.zeros((S,S))
    for i in range(S):
        for j in range(S):
            q=off[i,j]
            if kind=='ladder':ad[i,j]=-1. if (q in(2,2*(S//2)-2) or q==1) else 0
            else:ad[i,j]=-1. if q in(1,S-1) else 0
    ev=np.linalg.eigh(ad)[1];o=np.zeros((S*nsp,N));m=N//nsp
    for c in range(nsp):o[c*S:(c+1)*S,c*m:(c+1)*m]=ev[:,:m]
    npar=lambda arm,d:sum(q.numel() for q in Net(arm,F.shape[-1],S,off,N,nsp,d,dq=2).parameters())
    da=int(sys.argv[6]);d={'attn':da};pa=npar('attn',da)       # static arms: width with the closest parameter count
    for arm in arms:d[arm]=min(range(2,12),key=lambda q:abs(npar(arm,q)-pa))
    for sd in range(seeds):
        for arm in arms:
            r=run(kind,arm,d[arm],sd,tm,H,F,off,pos,S,nsp,w[0],w[1]-w[0],torch.tensor(o))
            print(f'seed {sd} {arm:7s} P={r[0]} steps={r[1]} relerr={r[2]:.3e} gap_err={(r[2]*abs(w[0]))/(w[1]-w[0]):.2e}',r[3],flush=True)
