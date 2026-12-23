# SU(3) attractive Hubbard, 2 particles per colour, Lx x Ly torus, ANTIPERIODIC in x (closed shell for fermions and for trions).
# Exact reduction by translations x colour permutations (GS sector: K=0, colour-symmetric tensor = singlet candidate).
import numpy as np,itertools,torch,scipy.sparse as sp,scipy.sparse.linalg as sla
torch.set_default_dtype(torch.float64);torch.set_num_threads(2)
class Sys:
    def __init__(s,Lx,Ly):
        s.Lx,s.Ly=Lx,Ly;V=s.V=Lx*Ly;X=np.arange(V)//Ly;Y=np.arange(V)%Ly;s.X,s.Y=X,Y
        P=s.P=np.array(list(itertools.combinations(range(V),2)));m=s.m=len(P);ix=np.full((V,V),-1);sg=np.zeros((V,V),int)
        ix[P[:,0],P[:,1]]=np.arange(m);sg[P[:,0],P[:,1]]=1;ix[P[:,1],P[:,0]]=np.arange(m);sg[P[:,1],P[:,0]]=-1
        # single-colour hopping, antiperiodic x
        nb={}
        for a in range(V):
            for dx,dy in((1,0),(0,1)):
                if (dx and Lx<2) or (dy and Ly<2):continue
                b=((X[a]+dx)%Lx)*Ly+(Y[a]+dy)%Ly;q=-1. if X[a]+dx>=Lx else 1.
                if dy and Ly==2 and Y[a]==1:continue
                nb[(a,b)]=nb.get((a,b),0)+q;nb[(b,a)]=nb.get((b,a),0)+q
        s.nb=nb;T=sp.lil_matrix((m,m))
        for j,(p,q) in enumerate(P):
            for (a,b),v in nb.items():
                if a==p and b!=q:T[ix[b,q],j]+=-v*sg[b,q]
                if a==q and b!=p:T[ix[p,b],j]+=-v*sg[p,b]
        T=s.T=T.tocsr()
        # translations on one colour
        tt=[];ts=[]
        for tx in range(Lx):
            for ty in range(Ly):
                x=X[P]+tx;y=(Y[P]+ty)%Ly;w=np.where(x>=Lx,-1,1).prod(1);r=(x%Lx)*Ly+y;tt.append(ix[r[:,0],r[:,1]]);ts.append(sg[r[:,0],r[:,1]]*w)
        n=m**3;c=np.arange(n);i,j,k=np.unravel_index(c,(m,)*3);best=c.copy();bs=np.ones(n,np.int8);bad=np.zeros(n,bool)
        for t,u in zip(tt,ts):
            a,b,d=t[i],t[j],t[k];z=u[i]*u[j]*u[k]
            for p in itertools.permutations((a,b,d)):
                q=(p[0]*m+p[1])*m+p[2];bad|=(q==c)&(z<0);l=q<best;bs=np.where(l,z,bs);best=np.where(l,q,best)
        reps,inv,cnt=np.unique(best,return_inverse=True,return_counts=True);ok=~bad[reps];new=np.cumsum(ok)-1
        s.reps=reps[ok];s.w=cnt[ok].astype(float);s.map=np.where(ok[inv],new[inv],-1);s.sgn=bs;R=len(s.reps);s.R=R
        i,j,k=np.unravel_index(s.reps,(m,)*3);s.ijk=np.stack([i,j,k],1);s.cfg=np.stack([P[i],P[j],P[k]],1)   # R,3,2 site indices
        rows=[];cols=[];vals=[];co=T.tocsr()
        for c_ in range(3):
            I=s.ijk[:,c_];ln=np.diff(co.indptr)[I];r=np.repeat(np.arange(R),ln);pp=np.concatenate([np.arange(co.indptr[a],co.indptr[a+1]) for a in I])
            q=s.ijk[r].copy();q[:,c_]=co.indices[pp];f=(q[:,0]*m+q[:,1])*m+q[:,2];g=s.map[f]>=0
            rows.append(r[g]);cols.append(s.map[f][g]);vals.append((co.data[pp]*s.sgn[f])[g])
        s.K=sp.csr_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),(R,R))
        o=np.zeros((R,3,V));
        for c_ in range(3):
            for a in range(2):o[np.arange(R),c_,s.cfg[:,c_,a]]=1
        s.dbl=(o[:,0]*o[:,1]+o[:,0]*o[:,2]+o[:,1]*o[:,2]).sum(1);s.tri=o.prod(1).sum(1);A=np.zeros((V,V))
        for (a,b) in nb:A[a,b]=1
        s.nn=sum(((o[:,a]@A)*o[:,b]).sum(1) for a,b in((0,1),(0,2),(1,2)))
        s.off=((X[:,None]-X[None])%Lx)*Ly+(Y[:,None]-Y[None])%Ly      # off[a,b]=a-b
        s.wr=np.where(X[:,None]-X[None]<0,-1.,1.)
    def H(s,U,V=0.):
        A=sp.diags(s.w)@(s.K+sp.diags(-U*s.dbl-V*s.nn));return A.tocsr()
    def gs(s,A,k=2):
        d=sp.diags(s.w**-.5);w,v=sla.eigsh(d@A@d,k=k,which='SA');o=np.argsort(w);return w[o],v[:,o[0]]*s.w**-.5
class HApply(torch.autograd.Function):
    @staticmethod
    def forward(c,p,A,w):
        q=p.detach().numpy();h=A@q;n=(w*q*q).sum();E=(q@h)/n;c.g=torch.from_numpy(2*(h-E*w*q)/n);return torch.tensor(E)
    @staticmethod
    def backward(c,g):return g*c.g,None,None
