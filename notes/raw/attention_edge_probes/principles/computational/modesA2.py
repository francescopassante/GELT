# lowest staggered modes, SU(2) 2+1D above T_c. Hellmann-Feynman: |dlam/dU_y| ~ |psi|^2 around y (exact).
import sys,time,numpy as np,torch,scipy.sparse as sp,scipy.sparse.linalg as sla
torch.set_num_threads(2)
from gelt.lattice import SU
from gelt.sampler import heatbath_overrelaxation_sweep as sw
Ls=int(sys.argv[1]);beta=float(sys.argv[2]);ncfg=int(sys.argv[3]);tmax=float(sys.argv[4]);Nt=4
torch.manual_seed(Ls);t0=time.time();G=SU(2)
U=torch.eye(2,dtype=torch.complex64).expand(3,Nt,Ls,Ls,2,2).clone()
for _ in range(60): U,_=sw(U,G,beta,n_or=1)
V=Nt*Ls*Ls;idx=np.arange(V).reshape(Nt,Ls,Ls)
c=np.indices((Nt,Ls,Ls));eta=[np.ones(c[0].shape),(-1.)**c[0],(-1.)**(c[0]+c[1])]
ev=((c.sum(0))%2==0).ravel()
def Dop(U):
    r=[];cc=[];v=[]
    for m in range(3):
        y=np.roll(idx,-1,m).ravel();u=U[m].reshape(V,2,2)*eta[m].ravel()[:,None,None]*.5
        if m==0: u=u*np.where(c[0].ravel()==Nt-1,-1,1)[:,None,None]
        for a in range(2):
            for b in range(2):
                x=idx.ravel();r+=[2*x+a,2*y+b];cc+=[2*y+b,2*x+a];v+=[u[:,a,b],-u[:,a,b].conj()]
    return sp.csr_matrix((np.concatenate(v),(np.concatenate(r),np.concatenate(cc))),(2*V,2*V))
e=np.repeat(ev,2);out=[];LZ=[]
for n in range(ncfg):
    for _ in range(4): U,_=sw(U,G,beta,n_or=2)
    if time.time()-t0>tmax: break
    p=U[0,0]
    for t in range(1,Nt): p=p@U[0,t]
    if p.diagonal(dim1=-2,dim2=-1).sum(-1).real.mean()<0: U=U.clone();U[0,0]*=-1   # exact centre symmetry: P>0 sector
    Un=U.numpy().astype(complex);D=Dop(Un);B=D[~e][:,e];M=(B.conj().T@B).tocsc()
    w,vv=sla.eigsh(M,8,sigma=-1e-3,which='LM')
    o=np.argsort(w);w=w[o];vv=vv[:,o]
    rho=[]
    for k in range(0,8,2):
        lam=np.sqrt(w[k]);ps=np.zeros((2*V,2),complex);ps[e]=vv[:,k:k+2];ps[~e]=(B@vv[:,k:k+2])/lam
        d=(abs(ps)**2).sum(1).reshape(V,2).sum(1).reshape(Nt,Ls,Ls);rho.append(d/d.sum())
        if k==0: psi0=ps.reshape(V,2,2)
    
    if n<15:   # cheap classical: k Lanczos steps from a random vector
        q=np.random.default_rng(n).normal(size=(2*V//2,2))@[1,1j];q/=np.linalg.norm(q);Qm=[q];al=[];be=[];pt=rho[0].sum(0);K=Ls*Ls//10;top=np.sort(pt.ravel())[-K:].sum();row=[]
        for k in range(1,121):
            z=B.conj().T@(B@Qm[-1]);al.append((Qm[-1].conj()@z).real);QQ=np.array(Qm)
            for _ in range(2): z=z-QQ.T@(QQ.conj()@z)
            be.append(np.linalg.norm(z));Qm.append(z/be[-1])
            if k in(10,20,40,80,120):
                ww,yy=np.linalg.eigh(np.diag(al)+np.diag(be[:-1],1)+np.diag(be[:-1],-1));xv=QQ.T@yy[:,0];d=np.zeros(2*V);d[e]=abs(xv)**2;d=d.reshape(Nt,Ls,Ls,2).sum((0,3));row+=[np.sqrt(ww[0])/np.sqrt(w[0])-1,pt.ravel()[np.argsort(d.ravel())[-K:]].sum()/top]
        LZ.append(row)
    out.append((np.sqrt(w[::2]),np.array(rho).astype(np.float32),Un.astype(np.complex64),psi0.astype(np.complex64)))
np.savez(f"modes_L{Ls}_b{beta}.npz",lam=np.array([o[0] for o in out]),rho=np.array([o[1] for o in out]),U=np.array([o[2] for o in out]),psi=np.array([o[3] for o in out]))
lam=np.array([o[0] for o in out]);r2=np.array([o[1][0].sum(0) for o in out])
pn=1/(r2**2).sum((1,2))
P=[]
print(f"L={Ls} beta={beta} n={len(out)} t={time.time()-t0:.0f}s lam0 {lam[:,0].mean():.3f}+-{lam[:,0].std():.3f}  gaps {np.diff(lam,axis=1).mean(0)}")
print("participation (spatial sites) median %.1f of %d = %.3f"%(np.median(pn),Ls*Ls,np.median(pn)/Ls**2))
f=r2.reshape(len(r2),-1);f=f/np.linalg.norm(f,axis=1,keepdims=True);C=f@f.T;iu=np.triu_indices(len(f),1)
print("cos overlap of maps between configs %.3f"%C[iu].mean())

LZ=np.array(LZ).mean(0).reshape(-1,2)
for k,r in zip((10,20,40,80,120),LZ): print('Lanczos',k,'steps: rel err lam0 %.3f, captured mass/ideal in top 10%% sites %.3f'%tuple(r))
