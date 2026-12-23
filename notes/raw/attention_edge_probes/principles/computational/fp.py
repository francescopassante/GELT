# classically perfect action in 3D SU(2): S_FP(V)=min_U S_W(U)+kappa T(U,V), blocking factor 2.
# response map: d(grad_x)/dV_y at one link y, by reconverged finite differences (envelope theorem gives grad exactly)
import sys,time,numpy as np,torch
torch.set_num_threads(2);torch.set_default_dtype(torch.float64)
from gelt.lattice import SU
from gelt.sampler import heatbath_overrelaxation_sweep as sw
from scipy.optimize import minimize
Lc=4;beta=float(sys.argv[1]);tmax=float(sys.argv[2]);kap=4.;t0=time.time()
def mul(a,b):
    a0,a1,a2,a3=a.unbind(-1);b0,b1,b2,b3=b.unbind(-1)
    return torch.stack([a0*b0-a1*b1-a2*b2-a3*b3,a0*b1+a1*b0-a2*b3+a3*b2,a0*b2+a2*b0-a3*b1+a1*b3,a0*b3+a3*b0-a1*b2+a2*b1],-1)
cj=torch.tensor([1.,-1,-1,-1])
def dg(a): return a*cj
def S(U):
    s=0
    for m in range(3):
        for n in range(m+1,3):
            p=mul(mul(U[m],U[n].roll(-1,m)),dg(mul(U[n],U[m].roll(-1,n))));s=s+(1-p[...,0]).sum()
    return s
def block(U): # smeared links then product of two, decimated
    Q=[]
    for m in range(3):
        st=0
        for n in range(3):
            if n==m: continue
            st=st+mul(mul(U[n],U[m].roll(-1,n)),dg(U[n].roll(-1,m)))
            Un=U[n].roll(1,n);st=st+mul(mul(dg(Un),U[m].roll(1,n)),Un.roll(-1,m))
        W=.6*U[m]+.1*st;q=mul(W,W.roll(-1,m));Q.append(q[::2,::2,::2])
    return torch.stack(Q)
def T(U,V): 
    Q=block(U);return (Q.norm(dim=-1)-(Q*V).sum(-1)).sum()
def ex(w):
    n=(w**2).sum(-1,keepdim=True).add(1e-30).sqrt();return torch.cat([n.cos(),w*n.sin()/n],-1)
def solve(V,U0,tol=1e-9,it=400):
    U=U0
    for rep in range(3):
        def f(x):
            w=torch.tensor(x).reshape(3,*U.shape[1:4],3).requires_grad_();l=S(mul(ex(w),U))+kap*T(mul(ex(w),U),V)
            l.backward();return l.item(),w.grad.numpy().ravel()
        r=minimize(f,np.zeros(U[...,:3].numel()),jac=True,method='L-BFGS-B',options=dict(maxiter=it,maxfun=it*2,ftol=0,gtol=tol,maxcor=25))
        U=mul(ex(torch.tensor(r.x).reshape(3,*U.shape[1:4],3)),U).detach()
        if abs(r.jac).max()<tol*3: break
    return U,r.fun,abs(r.jac).max(),r.nfev
def grad(V,U):
    w=torch.zeros(*V.shape[:-1],3,requires_grad=True);(kap*T(U,mul(ex(w),V))).backward();return w.grad.clone()
G=SU(2);C=torch.eye(2,dtype=torch.complex128).expand(3,Lc,Lc,Lc,2,2).clone();torch.manual_seed(1)
for _ in range(100): C,_=sw(C,G,beta,n_or=1)
maps=[];sg=[]
xs=torch.stack(torch.meshgrid(*[torch.arange(Lc)]*3,indexing='ij'),-1);d=torch.minimum(xs,Lc-xs).sum(-1).numpy()
while time.time()-t0<tmax:
    for _ in range(10): C,_=sw(C,G,beta,n_or=1)
    V=torch.stack([C[...,0,0].real,C[...,0,1].imag,C[...,0,1].real,C[...,0,0].imag],-1)
    # initial guess: spread coarse links
    U0=torch.zeros(3,2*Lc,2*Lc,2*Lc,4);U0[...,0]=1
    U,fv,g,ne=solve(V,U0)
    # second start for uniqueness
    U2,fv2,g2,ne2=solve(V,mul(ex(.6*torch.randn(*U0.shape[:-1],3)),U0))
    g0=grad(V,U);R=0
    for a in range(3):
        w=torch.zeros(*V.shape[:-1],3);w[0,0,0,0,a]=1e-3;Vp=mul(ex(w),V);Up,_,gp,nn=solve(Vp,U,it=150)
        R=R+((grad(Vp,Up)-g0)/1e-3)**2
    m=R.sum(-1).sqrt().numpy();maps.append(m)
    pl=float(S(V))/(3*Lc**3)
    sg.append((fv,pl*3*Lc**3,fv2-fv));print(f"S_FP {fv:.4f} S_W(V) {pl*192:.3f} second-start diff {fv2-fv:.2e} |g| {g:.1e} nfev {ne} t={time.time()-t0:.0f}",flush=True)
M=np.array(maps).reshape(len(maps),-1);p=M/M.sum(1,keepdims=True);print("n",len(M),"participation of response (links of",M.shape[1],"):",1/(p**2).sum(1))
f=M/np.linalg.norm(M,axis=1,keepdims=True);K=f@f.T;print("cos overlap between configs",K[np.triu_indices(len(K),1)].mean())
mu=M.mean(0);print("fraction of response^2 explained by one fixed map",1-((M-mu)**2).sum()/(M**2).sum())
for r in range(0,7): print("r",r,"mean response",M.reshape(len(M),3,-1)[:,:,d.ravel()==r].mean(),"config sd",M.reshape(len(M),3,-1)[:,:,d.ravel()==r].std(0).mean())
