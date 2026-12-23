from classical import *
t=time.time();S=Sys(4,3);print('reps',S.R,'full',S.m**3,'build',time.time()-t)
T=S.T.toarray();U=4.;m=S.m;o=np.zeros((m,S.V));o[np.arange(m)[:,None],S.P]=1;ov=o@o.T
D=-U*(ov[:,:,None]+ov[:,None,:]+ov[None])
def mv(x):
    x=x.reshape(m,m,m);return (np.tensordot(T,x,1)+np.einsum('ab,ibj->iaj',T,x,optimize=True)+x@T+D*x).ravel()
e=sla.eigsh(sla.LinearOperator((m**3,)*2,matvec=mv,dtype=float),k=2,which='SA',tol=1e-8)[0]
A=S.H(U);w,v=S.gs(A);print('full ED',np.sort(e),'reduced',w,'asym',abs(A-A.T).max(),time.time()-t)
# covariance of every head under a random translation/perm: evaluate on configurations of the full space, compare with sign*rep
rng=np.random.default_rng(0);f=rng.choice(m**3,3000,replace=False);f=f[S.map[f]>=0]
import copy
S2=copy.copy(S);i,j,k=np.unravel_index(f,(m,)*3);S2.cfg=np.stack([S.P[i],S.P[j],S.P[k]],1)
for h in('slater','pf','tri'):
    a=Ans(S,h,3);b=Ans(S2,h,3);x=torch.tensor(rng.normal(size=a.np)*.3);
    pa=a.psi(x);pb=b.psi(x);r=(pb/(pa[S.map[f]]*torch.tensor(S.sgn[f]*1.)))
    r=r[torch.isfinite(r)&(pb.abs()>1e-9*pb.abs().max())];print(h,a.np,'covariance spread',(r/r.median()-1).abs().max().item(),len(r))
# superset checks: slater inside pf and tri
for h in('pf','tri'):
    a=Ans(S,h,0);th=a.init(rng);
    if h=='pf':th[3*S.V:]=0
    else:
        aa,bb=np.divmod(np.arange(S.V**2),S.V);dx=np.arange(S.V)//S.Ly;z=np.exp(1j*a.k*(dx[aa]-dx[bb]));th=np.concatenate([z.real,z.imag])
    q=a.psi(torch.tensor(th));w=torch.tensor(S.w);print(h,'overlap with Slater',((w*q*a.sl).sum()**2/(w*q*q).sum()/(w*a.sl**2).sum()).item())
print(time.time()-t)
