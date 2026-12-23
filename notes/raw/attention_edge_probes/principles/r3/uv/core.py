import torch, math
D=4
def mul(a,b):
    a0,a1,a2,a3=a.unbind(-1); b0,b1,b2,b3=b.unbind(-1)
    return torch.stack((a0*b0-a1*b1-a2*b2-a3*b3,
        a0*b1+b0*a1-(a2*b3-a3*b2), a0*b2+b0*a2-(a3*b1-a1*b3), a0*b3+b0*a3-(a1*b2-a2*b1)),-1)
_c=torch.tensor([1.,-1,-1,-1])
def dag(a): return a*_c.to(a)
def nrm(a): return a/a.norm(dim=-1,keepdim=True).clamp_min(1e-12)
def sh(a,mu,s=1): return torch.roll(a,-s,dims=1+mu)   # value at x+s mu ; layout (B,*L,4)
def st(Unu,Umu,nu,mu):
    up=mul(mul(Unu,sh(Umu,nu)),dag(sh(Unu,mu)))
    Ud=sh(Unu,nu,-1)
    dn=mul(mul(dag(Ud),sh(Umu,nu,-1)),sh(Ud,mu))
    return up,dn
def plaq(U):  # U list of D -> (B,6,*L)
    return torch.stack([(mul(mul(U[m],sh(U[n],m)),dag(mul(U[n],sh(U[m],n)))))[...,0] for m in range(D) for n in range(m+1,D)],1)
def staples(U,mu):
    A=0
    for nu in range(D):
        if nu!=mu:
            u,d=st(U[nu],U[mu],nu,mu); A=A+u+d
    return A
def parity(L):
    g=torch.meshgrid(*[torch.arange(l) for l in L],indexing='ij'); return sum(g)%2
def sweep(U,beta,gen,n_or=2):
    L=U[0].shape[1:-1]; par=parity(L)
    for it in range(n_or+1):
        for mu in range(D):
            for p in (0,1):
                A=staples(U,mu); k=A.norm(dim=-1).clamp_min(1e-8); V=A/k[...,None]
                if it<n_or:
                    c=(U[mu]*V).sum(-1,keepdim=True); new=2*c*V-U[mu]
                else:
                    a=beta*k; x0=torch.ones_like(k); ok=torch.zeros_like(k,dtype=torch.bool)
                    for _ in range(60):   # Kennedy-Pendleton
                        r=torch.rand((4,)+k.shape,generator=gen).clamp_min(1e-12)
                        d=-(torch.log(r[0])+torch.cos(2*math.pi*r[1])**2*torch.log(r[2]))/a
                        acc=(r[3]**2<=1-d/2)&~ok
                        x0=torch.where(acc,1-d,x0); ok=ok|acc
                        if ok.all(): break
                    n=nrm(torch.randn(k.shape+(3,),generator=gen)); s=(1-x0**2).clamp_min(0).sqrt()
                    X=torch.cat((x0[...,None],s[...,None]*n),-1); new=mul(X,V)
                U[mu]=nrm(torch.where((par==p)[None,...,None],new,U[mu]))
    return U
def ens(beta,L=(8,8,8,8),B=8,n=200,seed=0):
    gen=torch.Generator().manual_seed(seed)
    U=[torch.zeros((B,)+L+(4,)) for _ in range(D)]
    for u in U: u[...,0]=1
    for i in range(n): U=sweep(U,beta,gen)
    return U
