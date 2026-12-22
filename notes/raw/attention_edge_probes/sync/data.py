# SU(2) gauge theory with quenched disorder on a graph: U_ij = Om_i E_ij Om_j^dag, recover the frames Om up to a global rotation.
import torch,math
def mul(a,b):
    a0,a1,a2,a3=a.unbind(-1); b0,b1,b2,b3=b.unbind(-1)
    return torch.stack((a0*b0-a1*b1-a2*b2-a3*b3,a0*b1+b0*a1-(a2*b3-a3*b2),a0*b2+b0*a2-(a3*b1-a1*b3),a0*b3+b0*a3-(a1*b2-a2*b1)),-1)
_c=torch.tensor([1.,-1,-1,-1])
def dag(a): return a*_c.to(a)
def nrm(a): return a/a.norm(dim=-1,keepdim=True).clamp_min(1e-9)
def small(sig,shape,g): v=torch.randn(shape+(3,),generator=g)*sig[...,None]; t=v.norm(dim=-1,keepdim=True).clamp_min(1e-9); return torch.cat((torch.cos(t/2),torch.sin(t/2)*v/t),-1)
def graphs(B,n,g,kind='uniform',deg=16,p=0.4,sig=0.1):
    pe=deg/(n-1); up=torch.triu(torch.rand(B,n,n,generator=g)<pe,1)
    ring=torch.zeros(n,n,dtype=torch.bool); i=torch.arange(n); ring[torch.minimum(i,(i+1)%n),torch.maximum(i,(i+1)%n)]=True; up=up|ring
    Om=nrm(torch.randn(B,n,4,generator=g)); s=torch.full((B,n,n),sig); bad=torch.rand(B,n,n,generator=g)
    if kind=='uniform': out=bad<p
    else:                                              # per-node quality, per-graph level, log-normal inlier noise
        lev=p+(torch.rand(B,1,1,generator=g)-.5)*.3; q=torch.rand(B,n,generator=g)**1.5; pn=(q[:,:,None]+q[:,None,:]); pn=pn/pn.mean((1,2),keepdim=True)*lev
        out=bad<pn.clamp(0,.95); s=sig*torch.exp(.7*torch.randn(B,n,n,generator=g))*torch.exp(.4*torch.randn(B,1,1,generator=g))
    E=small(s,(B,n,n),g); H=nrm(torch.randn(B,n,n,4,generator=g))
    if kind=='coherent':                               # a share of the outliers agrees with a second, wrong solution
        O2=nrm(torch.randn(B,n,4,generator=g)); alt=mul(mul(dag(Om)[:,:,None],mul(O2[:,:,None],dag(O2)[:,None])),Om[:,None]); H=torch.where((torch.rand(B,n,n,generator=g)<.4)[...,None],mul(alt,small(s,(B,n,n),g)),H)
    E=torch.where(out[...,None],H,E); U=mul(mul(Om[:,:,None],E),dag(Om)[:,None])
    U=torch.where(up[...,None],U,torch.zeros(())); U=U+dag(U).transpose(1,2); A=up|up.transpose(1,2); out=(out&up); out=out|out.transpose(1,2)
    return U,A,Om,out
def err(phi,Om):                                       # frames phi_i ~ Om_i g: rms and mean angle (degrees) over all pairs
    r=mul(dag(Om),phi); d=(r[:,:,None]*r[:,None]).sum(-1).clamp(-1,1); a=2*torch.arccos(d.abs() if False else d)*180/math.pi   # SU(2): sign is physical
    n=phi.shape[1]; m=~torch.eye(n,dtype=torch.bool); x=a[:,m]; return x.mean(1),x.median(1)[0]
def lap(U,w,k=60):                                     # leading eigenvector block of the weighted connection matrix -> frames
    B,n=U.shape[:2]; i=torch.eye(4)
    e=torch.stack([mul(U,i[c].expand_as(U)) for c in range(4)],-1)   # left multiplication matrices (B,n,n,4,4)
    d=w.sum(2).clamp_min(1e-9).rsqrt(); M=(e*(w*d[:,:,None]*d[:,None])[...,None,None]).permute(0,1,3,2,4).reshape(B,4*n,4*n); M=.5*(M+M.transpose(1,2))
    v=torch.linalg.eigh(M)[1][:,:,-1].reshape(B,n,4); return nrm(v)
_lap_eigh=lap
def lap(U,w,k=120):                                    # same leading eigenvector by shifted power iteration (it is one quaternion: 4-fold degenerate for eigh)
    B,n=U.shape[:2]; d=w.sum(2).clamp_min(1e-9).rsqrt(); M=U*(w*d[:,:,None]*d[:,None])[...,None]; v=nrm(torch.ones(B,n,4)+.3*torch.sin(torch.arange(4*n).reshape(n,4).float()))
    for _ in range(k): v=mul(M,v[:,None].expand_as(M)).sum(2)+.5*v; v=v/v.flatten(1).norm(dim=1)[:,None,None]
    return nrm(v)
