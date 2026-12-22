from data import *
def irls(U,A,phi,kind,scales,it=8):
    w=A.float()
    for s in scales:
        for _ in range(it):
            m=mul(U,phi[:,None].expand_as(U)); d=(m*phi[:,:,None]).sum(-1).clamp(-1,1); r=2*torch.arccos(d)
            w=A*{'l1':1/r.clamp_min(1e-2),'welsch':torch.exp(-(r/s)**2/2),'gm':1/(1+(r/s)**2)**2,'l12':r.clamp_min(1e-2)**-1.5}[kind]
            phi=nrm((w[...,None]*m).sum(2)+1e-9*phi)
    return phi
def cemp(U,A,betas):
    # s_ij: corruption level from triangle inconsistency, reweighted by the other two edges (Lerman & Shi)
    Af=A.float(); T=torch.einsum('bijq,bjkr->bikjqr',U,U) if False else None
    B,n=A.shape[:2]; tri=(A[:,:,None,:]&A.transpose(1,2)[:,None,:,:])                    # i,j,k : i-k and k-j
    P=mul(U[:,:,None,:],U.transpose(1,2)[:,None,:,:]); d=2*torch.arccos((P*U[:,:,:,None]).sum(-1).clamp(-1,1))/math.pi/2; d=d*tri
    c=tri.sum(-1).clamp_min(1); s=d.sum(-1)/c; hit=tri.any(-1)
    for b in betas:
        w=tri*torch.exp(-b*(s[:,:,None,:]+s[:,None,:,:])); s=(w*d).sum(-1)/w.sum(-1).clamp_min(1e-12)
    return torch.where(hit,s,torch.ones(()) *s.max())*A, tri,d
