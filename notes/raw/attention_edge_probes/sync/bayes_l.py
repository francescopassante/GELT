import torch,math
def logl(d,p,sig):      # d=<phi_i,U_ij phi_j>; density w.r.t. Haar of (1-p) small(sig) + p Haar
    th=2*torch.arccos(d.clamp(-1+1e-7,1-1e-7)); g=math.sqrt(2/math.pi)*4*math.pi/ (sig**3) *torch.exp(-th**2/(2*sig**2))*(th/2/torch.sin(th/2).clamp_min(1e-4))**2 ; return torch.log((1-p)*g+p)
