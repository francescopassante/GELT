# the adversary: certify a link by the (iterated) number of consistent loops through it, triangles and 4-cycles, then spectral + robust IRLS
import sys,time
from classical import *
def tricount(U,A,s,it,four=False,s4=None):
    tri=(A[:,:,None,:]&A.transpose(1,2)[:,None,:,:]); P=mul(U[:,:,None,:],U.transpose(1,2)[:,None,:,:]); K=torch.exp(-(2*torch.arccos((P*U[:,:,:,None]).sum(-1).clamp(-1,1))/s)**2/2)*tri
    w=A.float(); r=A.float()
    for _ in range(it):
        c=(K*r[:,:,None,:]*r.transpose(1,2)[:,None,:,:]).sum(-1); r=c/(c+.3)            # reliability in [0,1]
    return c*A+1e-6*A
def tri_solver(U,A,s=.3,it=3,end=.35):
    w=tricount(U,A,s,it); return irls(U,A,lap(U,w,200),'welsch',(1.,.6,end),6)
if __name__=='__main__':
    torch.set_num_threads(2)
    for deg,ps in ((16,(.6,.65,.7,.75)),(10,(.4,.5,.55,.6))):
        for p in ps:
            t=time.time(); tr=graphs(64,40,torch.Generator().manual_seed(777),'uniform',deg,p,.1); te=graphs(64,40,torch.Generator().manual_seed(1),'uniform',deg,p,.1); best=(999,)
            for s in (.2,.3,.45):
                for it in (1,2,3,5,8):
                    for end in (.25,.4):
                        e=err(tri_solver(tr[0],tr[1],s,it,end),tr[2])[0].mean().item()
                        if e<best[0]: best=(e,s,it,end)
            m,md=err(tri_solver(te[0],te[1],*best[1:]),te[2]); print(f'deg {deg} p {p}: loop certification, tuned {best[1:]} TEST mean {m.mean():.1f} median {md.mean():.1f} [{time.time()-t:.0f}s]',flush=True)
