# Gauge-equivariant message passing on frames. All arms: same start, same depth, same readout; they differ in what the edge weight may read.
#   conv      weight = f(node scalars)                      (static kernel + gates on the site)
#   loops     weight = f(node scalars, triangle loops)      (static kernel + gates on local Wilson loops: the strong L-CNN-like arm)
#   attn      weight = softmax over neighbours of f(pair score <phi_i, U_ij phi_j>, the same loops)
import sys,time,torch.nn as nn
from classical import *
def loopfeat(U,A):
    n=A.shape[1]; tri=(A[:,:,None,:]&A.transpose(1,2)[:,None,:,:]); P=mul(U[:,:,None,:],U.transpose(1,2)[:,None,:,:]); d=2*torch.arccos((P*U[:,:,:,None]).sum(-1).clamp(-1,1))/(2*math.pi)
    c=tri.sum(-1); f=[(d*tri).sum(-1)/c.clamp_min(1),c/8.]+[(torch.exp(-(d*2*math.pi/s)**2/2)*tri).sum(-1)/3. for s in (.2,.5,1.)]; return torch.stack(f,-1)*A[...,None]
class Net(nn.Module):
    def __init__(s,arm,T=8,H=24,C=2):
        super().__init__(); s.arm,s.T,s.C=arm,T,C; ne={'conv':0,'loops':6,'attn':6+C*C+1}[arm]; s.ls=nn.Parameter(torch.linspace(math.log(1.4),math.log(.4),T))
        s.mix=nn.Parameter(torch.eye(C).repeat(T,1,1)+.02*torch.randn(T,C,C)); s.h0=nn.Linear(2,H)
        s.e=nn.ModuleList(nn.Sequential(nn.Linear(ne+2*H,H),nn.GELU(),nn.Linear(H,C)) for _ in range(T))
        for q in s.e: nn.init.zeros_(q[-1].weight); nn.init.zeros_(q[-1].bias)
        s.u=nn.ModuleList(nn.Sequential(nn.Linear(H+3*C,H),nn.GELU(),nn.Linear(H,H)) for _ in range(T)); s.sk=nn.Parameter(torch.zeros(T,C))
    def forward(s,U,A,phi0,L):
        B,n=A.shape[:2]; phi=phi0[:,:,None].expand(B,n,s.C,4); deg=A.sum(-1).float(); h=s.h0(torch.stack((deg/16,torch.ones_like(deg)),-1)); outs=[]
        for t in range(s.T):
            m=mul(U[:,:,:,None],phi[:,None]);                                  # transported neighbours
            f=[h[:,:,None].expand(B,n,n,-1),h[:,None].expand(B,n,n,-1)]
            if s.arm!='conv': f.append(L)
            if s.arm=='attn':
                d=torch.einsum('bicq,bijkq->bijck',phi,m).flatten(-2); f+= [d*3,2*torch.arccos(d[...,:1].clamp(-.999,.999))]
            lo=s.e[t](torch.cat(f,-1)); lo=(lo-(f[-1]/s.ls[t].exp())**2/2 if s.arm=='attn' else lo).masked_fill(~A[...,None],-1e9); w=torch.softmax(lo,2); r=(w[...,None]*m).sum(2)       # B,n,C,4
            r=torch.einsum('ck,bnkq->bncq',s.mix[t],r)+s.sk[t][:,None]*phi; q=r.norm(dim=-1); new=nrm(r)
            ent=-(w*torch.log(w+1e-9)).sum(2); h=h+s.u[t](torch.cat((h,q,ent,(new*phi).sum(-1)),-1)); phi=new; outs.append(phi)
        return outs
def rel_loss(phi,Om): r=mul(dag(Om)[:,:,None],phi); d=torch.einsum('bicq,bjcq->bijc',r,r); return torch.sqrt((1-d).clamp_min(0)+1e-3).mean()
def batch(kind,p,sig,B,n,g,deg=16):
    U,A,Om,out=graphs(B,n,g,kind,deg,p,sig); s2,_,_=cemp(U,A,(1,2,4)); return U,A,Om,lap(U,A*torch.exp(-8*s2)+1e-6*A),torch.cat((loopfeat(U,A),s2[...,None]*3),-1)
COND={'uniform':(.5,.1),'hetero':(.4,.15),'coherent':(.4,.15)}
def evalnet(net,kind,p,sig,N=128,n=40,seed=1,deg=16):
    with torch.no_grad():
        U,A,Om,phi0,L=batch(kind,p,sig,N,n,torch.Generator().manual_seed(seed),deg); o=[net(U[i:i+32],A[i:i+32],phi0[i:i+32],L[i:i+32])[-1][:,:,0] for i in range(0,N,32)]; return err(torch.cat(o),Om)
if __name__=='__main__':
    torch.set_num_threads(1); arm,kind,seed,secs,lr=sys.argv[1],sys.argv[2],int(sys.argv[3]),float(sys.argv[4]),float(sys.argv[5]); p,sig=COND[kind]
    torch.manual_seed(seed); net=Net(arm); g=torch.Generator().manual_seed(10_000+seed); op=torch.optim.Adam(net.parameters(),lr=lr); t=time.time(); i=0; m0=evalnet(net,kind,p,sig)[0].mean().item(); t=time.time()
    while time.time()-t<secs:
        fr=(time.time()-t)/secs; op.param_groups[0]['lr']=lr*min(1,(i+1)/30)*(.5*(1+math.cos(math.pi*fr))+.02); U,A,Om,phi0,L=batch(kind,p,sig,12,40,g); o=net(U,A,phi0,L)
        l=sum(rel_loss(x,Om)*(j+1) for j,x in enumerate(o))/sum(range(1,len(o)+1)); op.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),1.); op.step(); i+=1
    m,md=evalnet(net,kind,p,sig); print(f'{kind:9s} {arm:6s} s{seed} par {sum(x.numel() for x in net.parameters())} steps {i} lr {lr} start {m0:.1f} TEST mean {m.mean():.2f} median {md.mean():.2f}',flush=True); torch.save(net.state_dict(),f'net_{kind}_{arm}_{seed}.pt')
