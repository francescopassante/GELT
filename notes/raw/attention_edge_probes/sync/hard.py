# Same frames-and-links message passing, trained inside the hard window. Every arm gets the same 4 classical starts and the same loop kernels.
#   conv   weights read site scalars only (static kernel + site gates)
#   loops  weights read the ITERATED loop reliability too (gates on local Wilson loops, recomputed at every layer) but never compare the two frames
#   attn   weights also read the pair scores <phi_i, U_ij phi_j>, normalised over the neighbours
import sys,time,torch.nn as nn
from classical import *
from tri import tricount
def prep(U,A):
    tri=(A[:,:,None,:]&A.transpose(1,2)[:,None,:,:]); P=mul(U[:,:,None,:],U.transpose(1,2)[:,None,:,:]); r=2*torch.arccos((P*U[:,:,:,None]).sum(-1).clamp(-1,1))
    K=torch.stack([torch.exp(-(r/s)**2/2)*tri for s in (.2,.45)],-1); s2,_,_=cemp(U,A,(1,2,4)); e=1e-6*A
    st=[lap(U,A*torch.exp(-8*s2)+e),lap(U,A.float()),lap(U,tricount(U,A,.3,5)),lap(U,tricount(U,A,.45,1))]; return torch.stack(st,2),K
class Net(nn.Module):
    def __init__(s,arm,T=8,H=32,C=4):
        super().__init__(); s.arm,s.T,s.C=arm,T,C; ne={'conv':0,'loops':4,'attn':4+C*C+C}[arm]; s.h0=nn.Linear(1,H); s.mix=nn.Parameter(torch.eye(C).repeat(T,1,1)+.02*torch.randn(T,C,C)); s.sk=nn.Parameter(torch.zeros(T,C))
        s.e=nn.ModuleList(nn.Sequential(nn.Linear(ne+2*H,H),nn.GELU(),nn.Linear(H,C+2)) for _ in range(T)); s.u=nn.ModuleList(nn.Sequential(nn.Linear(H+3*C,H),nn.GELU(),nn.Linear(H,H)) for _ in range(T)); s.ls=nn.Parameter(torch.linspace(math.log(1.2),math.log(.35),T))
        for q in s.e: nn.init.zeros_(q[-1].weight); nn.init.zeros_(q[-1].bias)
    def forward(s,U,A,phi,K):
        B,n=A.shape[:2]; Af=A.float(); deg=Af.sum(-1); h=s.h0(deg[...,None]/16); rel=Af[...,None].expand(-1,-1,-1,2); outs=[]
        for t in range(s.T):
            m=mul(U[:,:,:,None],phi[:,None]); f=[(h[:,:,None]+h[:,None]),(h[:,:,None]-h[:,None]).abs()]
            if s.arm!='conv':
                c=torch.einsum('bijks,biks,bkjs->bijs',K,rel,rel); f+= [c,c/(c+.3)]
            if s.arm=='attn':
                d=torch.einsum('bicq,bijkq->bijck',phi,m); a=2*torch.arccos(d.diagonal(dim1=-2,dim2=-1).clamp(-.999,.999)); f+= [d.flatten(-2)*2,a]
            o=s.e[t](torch.cat(f,-1)); lo=o[...,:s.C]; rel=torch.sigmoid(o[...,s.C:]+(2*c/(c+.3)-1 if s.arm!='conv' else 0))*Af[...,None]; rel=.5*(rel+rel.transpose(1,2))
            if s.arm!='conv': lo=lo+torch.log(c[...,1:]/(c[...,1:]+.3)+.05)
            if s.arm=='attn': lo=lo-(a/s.ls[t].exp())**2/2
            w=torch.softmax(lo.masked_fill(~A[...,None],-1e9),2); r=torch.einsum('ck,bnkq->bncq',s.mix[t],(w[...,None]*m).sum(2))+s.sk[t][:,None]*phi
            q=r.norm(dim=-1); new=nrm(r); h=h+s.u[t](torch.cat((h,q,-(w*torch.log(w+1e-9)).sum(2),(new*phi).sum(-1)),-1)); phi=new; outs.append(phi)
        return outs
def rel_loss(phi,Om): r=mul(dag(Om)[:,:,None],phi); d=torch.einsum('bicq,bjcq->bijc',r,r); return torch.sqrt((1-d).clamp_min(0)+1e-3)
def test(net,p,sig=.1,N=64,n=40,deg=16,seed=1,kind='uniform'):
    with torch.no_grad(): U,A,Om,_=graphs(N,n,torch.Generator().manual_seed(seed),kind,deg,p,sig); phi,K=prep(U,A); o=torch.cat([net(U[i:i+16],A[i:i+16],phi[i:i+16],K[i:i+16])[-1][:,:,0] for i in range(0,N,16)]); return err(o,Om)
if __name__=='__main__':
    import os; KIND=os.environ.get('KIND','uniform'); LO,HI=float(os.environ.get('PLO','.5')),float(os.environ.get('PHI','.7')); SIG=float(os.environ.get('SIG','.1')); TP=[float(x) for x in os.environ.get('TP','.5,.6,.65,.7').split(',')]
    torch.set_num_threads(1); arm,seed,secs,lr=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]); torch.manual_seed(seed); net=Net(arm); g=torch.Generator().manual_seed(10_000+seed); op=torch.optim.Adam(net.parameters(),lr=lr); i=0; m0=test(net,TP[1],SIG,kind=KIND)[0].mean().item(); t=time.time()
    while time.time()-t<secs:
        fr=(time.time()-t)/secs; op.param_groups[0]['lr']=lr*min(1,(i+1)/30)*(.5*(1+math.cos(math.pi*fr))+.02); p=LO+(HI-LO)*torch.rand((),generator=g).item(); U,A,Om,_=graphs(8,40,g,KIND,16,p,SIG); phi,K=prep(U,A); o=net(U,A,phi,K)
        l=sum((rel_loss(x,Om).mean((0,1,2))*torch.tensor([1.]+[.3]*(net.C-1))).sum()*(j+1) for j,x in enumerate(o))/36; op.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),1.); op.step(); i+=1
    r=' '.join('p%.2f %.1f/%.1f'%(p,*(x.mean().item() for x in test(net,p,SIG,N=128,kind=KIND))) for p in TP); print(f'{KIND} {arm:6s} s{seed} par {sum(x.numel() for x in net.parameters())} steps {i} lr {lr} start {m0:.1f} | TEST mean/median deg: {r}',flush=True); torch.save(net.state_dict(),f'hard_{KIND}_{arm}_{seed}.pt')
