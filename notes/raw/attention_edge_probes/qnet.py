# real-quaternion SU(2) nets on the 2D light-quark determinant. Arms differ ONLY in how offset weights are made.
import sys,time,torch,math,torch.nn as nn,torch.nn.functional as Fn
sys.path.insert(0,'.')
from gelt.lattice import SU,build_transport_average,plaquette_tensor,l1_ball_offsets
R=3; L=8
def toq(M): return torch.stack((M[...,0,0].real,M[...,0,1].imag,M[...,0,1].real,M[...,0,0].imag),-1)
def rot(q):                                     # T W T^dag for a (non-unit) quaternion: (n2, 3x3)
    a,b=q[...,0],q[...,1:]; n2=(q**2).sum(-1); I=torch.eye(3)
    e=torch.zeros(b.shape+(3,)); e[...,0,1]=-b[...,2]; e[...,0,2]=b[...,1]; e[...,1,0]=b[...,2]; e[...,1,2]=-b[...,0]; e[...,2,0]=-b[...,1]; e[...,2,1]=b[...,0]
    return n2,(a**2-(b**2).sum(-1))[...,None,None]*I+2*b[...,:,None]*b[...,None,:]-2*a[...,None,None]*e
def prep(f):
    d=torch.load(f'det_{f}.pt'); U=d['M']; G=SU(2); N=len(U); P=plaquette_tensor(U,G)
    def poly(m):
        T=U[:,m]
        for k in range(1,L): T=T@torch.roll(U[:,m],-k,1+m)
        return T
    W=toq(torch.cat([P,poly(0)[:,None],poly(1)[:,None]],1)).reshape(N,3,L*L,4)
    n2,Rm=rot(toq(build_transport_average(U,R,G)).reshape(N,-1,L*L,4))
    off=l1_ball_offsets(2,R); g=torch.arange(L*L).reshape(L,L); nb=torch.stack([torch.roll(g,(-o[0],-o[1]),(0,1)).ravel() for o in off])
    return W,n2,Rm,nb,off,d['y'].reshape(N,-1),d['F']
def qmul(a,b): return torch.cat((a[...,:1]*b[...,:1]-(a[...,1:]*b[...,1:]).sum(-1,keepdim=True),a[...,:1]*b[...,1:]+b[...,:1]*a[...,1:]-torch.cross(a[...,1:],b[...,1:],dim=-1)),-1)
class Block(nn.Module):
    def __init__(s,C,arm,off,H=4):
        super().__init__(); s.arm=arm; O=len(off)+1; s.H=H; k=C; i=0.5/C**.5; ax=torch.tensor([1.]+[float(0 in o and max(map(abs,o))<=2) for o in off]); s.register_buffer('ax',ax)
        s.A=nn.Parameter(torch.randn(k,2*C)*i); s.V=nn.Parameter(torch.randn(k,2*C)*i); s.M=nn.Parameter(torch.randn(C,k)*i); s.g=nn.Linear(C,C)
        s.ns={'static':k,'axis':k,'attn':0,'attn_frozen':0,'hybrid':k//2}[arm]; s.na=k-s.ns
        if s.ns: s.w=nn.Parameter(torch.randn(s.ns,k,O)/(k*O)**.5)
        if s.na:
            s.Q=nn.Parameter(torch.randn(H,3,2*C)*i); s.K=nn.Parameter(torch.randn(H,3,2*C)*i); s.b=nn.Parameter(torch.randn(H,O)*.5); s.t=nn.Parameter(torch.ones(H)*2)
    def forward(s,W,n2,Rm,nb):
        X=torch.cat((W,W*W.new_tensor([1.,-1,-1,-1])),1); r2=(W**2).sum(-1).mean(1,keepdim=True)+1e-3; X=X/r2.sqrt()[...,None]     # covariant pre-norm, all arms
        lin=lambda A,X: torch.einsum('...kc,bcxq->b...kxq',A,X)
        def tr(Y): Z=Y[:,:,nb]; return torch.cat((Y[:,:,None],torch.cat((Z[...,:1]*n2[:,None,...,None],torch.einsum('boxij,bcoxj->bcoxi',Rm,Z[...,1:])),-1)),2)
        V=tr(lin(s.V,X)); out=[]                                   # B,k,O,N,4
        if s.ns:
            w=s.w*s.ax if s.arm=='axis' else s.w; out.append(torch.einsum('eko,bkoxq->bexq',w,V))
        if s.na:
            lo=s.b[None,:,:,None]
            if s.arm!='attn_frozen':
                B=len(W); Kt=tr(lin(s.K,X).flatten(1,2)).unflatten(1,(s.H,3)); q=lin(s.Q,X); lo=lo+s.t[None,:,None,None]*torch.einsum('bhjoxq,bhjxq->bhox',Kt,q)/3
            al=torch.softmax(lo,2).repeat_interleave(s.na//s.H,1); out.append((al[...,None]*V[:,s.ns:]).sum(2))
        Y=torch.cat(out,1); Z=torch.einsum('ck,bkxq->bcxq',s.M,qmul(lin(s.A,X),Y))
        return W+Z*Fn.softplus(s.g(Z[...,0].transpose(1,2)).transpose(1,2))[...,None]
class Net(nn.Module):
    def __init__(s,arm,C,off,n=3):
        super().__init__(); s.l=nn.Parameter(torch.randn(C,3)*.6); s.bl=nn.ModuleList(Block(C,arm,off) for _ in range(n)); s.h=nn.Sequential(nn.Linear(C,32),nn.GELU(),nn.Linear(32,1))
    def forward(s,W,n2,Rm,nb):
        W=torch.einsum('ci,bixq->bcxq',s.l,W)
        for b in s.bl: W=b(W,n2,Rm,nb)
        return s.h(W[...,0].transpose(1,2))[...,0]
WIDTH={'static':8,'axis':8,'attn':16,'attn_frozen':16,'hybrid':8}
if __name__=='__main__':
    torch.set_num_threads(1); arm,f,seed,steps,lr=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),float(sys.argv[5]); C=int(sys.argv[6]) if len(sys.argv)>6 else WIDTH[arm]
    W,n2,Rm,nb,off,y,F=prep(f); N=len(W); tr=1100; mu,sd=y[:tr].mean(),y[:tr].std(); z=(y-mu)/sd; torch.manual_seed(seed); m=Net(arm,C,off); par=sum(p.numel() for p in m.parameters())
    if arm=='axis': par-=sum(int((b.ax==0).sum())*C*C for b in m.bl)
    op=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=1e-4); sc=torch.optim.lr_scheduler.OneCycleLR(op,lr,total_steps=steps,pct_start=.15); t=time.time()
    for i in range(steps):
        j=torch.randint(tr,(24,)); e=m(W[j],n2[j],Rm[j],nb)-z[j]; l=(e**2).mean()+8*(e.mean(1)**2).mean(); op.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.); op.step(); sc.step()
    with torch.no_grad(): p=torch.cat([m(W[i:i+100],n2[i:i+100],Rm[i:i+100],nb) for i in range(0,N,100)])
    S=y.sum(1);Pq=p.sum(1)*sd;a,b=slice(0,tr),slice(tr,N)
    def fit(X):
        X=torch.cat([torch.ones(N,1),(X-X[a].mean(0))/X[a].std(0)],1).double(); c=torch.linalg.lstsq(X[a],S[a].double()[:,None]).solution; r=S[b]-(X[b]@c)[:,0]; return r.std().item(),((torch.softmax(r,0)**2).sum().reciprocal()/len(r)).item()
    o=[fit(Pq[:,None]),fit(F),fit(torch.cat([F,Pq[:,None]],1))]; r2=1-((p[b]-z[b])**2).mean()/z[b].var(); r2t=1-((p[a]-z[a])**2).mean()/z[a].var()
    print(f'{f} {arm:11s} C{C} s{seed} par {par:5d} lr {lr} {steps}st {time.time()-t:.0f}s | site R2 test {r2:.4f} train {r2t:.4f} | resid net {o[0][0]:.3f} loops {o[1][0]:.3f} both {o[2][0]:.3f} | ESS net {o[0][1]:.2f} loops {o[1][1]:.2f} both {o[2][1]:.2f}',flush=True)
