# Slater x backflow x Jastrow with matched parameters; ONLY the content factor n*softmax(QK) of the relational weight differs (static = 1).
import sys,time,math;from lib import *;from torch.func import vmap,grad,functional_call
C=torch.arange(6)//2
KMAX=int(sys.argv[9]) if len(sys.argv)>9 else 10**6
PAIRS=[(i,j) for i in range(6) for j in range(6) if i//2!=j//2]
class Net(torch.nn.Module):
    def __init__(s,arm,V,k,d,H=2,dq=3,nl=2):
        super().__init__();s.pair=arm.startswith('pair');s.att=arm.endswith('attn');s.V,s.H,s.nl,s.k=V,H,nl,k
        P=lambda *a,g=1.:torch.nn.Parameter(g*torch.randn(*a));q=d**-.5;n=6 if not s.pair else 2
        s.E=P(2*V,d,g=.5);s.e0=P(d,g=.3)
        for l in range(nl):
            if s.pair:s.register_parameter(f'w{l}',P(H,2,V,g=.4));getattr(s,f'w{l}').data+=.8
            else:s.register_parameter(f'w{l}',P(H,2*V,g=.4))
            for r in range(2 if s.pair else 1):s.register_parameter(f'v{l}{r}',P(H,d,d,g=.5*q))
            if s.att:
                s.register_parameter(f'q{l}',P(H,d,dq,g=q))
                for r in range(2 if s.pair else 1):s.register_parameter(f'k{l}{r}',P(H,d,dq,g=q))
            s.register_parameter(f'g{l}',P(d,d,g=.3*q));s.register_parameter(f'm{l}',P(d,d,g=q));s.register_parameter(f'c{l}',P(d,g=.3));s.register_parameter(f'n{l}',P(d,d,g=.5*q))
        s.o=P(d,3,g=.03*q);s.J=P(2*V,g=.01)
        if s.pair:
            ix=-torch.ones(6,6,dtype=torch.long)
            for a,(i,j) in enumerate(PAIRS):ix[i,j]=a
            I=torch.tensor(PAIRS);s.register_buffer('I',I);kk=[[z for z in range(6) if z//2 not in(i//2,j//2)] for i,j in PAIRS];s.register_buffer('kk',torch.tensor(kk))
            s.register_buffer('ik',torch.stack([ix[i,torch.tensor(z)] for (i,j),z in zip(PAIRS,kk)]));s.register_buffer('jk',torch.stack([ix[j,torch.tensor(z)] for (i,j),z in zip(PAIRS,kk)]))
        s.register_buffer('same',(C[:,None]==C[None]).long());s.register_buffer('eye',torch.eye(6))
    def forward(s,D,x0):       # D: 6x6 offset index r_j-r_i ; x0: the six x coordinates
        g=lambda n:getattr(s,n);rel=D+s.V*s.same;E=s.E[rel]*(1-s.eye)[...,None]
        if not s.pair:
            x=s.e0+E.sum(1)
            for l in range(s.nl):
                A=g(f'w{l}')[:,rel]*(1-s.eye)
                if s.att:A=A*5*torch.softmax(torch.einsum('id,hdq,je,heq->hij',x,g(f'q{l}'),x,g(f'k{l}0'))-1e9*s.eye,-1)
                z=torch.einsum('hij,jd,hde->ie',A,x,g(f'v{l}0'))/3;x=x+z*(1+x@g(f'g{l}'));x=x+torch.tanh(x@g(f'm{l}')+g(f'c{l}'))@g(f'n{l}')
        else:
            i,j=s.I.T;p=s.e0+E[i,j];k=s.kk
            for l in range(s.nl):
                w=g(f'w{l}');A=w[:,0][:,D[i[:,None],k]]*w[:,1][:,D[j[:,None],k]]
                if s.att:A=A*2*torch.softmax(torch.einsum('ad,hdq,akhq->hak',p,g(f'q{l}'),torch.einsum('akd,hdq->akhq',p[s.ik],g(f'k{l}0'))+torch.einsum('akd,hdq->akhq',p[s.jk],g(f'k{l}1'))),-1)
                z=torch.einsum('hak,akd,hde->ae',A,p[s.ik],g(f'v{l}0'))+torch.einsum('hak,akd,hde->ae',A,p[s.jk],g(f'v{l}1'))
                p=p+z*(1+p@g(f'g{l}'));p=p+torch.tanh(p@g(f'm{l}')+g(f'c{l}'))@g(f'n{l}')
            x=(p.view(6,4,-1).sum(1)+(E*s.same[...,None]).sum(1))/2
        u,v,j=(x@s.o).T;c,sn=torch.cos(s.k*x0),torch.sin(s.k*x0);a=c*(1+u)-sn*v;b=sn*(1+u)+c*v
        return (a[0::2]*b[1::2]-b[0::2]*a[1::2]).prod()*torch.exp(j.sum()+(s.J[rel]*(1-s.eye)).sum())
def run(S,A,E0,gap,vex,arm,d,seed,tmax,marks=(20,40,80,120,160,240,320)):
    torch.manual_seed(seed);net=Net(arm,S.V,math.pi/S.Lx,d);cf=torch.as_tensor(S.cfg.reshape(-1,6));off=torch.as_tensor(S.off);D=off[cf[:,None,:],cf[:,:,None]];X=torch.as_tensor(S.X*1.)[cf]
    P0={k:v.detach() for k,v in net.named_parameters()};B=dict(net.named_buffers());keys=list(P0);sh=[P0[k].shape for k in keys];sz=[P0[k].numel() for k in keys]
    f=lambda v,a,b:functional_call(net,({k:t.view(q) for k,t,q in zip(keys,v.split(sz),sh)},B),(a,b))
    psi=vmap(f,(None,0,0));jac=vmap(grad(f),(None,0,0),chunk_size=600);th=torch.cat([P0[k].reshape(-1) for k in keys]);sw=torch.as_tensor(S.w**.5)
    Hs=sp.diags(S.w**-.5)@A@sp.diags(S.w**-.5)
    def en(v):
        with torch.no_grad():p=psi(v,D,X)*sw
        n=p.norm();p=p/n;h=torch.from_numpy(Hs@p.numpy());return float(p@h),p,h,n
    E,p,hp,nr=en(th);lr,lam=.1,1e-2;t0=time.time();log=[];k=0
    while time.time()-t0<tmax and k<KMAX:
        J=jac(th,D,X)*(sw/nr)[:,None];J=J-p[:,None]*(p@J)[None];Q=J.T@J;g=J.T@(hp-E*p);dg=torch.diagonal(Q);best=None
        for lm in(lam/4,lam*2):
            dx=torch.linalg.solve(Q+torch.diag(lm*dg+(1e-3*lm+1e-10)*dg.mean()),g)
            for r in(lr*.4,lr*1.6):
                e=en(th-r*dx)
                if math.isfinite(e[0]) and(best is None or e[0]<best[0][0]):best=(e,r,lm,dx)
        k+=1
        if best is None or best[0][0]>=E:lr*=.2;lam*=4
        else:(E,p,hp,nr),lr,lam,dx=best;th=th-lr*dx
        lr=min(lr,3.);lam=min(max(lam,1e-8),1.)
        if lr<1e-9:break
        if k in marks:log.append((k,float('%.2e'%((E-E0)/abs(E0)))))
    v=torch.as_tensor(vex)*sw;v=v/v.norm();return len(th),k,(E-E0)/abs(E0),(E-E0)/gap,1-float(p@v)**2,log
npar=lambda arm,V,d:sum(q.numel() for q in Net(arm,V,1.,d).parameters())
if __name__=='__main__':
    Lx,Ly=int(sys.argv[1]),int(sys.argv[2]);U,Vn=float(sys.argv[3]),float(sys.argv[4]);tm=float(sys.argv[5]);seeds=[int(x) for x in sys.argv[6].split(',')];arms=sys.argv[7].split(',');target=int(sys.argv[8])
    S=Sys(Lx,Ly);A=S.H(U,Vn);w,v=S.gs(A);print(f'{Lx}x{Ly} U={U} V={Vn} E0={w[0]:.5f}',flush=True)
    for sd in seeds:
        for a in arms:
            d=min(range(3,16),key=lambda q:abs(npar(a,S.V,q)-target));r=run(S,A,w[0],w[1]-w[0],v,a,d,sd,tm)
            print(f'seed {sd} {a:12s} d={d} P={r[0]} steps={r[1]} relerr={r[2]:.2e} dE/gap={r[3]:.3f} infid={r[4]:.2e}',r[5],flush=True)
