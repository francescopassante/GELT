# Pilot with the repo's own classes. 2D SU(2), L=12, ball R=5, pairs of adjoint charges in a colour singlet (n_y = -Ad(T^dag) n_x), each
# charge with a random +-1 tag; per-site target = the partner's tag. Training: partner at |d|_1 <= 3. Test: 1..3 and 4..5 (never seen).
# Flat gauge; the last line repeats the test on a Haar-random gauge transform of the same fields.
import torch, sys, time, math
from gelt.lattice import SU, l1_ball_offsets, build_transport_average
from gelt.blocks import GELT
from gelt.lcnn import LCNN, build_axis_transports
arm=sys.argv[1]; T_=float(sys.argv[2]); seed=int(sys.argv[3]); lr=float(sys.argv[4]); HI=int(sys.argv[5]); torch.set_num_threads(1); torch.manual_seed(seed)
L,R,NP,B,K=12,5,10,8,2; G=SU(2); gen=torch.Generator().manual_seed(100+seed)
off=torch.tensor([list(o) for o in l1_ball_offsets(2,R)]); dist=off.abs().sum(1)
sig=torch.tensor([[[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]],dtype=torch.complex64); eye=torch.eye(2,dtype=torch.complex64)
def fields(B,lo,hi):
    cand=off[(dist>=lo)&(dist<=hi)]; occ=torch.zeros(B,L,L); n=torch.zeros(B,L,L,3); s=torch.zeros(B,L,L); y=torch.zeros(B,L,L); b=torch.arange(B)
    for _ in range(NP):
        x=torch.randint(L,(B,2),generator=gen); d=cand[torch.randint(len(cand),(B,),generator=gen)]
        while True:
            z=(x+d)%L; bad=(occ[b,x[:,0],x[:,1]]+occ[b,z[:,0],z[:,1]])>0
            if not bad.any(): break
            x=torch.where(bad[:,None],torch.randint(L,(B,2),generator=gen),x); d=torch.where(bad[:,None],cand[torch.randint(len(cand),(B,),generator=gen)],d)
        v=torch.randn(B,3,generator=gen); v=v/v.norm(dim=1,keepdim=True); t=torch.randint(2,(2,B),generator=gen).float()*2-1
        for p,sg,a,c in ((x,1,0,1),(z,-1,1,0)):
            i,j=p[:,0],p[:,1]; occ[b,i,j]=1; n[b,i,j]=sg*v; s[b,i,j]=t[a]; y[b,i,j]=t[c]
    N=torch.einsum('bxya,aij->bxyij',n.to(torch.complex64),sig); e=eye.expand(B,L,L,2,2)
    W=torch.stack([N,s[...,None,None]*N,s[...,None,None]*e,occ[...,None,None]*e],1); return W,y,occ
def trans(U): return build_axis_transports(U,K,G) if arm[:4]=='lcnn' else build_transport_average(U,R,G)
if arm[:4]=='lcnn': net=LCNN(G,L,2,K,int(arm[4:] or 8),3,reduction='none',in_channels=4)
else:
    net=GELT(G,L,2,R,2,2,d_qkv=4,reduction='none',in_channels=4,d_model=8,alpha_mode='frozen' if arm=='frozen' else 'softmax')
    if arm=='gelt0':
        for l in net.gemhsa_models: l.rope_freq.data.zero_(); l.rope_freq.requires_grad_(False)
dof=sum(p.numel()*(2 if p.is_complex() else 1) for p in net.parameters() if p.requires_grad)
U1=eye.expand(1,2,L,L,2,2).clone(); T1=trans(U1); TT=T1.expand(B,*T1.shape[1:]); opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=0); t0=time.time(); k=0; bad=0
while time.time()-t0<T_:
    fr=(time.time()-t0)/T_
    for g in opt.param_groups: g['lr']=lr*min(1,(k+1)/30)*max(.02,.5*(1+math.cos(math.pi*fr)))
    W,y,m=fields(B,1,HI); l=(((net(W,TT)-y)**2)*m).sum()/m.sum(); opt.zero_grad(); l.backward(); gn=nn_=torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
    if torch.isfinite(gn): opt.step()
    else: bad+=1
    k+=1
@torch.no_grad()
def r2(lo,hi,gauge=False):
    a=c=0
    for _ in range(12):
        W,y,m=fields(B,lo,hi); X=TT
        if gauge:
            O=G.project(torch.randn(B,L,L,2,2,dtype=torch.complex64)); W=O[:,None]@W@O.conj().transpose(-1,-2)[:,None]
            U=torch.stack([O@torch.roll(O,-1,1+mu).conj().transpose(-1,-2) for mu in (0,1)],1); X=trans(U)
        a+=(((net(W,X)-y)**2)*m).sum().item(); c+=m.sum().item()
    return 1-a/c
print(f'{arm:8s} trained on 1-{HI} seed {seed} lr {lr:g} real DOF {dof:6d} steps {k:5d} ({1e3*T_/k:.0f} ms) skipped {bad} | R2 seen 1-3: {r2(1,3):+.3f}  never seen 4-5: {r2(4,5):+.3f} | seen, random gauge: {r2(1,3,True):+.3f}',flush=True)

if arm=='gelt0':      # same parameters, larger lattice and ball: L 12->20, R 5->8, same density, partners at 6-8
    P={k:v for k,v in net.named_parameters()}; L,R,NP,B=20,8,28,4
    big=GELT(G,L,2,R,2,2,d_qkv=4,reduction='none',in_channels=4,d_model=8); big.load_state_dict({**big.state_dict(),**{k:v.data for k,v in P.items()}})
    off=torch.tensor([list(o) for o in l1_ball_offsets(2,R)]); dist=off.abs().sum(1); net=big
    TT=trans(eye.expand(1,2,L,L,2,2).clone()); TT=TT.expand(B,*TT.shape[1:])
    print(f'         same weights at L=20, R=8 (145 sites in the ball, 2.4x the candidates): partners at 6-8 R2 {r2(6,8):+.3f}',flush=True)
