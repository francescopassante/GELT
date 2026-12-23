# Pilot with the repo's own classes. 2D SU(2), L=12, ball R=5, pairs of adjoint charges in a colour singlet (n_y = -Ad(T^dag) n_x), each
# charge with a random +-1 tag; per-site target = the partner's tag. Training: partner at |d|_1 <= 3. Test: 1..3 and 4..5 (never seen).
# Flat gauge; the last line repeats the test on a Haar-random gauge transform of the same fields.
import torch, sys, time, math
from gelt.lattice import SU, l1_ball_offsets, build_transport_average
from gelt.blocks import GELT
from gelt.lcnn import LCNN, build_axis_transports
arm=sys.argv[1]; T_=float(sys.argv[2]); seed=int(sys.argv[3]); lr=float(sys.argv[4]); HI=int(sys.argv[5]); torch.set_num_threads(2); STEPS=int(T_); torch.manual_seed(seed)
L,R,NP,B,K=20,8,28,2,2; G=SU(2); gen=torch.Generator().manual_seed(100+seed)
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
U1=eye.expand(1,2,L,L,2,2).clone(); T1=trans(U1); TT=T1.expand(B,*T1.shape[1:]); P=torch.load(f'{arm}_s{seed}.pt'); net.load_state_dict({**net.state_dict(),**P})
@torch.no_grad()
def r2(lo,hi,gauge=False):
    a=c=0
    for _ in range(8):
        W,y,m=fields(B,lo,hi); X=TT
        if gauge:
            O=G.project(torch.randn(B,L,L,2,2,dtype=torch.complex64)); W=O[:,None]@W@O.conj().transpose(-1,-2)[:,None]
            U=torch.stack([O@torch.roll(O,-1,1+mu).conj().transpose(-1,-2) for mu in (0,1)],1); X=trans(U)
        a+=(((net(W,X)-y)**2)*m).sum().item(); c+=m.sum().item()
    return 1-a/c

@torch.no_grad()
def rule(lo,hi):          # one line, no training: the tag of the candidate whose colour is most antiparallel
    a=c=0
    for _ in range(8):
        W,y,m=fields(B,lo,hi); n=torch.einsum('bxyij,aji->bxya',W[:,0],sig).real/2; s=W[:,2,...,0,0].real
        nb=torch.stack([torch.roll(n,(-int(d[0]),-int(d[1])),(1,2)) for d in off],3); sb=torch.stack([torch.roll(s,(-int(d[0]),-int(d[1])),(1,2)) for d in off],3)
        p=sb.gather(3,(n[:,:,:,None]*nb).sum(-1).argmin(3,keepdim=True))[...,0]; a+=(((p-y)**2)*m).sum().item(); c+=m.sum().item()
    return 1-a/c
print(f'seed {seed} trained at L=12 R=5 on 1-3, run at L=20 R=8: partners at 6-8 R2 {r2(6,8):+.3f} | one-line rule {rule(6,8):+.3f}',flush=True)
