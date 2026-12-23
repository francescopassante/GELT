# predict the response map (mode density on spatial sites) and lam0. Train L=16, test L=24 (volume transfer) and held-out L=16
import sys,time,numpy as np,torch,torch.nn as nn,torch.nn.functional as F
torch.set_num_threads(1);T=float(sys.argv[2])
def feats(U):
    n,_,Nt,L,_,_,_=U.shape;d=lambda a:np.swapaxes(a.conj(),-1,-2);tr=lambda a:np.trace(a,axis1=-2,axis2=-1).real/2
    P=U[:,0,0]
    for t in range(1,Nt):P=P@U[:,0,t]
    f=[tr(P)]
    pl=lambda m,k:tr(U[:,m]@np.roll(U[:,k],-1,m+1)@d(np.roll(U[:,m],-1,k+1))@d(U[:,k]))
    f+=[pl(0,1).mean(1),pl(0,2).mean(1),pl(1,2).mean(1)]
    pair=[]  # covariant PAIR features: 1/2 Tr[P(x) S P(x+i)^dag S^dag], links at t=0
    for i in(1,2):
        S=U[:,i,0];pair.append(tr(P@S@d(np.roll(P,-1,i))@d(S)))
    return np.stack(f,1),np.stack(pair,1)
def load(L):
    z=np.load(f'modes_L{L}_b12.0.npz');a,b=feats(z['U']);return a,b,z['rho'][:,0].sum(1),z['lam'][:,0]
A=load(16);B=load(24);mu=A[0].mean((0,2,3),keepdims=True);sd=A[0].std((0,2,3),keepdims=True);m2=A[1].mean((0,2,3),keepdims=True);s2=A[1].std((0,2,3),keepdims=True)
prep=lambda D,p:torch.tensor(np.concatenate([(D[0]-mu)/sd]+([(D[1]-m2)/s2] if p else []),1)).float()
lm,ls=A[3].mean(),A[3].std()
class Net(nn.Module):
    def __init__(s,ci,w,ks,mode):
        super().__init__();s.mode=mode;l=[];c=ci
        for k in ks:l.append(nn.Conv2d(c,w,k,padding=k//2,padding_mode='circular'));c=w
        s.c=nn.ModuleList(l)
        if mode=='attn':s.q=nn.Linear(w,w);s.k=nn.Linear(w,w);s.v=nn.Linear(w,w)
        if mode=='pool':s.g=nn.Linear(w,1);s.v=nn.Linear(w,w)
        s.o=nn.Sequential(nn.Conv2d(w,w,1),nn.GELU(),nn.Conv2d(w,1,1));s.a=nn.Parameter(torch.zeros(()));s.b=nn.Parameter(torch.tensor(-.3))
    def forward(s,x):
        for i,c in enumerate(s.c):
            y=F.gelu(c(x));x=y+x if i else y
        B_,C,L,_=x.shape
        if s.mode in('attn','pool'):
            h=x.flatten(2).transpose(1,2)
            w=torch.softmax(s.q(h)@s.k(h).transpose(1,2)/C**.5,-1) if s.mode=='attn' else torch.softmax(s.g(h).transpose(1,2),-1).expand(-1,L*L,-1)
            x=x+(w@s.v(h)).transpose(1,2).reshape(x.shape)
        z=s.o(x).flatten(1);return z,s.a+s.b*(torch.logsumexp(z,1)-np.log(z.shape[1]))
def score(z,l,D):
    r=torch.tensor(D[2]).flatten(1);p=z.softmax(1);K=r.shape[1]//10;ov=(r*p).sqrt().sum(1).mean()
    cap=(r.gather(1,z.topk(K,1)[1]).sum(1)/r.topk(K,1)[0].sum(1)).mean();lam=torch.tensor((D[3]-lm)/ls).float()
    kl=(r*(torch.log(r+1e-12)-p.clamp_min(1e-12).log())).sum(1).mean()
    rr=np.corrcoef(l.numpy(),lam.numpy())[0,1]
    return f"KL {kl:.3f} overlap {ov:.3f} captured {cap:.3f} corr(lam) {rr:.3f}"
u=torch.tensor(A[2]).flatten(1);print("uniform baseline KL L16 %.3f"%(u*torch.log(u*u.shape[1]+1e-12)).sum(1).mean(),"L24 %.3f"%(lambda u:(u*torch.log(u*u.shape[1]+1e-12)).sum(1).mean())(torch.tensor(B[2]).flatten(1)))
arms={'gate1x1':(0,[1,1,1],''),'gate_rf1':(0,[3,1,1],''),'conv_rf3':(0,[3,3,3],''),'conv_rf6':(0,[5,5,5],''),'conv_rf3+pairfeat':(1,[3,3,3],''),'conv_rf3+pool':(0,[3,3,3],'pool'),'conv_rf3+attn':(0,[3,3,3],'attn'),'gate1x1+attn':(0,[1,1,1],'attn')}
sel=sys.argv[1].split(',');ntr=240
for s in sel:
  for seed in range(2):
    p,ks,mode=arms[s];torch.manual_seed(seed);X=prep(A,p);R=torch.tensor(A[2]);l=torch.tensor((A[3]-lm)/ls).float();n=Net(X.shape[1],24,ks,mode);o=torch.optim.AdamW(n.parameters(),3e-3,weight_decay=1e-2);t0=time.time();it=0
    while time.time()-t0<T/len(sel)/2:
        fr=(time.time()-t0)/(T/len(sel)/2)
        for g in o.param_groups:g['lr']=3e-3*min(1,(it+1)/20)*(1-.95*fr)
        i=torch.randint(0,ntr,(24,));x=X[i];r=R[i]
        # only flips: x1<->x2 would permute the anisotropic plaquette channels; translations are exact in the net
        z,h=n(x);r=r.flatten(1);loss=-(r*z.log_softmax(1)).sum(1).mean()+.3*((h-l[i])**2).mean();o.zero_grad();loss.backward();o.step();it+=1
    with torch.no_grad():
        print(s,seed,'it',it,'| L16 held-out:',score(*n(X[ntr:]),[a[ntr:] for a in A]),'| L24:',score(*n(prep(B,p)),B),flush=True)
